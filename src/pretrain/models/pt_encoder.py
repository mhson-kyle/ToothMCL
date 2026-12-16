from contextlib import contextmanager, nullcontext

import torch
from torch.utils.checkpoint import checkpoint
import torch.nn as nn

from .pt_blocks import TransitionDown, TransitionUp


@contextmanager
def _temporary_batchnorm_buffers(stage):
    """Recompute with batch statistics, writing running updates into temporary buffers."""
    originals = []
    try:
        for layer in stage.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm) and layer.track_running_stats:
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    buffer = getattr(layer, name)
                    originals.append((layer, name, buffer))
                    setattr(layer, name, buffer.clone())
        yield
    finally:
        for layer, name, buffer in originals:
            setattr(layer, name, buffer)


def _checkpoint_stage(stage, inputs):
    return checkpoint(stage, inputs, use_reentrant=False,
                      context_fn=lambda: (nullcontext(), _temporary_batchnorm_buffers(stage)))


class PointTransformerEncoder(nn.Module):
    def __init__(
        self,
        block,
        blocks,
        in_channels,
        mask_head=None,
        planes=None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.in_planes = in_channels
        self.mask_head = mask_head
        self.use_checkpoint = use_checkpoint
        planes = [32, 64, 128, 256, 512]

        fpn_planes, fpnhead_planes, share_planes = 128, 64, 8
        stride, nsample = [1, 4, 4, 4, 4], [8, 16, 16, 16, 16]

        self.enc1 = self._make_enc(
            block,
            planes[0],
            blocks[0],
            share_planes,
            stride=stride[0],
            nsample=nsample[0],
        )  # N/1   - planes(fdims)=32,  blocks=2, nsample=8

        self.enc2 = self._make_enc(
            block,
            planes[1],
            blocks[1],
            share_planes,
            stride=stride[1],
            nsample=nsample[1],
        )  # N/4   - planes(fdims)=64,  blocks=3, nsample=16

        self.enc3 = self._make_enc(
            block,
            planes[2],
            blocks[2],
            share_planes,
            stride=stride[2],
            nsample=nsample[2],
        )  # N/16  - planes(fdims)=128, blocks=4, nsample=16

        self.enc4 = self._make_enc(
            block,
            planes[3],
            blocks[3],
            share_planes,
            stride=stride[3],
            nsample=nsample[3],
        )  # N/64  - planes(fdims)=256, blocks=6, nsample=16

        self.enc5 = self._make_enc(
            block,
            planes[4],
            blocks[4],
            share_planes,
            stride=stride[4],
            nsample=nsample[4],
        )  # N/256 - planes(fdims)=512, blocks=3, nsample=16

        self.dec5 = self._make_dec(
            block, planes[4], 2, share_planes, nsample=nsample[4], is_head=True
        )  # transform p5

        self.dec4 = self._make_dec(
            block, planes[3], 2, share_planes, nsample=nsample[3]
        )  # fusion p5 and p4

        self.dec3 = self._make_dec(
            block, planes[2], 2, share_planes, nsample=nsample[2]
        )  # fusion p4 and p3

        self.dec2 = self._make_dec(
            block, planes[1], 2, share_planes, nsample=nsample[1]
        )  # fusion p3 and p2

        self.dec1 = self._make_dec(
            block, planes[0], 2, share_planes, nsample=nsample[0]
        )  # fusion p2 and p1

    def _make_enc(self, block, planes, blocks, share_planes=8, stride=1, nsample=16):
        """
        stride = 1 => TransitionDown = mlp, [block, ...]
        stride > 1 =>
        """
        layers = [
            TransitionDown(self.in_planes, planes * block.expansion, stride, nsample)
        ]
        self.in_planes = planes * block.expansion  # expansion default to 1
        for _ in range(1, blocks):
            layers.append(
                block(self.in_planes, self.in_planes, share_planes, nsample=nsample)
            )
        return nn.Sequential(*layers)

    def _make_dec(
        self, block, planes, blocks, share_planes=8, nsample=16, is_head=False
    ):
        layers = []
        layers.append(
            TransitionUp(self.in_planes, None if is_head else planes * block.expansion)
        )
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.in_planes, self.in_planes, share_planes, nsample=nsample)
            )
        return nn.Sequential(*layers)

    def forward(self, inputs):
        """
        input:
            inputs[0] -> pxo -> batch_size, channel, 24000
            inputs[1] -> target -> batch_size, 24000
            inputs[2] -> pxo_prev -> batch_size, channel(32), 24000
        """
        B, C, N = inputs[0].shape
        pxo = inputs[0].permute(0, 2, 1)  # (B, N, C)
        x0 = pxo.reshape(-1, C)  # (B * N, C)
        p0 = pxo[:, :, :3].reshape(-1, 3).contiguous()  # (B * N, 3)
        o0 = torch.arange(
            1, B + 1, dtype=torch.int, device=inputs[0].device
        )  # (B, ) (1, 2, ..., B)
        o0 *= N  # (B, ) (N, 2N, ..., BN)

        stage_list = {"inputs": inputs}

        def run(stage, inputs):
            if self.use_checkpoint and torch.is_grad_enabled():
                return _checkpoint_stage(stage, inputs)
            return stage(inputs)

        p1, x1, o1 = run(self.enc1, [p0, x0, o0])
        p2, x2, o2 = run(self.enc2, [p1, x1, o1])
        p3, x3, o3 = run(self.enc3, [p2, x2, o2])
        p4, x4, o4 = run(self.enc4, [p3, x3, o3])
        p5, x5, o5 = run(self.enc5, [p4, x4, o4])

        down_list = [
            {
                "p_out": p1,
                "f_out": x1,
                "offset": o1,
            },  # (n, 3), (n, base_fdims), (b) - default base_fdims = 32
            {"p_out": p2, "f_out": x2, "offset": o2},  # n_1
            {"p_out": p3, "f_out": x3, "offset": o3},  # n_2
            {"p_out": p4, "f_out": x4, "offset": o4},  # n_3
            {"p_out": p5, "f_out": x5, "offset": o5},  # n_4 - fdims = 512
        ]
        stage_list["down"] = down_list

        return stage_list
