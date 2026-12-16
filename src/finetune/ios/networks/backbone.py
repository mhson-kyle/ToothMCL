import torch
import torch.nn as nn

from .blocks import PointTransformerBlock, TransitionDown, TransitionUp
from .heads import MultiHead


class PointTransformerSeg(nn.Module):
    def __init__(self, block, blocks, c, k, planes=None, block_num=None, config=None, **kwargs):
        super().__init__()
        self.c = c
        self.in_planes = c
        self.k = k
        self.block_num = block_num
        planes = config.planes

        if 'share_planes' not in config:
            config.share_planes = 8
        share_planes = config.share_planes

        stride, nsample = config.stride, config.nsample
        self.enc1 = self._make_enc(block, planes[0], blocks[0], share_planes, stride=stride[0], nsample=nsample[0])  # N/1   - planes(fdims)=32,  blocks=2, nsample=8
        self.enc2 = self._make_enc(block, planes[1], blocks[1], share_planes, stride=stride[1], nsample=nsample[1])  # N/4   - planes(fdims)=64,  blocks=3, nsample=16
        if self.block_num>=3:
            self.enc3 = self._make_enc(block, planes[2], blocks[2], share_planes, stride=stride[2], nsample=nsample[2])  # N/16  - planes(fdims)=128, blocks=4, nsample=16
            if self.block_num==5:
                self.enc4 = self._make_enc(block, planes[3], blocks[3], share_planes, stride=stride[3], nsample=nsample[3])  # N/64  - planes(fdims)=256, blocks=6, nsample=16
                self.enc5 = self._make_enc(block, planes[4], blocks[4], share_planes, stride=stride[4], nsample=nsample[4])  # N/256 - planes(fdims)=512, blocks=3, nsample=16
                self.dec5 = self._make_dec(block, planes[4], 2, share_planes, nsample=nsample[4], is_head=bool(block_num-1==4))  # transform p5
                self.dec4 = self._make_dec(block, planes[3], 2, share_planes, nsample=nsample[3], is_head=bool(block_num-1==3) )  # fusion p5 and p4
            self.dec3 = self._make_dec(block, planes[2], 2, share_planes, nsample=nsample[2], is_head=bool(block_num-1==2))  # fusion p4 and p3
        self.dec2 = self._make_dec(block, planes[1], 2, share_planes, nsample=nsample[1], is_head=bool(block_num-1==1))  # fusion p3 and p2
        self.dec1 = self._make_dec(block, planes[0], 2, share_planes, nsample=nsample[0])  # fusion p2 and p1
        config.num_layers = block_num
        config.num_classes = k
        self.cls_head = MultiHead(planes, config.multi, config, k=self.k)

    def _make_enc(self, block, planes, blocks, share_planes=8, stride=1, nsample=16):
        layers = []
        layers.append(TransitionDown(self.in_planes, planes * block.expansion, stride, nsample))
        self.in_planes = planes * block.expansion  # expansion default to 1
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, self.in_planes, share_planes, nsample=nsample))
        return nn.Sequential(*layers)

    def _make_dec(self, block, planes, blocks, share_planes=8, nsample=16, is_head=False):
        layers = []
        layers.append(TransitionUp(self.in_planes, None if is_head else planes * block.expansion))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, self.in_planes, share_planes, nsample=nsample))
        return nn.Sequential(*layers)

    def forward(self, points):
        B, C, N = points.shape
        pxo = points.permute(0, 2, 1)
        x0 = pxo.reshape(-1, C)
        p0 = pxo[:,:,:3].reshape(-1, 3).contiguous()
        o0 = torch.arange(1, B+1, dtype=torch.int).cuda()
        o0 *= N

        stage_list = {}

        if self.block_num==5:
            p1, x1, o1 = self.enc1([p0, x0, o0])
            p2, x2, o2 = self.enc2([p1, x1, o1])
            p3, x3, o3 = self.enc3([p2, x2, o2])
            p4, x4, o4 = self.enc4([p3, x3, o3])
            p5, x5, o5 = self.enc5([p4, x4, o4])
            down_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # (n, 3), (n, base_fdims), (b) - default base_fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
                {'p_out': p3, 'f_out': x3, 'offset': o3},  # n_2
                {'p_out': p4, 'f_out': x4, 'offset': o4},  # n_3
                {'p_out': p5, 'f_out': x5, 'offset': o5},  # n_4 - fdims = 512
            ]
            stage_list['down'] = down_list

            x5 = self.dec5[1:]([p5, self.dec5[0]([p5, x5, o5]), o5])[1]  # no upsample - concat with per-cloud mean: mlp[ x, mlp[mean(x)] ]
            x4 = self.dec4[1:]([p4, self.dec4[0]([p4, x4, o4], [p5, x5, o5]), o4])[1]
            x3 = self.dec3[1:]([p3, self.dec3[0]([p3, x3, o3], [p4, x4, o4]), o3])[1]
            x2 = self.dec2[1:]([p2, self.dec2[0]([p2, x2, o2], [p3, x3, o3]), o2])[1]
            x1 = self.dec1[1:]([p1, self.dec1[0]([p1, x1, o1], [p2, x2, o2]), o1])[1]
            up_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # n_0 = n, fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
                {'p_out': p3, 'f_out': x3, 'offset': o3},  # n_2
                {'p_out': p4, 'f_out': x4, 'offset': o4},  # n_3
                {'p_out': p5, 'f_out': x5, 'offset': o5},  # n_4 - fdims = 512 (extracted through dec5 = mlps)
            ]
            stage_list['up'] = up_list

        elif self.block_num==3:
            p1, x1, o1 = self.enc1([p0, x0, o0])
            p2, x2, o2 = self.enc2([p1, x1, o1])
            p3, x3, o3 = self.enc3([p2, x2, o2])
            down_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # (n, 3), (n, base_fdims), (b) - default base_fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
                {'p_out': p3, 'f_out': x3, 'offset': o3},  # n_2
            ]
            stage_list['down'] = down_list

            x3 = self.dec3[1:]([p3, self.dec3[0]([p3, x3, o3]), o3])[1]
            x2 = self.dec2[1:]([p2, self.dec2[0]([p2, x2, o2], [p3, x3, o3]), o2])[1]
            x1 = self.dec1[1:]([p1, self.dec1[0]([p1, x1, o1], [p2, x2, o2]), o1])[1]
            up_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # n_0 = n, fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
                {'p_out': p3, 'f_out': x3, 'offset': o3},  # n_2
            ]

            stage_list['up'] = up_list

        elif self.block_num==2:
            p1, x1, o1 = self.enc1([p0, x0, o0])
            p2, x2, o2 = self.enc2([p1, x1, o1])
            down_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # (n, 3), (n, base_fdims), (b) - default base_fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
            ]
            stage_list['down'] = down_list

            x2 = self.dec2[1:]([p2, self.dec2[0]([p2, x2, o2]), o2])[1]
            x1 = self.dec1[1:]([p1, self.dec1[0]([p1, x1, o1], [p2, x2, o2]), o1])[1]
            up_list = [
                {'p_out': p1, 'f_out': x1, 'offset': o1},  # n_0 = n, fdims = 32
                {'p_out': p2, 'f_out': x2, 'offset': o2},  # n_1
            ]

            stage_list['up'] = up_list


        logits, _ = self.cls_head(stage_list)
        return logits.view(B, N, self.k).permute(0, 2, 1)


def get_model(**kwargs):
    from .config import CfgNode, load_cfg_from_cfg_file
    import os
    dir_path = os.path.dirname(os.path.realpath(__file__))
    cfg = load_cfg_from_cfg_file(os.path.join(dir_path, "default.yaml"))
    cfg = CfgNode(cfg, default='')
    cfg["base_fdim"] = 32
    cfg["planes"] = kwargs["planes"]
    cfg["nstride"] = kwargs["stride"]
    cfg["nsample"] = kwargs["nsample"]
    cfg["stride"] = kwargs["stride"]
    cfg["block_num"] = kwargs["block_num"]
    kwargs["config"] = cfg
    model = PointTransformerSeg(PointTransformerBlock, **kwargs)
    return model
