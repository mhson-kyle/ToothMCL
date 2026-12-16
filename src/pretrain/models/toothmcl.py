import math

import torch
from torch import nn
from torch.nn import functional as F


class ToothMCL(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.cbct_mask = args.cbct_weight > 0
        self.ios_mask = args.ios_weight > 0
        checkpointing = not args.no_gradient_checkpointing
        from .swin_encoder import SwinEncoder
        from .pt_blocks import PointTransformerBlock
        from .pt_encoder import PointTransformerEncoder

        self.image_encoder = SwinEncoder(3, 1, args.feature_size, args.dropout_path_rate, checkpointing)
        # Keep both checkpoint keys for the same PointTransformer.
        self.pcd_lower_encoder = self.pcd_upper_encoder = PointTransformerEncoder(
            PointTransformerBlock, [2, 3, 4, 6, 3], 6, use_checkpoint=checkpointing
        )
        self.projection_image = nn.Conv1d(16 * args.feature_size, 512, 1)
        self.projection_pcd = nn.Conv1d(512, 512, 1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def forward(self, image, ios_lower, ios_upper, label=None):
        output = {'logit_scale': self.logit_scale.exp(), 'logit_bias': self.logit_bias}
        feature = self.image_encoder(image, deepest_only=True)
        output['image_feature'] = self.projection_image(feature.flatten(2))
        if self.cbct_mask:
            mask = F.interpolate(label.float(), size=feature.shape[2:], mode='trilinear', align_corners=False)
            output['image_mask'] = (mask > 0.5).float().flatten(1)
        features, masks = [], []
        for jaw, encoder in ((ios_lower, self.pcd_lower_encoder), (ios_upper, self.pcd_upper_encoder)):
            stage = encoder([jaw[:, :6]])['down'][-1]
            features.append(stage['f_out'].reshape(len(jaw), -1, 512).transpose(1, 2))
            if self.ios_mask:
                masks.append(point_mask(jaw, stage))
        output['pcd_feature'] = self.projection_pcd(torch.cat(features, dim=2))
        if self.ios_mask:
            output['pcd_mask'] = torch.cat(masks, dim=1)
        return output


def point_mask(jaw, stage):
    """Use a strict majority of the nearest 64 input points at each token."""
    from ..external_libs.pointops.functions import pointops

    batch, _, count = jaw.shape
    offsets = torch.arange(1, batch + 1, dtype=torch.int, device=jaw.device) * count
    neighbors = pointops.queryandgroup(
        nsample=64, xyz=jaw[:, :3].transpose(1, 2).reshape(-1, 3).contiguous(),
        new_xyz=stage['p_out'], feat=(jaw[:, 6] > 0.5).float().reshape(-1, 1),
        idx=None, offset=offsets, new_offset=stage['offset'], use_xyz=False,
    )
    return ((neighbors > 0.5).sum(dim=1) > 32).float().view(batch, -1)
