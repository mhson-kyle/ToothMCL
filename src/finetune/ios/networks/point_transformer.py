import torch
import torch.nn as nn

from .backbone import get_model
import torch.nn.functional as F
from finetune.ios.utils.utils import LossMap


class PointTransformerModule(nn.Module):
    def __init__(self, config):
        self.config = config

        super().__init__()
        self.first_ins_cent_model = get_model(
            **config["model_parameter"],
            c=config["model_parameter"]["input_feat"],
            k=16 + 1)

    def forward(self, inputs):
        return {"cls_pred": self.first_ins_cent_model(inputs[0])}

    def get_loss(self, gt_seg_label_1, sem_1):
        # Shift background (-1) and tooth IDs (0–15) to classes 0–16.
        tooth_class_loss_1 = F.cross_entropy(sem_1, gt_seg_label_1.squeeze(1).long() + 1)
        return {
            "tooth_class_loss_1": (tooth_class_loss_1, self.config["loss"]["tooth_class_loss_1"]),
        }

    def step(self, batch_item, return_logits=False):
        points = batch_item["feat"].cuda()
        seg_label = batch_item["gt_seg_label"].cuda()

        output = self.forward([points])

        loss_meter = LossMap()
        loss_meter.add_loss_by_dict(
            loss_dict=self.get_loss(
                seg_label,
                output["cls_pred"],
            )
        )

        if return_logits:
            return loss_meter, output["cls_pred"]
        return loss_meter


def restore_checkpoint(model, checkpoint, optimizer=None, jaw=None):
    """Load segmentation weights and optionally resume the single optimizer group."""
    if "model_state_dict" not in checkpoint and jaw in checkpoint:
        checkpoint = checkpoint[jaw]
    weights = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    removed = ("first_ins_cent_model.mask_head.", "first_ins_cent_model.offset_head.",
               "first_ins_cent_model.criterion.contrast_head.")
    active = {k: v for k, v in weights.items() if not k.startswith(removed)}
    model.load_state_dict(active, strict=True)
    if optimizer is None:
        return

    saved = checkpoint["optimizer_state_dict"]
    if len(active) != len(weights):
        # The optimizer used model.parameters() order. BatchNorm buffers have no slots.
        buffers = (".running_mean", ".running_var", ".num_batches_tracked")
        names = [name for name in weights if not name.endswith(buffers)]
        group, = saved["param_groups"]
        retained = [name for name in names if name in active]
        if len(names) != len(group["params"]) or retained != list(dict(model.named_parameters())):
            raise ValueError("Cannot match optimizer slots to segmentation parameters.")
        ids = [idx for name, idx in zip(names, group["params"]) if name in active]
        state = {idx: saved["state"][idx] for idx in ids if idx in saved["state"]}
        saved = {"param_groups": [dict(group, params=ids)], "state": state}
    optimizer.load_state_dict(saved)


def set_mode(model, mode):
    model.eval()
    if mode == 'batch':
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.train()
                m.track_running_stats = False  # Keep all checkpoint buffers fixed.
