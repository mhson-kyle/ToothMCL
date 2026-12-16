from collections import defaultdict

import numpy as np
import torch


def class_counts(pred, gt, num_classes):
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape or not gt.size:
        raise ValueError('Predictions and labels must cover the same nonempty point set.')
    for values in (pred, gt):
        if values.min() < 0 or values.max() >= num_classes or not np.equal(values, values.astype(int)).all():
            raise ValueError('Invalid segmentation class index.')
    indices = gt.astype(np.int64) * num_classes + pred.astype(np.int64)
    counts = np.bincount(indices.ravel(), minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return counts.diagonal(), counts.sum(axis=1), counts.sum(axis=0)


def tooth_dice(intersection, actual, predicted):
    """Mean over tooth IDs present in the reference. Class zero is background."""
    present = actual > 0
    present[0] = False
    if not present.any():
        return float('nan')
    return float(np.mean(2 * intersection[present] / (actual + predicted)[present]))


class ValidationDice:
    def __init__(self):
        self.by_dataset = defaultdict(list)

    def update(self, logits, batch):
        if logits.ndim != 3 or logits.shape[1] != 17:
            raise ValueError("Validation tooth Dice requires logits with shape [batch, 17, points].")
        predictions = logits.detach().argmax(dim=1).to(torch.uint8).cpu().numpy()
        labels = batch["gt_seg_label"][:, 0, :].numpy()
        if predictions.shape != labels.shape:
            raise ValueError("Validation predictions and labels must cover the same points.")

        for pred, label, dataset, length in zip(predictions, labels, batch["dataset"], batch["valid_points"]):
            # The loader subtracts one from each ground-truth class and appends any padding.
            gt = label[:length] + 1
            pred = pred[:length]
            score = tooth_dice(*class_counts(pred, gt, 17))
            scores = self.by_dataset[dataset]
            if np.isfinite(score):
                scores.append(score)

    def summary(self):
        scores = {
            "val_tooth_dice_" + dataset: np.mean(values) if values else float("nan")
            for dataset, values in self.by_dataset.items()
        }
        scores["val_tooth_dice_macro"] = np.mean(list(scores.values())) if scores else float("nan")
        return scores


def predict_labels(model, features, *, tta=False):
    """Predict point IDs from (batch, XYZ + normals, points) features."""
    if not tta:
        return model([features])['cls_pred'].argmax(1)
    angle = np.deg2rad(8)
    c, s = np.cos(angle), np.sin(angle)
    rotation = features.new_tensor([[c, -s], [s, c]])
    total = 0
    for mirror in (False, True):
        for transform in (None, rotation, rotation.T):
            view = features.clone()
            if mirror:
                view[:, [0, 3]] *= -1
            if transform is not None:
                # Rotate coordinates and surface normals around the same Z axis.
                for start in (0, 3):
                    xy = view[:, start:start + 2]
                    xy.copy_(transform @ xy)
            logits = model([view.contiguous()])['cls_pred']
            if mirror:
                logits = logits[:, [0, *range(9, 17), *range(1, 9)]]
            total = total + logits.float().softmax(1)
    return total.argmax(1)
