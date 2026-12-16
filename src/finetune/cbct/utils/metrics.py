import math

import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete


def predict_volume(model, image, args, device):
    with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
        return sliding_window_inference(image, tuple(args.roi), args.sw_batch_size, model,
                                        overlap=args.infer_overlap)


def validate(model, loader, args, device):
    model.eval()
    metric = DiceMetric(include_background=False, reduction='mean', get_not_nans=True, ignore_empty=True)
    tooth_metric = (DiceMetric(include_background=False, reduction='mean', get_not_nans=True, ignore_empty=True)
                    if args.out_channels == 34 else None)
    empty_fractions = []
    post_label = AsDiscrete(to_onehot=args.out_channels)
    post_pred = AsDiscrete(argmax=True, to_onehot=args.out_channels)
    with torch.no_grad():
        for batch in loader:
            image, label = batch['image'].to(device), batch['label'].to(device)
            logits = predict_volume(model, image, args, device)
            labels = decollate_batch(label)
            predictions = [post_pred(x) for x in decollate_batch(logits)]
            one_hot_labels = [post_label(x) for x in labels]
            metric(y_pred=predictions, y=one_hot_labels)
            if tooth_metric is not None:
                # Class 33 is metal; preserve classes 0 through 32 for tooth-only Dice.
                tooth_metric(y_pred=[x[:33] for x in predictions], y=[x[:33] for x in one_hot_labels])
            for pred, target in zip(predictions, labels):
                if not torch.any(target != 0):
                    # All predicted foreground is false positive for an empty label.
                    empty_fractions.append(float((1.0 - pred[0].float().mean()).item()))
    score, count = metric.aggregate()
    if count.item() == 0 or not math.isfinite(score.item()):
        raise RuntimeError('Validation produced no finite foreground Dice values.')
    details = {'validation/empty_label_cases': len(empty_fractions)}
    if empty_fractions:
        details['validation/empty_case_mean_foreground_fraction'] = sum(empty_fractions) / len(empty_fractions)
    if tooth_metric is not None:
        tooth_score, tooth_count = tooth_metric.aggregate()
        if tooth_count.item() and math.isfinite(tooth_score.item()):
            details['validation/tooth_mean_dice'] = float(tooth_score.item())
    return float(score.item()), details


def predict_labels(model, image, args, *, tta=False):
    """Predict an RAS volume, optionally averaging left-right mirror probabilities."""
    logits = predict_volume(model, image, args, image.device)
    if not tta:
        return logits.argmax(1, keepdim=True).byte()
    if logits.size(1) not in (33, 34):
        raise ValueError('CBCT TTA requires 32 tooth IDs, background and optional metal.')
    # Swap the two eight-tooth quadrants of each jaw. Keep background and metal.
    order = [0, *range(9, 17), *range(1, 9), *range(25, 33), *range(17, 25)]
    if logits.size(1) == 34:
        order.append(33)
    swap = torch.tensor(order, device=image.device)
    mirrored = predict_volume(model, image.flip(2), args, image.device)
    labels = torch.empty_like(logits[:, :1], dtype=torch.uint8)
    # Limit temporary probability tensors to 16 slices at a time.
    width = logits.size(2)
    for start in range(0, width, 16):
        end = min(start + 16, width)
        a = logits[:, :, start:end]
        b = mirrored[:, :, width-end:width-start].index_select(1, swap).flip(2)
        probs = torch.lerp(a.float().softmax(1), b.float().softmax(1), 0.5)
        labels[:, :, start:end] = probs.argmax(1, keepdim=True)
    return labels
