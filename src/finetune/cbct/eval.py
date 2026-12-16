#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from types import SimpleNamespace

import numpy as np
import torch
from monai import data, transforms as T

DATA_ROOT = Path(__file__).resolve().parents[3] / 'data'
from finetune.cbct.datasets.loaders import load_cases, volume_transforms
from finetune.cbct.networks.swin_unetr import build_model
from finetune.cbct.utils.metrics import predict_labels
from finetune.cbct.utils.postprocess import postprocess


def add_arguments(parser):
    parser.add_argument('--checkpoint', type=Path, help='Trusted segmentation checkpoint')
    parser.add_argument('--dataset', nargs='+', type=str.lower,
                        help='One or more held-out datasets')
    parser.add_argument('--split-csv', type=Path, nargs='+', required=True,
                        help='One split CSV per dataset, in the same order as --dataset')
    parser.add_argument('--output-dir', type=Path, help='New or empty report directory')
    parser.add_argument('--data-dir', type=Path, help='Override the data root')
    parser.add_argument('--device', default='cuda', help='Torch device, e.g. cuda:0')
    parser.add_argument('--tta', action='store_true',
                        help='Average class probabilities across the original and left-right mirrored views')
    parser.add_argument('--postprocess', action=argparse.BooleanOptionalAction, default=True,
                        help='Clean tooth predictions before saving or scoring (default: enabled)')
    parser.add_argument('--save-predictions', action=argparse.BooleanOptionalAction, default=True,
                        help='Save evaluated class maps as NPZ files by default')


def check_arguments(parser, args):
    if not args.checkpoint or not args.dataset or not args.output_dir:
        parser.error('Provide --checkpoint, --dataset and --output-dir.')
    if any(not re.fullmatch(r'[a-z0-9][a-z0-9_.-]*', name) for name in args.dataset):
        parser.error('Use letters, numbers, dots, underscores or hyphens in dataset names.')
    if len(set(args.dataset)) != len(args.dataset):
        parser.error('A dataset was selected twice.')
    if len(args.split_csv) != len(args.dataset):
        parser.error('Provide one --split-csv path per dataset in --dataset order.')
    if len({path.resolve() for path in args.split_csv}) != len(args.split_csv):
        parser.error('A split CSV was selected twice.')
    for path in args.split_csv:
        if not path.is_file():
            parser.error(f'Split CSV not found: {path}')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error('Use a new or empty --output-dir to avoid mixing reports.')


def class_counts(pred, gt, num_classes):
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape or not gt.size:
        raise ValueError('Predictions and labels must cover the same nonempty grid.')
    # Bound temporary memory for large CBCT volumes.
    matrix = np.zeros(num_classes ** 2, dtype=np.int64)
    for start in range(0, gt.size, 1_000_000):
        stop = start + 1_000_000
        p, g = pred.flat[start:stop], gt.flat[start:stop]
        for values in (p, g):
            if values.min() < 0 or values.max() >= num_classes or not np.equal(values, values.astype(int)).all():
                raise ValueError('Invalid segmentation class index.')
        matrix += np.bincount(g.astype(np.int64) * num_classes + p.astype(np.int64), minlength=matrix.size)
    counts = matrix.reshape(num_classes, num_classes)
    return counts.diagonal(), counts.sum(axis=1), counts.sum(axis=0)


def mean(values):
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(valid)) if valid else None


def scores(pred, gt, classes, teeth):
    hit, actual, predicted = class_counts(pred, gt, classes)
    total = actual + predicted
    used = total > 0
    dice = 2 * hit / np.maximum(total, 1)
    iou = hit / np.maximum(total - hit, 1)
    rows = []
    for c in range(1, teeth + 1):
        if used[c]:
            rows.append(dict(tooth=c, reference_count=int(actual[c]), predicted_count=int(predicted[c]),
                             dice=float(dice[c]), iou=float(iou[c]),
                             precision=float(hit[c] / max(predicted[c], 1)),
                             recall=float(hit[c] / actual[c]) if actual[c] else None))
    present = [r for r in rows if r['reference_count']]
    metrics = dict(tooth_dice=mean(r['dice'] for r in present),
                   miou=float(iou[used].mean()), accuracy=float(hit.sum() / actual.sum()),
                   precision=mean(r['precision'] for r in present), recall=mean(r['recall'] for r in present),
                   false_tooth_classes=len(rows) - len(present),
                   background_dice=float(dice[0]) if used[0] else None,
                   foreground_dice=mean(dice[1:][actual[1:] > 0]))
    return metrics, rows


def write_csv(path, rows, fields):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Report:
    def __init__(self, args):
        self.directory = args.output_dir
        self.save_predictions = args.save_predictions
        self.scans = []
        self.teeth = []

    def add(self, dataset, index, pred, gt, classes, teeth, *, affine):
        metrics, rows = scores(pred, gt, classes, teeth)
        scan = f'{dataset}_{index:05d}'
        self.scans.append(dict(dataset=dataset, scan=scan, **metrics))
        self.teeth.extend(dict(dataset=dataset, scan=scan, **row) for row in rows)
        if self.save_predictions:
            folder = self.directory / 'predictions'
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f'{scan}.npz').open('xb') as f:
                np.savez_compressed(f, prediction=pred.astype(np.uint8), affine=affine)

    def write(self):
        if not self.scans:
            raise ValueError('No scans evaluated.')
        keys = [k for k in self.scans[0] if k not in ('dataset', 'scan')]
        datasets = []
        for name in dict.fromkeys(r['dataset'] for r in self.scans):
            scans = [r for r in self.scans if r['dataset'] == name]
            datasets.append(dict(dataset=name, scans=len(scans),
                                 scored_scans=sum(r['tooth_dice'] is not None for r in scans),
                                 **{k: mean(r[k] for r in scans) for k in keys}))
        macro = {k: mean(d[k] for d in datasets) for k in keys}
        summary = dict(scans=len(self.scans), primary_metric='tooth_dice',
                       per_dataset=datasets, macro=macro)
        out = self.directory
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / 'per_dataset.csv', datasets, list(datasets[0]))
        write_csv(out / 'per_scan.csv', self.scans, list(self.scans[0]))
        write_csv(out / 'per_tooth.csv', self.teeth,
                  ['dataset', 'scan', 'tooth', 'reference_count', 'predicted_count', 'dice', 'iou', 'precision', 'recall'])
        with (out / 'summary.json').open('x') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write('\n')
        print(f"Saved {out / 'summary.json'} (macro tooth Dice {macro['tooth_dice']})")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_arguments(parser)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--sw-batch-size', type=int, default=1)
    args = parser.parse_args()
    check_arguments(parser, args)
    if args.workers < 0 or args.sw_batch_size < 1:
        parser.error('workers must be nonnegative and sw-batch-size positive.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable.')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    splits = dict(zip(args.dataset, args.split_csv))
    root = args.data_dir or config.get('data_dir') or DATA_ROOT
    datasets = {name: load_cases(root, path, 'test') for name, path in splits.items()}
    model = build_model(config['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True)
    model = model.to(device).eval()
    val_args = SimpleNamespace(out_channels=config['out_channels'], roi=config['roi'],
                               sw_batch_size=args.sw_batch_size, infer_overlap=config['infer_overlap'])
    report = Report(args)
    transform = T.Compose(volume_transforms(SimpleNamespace(**config), check_labels=True))
    for name, cases in datasets.items():
        loader = data.DataLoader(data.Dataset(cases, transform), batch_size=1,
                                 shuffle=False, num_workers=args.workers)
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                image = batch['image'].to(device)
                pred = predict_labels(model, image, val_args, tta=args.tta)[0, 0].cpu().numpy()
                if args.postprocess:
                    pred = postprocess(pred)
                gt = batch['label'][0, 0].numpy()
                report.add(name, i, pred, gt, config['out_channels'], min(32, config['out_channels'] - 1),
                           affine=batch['image'].affine[0].numpy())
    report.write()


if __name__ == '__main__':
    main()
