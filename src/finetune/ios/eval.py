#!/usr/bin/env python3
import argparse
import csv
import json
import re
import sys
import yaml
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
DATA_ROOT = ROOT / 'data'
from finetune.ios.datasets.loaders import load_cases, load_scan
from finetune.ios.utils.metrics import class_counts, predict_labels
from finetune.ios.utils.postprocess import postprocess
from finetune.ios.networks.point_transformer import PointTransformerModule, restore_checkpoint, set_mode  # noqa: E402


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
                        help='Average class probabilities across six rotated and mirrored views')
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

    def add(self, dataset, index, pred, gt):
        metrics, rows = scores(pred, gt, 17, 16)
        scan = f'{dataset}_{index:05d}'
        self.scans.append(dict(dataset=dataset, scan=scan, **metrics))
        self.teeth.extend(dict(dataset=dataset, scan=scan, **row) for row in rows)
        if self.save_predictions:
            folder = self.directory / 'predictions'
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f'{scan}.npz').open('xb') as f:
                np.savez_compressed(f, prediction=pred.astype(np.uint8))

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


def parse_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_arguments(parser)
    parser.add_argument('--config', type=Path, help='Override the saved run config.yaml')
    parser.add_argument('--jaw', choices=('upper', 'lower', 'both'), help='Check against the saved jaw')
    parser.add_argument('--gpu-frac', type=float, default=0.2)
    parser.add_argument('--bn-mode', choices=('batch', 'eval'), default='batch',
                        help='Use one jaw per batch (batch) or saved BatchNorm statistics (eval)')
    args = parser.parse_args()
    check_arguments(parser, args)
    if not 0 < args.gpu_frac <= 1:
        parser.error('--gpu-frac must be in (0, 1].')
    device = torch.device(args.device)
    if device.type != 'cuda':
        parser.error('IOS PointTransformer requires CUDA PointOps.')
    return args


def main():
    args = parse_args()
    path = args.checkpoint
    ck = torch.load(path, map_location='cpu', weights_only=True)
    bundled = 'model_state_dict' not in ck and ('lower' in ck or 'upper' in ck)
    config_path = args.config or (path.parent.parent if path.parent.name == 'ckpts' else path.parent) / 'config.yaml'
    if bundled:
        if args.jaw not in ('upper', 'lower') or args.jaw not in ck:
            raise ValueError('Specify --jaw upper or --jaw lower for a bundled IOS checkpoint.')
        jaw = args.jaw
        if not config_path.exists():
            config_path = ROOT / 'src/finetune/ios/configs/pointtransformer.yaml'
        cfg = (ck[jaw].get('config') if isinstance(ck[jaw], dict) else None) \
            or ck.get('config') \
            or yaml.safe_load(config_path.read_text())
    else:
        cfg = yaml.safe_load(config_path.read_text())
        saved_jaw = cfg.get('jaw')
        if saved_jaw not in ('upper', 'lower', 'both') or (args.jaw and saved_jaw != 'both' and args.jaw != saved_jaw):
            raise ValueError('The run configuration must specify the correct jaw.')
        jaw = args.jaw or saved_jaw
    splits = dict(zip(args.dataset, args.split_csv))
    args.data_dir = Path(args.data_dir or cfg.get('data_dir') or DATA_ROOT).expanduser()
    datasets = {name: load_cases(args.data_dir, path, 'test', jaw) for name, path in splits.items()}

    if not torch.cuda.is_available():
        raise RuntimeError('IOS PointTransformer requires CUDA PointOps.')
    device = torch.device(args.device)
    if device.index is not None:
        torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)
    model = PointTransformerModule(cfg).to(device)
    restore_checkpoint(model, ck, jaw=jaw)
    report = Report(args)

    set_mode(model, args.bn_mode)
    for name, files in datasets.items():
        print(f'{name}: {len(files)} scans, BatchNorm {args.bn_mode}', flush=True)
        for i, file in enumerate(files, 1):
            arr = load_scan(file)
            gt = arr[:, 6].astype(int)
            with torch.no_grad():
                feat = torch.as_tensor(arr[:, :6], dtype=torch.float32, device=device).T[None]
                pred = predict_labels(model, feat, tta=args.tta)[0].cpu().numpy()
            if args.postprocess:
                pred = postprocess(arr[:, :3], pred)
            report.add(name, i, pred, gt)
    report.write()


if __name__ == '__main__':
    main()
