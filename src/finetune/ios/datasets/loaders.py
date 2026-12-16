import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose

from .transforms import RandomRotation, RandomScaling, RandomTranslation


def read_split(path, columns=None, *, allow_partial_test=False):
    split = {}
    seen = set()
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if columns and reader.fieldnames != ["split", *columns]:
            raise ValueError(f"Expected split,{','.join(columns)} in {path}")
        for row in reader:
            role = row.pop("split")
            if role not in {"train", "validation", "test"}:
                raise ValueError(f"Unknown role {role} in {path}")
            partial = allow_partial_test and role == "test"
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path}")
            if not any(row.values()) or (not partial and not all(row.values())):
                raise ValueError(f"Incomplete row in {path}")
            key = next(value for value in row.values() if value)
            if key in seen:
                raise ValueError(f"Duplicate case in {path}")
            seen.add(key)
            split.setdefault(role, []).append(row)
    if not seen:
        raise ValueError(f"Empty split {path}")
    return split


def load_cases(root, split_csv, split, jaw):
    """Select one or both jaws and reject repeated scan paths across all splits."""
    jaws = ('lower', 'upper') if jaw == 'both' else (jaw,)
    groups = read_split(split_csv, ('lower', 'upper'), allow_partial_test=True)
    if split not in groups:
        raise ValueError(f'Missing {split} rows in {split_csv}')
    seen = set()
    files = []
    for role, rows in groups.items():
        for row in rows:
            for j in jaws:
                if not row[j]:
                    continue
                path = Path(root) / row[j]
                resolved = path.resolve()
                if resolved in seen:
                    raise ValueError(f'Duplicate {j} scan in {split_csv}')
                seen.add(resolved)
                if role == split:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    files.append(path)
    if not files:
        raise ValueError(f'No {jaw} scans in {split} split of {split_csv}')
    return files


def load_scan(path):
    points = np.load(path)
    if points.ndim != 2 or points.shape[1] != 7 or not len(points):
        raise ValueError(f'{path}: expected XYZ, normals and one tooth label per point.')
    labels = points[:, 6]
    if not np.isin(labels, np.arange(17)).all():
        raise ValueError(f'{path}: expected integer labels from 0 to 16.')
    return points


class IOSDataset(Dataset):
    def __init__(self, config, split, transform=None):
        self.split = split
        self.transform = transform
        self.num_points = config.get("num_points")
        self.include_scan_info = split == "validation" and config.get("val_tooth_dice", False)
        self.scans = []
        for manifest in config["split_csv"]:
            files = load_cases(config["data_dir"], manifest, split, config["jaw"])
            self.scans.extend((Path(manifest).stem, path) for path in files)

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, idx):
        dataset, path = self.scans[idx]
        pcd = load_scan(path)
        original_count = len(pcd)
        if self.num_points is not None and pcd.shape[0] != self.num_points:
            # few scans have fewer than N points: repeat random points (with their labels) up to N;
            # train = random every time, val/test = fixed by scan index so results are reproducible
            rng = np.random if self.split == 'train' else np.random.RandomState(idx)
            n = pcd.shape[0]
            extra = rng.choice(n, self.num_points - n, replace=True) if n < self.num_points else None
            keep = np.arange(n) if n <= self.num_points else rng.choice(n, self.num_points, replace=False)
            pcd = pcd[keep] if extra is None else np.concatenate([pcd[keep], pcd[extra]], axis=0)

        features = pcd[:, :6].astype(np.float32)
        if self.transform:
            features = self.transform(features)
        # Gingiva maps to -1, teeth to 0–15.
        labels = pcd[:, 6:].astype(np.int64) - 1
        output = {
            "feat": torch.from_numpy(features).T,
            "gt_seg_label": torch.from_numpy(labels).T,
            "casename": path.name,
        }
        if self.include_scan_info:
            output["dataset"] = dataset
            output["valid_points"] = min(original_count, len(pcd))
        return output


def pad_if_needed(batch):
    """Batch size > 1 needs equal point counts. Pad ONLY when a batch mixes sizes: the shorter scan repeats random
    points (with their labels) up to the longest scan in the batch. Equal sizes (~99% of pairs) pass unchanged."""
    ns = [b["feat"].shape[-1] for b in batch]
    if len(set(ns)) == 1:
        return batch
    m = max(ns)
    for b in batch:
        n = b["feat"].shape[-1]
        if n < m:
            idx = torch.randint(0, n, (m - n,))
            b["feat"] = torch.cat([b["feat"], b["feat"][:, idx]], dim=-1)
            b["gt_seg_label"] = torch.cat([b["gt_seg_label"], b["gt_seg_label"][:, idx]], dim=-1)
    return batch


def collate_fn(batch):
    batch = pad_if_needed(batch)
    result = {key: [scan[key] for scan in batch] for key in batch[0]}
    for key in ("feat", "gt_seg_label"):
        result[key] = torch.stack(result[key])
    return result


def get_loaders(config):
    augment = Compose([
        RandomScaling([0.85, 1.15]),
        RandomRotation([-30, 30], config.get("aug_rotation_axis", "rand")),
        RandomTranslation([-0.2, 0.2]),
    ])
    train = IOSDataset(config, "train", augment)
    val = IOSDataset(config, "validation")
    paths = [path.resolve() for dataset in (train, val) for _, path in dataset.scans]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate training or validation scans across split CSVs.")
    print(f"Training Set: {len(train)}, Validation Set: {len(val)}")
    return (
        DataLoader(train, batch_size=config["train_batch_size"], shuffle=True, collate_fn=collate_fn),
        DataLoader(val, batch_size=config["val_batch_size"], collate_fn=collate_fn),
    )
