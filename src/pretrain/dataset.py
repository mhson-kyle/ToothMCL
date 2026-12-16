import csv
import math
from pathlib import Path

import numpy as np
import torch
from monai import transforms as T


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


def rotation_matrix(axis, degrees):
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


class PairedDataset(torch.utils.data.Dataset):
    """Load paired scans and the labels required by the active losses."""

    def __init__(self, pairs, args, train=True):
        self.pairs, self.args, self.train = pairs, args, train
        keys = ['image', 'label'] if args.cbct_weight else ['image']
        self.cbct = T.Compose([
            T.LoadImaged(keys=keys), T.EnsureChannelFirstd(keys=keys),
            T.Orientationd(keys=keys, axcodes='RAS'),
            T.Spacingd(keys=keys, pixdim=tuple(args.spacing), mode=('bilinear', 'nearest') if args.cbct_weight else 'bilinear'),
            T.ScaleIntensityRanged(keys='image', a_min=args.intensity_min, a_max=args.intensity_max,
                                   b_min=0.0, b_max=1.0, clip=True),
            T.SpatialPadd(keys=keys, spatial_size=tuple(args.roi), mode='constant'),
            (T.RandSpatialCropd(keys=keys, roi_size=tuple(args.roi), random_size=False) if train
             else T.CenterSpatialCropd(keys=keys, roi_size=tuple(args.roi))),
        ])

    def __len__(self):
        return len(self.pairs)

    def load_ios(self, path, rng):
        pcd = np.load(path).astype(np.float32)
        if pcd.ndim != 2 or pcd.shape[1] not in (6, 7):
            raise ValueError(f'{path}: expected XYZ, normals and an optional label, found {pcd.shape}')
        if self.args.ios_weight and pcd.shape[1] != 7:
            raise ValueError(f'{path}: IOS intra-modal loss requires point labels.')
        if not self.args.ios_weight:
            pcd = pcd[:, :6]
        n = self.args.ios_points
        if len(pcd) < n:
            raise ValueError(f'{path}: {len(pcd)} points, fewer than --ios-points {n}')
        if len(pcd) > n:
            pcd = pcd[rng.choice(len(pcd), n, replace=False)]
        return pcd

    def augment(self, jaws, rng):
        # One transform for both jaws keeps their relative position.
        a = self.args
        scale = rng.uniform(*a.ios_scale)
        rot = rotation_matrix(rng.normal(size=3), rng.uniform(-a.ios_rotate_deg, a.ios_rotate_deg)).astype(np.float32)
        shift = rng.uniform(-a.ios_translate, a.ios_translate, size=3).astype(np.float32)
        for pcd in jaws:
            pcd[:, :3] = (pcd[:, :3] * scale) @ rot.T + shift
            pcd[:, 3:6] = pcd[:, 3:6] @ rot.T
        return jaws

    def __getitem__(self, i):
        pair = self.pairs[i]
        result = {}
        inputs = {'image': pair['cbct_image']}
        if self.args.cbct_weight:
            inputs['label'] = pair['cbct_label']
        item = self.cbct(inputs)
        result['image'] = item['image'].as_tensor().float()
        if self.args.cbct_weight:
            result['label'] = (item['label'].as_tensor() > 0).float()
        rng = np.random.default_rng(None if self.train else self.args.seed + i)
        names = ('ios_lower', 'ios_upper')
        jaws = [self.load_ios(pair[k], rng) for k in names]
        if self.train:
            jaws = self.augment(jaws, rng)
        for name, jaw in zip(names, jaws):
            result[name] = torch.from_numpy(jaw.T.copy())
        return result


def required_keys(args):
    yield 'cbct_image'
    if args.cbct_weight:
        yield 'cbct_label'
    yield 'ios_lower'
    yield 'ios_upper'


def paired_split(path, cbct_root, ios_root):
    split = read_split(path)
    if set(split) != {"train", "validation"}:
        raise ValueError("Pretraining split requires train and validation rows")
    for rows in split.values():
        for row in rows:
            for key, value in row.items():
                root = ios_root if key.startswith("ios_") else cbct_root
                row[key] = str(Path(root) / value)
    return split


def load_cases(args):
    split = paired_split(args.split_csv, args.cbct_root, args.ios_root)
    train, validation = split['train'], split['validation']
    if args.limit_pairs:
        if args.limit_pairs <= len(validation):
            raise ValueError('--limit-pairs must leave room for training after validation.')
        train = train[:args.limit_pairs - len(validation)]
    for cases in (train, validation):
        for pair in cases:
            for key in required_keys(args):
                if not Path(pair[key]).is_file():
                    raise FileNotFoundError(pair[key])
    return train, validation
