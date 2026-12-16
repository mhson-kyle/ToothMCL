import csv
from pathlib import Path

import torch
from monai import data, transforms as T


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


def load_cases(root, split_csv, split):
    """Read paired volumes and labels, checking for overlap across all splits."""
    groups = read_split(split_csv, ('image', 'label'))
    if split not in groups:
        raise ValueError(f'Missing {split} rows in {split_csv}')
    seen = set()
    case_ids = set()
    cases = []
    for role, rows in groups.items():
        for row in rows:
            image, label = (Path(root) / row[key] for key in ('image', 'label'))
            case_id = label.name.removesuffix('.nii.gz')
            if image.name.endswith('_0000.nii.gz') and image.name.removesuffix('_0000.nii.gz') != case_id:
                raise ValueError(f'Image and label IDs differ in {split_csv}')
            paths = {image.resolve(), label.resolve()}
            if len(paths) != 2 or seen.intersection(paths) or case_id in case_ids:
                raise ValueError(f'Duplicate image, label or case ID in {split_csv}')
            seen.update(paths)
            case_ids.add(case_id)
            if role == 'train' and any(part.lower() in ('imagests', 'labelsts')
                                       for path in (image, label) for part in path.parts):
                raise ValueError('Training contains a held-out image or label.')
            if role == split:
                for path in (image, label):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                cases.append({'image': str(image), 'label': str(label)})
    return cases


class CheckLabels(T.MapTransform):
    """Range and integer checks cannot establish whether class semantics match."""
    def __init__(self, classes):
        super().__init__('label')
        self.classes = classes

    def __call__(self, data):
        result = dict(data)
        label = result['label']
        if (not torch.isfinite(label).all() or (label < 0).any() or
                (label >= self.classes).any() or (label != label.round()).any()):
            raise ValueError('A label contains non-integer or out-of-range class IDs.')
        return result


def volume_transforms(args, check_labels=False):
    keys = ['image', 'label']
    transforms = [T.LoadImaged(keys=keys), T.EnsureChannelFirstd(keys=keys)]
    if check_labels:
        transforms.append(CheckLabels(args.out_channels))
    return transforms + [
        T.Orientationd(keys=keys, axcodes='RAS'),
        T.Spacingd(keys=keys, pixdim=tuple(args.spacing), mode=('bilinear', 'nearest')),
        T.ScaleIntensityRanged(keys=['image'], a_min=args.intensity_min, a_max=args.intensity_max,
                               b_min=0.0, b_max=1.0, clip=True),
        T.CropForegroundd(keys=keys, source_key='image'),
        T.SpatialPadd(keys=keys, spatial_size=tuple(args.roi), mode='constant')]


def get_loaders(args):
    keys = ['image', 'label']
    common = volume_transforms(args)
    train_transform = T.Compose(common + [
        T.RandCropByPosNegLabeld(keys=keys, label_key='label', spatial_size=tuple(args.roi), pos=1, neg=1,
                                  num_samples=args.samples_per_volume, image_key='image', image_threshold=0),
        T.RandRotated(keys=keys, range_x=(-args.rotation_range, args.rotation_range),
                      range_y=(-args.rotation_range, args.rotation_range),
                      range_z=(-args.rotation_range, args.rotation_range), prob=args.rotation_prob,
                      keep_size=True, mode=('bilinear', 'nearest')),
        T.RandGaussianNoised(keys='image', prob=args.noise_prob, std=args.noise_std, mean=0),
        T.RandShiftIntensityd(keys='image', offsets=0.1, prob=args.shift_prob)])
    val_transform = T.Compose(common)
    training = load_cases(args.data_dir, args.split_csv, 'train')
    validation = load_cases(args.data_dir, args.split_csv, 'validation')
    if args.cache_dir:
        # Hashing the transform prevents stale deterministic preprocessing from being reused.
        from monai.data.utils import pickle_hashing
        train_ds = data.PersistentDataset(training, train_transform, cache_dir=str(Path(args.cache_dir) / 'train'),
                                          hash_transform=pickle_hashing)
        val_ds = data.PersistentDataset(validation, val_transform, cache_dir=str(Path(args.cache_dir) / 'validation'),
                                        hash_transform=pickle_hashing)
    else:
        train_ds = data.CacheDataset(training, train_transform, cache_num=args.cache_num, num_workers=args.workers)
        val_ds = data.Dataset(validation, val_transform)
    train = data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            pin_memory=True)
    val = data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=False)
    return train, val
