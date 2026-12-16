#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from monai.data import DataLoader, Dataset, decollate_batch
from finetune.cbct.utils.metrics import predict_labels
from monai.transforms import (Compose, CropForegroundd, EnsureChannelFirstd, Invertd,
                              LoadImaged, Orientationd, SaveImaged, ScaleIntensityRanged, SpatialPadd, Spacingd)
from finetune.cbct.utils.postprocess import postprocess
from finetune.cbct.networks.swin_unetr import build_model


def infer(checkpoint, image, output_dir, device='cuda', sw_batch_size=1, *, clean=True, tta=False):
    """Run sliding-window CBCT segmentation and save {stem}_seg.nii.gz in output_dir."""
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu for CPU inference.')
    if sw_batch_size < 1:
        raise ValueError('sw-batch-size must be positive.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    model = build_model(config['model_config'])
    model.load_state_dict(state['model'], strict=True)
    model = model.to(device).eval()
    preprocess = Compose([
        LoadImaged(keys='image'), EnsureChannelFirstd(keys='image'),
        Orientationd(keys='image', axcodes='RAS'),
        Spacingd(keys='image', pixdim=tuple(config['spacing']), mode='bilinear'),
        ScaleIntensityRanged(keys='image', a_min=config['intensity_min'], a_max=config['intensity_max'],
                             b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys='image', source_key='image'),
        SpatialPadd(keys='image', spatial_size=tuple(config['roi']), mode='constant'),
    ])
    options = SimpleNamespace(roi=config['roi'], sw_batch_size=sw_batch_size,
                              infer_overlap=config['infer_overlap'])
    restore_and_save = Compose([
        Invertd(keys='pred', transform=preprocess, orig_keys='image', nearest_interp=True, to_tensor=True),
        SaveImaged(keys='pred', output_dir=str(output_dir), output_postfix='seg',
                   output_ext='.nii.gz', resample=False, separate_folder=False, output_dtype='uint8'),
    ])
    image_path = Path(image).resolve()
    loader = DataLoader(Dataset([{'image': str(image_path)}], preprocess), batch_size=1)
    with torch.no_grad():
        for batch in loader:
            batch['pred'] = predict_labels(model, batch['image'].to(device), options, tta=tta).cpu()
            for sample in decollate_batch(batch):
                if clean:
                    # Keep MONAI metadata for the inverse spatial transforms.
                    mask = sample['pred'][0]
                    mask.copy_(torch.from_numpy(postprocess(mask.byte().numpy())))
                restore_and_save(sample)
    stem = image_path.name[:-7] if image_path.name.endswith('.nii.gz') else image_path.stem
    return Path(output_dir) / f'{stem}_seg.nii.gz'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='Swin UNETR best.pt or latest.pt from CBCT training')
    p.add_argument('--image', required=True, help='Input NIfTI CBCT volume')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--sw-batch-size', type=int, default=1)
    p.add_argument('--tta', action='store_true',
                        help='Average class probabilities across the original and left-right mirrored views')
    p.add_argument('--postprocess', action=argparse.BooleanOptionalAction, default=True,
                        help='Clean tooth predictions before saving or scoring (default: enabled)')
    args = p.parse_args()
    infer(args.checkpoint, args.image, args.output_dir, device=args.device,
          sw_batch_size=args.sw_batch_size, clean=args.postprocess, tta=args.tta)


if __name__ == '__main__':
    main()
