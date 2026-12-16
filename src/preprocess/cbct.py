import argparse
import json
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk


def read_volume(path):
    volume = sitk.ReadImage(str(path))
    if volume.GetDimension() != 3 or volume.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f'Expected a scalar 3D scan: {path}')
    return sitk.DICOMOrient(volume, 'RAS')


def resize(image, spacing):
    if not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError('Spacing must be positive and finite.')
    size = [round((n - 1) * old / new) + 1
            for n, old, new in zip(image.GetSize(), image.GetSpacing(), spacing)]
    return sitk.Resample(image, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(),
                         spacing, image.GetDirection(), 0, sitk.sitkFloat32)


def align(mask, reference):
    return sitk.Resample(mask, reference, sitk.Transform(), sitk.sitkNearestNeighbor)


def predict_roi(image, checkpoint, device):
    import torch
    from monai.inferers import sliding_window_inference
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from finetune.cbct.networks.swin_unetr import build_model

    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    config = state['config']
    model = build_model(config['model_config'])
    model.load_state_dict(state['model'])
    model.to(device).eval()
    grid = resize(image, config['spacing'])
    # SimpleITK arrays are ZYX. Swin training uses RAS-indexed XYZ.
    x = torch.from_numpy(sitk.GetArrayFromImage(grid).T.copy())[None, None]
    low, high = config['intensity_min'], config['intensity_max']
    x.sub_(low).div_(high - low).clamp_(0, 1)

    def foreground(window):
        logits = model(window)
        # Stitch one foreground margin per voxel instead of 34 full volumes.
        return (logits[:, 1:].amax(1, keepdim=True) - logits[:, :1]).float()

    with torch.inference_mode(), torch.autocast('cuda', enabled=torch.device(device).type == 'cuda'):
        scores = sliding_window_inference(x, tuple(config['roi']), 1, foreground,
                                          overlap=config['infer_overlap'], sw_device=device, device='cpu')
    mask = sitk.GetImageFromArray((scores[0, 0].numpy().T > 0).astype(np.uint8))
    mask.CopyInformation(grid)
    return align(mask, image)


def prepare(image_path, output, label=None, roi_mask=None, spacing=(0.3, 0.3, 0.3),
            margin=(10, 10, 5), checkpoint=None, device='cpu'):
    if not (roi_mask or label or checkpoint):
        raise ValueError('Supply --roi-mask, --label or --checkpoint for ROI prediction.')
    if min(margin) < 0:
        raise ValueError('ROI margins must be nonnegative.')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new case directory: {output}')
    image = read_volume(image_path)
    target = align(read_volume(label), image) if label else None
    if roi_mask:
        mask = align(read_volume(roi_mask), image)
        source = 'supplied'
    elif target is not None:
        mask, source = target, 'label'
    else:
        mask, source = predict_roi(image, checkpoint, device), 'predicted'

    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask > 0)
    if not stats.HasLabel(1):
        raise ValueError('Empty ROI. Check image and mask alignment or supply a dental mask.')
    box = stats.GetBoundingBox(1)
    start = [max(0, i - pad) for i, pad in zip(box[:3], margin)]
    stop = [min(n, i + length + pad) for n, i, length, pad in
            zip(image.GetSize(), box[:3], box[3:], margin)]
    crop = tuple(slice(i, j) for i, j in zip(start, stop))
    # Slicing updates the physical origin. Keep raw intensities for the training loader.
    result = resize(image[crop], spacing)
    outputs = {'image': result}
    if target is not None:
        outputs['label'] = align(target[crop], result)
    if source != 'label':
        outputs['roi_mask'] = align(mask[crop] > 0, result)
    final_mask = outputs['label'] if source == 'label' else outputs['roi_mask']
    if not np.any(sitk.GetArrayViewFromImage(final_mask) > 0):
        raise ValueError('ROI disappeared at the requested spacing.')
    metadata = dict(orientation='RAS', spacing_mm=list(spacing), roi_source=source,
                    start_xyz=start, stop_xyz=stop, ras_size=image.GetSize(), size=result.GetSize())
    if source == 'predicted':
        metadata['checkpoint'] = str(checkpoint)
    output.mkdir(parents=True)
    for name, volume in outputs.items():
        sitk.WriteImage(volume, str(output / f'{name}.nii.gz'))
    (output / 'crop.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image_path', type=Path)
    parser.add_argument('output', type=Path, help='New directory for this case')
    parser.add_argument('--label', type=Path, help='Aligned segmentation with background 0')
    parser.add_argument('--roi-mask', type=Path, help='Explicit crop mask, overrides the label box')
    parser.add_argument('--spacing', type=float, nargs=3, default=(0.3, 0.3, 0.3), metavar=('X', 'Y', 'Z'))
    parser.add_argument('--margin', type=int, nargs=3, default=(10, 10, 5), help='Source voxels in RAS order')
    parser.add_argument('--checkpoint', type=Path, help='Swin UNETR checkpoint for automatic ROI prediction')
    parser.add_argument('--device', default='cpu')
    print(prepare(**vars(parser.parse_args())))
