import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.neighbors import KDTree
import torch
from tqdm import tqdm
import yaml

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from finetune.ios.utils.metrics import predict_labels
from finetune.ios.utils.postprocess import postprocess
from finetune.ios.networks.point_transformer import PointTransformerModule, restore_checkpoint, set_mode
from preprocess.ios import add_orientation_arguments, sample_mesh


def vertex_labels(xyz, indices, labels):
    """Keep predictions for sampled vertices and interpolate only missing vertices."""
    if len(xyz) <= len(indices):
        # Short meshes repeat vertices after one complete pass in source order.
        return labels[:len(xyz)]
    result = np.empty(len(xyz), dtype=labels.dtype)
    result[indices] = labels
    missing = np.ones(len(xyz), dtype=bool)
    missing[indices] = False
    nearest = KDTree(xyz[indices]).query(xyz[missing], k=1, return_distance=False)
    result[missing] = labels[nearest.ravel()]
    return result


@torch.no_grad()
def predict(model, path, jaw, orientation='auto', mirror_x=False, *, clean=True, tta=False):
    xyz, points, indices, _ = sample_mesh(path, jaw, orientation, mirror_x, device='cuda')
    features = torch.as_tensor(points, dtype=torch.float32, device='cuda').T[None]
    labels = predict_labels(model, features, tta=tta)[0].cpu().numpy()
    if clean:
        labels = postprocess(points[:, :3], labels)
    labels[labels >= 9] += 2
    labels[labels > 0] += 30 if jaw == 'lower' else 10
    return vertex_labels(xyz, indices, labels).tolist()


def load_model(checkpoint_path, jaw, bn_mode='batch'):
    """Load a fine-tuned PointTransformer checkpoint onto CUDA for inference."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    bundled = 'model_state_dict' not in checkpoint and ('lower' in checkpoint or 'upper' in checkpoint)
    if bundled and jaw not in checkpoint:
        raise ValueError(f'The bundled checkpoint does not contain {jaw} weights.')
    ckpt_dir = checkpoint_path.parent
    config_path = (ckpt_dir.parent if ckpt_dir.name == 'ckpts' else ckpt_dir) / 'config.yaml'
    if not config_path.exists():
        config_path = SRC / 'finetune/ios/configs/pointtransformer.yaml'
    config = (checkpoint[jaw].get('config') if bundled and isinstance(checkpoint[jaw], dict) else None) \
        or (checkpoint.get('config') if bundled else None) \
        or yaml.safe_load(config_path.read_text())
    if not bundled:
        saved_jaw = config.get('jaw', jaw)
        if saved_jaw not in (jaw, 'both'):
            raise ValueError('The checkpoint configuration specifies a different jaw.')
    model = PointTransformerModule(config)
    restore_checkpoint(model, checkpoint, jaw=jaw)
    set_mode(model.cuda(), bn_mode)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--input-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--jaw', choices=('upper', 'lower'), default='upper')
    parser.add_argument('--bn-mode', choices=('batch', 'eval'), default='batch',
                        help='Use one jaw per batch (batch) or saved BatchNorm statistics (eval)')
    add_orientation_arguments(parser)
    parser.add_argument('--tta', action='store_true',
                        help='Average class probabilities across six rotated and mirrored views')
    parser.add_argument('--postprocess', action=argparse.BooleanOptionalAction, default=True,
                        help='Clean tooth predictions before saving or scoring (default: enabled)')
    args = parser.parse_args()
    try:
        model = load_model(args.checkpoint, args.jaw, bn_mode=args.bn_mode)
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(sorted(args.input_dir.glob(f'*{args.jaw}.obj'))):
        labels = predict(model, path, args.jaw, args.orientation, args.mirror_x, clean=args.postprocess, tta=args.tta)
        result = dict(id_patient=path.name, jaw=args.jaw, labels=labels, instances=labels)
        (args.output_dir / f'{path.stem}.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
