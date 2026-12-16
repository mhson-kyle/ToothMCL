import argparse
from pathlib import Path
import re
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.ios import HIGH, LOW, POINTS, sample_indices, vertex_normals

# Face RGB values in class order (gingiva, then tooth indices 1 through 16).
PALETTE = {
    'lower': [
        (255, 255, 255), (255, 48, 48), (0, 191, 255), (255, 165, 0), (202, 255, 112),
        (200, 255, 255), (255, 228, 255), (255, 155, 255), (255, 69, 0),
        (139, 0, 0), (144, 238, 144), (0, 139, 139), (0, 0, 139),
        (139, 0, 139), (255, 105, 180), (230, 230, 250), (255, 228, 181),
    ],
    'upper': [
        (255, 255, 255), (255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0),
        (0, 255, 255), (255, 0, 255), (30, 144, 255), (0, 255, 127),
        (127, 255, 0), (255, 246, 143), (60, 179, 113), (255, 106, 106),
        (131, 111, 255), (255, 211, 155), (255, 99, 71), (155, 48, 255),
    ],
}


# Additional face colors in the downsampled release. Vote before mapping variants.
VARIANTS = {
    'lower': {
        (0, 0, 255): 0, (255, 0, 0): 0, (139, 0, 2): 9, (255, 165, 2): 3,
        (202, 255, 122): 4, (202, 255, 102): 4, (202, 255, 115): 4,
        (230, 230, 255): 15, (1, 191, 255): 2,
    },
    'upper': {(60, 197, 113): 11, (60, 155, 113): 11, (255, 211, 122): 14},
}


def vertex_labels(mesh, jaw):
    """Vote by incident face count. Break ties by ascending RGB value."""
    if mesh.visual.kind != 'face':
        raise ValueError('Expected a PLY mesh with RGB face labels.')
    colors, ids = np.unique(mesh.visual.face_colors[:, :3], axis=0, return_inverse=True)
    palette = {color: i for i, color in enumerate(PALETTE[jaw])}
    palette.update(VARIANTS[jaw])
    try:
        labels = np.array([palette[tuple(rgb)] for rgb in colors])
    except KeyError as exc:
        raise ValueError(f'Unknown {jaw} face color {exc}') from exc
    votes = np.zeros((len(mesh.vertices), len(colors)), dtype=np.int32)
    for vertices in mesh.faces.T:
        np.add.at(votes, (vertices, ids.ravel()), 1)
    if not votes.any(axis=1).all():
        raise ValueError('Cannot label vertices without incident faces.')
    return labels[votes.argmax(axis=1)]


def convert(path, jaw, device='cpu'):
    mesh = trimesh.load_mesh(path, process=False)
    labels = vertex_labels(mesh, jaw)
    # Rotate from the dataset axes into the training frame.
    signs = (-1, -1, 1) if jaw == 'lower' else (1, -1, -1)
    mesh.vertices = mesh.vertices[:, [2, 0, 1]] * signs
    normals = vertex_normals(mesh)
    xyz = (mesh.vertices - LOW) * (2 / (HIGH - LOW)) - 1
    points = np.column_stack((xyz, normals, labels)).astype(np.float32)
    # Keep each measured point once on short evaluation scans.
    if len(points) > POINTS:
        points = points[sample_indices(xyz, device)]
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', type=Path, help='Extracted dataset or a train/test subdirectory')
    parser.add_argument('output_dir', type=Path, help='Destination for the sampled .npy files')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='Device for FPS')
    args = parser.parse_args()
    jobs = {}
    for path in sorted(args.input_dir.rglob('*.ply')):
        match = re.fullmatch(r'(\d{3})_([LU])', path.stem)
        if not match:
            continue
        case, side = match.groups()
        jaw = 'lower' if side == 'L' else 'upper'
        dest = args.output_dir / f'3DSEG_{case}_{jaw}_sampled_points.npy'
        if dest in jobs or dest.exists():
            parser.error(f'Duplicate or existing output: {dest}')
        jobs[dest] = (path, jaw)
    if not jobs:
        parser.error('No meshes named like 016_L.ply or 016_U.ply found.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dest, (path, jaw) in jobs.items():
        try:
            points = convert(path, jaw, args.device)
        except ValueError as exc:
            parser.error(f'{path}: {exc}')
        with dest.open('xb') as stream:
            np.save(stream, points)
    print(f'Saved {len(jobs)} scans in {args.output_dir}')


if __name__ == '__main__':
    main()
