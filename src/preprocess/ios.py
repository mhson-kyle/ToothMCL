import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import trimesh

POINTS = 24_000
# Fixed training-set bounds used for all three coordinates by ToothMCL.
LOW, HIGH = -36.9843781139949, 33.15232091532151


def labels_for_mesh(path, jaw, size, label_format):
    data = json.loads(Path(path).read_text())
    if data.get('jaw', jaw) != jaw:
        raise ValueError('Label jaw differs from --jaw.')
    labels = np.asarray(data['labels'])
    if labels.shape != (size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected one integer label per original vertex.')
    if label_format == 'index':
        if np.any((labels < 0) | (labels > 16)):
            raise ValueError('Expected class indices 0 through 16.')
        return labels
    base = 30 if jaw == 'lower' else 10
    ids = np.r_[0, base + np.arange(1, 9), base + np.arange(11, 19)]
    if not np.isin(labels, ids).all():
        raise ValueError(f'Invalid permanent FDI labels for {jaw} jaw. Check --label-format.')
    return np.searchsorted(ids, labels)


def arch_frame(xyz, normals, jaw):
    """Estimate a full arch frame using width, arch curvature and outward normals."""
    centered = xyz - xyz.mean(0)
    values, axes = np.linalg.eigh(centered.T @ centered)
    z, y, x = axes.T
    # The arch widens toward the posterior (+Y). Crowns face +Z for lower jaws.
    curve = np.corrcoef(abs(centered @ x), centered @ y)[0, 1]
    crown = normals.mean(0) @ z
    if (values[1] <= 0 or values[0] > 0.6 * values[1] or not np.isfinite(curve)
            or abs(curve) < 0.2 or abs(crown) < 0.025):
        raise ValueError('Ambiguous jaw orientation. Inspect the mesh and use --orientation keep if aligned.')
    y = y * np.sign(curve)
    z = z * np.sign(crown) * (1 if jaw == 'lower' else -1)
    return np.column_stack((np.cross(y, z), y, z))


def sample_indices(xyz, device):
    """Use farthest-point sampling (FPS) above 24,000 vertices. Repeat short meshes in order."""
    if len(xyz) <= POINTS:
        return np.arange(POINTS) % len(xyz)
    if device == 'cuda':
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pretrain.external_libs.pointops.functions import pointops
        points = torch.as_tensor(xyz, dtype=torch.float32, device='cuda').contiguous()
        offset = points.new_tensor([len(points)], dtype=torch.int32)
        target = points.new_tensor([POINTS], dtype=torch.int32)
        return pointops.furthestsampling(points, offset, target).cpu().numpy()

    # Deterministic farthest-point sampling, starting at vertex zero like PointOps.
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    nearest = np.full(len(xyz), np.inf)
    distances = np.empty((1, len(xyz)))
    indices = np.empty(POINTS, dtype=np.int64)
    current = 0
    for i in range(POINTS):
        indices[i] = current
        cdist(xyz[current:current + 1], xyz, 'sqeuclidean', out=distances)
        np.minimum(nearest, distances[0], out=nearest)
        nearest[current] = -1
        current = nearest.argmax()
    return indices


def vertex_normals(mesh):
    xyz = np.asarray(mesh.vertices, dtype=np.float64)
    # Area-weighted vertex normals match the original Open3D preprocessing.
    normals = np.zeros_like(xyz)
    for vertex in mesh.faces.T:
        np.add.at(normals, vertex, mesh.triangles_cross)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(xyz).all() or not np.isfinite(lengths).all() or not lengths.any():
        raise ValueError('Invalid mesh geometry.')
    normals /= np.maximum(lengths[:, None], 1e-12)
    return normals


def sample_mesh(mesh_path, jaw, orientation='auto', mirror_x=False, device='cpu'):
    """Return all transformed vertices, sampled features, source indices and orientation."""
    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError('Expected a single triangular jaw mesh.')
    xyz = np.asarray(mesh.vertices, dtype=np.float64)
    normals = vertex_normals(mesh)

    rotation = np.eye(3)
    if orientation != 'keep':
        frame = arch_frame(xyz, normals, jaw)
        # Preserve already oriented scans and their shared coordinate system.
        if orientation == 'align' or np.min(np.diag(frame)) < np.cos(np.deg2rad(25)):
            rotation = frame
    if mirror_x:
        rotation[:, 0] *= -1
    xyz = (xyz @ rotation - LOW) * (2 / (HIGH - LOW)) - 1
    indices = sample_indices(xyz, device)
    features = np.column_stack((xyz[indices], normals[indices] @ rotation)).astype(np.float32)
    return xyz, features, indices, rotation


def prepare(mesh_path, output, jaw, labels=None, label_format='fdi', orientation='auto',
            mirror_x=False, device='cpu'):
    output = Path(output)
    if output.suffix != '.npy':
        raise ValueError('Output must end in .npy')
    if output.exists():
        raise FileExistsError(output)
    xyz, result, indices, rotation = sample_mesh(mesh_path, jaw, orientation, mirror_x, device)
    if labels:
        target = labels_for_mesh(labels, jaw, len(xyz), label_format)
        result = np.column_stack((result, target[indices].astype(np.float32)))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('xb') as f:
        np.save(f, result)
    return dict(jaw=jaw, vertices=len(xyz), shape=result.shape,
                repeated=max(0, POINTS - len(xyz)), transform=rotation.round(6).tolist())


def add_orientation_arguments(parser):
    parser.add_argument('--orientation', choices=('auto', 'align', 'keep'), default='auto')
    parser.add_argument('--mirror-x', action='store_true', help='For known mirrored scans such as raw TSegNet lower')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mesh_path', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jaw', choices=('upper', 'lower'), required=True)
    parser.add_argument('--labels', type=Path, help='Optional JSON with one label per vertex (required for fine-tuning and evaluation)')
    parser.add_argument('--label-format', choices=('fdi', 'index'), default='fdi')
    add_orientation_arguments(parser)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    print(prepare(**vars(parser.parse_args())))
