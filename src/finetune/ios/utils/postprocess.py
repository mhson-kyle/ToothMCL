import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _surface_graph(xyz):
    n = len(xyz)
    distances, neighbors = cKDTree(xyz).query(xyz, k=min(9, n))
    cutoff = 2 * np.median(distances[:, -1])
    valid = (distances <= cutoff) & (neighbors != np.arange(n)[:, None])
    rows, slots = np.nonzero(valid)
    graph = csr_matrix((np.ones(len(rows), bool), (rows, neighbors[rows, slots])), shape=(n, n))
    return graph.maximum(graph.T).tocsr()


def postprocess(xyz, pred):
    """Merge fragments by unique neighboring point votes. Labels range from 0 to 16."""
    labels = pred.copy()
    if len(labels) < 2:
        return labels
    graph = _surface_graph(xyz)

    def neighbor(points, tooth):
        border = labels[np.unique(graph[points].indices)]
        votes = border[(border != 0) & (border != tooth)]
        return np.bincount(votes).argmax() if votes.size else 0

    # Find components in the original predictions. Vote with the updated labels.
    for tooth in range(1, 17):
        points = np.flatnonzero(pred == tooth)
        if not points.size:
            continue
        count, ids = connected_components(graph[points][:, points], directed=False)
        if count < 2:
            continue
        sizes = np.bincount(ids)
        order = np.argsort(-sizes, kind='stable')
        for component in order[1:]:
            fragment = points[ids == component]
            target = neighbor(fragment, tooth)
            if target or 4 * fragment.size < sizes[order[0]]:
                labels[fragment] = target

    sizes = np.bincount(labels, minlength=17)
    for tooth in sorted(range(1, 17), key=sizes.__getitem__):
        if 0 < 400 * sizes[tooth] < len(labels):
            points = np.flatnonzero(labels == tooth)
            target = neighbor(points, tooth)
            labels[points] = target
            sizes[target] += points.size
    return labels
