import numpy as np
from scipy import ndimage

CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
MIN_VOXELS = 2000


def _border_tooth(region, labels):
    shell = ndimage.binary_dilation(region, CONNECTIVITY) & ~region
    border = labels[shell]
    teeth = border[(border >= 1) & (border <= 32)]
    return np.bincount(teeth).argmax() if teeth.size else 0


def postprocess(pred):
    """Merge touching fragments and remove small isolated regions."""
    out = pred.copy()
    for tooth, box in enumerate(ndimage.find_objects(pred, max_label=32), 1):
        if box is None:
            continue
        box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
        components, count = ndimage.label(pred[box] == tooth, CONNECTIVITY)
        if count < 2:
            continue
        sizes = np.bincount(components.ravel())[1:]
        threshold = sizes.max() * 0.25
        view = out[box]
        for i in np.argsort(-sizes)[1:]:
            region = components == i + 1
            target = _border_tooth(region, view)
            if target or sizes[i] < threshold:
                view[region] = target

    # Process whole teeth smallest first. Earlier merges can save a small tooth.
    sizes = np.bincount(out.ravel(), minlength=33)
    for tooth in sorted(range(1, 33), key=sizes.__getitem__):
        if 0 < sizes[tooth] < MIN_VOXELS:
            region = out == tooth
            target = _border_tooth(region, out)
            out[region] = target
            sizes[target] += sizes[tooth]
    return out
