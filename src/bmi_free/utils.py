import numpy as np
from pathlib import Path

# import inspect
# from bmi_free.io import import_coor_selection, path, import_ecog_prep, import_onsets
# import mne

def shuffle(X, dim, rng):
    """
    Shuffle the given dimension of X, using an independent permutation for
    each sample (axis 0).

    Parameters
    ----------
    X : numpy.ndarray
        Input array.
    dim : int
        Index of the dimension to shuffle.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    X_shuffled : numpy.ndarray
        Shuffled array.
    perm_idx : numpy.ndarray
        Permutation indices used, shape (N, size_d).
    """
    X = np.moveaxis(X, dim, 1)          # -> (N, size_d, ...)
    N, size_d = X.shape[0], X.shape[1]

    rand = rng.random((N, size_d))
    perm_idx = np.argsort(rand, axis=1)  # (N, size_d), one independent permutation per sample

    reshaped = perm_idx.reshape(N, size_d, *([1] * (X.ndim - 2)))
    X_shuffled = np.take_along_axis(X, reshaped, axis=1)

    return np.moveaxis(X_shuffled, 1, dim), perm_idx



def select_epoch(epoch_start, epoch_end, annot_start, annot_end, remove_annot=True):
    """
    Filter epochs by annotation intervals, returning indices of epochs that
    do not overlap (or do overlap) with annotations.

    Parameters
    ----------
    epoch_start : array-like
        Start time of each epoch.
    epoch_end : array-like
        End time of each epoch.
    annot_start : array-like
        Start time of each annotation.
    annot_end : array-like
        End time of each annotation.
    remove_annot : bool
        If True, return epochs without overlap; if False, return epochs that
        overlap with annotations.

    Returns
    -------
    tuple of numpy.ndarray
        Indices of matching epochs (tuple format, usable directly for numpy
        indexing).
    """

    epoch_start = np.asarray(epoch_start)
    epoch_end = np.asarray(epoch_end)
    annot_start = np.asarray(annot_start)
    annot_end = np.asarray(annot_end)

    overlap = (
        epoch_start[:, None] <= annot_end[None, :]
    ) & (
        epoch_end[:, None] >= annot_start[None, :]
    )
    mask = overlap.any(axis=1)

    if remove_annot:
        mask = ~mask

    return np.where(mask)

def apply_transformation(cage_points, transformation_matrix):
    """
    Apply a homogeneous transformation matrix to a set of 3D points.

    Parameters
    ----------
    cage_points : numpy.ndarray, shape (N, 3)
        3D point coordinates to transform.
    transformation_matrix : numpy.ndarray, shape (4, 4)
        Homogeneous transformation matrix.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Transformed 3D point coordinates.
    """
    # Convert cage_points to homogeneous coordinates.
    num_points = cage_points.shape[0]
    homogeneous_points = np.hstack(
        (cage_points, np.ones((num_points, 1))))  # shape (N, 4)

    # Apply the transformation matrix.
    transformed_homogeneous_points = (
        transformation_matrix @ homogeneous_points.T).T  # shape (N, 4)

    # Convert back to 3D coordinates.
    transformed_points = transformed_homogeneous_points[:, :3]

    return transformed_points

class Tag(dict):
    """
    Tag is an ordered dict whose key-value pairs serialize to the _key[value]
    format.

    Usage:
        tag = Tag(ncomp=10, time_range=[-1, 0])
        str(tag)  # '_ncomp[10]_time_range[[-1, 0]]'
        Tag.from_str('_ncomp[10]_time_range[[-1, 0]]')  # Tag({'ncomp': 10, 'time_range': [-1, 0]})
    """
    def __str__(self):
        return ''.join(f'_{k}[{v!r}]' for k, v in self.items())

    def __repr__(self):
        return f'Tag({dict.__repr__(self)})'
    
    def __or__(self, other):
        return Tag({**self, **other})

    @classmethod
    def from_str(cls, tag_str: str) -> 'Tag':
        import re, ast
        pattern = re.compile(r'_([a-zA-Z][a-zA-Z0-9_]*)\[(.+?)\](?=_[a-zA-Z]|$)')
        result = cls()
        for m in pattern.finditer(tag_str):
            key, val_str = m.group(1), m.group(2)
            try:
                result[key] = ast.literal_eval(val_str)
            except (ValueError, SyntaxError):
                result[key] = val_str
        return result
    
def simp_idx(nums):
    """
    Compress a list of integers into a concise interval representation string.

    Parameters
    ----------
    nums : iterable of int
        List of integers.

    Returns
    -------
    str
        Compressed interval representation, e.g. '[1-3, 5, 7-9]'.

    Examples
    --------
    >>> simp_idx([1, 2, 3, 5, 7, 8, 9])
    '[1-3, 5, 7-9]'
    """
    nums = sorted(set(nums))
    groups = []
    start = end = nums[0]
    for n in nums[1:]:
        if n == end + 1:
            end = n
        else:
            groups.append(f'{start}-{end}' if start != end else str(start))
            start = end = n
    groups.append(f'{start}-{end}' if start != end else str(start))
    return '[' + ', '.join(groups) + ']'

def p2aster(pval, thresholds='Regular'):
    """
    Convert a p-value into a significance asterisk marker.

    Parameters
    ----------
    pval : float
        The p-value.
    thresholds : {'Regular', 'Loose'}
        Significance threshold scheme:
        - 'Regular' : 0.001 → '***', 0.01 → '**', 0.05 → '*'
        - 'Loose' : additionally includes 0.1 → '.'

    Returns
    -------
    str
        Significance marker, e.g. '***', '**', '*', '.' or 'n.s'.
    """
    if thresholds == 'Regular':
        map = {0.001: '***', 0.01: '**', 0.05: '*'}
    elif thresholds == 'Loose':
        map  = {0.001: '***', 0.01: '**', 0.05: '*', 0.1: '.'}  
    for threshold, symbol in map.items():
        if pval < threshold:
            return symbol
    return 'n.s'