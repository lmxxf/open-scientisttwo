import numpy as np


def archive_cell_indices(descriptors, grid_size):
    clipped = np.clip(np.asarray(descriptors, dtype=float), -0.999999, 0.999999)
    scaled = (clipped + 1.0) * 0.5 * int(grid_size)
    ij = np.floor(scaled).astype(int)
    return np.clip(ij[:, 0], 0, grid_size - 1), np.clip(ij[:, 1], 0, grid_size - 1)
