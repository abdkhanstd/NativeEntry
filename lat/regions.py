"""Region grids over a chest CT volume (array order Z, Y, X after reorientation to SPL)."""
import numpy as np


def to_spl(a):
    """RadGenome arrays are stored (X,Y,Z) = (Right, Anterior, Superior); return (Z,Y,X) in
    SPL: z towards superior, y towards posterior, x towards the patient's left."""
    return np.ascontiguousarray(a.transpose(2, 1, 0)[:, ::-1, ::-1])

class _Grids(dict):
    """Grid table that also resolves source specs such as "g16x2@4" (regions of g16 encoded at 2x
    down-sampling, glance at 4x) to the base grid."""

    def __missing__(self, key):
        return dict.__getitem__(self, base_grid(key))


def base_grid(spec):
    return spec.split("@")[0].replace("x2", "")


def parse_spec(spec):
    """spec -> (region feature prefix, glance factor). "g16" -> ("g16", 2); "g16x2@4" -> ("g16x2", 4)."""
    head = spec.split("@")
    return head[0], (int(head[1]) if len(head) > 1 else 2)


GRIDS = _Grids({"g8": (2, 2, 2), "g16": (4, 2, 2), "g36": (4, 3, 3)})
# margin added around each region (voxels) so that findings on a border keep context
MARGIN = (1, 8, 8)
STRIDE = 16  # total down-sampling of the encoder (inputs need not be multiples of it)


def grid_boxes(shape, grid, margin=MARGIN):
    """Return list of (z0,z1,y0,y1,x0,x1) core boxes and padded boxes for a grid.

    Regions are equal fractions of the volume extent along each axis, so the same
    index covers roughly the same anatomy in every scan (apex to base along z,
    anterior/posterior along y, right/left along x).
    """
    Z, Y, X = shape
    gz, gy, gx = grid
    ze = np.linspace(0, Z, gz + 1).round().astype(int)
    ye = np.linspace(0, Y, gy + 1).round().astype(int)
    xe = np.linspace(0, X, gx + 1).round().astype(int)
    core, padded = [], []
    for iz in range(gz):
        for iy in range(gy):
            for ix in range(gx):
                c = (ze[iz], ze[iz + 1], ye[iy], ye[iy + 1], xe[ix], xe[ix + 1])
                p = (max(0, c[0] - margin[0]), min(Z, c[1] + margin[0]),
                     max(0, c[2] - margin[1]), min(Y, c[3] + margin[1]),
                     max(0, c[4] - margin[2]), min(X, c[5] + margin[2]))
                core.append(c)
                padded.append(p)
    return core, padded


def region_centers(grid):
    """Normalised (z,y,x) centres in [0,1] of the regions of a grid, in grid order."""
    gz, gy, gx = grid
    out = []
    for iz in range(gz):
        for iy in range(gy):
            for ix in range(gx):
                out.append(((iz + .5) / gz, (iy + .5) / gy, (ix + .5) / gx))
    return np.array(out, dtype=np.float32)


def region_sizes(grid):
    gz, gy, gx = grid
    return np.array([1 / gz, 1 / gy, 1 / gx], dtype=np.float32)


def pad_to_multiple(shape, m=STRIDE):
    return tuple(int(np.ceil(s / m) * m) for s in shape)
