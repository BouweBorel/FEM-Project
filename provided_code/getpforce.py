import numpy as np

from .dofpos import compute_dofpos

def getpforce(nodf: np.ndarray, nnode: int) -> np.ndarray:

    """
    Create the global force vector from the specified nodal point loads.

    Parameters
    ----------
    nodf : np.ndarray
        Nodal force array from input file, shape (nnodf, 3):
        [node#, dir, value], 1-based indexing for node# and dir.
    dofpos : np.ndarray
        Positioning of the degrees of freedom in the unknowns, shape (nnode, 3).
        dofpos[i, j] = global dof index (0-based) for node i, dir j.

    Returns
    -------
    Fp : np.ndarray
        Force vector corresponding to the point loads, shape (ndof,)
    """

    ndof = 3 * nnode
    # dofpos[i, j] gives global dof index (0-based) for node i and dir j
    dofpos = compute_dofpos(nnode)

    Fp = np.zeros(ndof, dtype=float)
    if nodf.size == 0:
        return Fp

    # convert 1-based node and dir to 0-based indices
    nodes = nodf[:, 0].astype(int) - 1
    dirs  = nodf[:, 1].astype(int) - 1
    vals  = nodf[:, 2].astype(float)

    # map (node, dir) -> global dof index
    gdofs = dofpos[nodes, dirs]

    # accumulate loads in case multiple loads hit the same dof
    np.add.at(Fp, gdofs, vals)
    return Fp