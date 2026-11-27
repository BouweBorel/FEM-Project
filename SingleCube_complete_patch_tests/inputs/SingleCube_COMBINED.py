"""Combined constant normal and shear strains — TETRA4 SingleCube patch test.

All 3 DOFs of boundary nodes 1–8 are prescribed explicitly.
Internal node 9 has NO pdof entry and must be calculated by the solver.
Voigt convention in elements.py: (exx, eyy, ezz, gxy, gxz, gyz).
Expected constant strain: [0.001, -0.0005, 0.0003, 0.0004, -0.0002, 0.0006]
"""
import numpy as np

node = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
    [0.4, 0.7, 0.6]
], dtype=float)

elem = np.array([
    [1, 1, 3, 1, 2, 9],
    [1, 1, 2, 5, 3, 9],
    [1, 1, 7, 4, 1, 9],
    [1, 1, 1, 3, 7, 9],
    [1, 1, 8, 6, 4, 9],
    [1, 1, 4, 7, 8, 9],
    [1, 1, 5, 2, 6, 9],
    [1, 1, 6, 8, 5, 9],
    [1, 1, 1, 4, 6, 9],
    [1, 1, 6, 2, 1, 9],
    [1, 1, 8, 7, 3, 9],
    [1, 1, 3, 5, 8, 9]
], dtype=int)

eltp = {1: "tetra4"}
E = 1000.0
nu = 0.3
mater = np.array([[E, nu]], dtype=float)

# Format: [node ID (1-based), direction (1=x, 2=y, 3=z), prescribed u]
# DO NOT put node 9 here: its displacement is unknown.
pdof = np.array([
    # Node 1: (0, 0, 0)
    [1, 1, 0.0000000],  # ux
    [1, 2, 0.0000000],  # uy
    [1, 3, 0.0000000],  # uz

    # Node 2: (1, 0, 0)
    [2, 1, 0.0010000],  # ux
    [2, 2, 0.0002000],  # uy
    [2, 3, -0.0001000],  # uz

    # Node 3: (0, 1, 0)
    [3, 1, 0.0002000],  # ux
    [3, 2, -0.0005000],  # uy
    [3, 3, 0.0003000],  # uz

    # Node 4: (0, 0, 1)
    [4, 1, -0.0001000],  # ux
    [4, 2, 0.0003000],  # uy
    [4, 3, 0.0003000],  # uz

    # Node 5: (1, 1, 0)
    [5, 1, 0.0012000],  # ux
    [5, 2, -0.0003000],  # uy
    [5, 3, 0.0002000],  # uz

    # Node 6: (1, 0, 1)
    [6, 1, 0.0009000],  # ux
    [6, 2, 0.0005000],  # uy
    [6, 3, 0.0002000],  # uz

    # Node 7: (0, 1, 1)
    [7, 1, 0.0001000],  # ux
    [7, 2, -0.0002000],  # uy
    [7, 3, 0.0006000],  # uz

    # Node 8: (1, 1, 1)
    [8, 1, 0.0011000],  # ux
    [8, 2, 0.0000000],  # uy
    [8, 3, 0.0005000],  # uz
], dtype=float)

# No nodal external forces; boundary displacements generate reactions.
nodf = np.array([], dtype=float)
bc_method = -1  # direct elimination
