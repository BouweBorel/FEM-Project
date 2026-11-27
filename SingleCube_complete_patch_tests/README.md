# SingleCube — explicit TETRA4 patch tests

These are COMPLETE, independent inputs for the FEM-Project solver. Copy the `inputs/SingleCube_*.py` files into your repository's `inputs/` directory. You can retain your original `SingleCube.py` unchanged. Run your project from the repository root (`uv run python main.py` if your main driver processes every input), then plot a case with a command such as:

```bash
uv run python -m provided_code.plotting SingleCube_EXX --what strain --component exx --scale 1
uv run python -m provided_code.plotting SingleCube_GXY --what strain --component gxy --scale 1
```

Note: Your provided plotting code uses shear ordering `(gyz,gxz,gxy)` while your current `elements.py` uses `(gxy,gxz,gyz)`; fix that mapping before trusting GXY and GYZ shear plots. You can also use the bundled `verify_singlecube_patches.py` independent of the plotter.

## Six core constant-strain patch tests

Amplitude 0.001 (strain), material E=1000, nu=0.3. Engineering shears: `gamma_xy = dux/dy + duy/dx`, etc. The fields are affine and symmetric (no rigid rotation).

- `SingleCube_EXX.py`: `u=(0.001*x, 0, 0)`, expect `eps=(.001,0,0,0,0,0)`, `sigma=(1.346153846,0.576923077,0.576923077,0,0,0)`.
- `SingleCube_EYY.py`: `u=(0,0.001*y,0)`, expect `eps=(0,.001,0,0,0,0)`, `sigma=(0.576923077,1.346153846,0.576923077,0,0,0)`.
- `SingleCube_EZZ.py`: `u=(0,0,0.001*z)`, expect `eps=(0,0,.001,0,0,0)`, `sigma=(0.576923077,0.576923077,1.346153846,0,0,0)`.
- `SingleCube_GXY.py`: `u=(0.0005*y,0.0005*x,0)`, expect `eps=(0,0,0,.001,0,0)`, `sigma=(0,0,0,0.384615385,0,0)`.
- `SingleCube_GXZ.py`: `u=(0.0005*z,0,0.0005*x)`, expect `eps=(0,0,0,0,.001,0)`, `sigma=(0,0,0,0,0.384615385,0)`.
- `SingleCube_GYZ.py`: `u=(0,0.0005*z,0.0005*y)`, expect `eps=(0,0,0,0,0,.001)`, `sigma=(0,0,0,0,0,0.384615385)`.

## Additional cases

- `SingleCube_HYDRO.py`: `u=(.001*x,.001*y,.001*z)`, strain normals all .001; stress normals all 2.5.
- `SingleCube_COMBINED.py`: strain and shear mixed, expected Voigt strain in its docstring.
- `SingleCube_TRANSLATE_{X,Y,Z}.py` and `SingleCube_ROTATE_{X,Y,Z}.py`: six infinitesimal rigid-body fields, exactly zero strain/stress; rotations have angular amplitude .001 radians.

All cases impose the 24 boundary DOFs at nodes 1..8, leaving the 3 DOFs of center node 9 free. Verify computed nodal displacement, all 12 element strains/stresses, and nodal equilibrium with `uv run python verify_singlecube_patches.py` from repo root (place that file in repo root).

## Important distinction

The EXX case is *uniaxial strain*: lateral strains are zero but lateral stresses are NOT zero. Your earlier X tension with `uy=-nu*epsilon*y, uz=-nu*epsilon*z` is *uniaxial stress* and gives different stress components.
