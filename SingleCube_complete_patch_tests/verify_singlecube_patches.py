"""Verify all explicit SingleCube patch-test inputs against the FE solver.
Copy this file into the FEM-Project repository root, alongside main.py;
copy all inputs/SingleCube_*.py from the bundle to inputs/.
Run: uv run python verify_singlecube_patches.py
"""
import runpy
import pathlib
import numpy as np

from code_to_be_implemented.assembly import Assembler
from code_to_be_implemented.boundcond import BoundaryConditions
from code_to_be_implemented.elements import Tetra4Element

ROOT = pathlib.Path(__file__).resolve().parent
CASE_DIR = ROOT / "inputs"


def expected_strain_from_field(node, u):
    """Independent affine-gradient regression, computed using least squares."""
    X = np.column_stack((np.ones(len(node)), node))
    C = np.linalg.lstsq(X, u, rcond=None)[0]
    G = C[1:, :].T
    return np.array([G[0, 0], G[1, 1], G[2, 2],
                     G[0, 1]+G[1, 0], G[0, 2]+G[2, 0], G[1, 2]+G[2, 1]])


def check_case(path):
    data=runpy.run_path(str(path))
    node=data['node'];elem=data['elem'];mater=data['mater']; pdof=data['pdof']
    expected_U, expected_strain, expected_stress = exact_fields(path.stem.removeprefix("SingleCube_"), data)
    assert pdof.shape == (24,3), (path,pdof.shape)
    assert np.array_equal(pdof[:,0].astype(int),np.repeat(np.arange(1,9),3))
    assert np.array_equal(pdof[:,1].astype(int),np.tile([1,2,3],8))
    np.testing.assert_allclose(pdof[:,2], expected_U[:8].reshape(-1),rtol=0,atol=1e-12)

    K=Assembler(node,elem,data['eltp'],mater).assemble()
    F=np.zeros(3*len(node))
    bc=BoundaryConditions(pdof,-1,len(node))
    Kcl,Fcl=bc.apply(K,F)
    u=np.linalg.solve(Kcl,Fcl)
    np.testing.assert_allclose(u,expected_U.reshape(-1),atol=1e-11,rtol=0)
    np.testing.assert_allclose((K@u).reshape(-1,3)[8],0,atol=1e-8,rtol=0)
    for entry in elem:
        ids=entry[2:6].astype(int)-1
        tet=Tetra4Element(node[ids],mater[int(entry[1])-1])
        eps,stress=tet.strain_stress(u.reshape(-1,3)[ids].reshape(-1))
        np.testing.assert_allclose(eps,expected_strain,atol=1e-10,rtol=0)
        np.testing.assert_allclose(stress,expected_stress,atol=1e-8,rtol=0)
    return np.max(np.abs(u-expected_U.reshape(-1)))


def exact_fields(name,data):
    a=0.001
    e=np.zeros(6)
    G=np.zeros((3,3))
    trans=np.zeros(3)
    if name in {'EXX','EYY','EZZ','GXY','GXZ','GYZ'}:
        p={'EXX':0,'EYY':1,'EZZ':2,'GXY':3,'GXZ':4,'GYZ':5}[name]
        e[p]=a
        G=np.array([[e[0],e[3]/2,e[4]/2],[e[3]/2,e[1],e[5]/2],[e[4]/2,e[5]/2,e[2]]])
    elif name=='HYDRO':
        e[:3]=a
        G=np.diag(e[:3])
    elif name=='COMBINED':
        e=np.array([a,-0.0005,0.0003,0.0004,-0.0002,0.0006])
        G=np.array([[e[0],e[3]/2,e[4]/2],[e[3]/2,e[1],e[5]/2],[e[4]/2,e[5]/2,e[2]]])
    elif name.startswith('TRANSLATE_'):
        trans['XYZ'.index(name[-1])]=a
    elif name.startswith('ROTATE_'):
        axis=np.eye(3)['XYZ'.index(name[-1])]
        for j,unit in enumerate(np.eye(3)):
            G[:,j]=np.cross(a*axis,unit)
    else: raise ValueError(name)
    U=data['node']@G.T+trans
    E,nu=data['mater'][0,:2]
    lam=E*nu/((1+nu)*(1-2*nu));mu=E/(2*(1+nu))
    stress=np.zeros(6);stress[:3]=2*mu*e[:3]+lam*sum(e[:3]);stress[3:]=mu*e[3:]
    return U,e,stress

if __name__=='__main__':
    files=sorted(CASE_DIR.glob('SingleCube_*.py'))
    if len(files)<14:
        raise SystemExit('Expected 14 SingleCube_*.py files in inputs/')
    for f in files:
        maxerr=check_case(f)
        print(f'PASS {f.name:32s} max |u-u_exact| = {maxerr:.2e}')
    print(f'All {len(files)} cases passed.')
