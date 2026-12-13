import numpy as np
from elements import Tetra4Element

nodee = np.array([[0, 0, 0], 
                  [1, 0, 0], 
                  [0, 1, 0], 
                  [0, 0, 1]])
nodee2 = np.array([[0, 0, 0],
                  [2, 0, 0],
                  [0, 2, 0],
                  [0, 0, 2]])
matere = np.array([1000, 0.3])
element = Tetra4Element(nodee, matere)
element2 = Tetra4Element(nodee2, matere)

#Fast complilling commands:
# uv run python main.py
# uv run python -m provided_code.plotting SingleCube --what displ --component mag --scale 3
# uv run python -m provided_code.plotting SingleCube_EYY --what displ --component mag --scale 3
# uv run python -m provided_code.plotting DoubleCube --what displ --component mag --scale 3
# uv run python patchTest.py


#Test 1: Volume test
print("Volume1:", element.volume())
print("Volume2:", element2.volume())

#Test 2: Stiffness matrix test
ke = element.stiffness()
#print("Stiffness Matrix:\n", ke)
#print("Ke^T:\n", ke.T)
print("Ke is symmetric:", np.allclose(ke, ke.T))

#Test 3: Testing 0 displacement
ue_zero = np.zeros(12)
strain, stress = element.strain_stress(ue_zero)
print("Strain 0 displacement:", strain)
print("Stress 0 displacement:", stress)

#Test 4: rigid body translation along x-axis
ue = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0])
strain, stress = element.strain_stress(ue)
print("Strain rigid body translation x:", strain)
print("Stress rigid body translation x:", stress)

#Test 5: rigid body translation along y-axis
ue = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0])
strain, stress = element.strain_stress(ue)
print("Strain rigid body translation y:", strain)
print("Stress rigid body translation y:", stress)

#Test 6: rigid body translation along z-axis
ue = np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
strain, stress = element.strain_stress(ue)
print("Strain rigid body translation z:", strain)
print("Stress rigid body translation z:", stress)

#Test 7: rigid body rotations

for axis in [[1, 0, 0], [0, 1, 0], [0, 0, 1]]:

    ue = 0.01*np.cross(axis, nodee).flatten()

    strain, stress = element.strain_stress(ue)

    print("Strain rigid body rotation:",axis, strain)
    print("Stress rigid body rotation:",axis, stress)

#Test 8: Normal strain along x-axis
ue = np.array([0, 0, 0,
               1, 0, 0,
               0, 0, 0,
               0, 0, 0])

strain, stress = element.strain_stress(ue)

print("Strain normal strain x:", strain)
print("Stress normal strain x:", stress)

#Test 9 : Normal strain along y-axis
ue = np.array([0, 0, 0,
               0, 0, 0,
               0, 1, 0,
               0, 0, 0])
strain, stress = element.strain_stress(ue)
print("Strain normal strain y:", strain)
print("Stress normal strain y:", stress)

#Test 10: Normal strain along z-axis
ue = np.array([0, 0, 0,
               0, 0, 0,
               0, 0, 0,
               0, 0, 1])
strain, stress = element.strain_stress(ue)
print("Strain normal strain z:", strain)
print("Stress normal strain z:", stress)

#Test 11: Shear strain in xy-plane
ue = np.array([0, 0, 0,
               0, 0.001, 0,
               0, 0, 0,
               0, 0, 0])
strain, stress = element.strain_stress(ue)
print("Strain shear strain xy:", strain)
print("Stress shear strain xy:", stress)

#Test 12: Shear strain in xz-plane
ue = np.array([0, 0, 0,
               0, 0, 0,
               0, 0, 0,
               0.001, 0, 0])
strain, stress = element.strain_stress(ue)
print("Strain shear strain xz:", strain)
print("Stress shear strain xz:", stress)

#Test 13: Shear strain in yz-plane
ue = np.array([0, 0, 0,
               0, 0, 0,
               0, 0, 0.001,
               0, 0, 0])
strain, stress = element.strain_stress(ue)
print("Strain shear strain yz:", strain)
print("Stress shear strain yz:", stress)

#Test 14 : no poisson effect
matere = np.array([1000, 0.0])
element = Tetra4Element(nodee, matere)

ue = np.array([0, 0, 0,
               1, 0, 0,
               0, 0, 0,
               0, 0, 0])

strain, stress = element.strain_stress(ue)

print("Strain with no poisson effect:", strain)
print("Stress with no poisson effect:", stress)