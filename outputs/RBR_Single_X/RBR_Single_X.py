import numpy as np

AXIS = 'x'

node = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
elem = np.array([[1, 1, 1, 2, 3, 4]], dtype=int)
eltp = {1: "tetra4"}
mater = np.array([[1000.0, 0.3]], dtype=float)
nodf = np.array([], dtype=float)
bc_method = -1

theta = 1e-6  
c = np.cos(theta)
s = np.sin(theta)

if AXIS == 'x':
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
elif AXIS == 'y':
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
elif AXIS == 'z':
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

pdof_list = []
for i, coord in enumerate(node):
    n_id = i + 1
    new_pos = R @ coord
    disp = new_pos - coord
    
    pdof_list.append([n_id, 1, disp[0]])
    pdof_list.append([n_id, 2, disp[1]])
    pdof_list.append([n_id, 3, disp[2]])

pdof = np.array(pdof_list, dtype=float)