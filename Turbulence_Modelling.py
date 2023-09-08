#!/usr/bin/env python3
"""Turbulece_Modelling.py: Turbulen Plasma Physics modelling using pySINDY modelling"""

__author__ = "Rohin Nayar"
__copyright__ = "UROP Imperial Plasma Physics Laboratory"
__credits__ = ["Rohin Nayar", "Aaron Knoll"]
__version__ = "0.1.0"
__license__ = "MIT"
__email__ = "rohin.nayar@imperial.ac.uk"
__status__ = "Prototype"

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.io import loadmat
from sklearn.metrics import mean_squared_error
from scipy.integrate import solve_ivp
import pysindy as ps

# Variable Defintions
# B - Magnetic field strength (x,y,z) subscripts for corresponding direction
# C - Average speed (e,i,n) subscripts for: electron, ion and neutral particles
# E_rho - Number density of electrons
# N_rho - Neutal number density
# P - Plasma potential measured in volts within each cell
# U_e - Electron velocity (x,y,z) subscripts for corresponding direction
# U_i - Ion velocity (x,y,z) subscripts for corresponding direction

# Loading the Data
# Magnetic Field in x,y,z directions
Bx = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\Bx.txt")
By = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\By.txt")
Bz = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\Bz.txt")
# Average electon speed
Ce = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\Ce.txt")
Ce = Ce[:, 1:]
# Average ion speed 
Ci = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\Ci.txt")
Ci = Ci[:, 1:]
# Average neutral particle speed
Cn = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\Cn.txt")
Cn = Cn[:, 1:]
# Neutral number density
N_rho = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\nn.txt")
N_rho = N_rho[:, 1:]
# Number density of electrons
E_rho = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\ne.txt")
E_rho = E_rho[:, 1:]
# Plasma potential measured in volts within each cell
P = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\potential.txt")
P = P[:, 1:]
# Electron velocity in x,y,z directions
U_ex = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\uex.txt")
U_ex = U_ex[:, 1:]
U_ey = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\uey.txt")
U_ey = U_ey[:, 1:]
U_ez = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\uez.txt")
U_ez = U_ez[:, 1:]
# Ion velocity in x direction
Ui_x = np.loadtxt(r"C:\Users\rohin\PIC_python\Weakly magnetized cross-field transport\uix.txt")
Ui_x = Ui_x[:, 1:]

# Data Preprocessing

# Checker for NAN values in text files
nan_indices = np.isnan(Ce)
if np.any(nan_indices):
    print("NaN values found at the following indices:")
    indices = np.where(nan_indices)
    for row, col in zip(indices[0], indices[1]):
        print(f"Row: {row}, Column: {col}")
else:
    print("No NaN values found in the file.")

scaler = StandardScaler()
Ce_norm = scaler.fit_transform(Ce)
Ci_norm = scaler.fit_transform(Ci)
Cn_norm = scaler.fit_transform(Cn)
N_rho_norm = scaler.fit_transform(N_rho)
E_rho_norm = scaler.fit_transform(E_rho)
P_norm = scaler.fit_transform(P)
U_ex_norm = scaler.fit_transform(U_ex)
U_ey_norm = scaler.fit_transform(U_ey)
U_ez_norm = scaler.fit_transform(U_ez)
Ui_x_norm = scaler.fit_transform(Ui_x)

# Define simulation time
t = Ce[:, 0]
dt = t[1] - t[0]

# Variable Numerical Differentiation
# Either Finite Difference or Smoothed Finite Difference can be used

# An issue could be that the derivative data doesn't make too much sense
# not possible

Ce_dot = ps.SmoothedFiniteDifference()._differentiate(Ce_norm, t=dt)
Ci_dot = ps.SmoothedFiniteDifference()._differentiate(Ci_norm, t=dt)
Cn_dot = ps.SmoothedFiniteDifference()._differentiate(Cn_norm, t=dt)

N_rho_dot = ps.SmoothedFiniteDifference()._differentiate(N_rho_norm, t=dt)
E_rho_dot = ps.SmoothedFiniteDifference()._differentiate(E_rho_norm, t=dt)
P_dot = ps.SmoothedFiniteDifference()._differentiate(P_norm, t=dt) 

U_ex_dot = ps.SmoothedFiniteDifference()._differentiate(U_ex_norm, t=dt)
U_ey_dot = ps.SmoothedFiniteDifference()._differentiate(U_ey_norm, t=dt)
U_ez_dot = ps.SmoothedFiniteDifference()._differentiate(U_ez_norm, t=dt)

Ui_x_dot = ps.SmoothedFiniteDifference()._differentiate(Ui_x_norm, t=dt)

# SAMPLED DATA MATRICES
# Plan is to iterate through the columns (PIC cells) to run pySINDY
# For first iteration and working code the first column is selected

# At the moment only one PIC cell data is being used,
# this is not reflective of the entire simulation and so
# data from across the boundaries should be used instead 
i = 1
X = np.column_stack((Ce_norm[:,i], Ci_norm[:,i], Cn_norm[:,i], 
              N_rho_norm[:,i], E_rho_norm[:,i], P_norm[:,i], 
              U_ex_norm[:,i], U_ey_norm[:,i], U_ez_norm[:,i], 
              Ui_x_norm[:,i]))

X_dot = np.column_stack((Ce_dot[:,i], Ci_dot[:,i], Cn_dot[:,i], 
                  N_rho_dot[:,i], E_rho_dot[:,i], P[:,i], 
                  U_ex_dot[:,i], U_ey_dot[:,i], U_ez_dot[:,i], 
                  Ui_x_dot[:,i]))

no_cells = [len(Ce[0]), len(Ci[0]), len(Cn[0]), len(N_rho[0]), len(E_rho[0]), len(P_dot[0]), len(U_ex[0]), len(U_ey[0]), len(U_ez[0]), len(Ui_x[0])]
print(no_cells)

example_cell = [Ce_norm[0,0], Ci_norm[0,0], Cn_norm[0,0], N_rho_norm[0,0], E_rho_norm[0,0], P_norm[0,0], U_ex_norm[0,0], U_ey_norm[0,0], U_ez_norm[0,0], Ui_x_norm[0,0]]
print(example_cell)

# DEFINE TRAINING & TEST DATASETS

train = range(0, int(len(t)*0.85))
test = [j for j in np.arange(len(t)) if j not in train]
X_train = X[train, :]
X_test = X[test, :]
X_dot_train = X_dot[train, :]
X_dot_test = X_dot[test, :]
t_train = t[train]
t_test = t[test]

# CONSTRUCT FEATURE LIBRARY

library_functions = [
    lambda X: X,
]

library_function_names = [
    lambda X: X,
]

pde_lib = ps.PDELibrary(
    library_functions = library_functions,
    function_names = library_function_names,
    derivative_order = 2,
    spatial_grid = X,
    include_bias = True,
    is_uniform = True,
    periodic = True
)

# OPTIMIZER FOR SPARSE REGRESSION

print(X.shape)

print("STLSQ model: ")
optimizer = ps.STLSQ(threshold=0.1, normalize_columns=True)
model = ps.SINDy(feature_library=pde_lib, optimizer=optimizer)
model.fit(X_train, t=dt)
model.print()
X_dot_stlsq = model.predict(X_test)