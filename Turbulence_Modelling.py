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

from scipy.io import loadmat
from sklearn.metrics import mean_squared_error
from scipy.integrate import solve_ivp
import pysindy as ps
import Data_Processing
import os

# Loading Particle In Cell Simulation Data from Data_Processing 
ElectronAvgSpeed = Data_Processing.electronAvgSpeed
ElectronNumDensity =  Data_Processing.electronNumDensity
ElectronVelX = Data_Processing.electronVelocityX
ElectornVelY = Data_Processing.electronVelocityY
ElectronVelZ = Data_Processing.electronVelocityZ
IonAvgSpeed = Data_Processing.ionAvgSpeed
NeuAvgSpeed = Data_Processing.neutralAvgSpeed
NeuNumDensity = Data_Processing.neutralNumDensity
PlasmaPotential = Data_Processing.plasmaPotential
SimTime = Data_Processing.simulationTime

# Varibale Derivatives Calcualted using PySINDY in-built function
ElectronAvgSpeed_dot = ps.FiniteDifference()._differentiate(ElectronAvgSpeed, SimTime=dt)
ElectronNumDensity_dot = ps.FiniteDifference()._differentiate(ElectronNumDensity,  SimTime=dt)
ElectronVelX_dot = ps.FiniteDifference()._differentiate(ElectronVelX, SimTime=dt)
ElectronVelY_dot = ps.FiniteDifference()._differentiate(ElectronVelY, SimTime=dt)
ElectronVelZ_dot = ps.FiniteDifference()._differentiate(ElectronVelZ, SimTime=dt)
IonAvgSpeed_dot = ps.FiniteDifference()._differentiate(IonAvgSpeed, SimTime=dt) 
NeuAvgSpeed_dot = ps.FiniteDifference()._differentiate(NeuAvgSpeed, SimTime=dt)
NeuNumDensity_dot = ps.FiniteDifference()._differentiate(NeuNumDensity, SimTime=dt)
PlasmaPotential_dot = ps.FiniteDifference()._differentiate(PlasmaPotential, SimTime=dt)

# SAMPLED DATA MATRICES
i = 1
X = np.column_stack((ElectronAvgSpeed[:,i], ElectronNumDensity[:,i], ElectronVelX[:,i], 
              ElectronVelY[:,i], ElectronVelZ[:,i], IonAvgSpeed[:,i], 
              NeuAvgSpeed[:,i], NeuNumDensity[:,i], PlasmaPotential[:,i]))

X_dot = np.column_stack((ElectronAvgSpeed_dot[:,i], ElectronNumDensity_dot[:,i], ElectronVelX_dot[:,i], 
              ElectronVelY_dot[:,i], ElectronVelZ_dot[:,i], IonAvgSpeed_dot[:,i], 
              NeuAvgSpeed_X_dot[:,i], NeuNumDensity_dot[:,i], PlasmaPotential_dot[:,i]))


# DEFINE TRAINING & TEST DATASETS
train = range(0, int(len(SimTime)*0.85))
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
print("STLSQ model: ")
optimizer = ps.STLSQ(threshold=0.1, normalize_columns=True)
model = ps.SINDy(feature_library=pde_lib, optimizer=optimizer)
model.fit(X_train, t=dt)
model.print()
X_dot_stlsq = model.predict(X_test)