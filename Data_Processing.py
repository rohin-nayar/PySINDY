import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    scaler = StandardScaler()

    magneticFieldXRaw = np.loadtxt("Data/Bx.txt")
    simulationTime = magneticFieldXRaw[:, 0]
    magneticFieldXRaw = magneticFieldXRaw[:, 1:]
    magneticFieldX = scaler.fit_transform(magneticFieldXRaw)

    magneticFieldYRaw = np.loadtxt("Data/By.txt")
    magneticFieldY = magneticFieldYRaw[:, 1:]
    magneticFieldY = scaler.fit_transform(magneticFieldYRaw)

    magneticFieldZRaw = np.loadtxt("Data/Bz.txt")
    magneticFieldZ = magneticFieldZRaw[:, 1:]
    magneticFieldZ = scaler.fit_transform(magneticFieldZRaw)
 
    electronAvgSpeedRaw = np.loadtxt("Data/Ce.txt")
    electronAvgSpeedRaw = electronAvgSpeedRaw[:, 1:]
    electronAvgSpeed = scaler.fit_transform(electronAvgSpeedRaw)

    ionAvgSpeedRaw = np.loadtxt("Data/Ci.txt")
    ionAvgSpeedRaw= ionAvgSpeedRaw[:, 1:]
    ionAvgSpeed = scaler.fit_transform(ionAvgSpeedRaw)

    neutralAvgSpeedRaw = np.loadtxt("Data/Cn.txt")
    neutralAvgSpeedRaw = neutralAvgSpeedRaw[:, 1:]
    neutralAvgSpeed = scaler.fit_transform(neutralAvgSpeedRaw)

    neutralNumDensityRaw = np.loadtxt("Data/nn.txt")
    neutralNumDensityRaw = neutralNumDensityRaw[:, 1:]
    neutralNumDensity = scaler.fit_transform(neutralNumDensityRaw)

    electronNumDensityRaw = np.loadtxt("Data/ne.txt")
    electronNumDensityRaw= electronNumDensityRaw[:, 1:]
    electronNumDensity = scaler.fit_transform(electronNumDensityRaw)

    plasmaPotentialRaw = np.loadtxt("Data/potential.txt")
    plasmaPotentialRaw = plasmaPotentialRaw[:, 1:]
    plasmaPotential = scaler.fit_transform(plasmaPotentialRaw)

    electronVelocityXRaw = np.loadtxt("Data/uex.txt")
    electronVelocityXRaw= electronVelocityXRaw[:, 1:]
    electronVelocityX = scaler.fit_transform(electronVelocityXRaw)

    electronVelocityYRaw = np.loadtxt("Data/uey.txt")
    electronVelocityYRaw = electronVelocityYRaw[:, 1:]
    electronVelocityY = scaler.fit_transform(electronVelocityYRaw)

    electronVelocityZRaw = np.loadtxt("Data/uez.txt")
    electronVelocityZRaw = electronVelocityZRaw[:, 1:]
    electronVelocityZ = scaler.fit_transform(electronVelocityZRaw)

except FileNotFoundError:
    print("File path(s) not found")

# Checker for NAN values in text files
# nan_indices = np.isnan(Ce)
# if np.any(nan_indices):
#     print("NaN values found at the following indices:")
#     indices = np.where(nan_indices)
#     for row, col in zip(indices[0], indices[1]):
#         print(f"Row: {row}, Column: {col}")
# else:
#     print("No NaN values found in the file.")