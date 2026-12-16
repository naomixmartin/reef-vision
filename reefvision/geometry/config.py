"""Default parameters for reef registration and change detection."""

# surface sampling
N_POINTS = 500_000
SEED = 42

# global registration
REGISTRATION_VOXEL_SIZE = 0.05
REGISTRATION_NORMAL_K = 30
FPFH_K = 200
FPFH_DISTANCE_POWER = 2.0

# high-resolution preprocessing
FINE_VOXEL_SIZE = 0.005
FINE_NORMAL_K = 10