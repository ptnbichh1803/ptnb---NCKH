import numpy as np

from filters.ekf_baseline import EKFOrientation

ekf = EKFOrientation()

gyro = np.array([0.1, 0.2, 0.05])

dt = 0.01

ekf.predict(gyro, dt)

print("State:")
print(ekf.get_state())