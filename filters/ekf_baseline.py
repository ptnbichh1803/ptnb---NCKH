import numpy as np
from filterpy.kalman import ExtendedKalmanFilter

class EKFOrientation:

    def __init__(self):

        self.ekf = ExtendedKalmanFilter(
            dim_x=7,
            dim_z=3
        )

        self.ekf.x = np.array([
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
        ])

        self.ekf.P *= 0.1
        self.ekf.Q *= 0.001
        self.ekf.R *= 0.05

    def predict(self, gyro, dt):

        q = self.ekf.x[:4]

        wx, wy, wz = gyro

        Omega = np.array([
            [0, -wx, -wy, -wz],
            [wx, 0, wz, -wy],
            [wy, -wz, 0, wx],
            [wz, wy, -wx, 0]
        ])

        q_dot = 0.5 * Omega @ q

        q_new = q + q_dot * dt

        q_new /= np.linalg.norm(q_new)

        self.ekf.x[:4] = q_new

    def get_state(self):
        return self.ekf.x