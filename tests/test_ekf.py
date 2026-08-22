import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

import pandas as pd
import numpy as np

from filters.ekf_baseline import EKFOrientation
from utils.quaternion_utils import quaternion_to_yaw

ekf = EKFOrientation()

data = pd.read_csv("data/sample_data.csv")

dt = 0.01

# Chạy EKF trên toàn bộ dữ liệu
for _, row in data.iterrows():

    gyro = np.array([
        row["gx"],
        row["gy"],
        row["gz"]
    ])

    ekf.predict(gyro, dt)

# Lấy quaternion cuối cùng
q = ekf.get_state()[:4]

# Chuyển sang yaw
yaw_est = quaternion_to_yaw(q)

# Ground Truth
yaw_true = 1.0

# Sai số
error = abs(yaw_est - yaw_true)

print("Yaw true :", yaw_true)
print("Yaw est  :", yaw_est)
print("Error    :", error)