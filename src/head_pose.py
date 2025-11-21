# head_pose.py
import numpy as np
import cv2

# 3D model points of facial landmarks in approx mm - standard
_MODEL_3D_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye left corner
    (225.0, 170.0, -135.0),   # Right eye right corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0)   # Right mouth corner
], dtype=np.float64)

def estimate_head_pose(image_points, image_size):
    """
    image_points: numpy array shape (6,2) corresponding to the 3D model points order above.
    image_size: (w, h)
    Returns (success, rotation_vector, translation_vector, euler_angles_deg)
    """
    w, h = image_size
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([[focal_length, 0, center[0]],
                              [0, focal_length, center[1]],
                              [0, 0, 1]], dtype="double")
    dist_coeffs = np.zeros((4,1)) # assume no lens distortion

    success, rotation_vector, translation_vector = cv2.solvePnP(
        _MODEL_3D_POINTS, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    # Convert rotation vector to euler angles
    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    # euler_angles are [pitch, yaw, roll] in degrees
    pitch, yaw, roll = euler_angles.flatten()
    return success, rotation_vector, translation_vector, (pitch, yaw, roll)
