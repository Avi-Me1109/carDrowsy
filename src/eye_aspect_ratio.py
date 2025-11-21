import numpy as np

def euclidean(a, b):
    return np.linalg.norm(a - b)

def eye_aspect_ratio(eye_points):
    """
    eye_points: 6 points (x,y) arranged as typical (for MediaPipe, map indices accordingly)
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    A = euclidean(p2, p6)
    B = euclidean(p3, p5)
    C = euclidean(p1, p4)
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear
