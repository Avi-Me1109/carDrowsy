import mediapipe as mp
import numpy as np
import cv2

mp_face_mesh = mp.solutions.face_mesh

class FaceDetector:
    def __init__(self, static_mode=False, max_faces=1, refine_landmarks=True, min_detection_confidence=0.5):
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_mode,
            max_num_faces=max_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )

    def process(self, image):
        """
        Input: BGR image (OpenCV)
        Returns: dict { 'landmarks': numpy array (468,2) in image coords } or None
        """
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(img_rgb)
        if not results.multi_face_landmarks:
            return None
        face_landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]
        pts = np.array([[lm.x * w, lm.y * h] for lm in face_landmarks.landmark], dtype=np.float32)
        return {'landmarks': pts}
