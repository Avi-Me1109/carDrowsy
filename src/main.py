# main.py
import cv2
import numpy as np
import time
from facedetector import FaceDetector
from eye_aspect_ratio import eye_aspect_ratio
from head_pose import estimate_head_pose
from alert_system import AlertSystem

# MediaPipe eye landmark indices (example index mapping - verified for MediaPipe Face Mesh)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]   # p1..p6
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Head pose image points mapping we will extract:
# nose_tip, chin, left_eye_corner, right_eye_corner, left_mouth_corner, right_mouth_corner
POSE_IDX = [1, 152, 33, 263, 61, 291]  # approximate indices

def draw_overlay(frame, text_lines, landmarks=None):
    y0, dy = 30, 25
    for i, line in enumerate(text_lines):
        cv2.putText(frame, line, (10, y0 + i*dy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0) if "ALERT" not in line else (0,0,255), 2)

    if landmarks is not None:
        for (x,y) in landmarks.astype(int):
            cv2.circle(frame, (int(x), int(y)), 1, (255,0,0), -1)

def main():
    cap = cv2.VideoCapture(0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    detector = FaceDetector(min_detection_confidence=0.6)
    alerts = AlertSystem(ear_threshold=0.22, ear_consec_frames=int(2.5*fps), yaw_threshold=25, pitch_threshold=15, fps=fps)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        data = detector.process(frame)
        text_lines = []
        if data is not None:
            lm = data['landmarks']  # (468,2)
            # compute EAR
            left_eye = lm[LEFT_EYE_IDX]
            right_eye = lm[RIGHT_EYE_IDX]
            ear_left = eye_aspect_ratio(left_eye)
            ear_right = eye_aspect_ratio(right_eye)
            ear = (ear_left + ear_right) / 2.0

            # head pose
            pose_2d = np.array([lm[i] for i in POSE_IDX], dtype=np.float64)
            success, rvec, tvec, (pitch, yaw, roll) = estimate_head_pose(pose_2d, (w,h))

            # alerts
            current_alerts = alerts.update(ear, pitch, yaw)

            # overlay debug
            text_lines.append(f"EAR: {ear:.3f}")
            text_lines.append(f"Pitch: {pitch:.1f}  Yaw: {yaw:.1f}  Roll: {roll:.1f}")
            for a in current_alerts:
                text_lines.append(a)

            draw_overlay(frame, text_lines, landmarks=lm)

            # color-coded background if alert
            if any("DROWSINESS" in a for a in current_alerts):
                cv2.rectangle(frame, (0,0), (w,h), (0,0,255), 10)
            elif any("DISTRACTION" in a for a in current_alerts):
                cv2.rectangle(frame, (0,0), (w,h), (0,255,255), 8)

        else:
            text_lines.append("No face detected")
            draw_overlay(frame, text_lines)

        cv2.imshow("Driver Monitor", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import cv2
    main()
