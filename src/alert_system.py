# alert_system.py
import time
from collections import deque

class AlertSystem:
    def __init__(self, ear_threshold=0.22, ear_consec_frames=48, yaw_threshold=25, pitch_threshold=15, buffer_seconds=2, fps=15):
        # EAR thresholds
        self.ear_threshold = ear_threshold
        self.ear_consec_frames = ear_consec_frames # frames under threshold triggers drowsiness
        self.ear_counter = 0

        # Head pose thresholds (degrees)
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold

        # Short-term buffer for smoothing
        self.buffer = deque(maxlen=int(buffer_seconds * fps))
        self.fps = fps

        # last alert times to avoid spamming
        self.last_drowsy_alert = 0
        self.last_distraction_alert = 0
        self.alert_cooldown = 3.0 # seconds

    def update(self, ear, pitch, yaw):
        """
        Call once per frame with computed metrics.
        Returns: list of alert strings (empty if no alert)
        """
        alerts = []
        # EAR logic
        if ear < self.ear_threshold:
            self.ear_counter += 1
        else:
            self.ear_counter = 0

        if self.ear_counter >= self.ear_consec_frames:
            now = time.time()
            if now - self.last_drowsy_alert > self.alert_cooldown:
                alerts.append("DROWSINESS ALERT")
                self.last_drowsy_alert = now

        # Head pose logic: distraction
        if abs(yaw) > self.yaw_threshold or pitch > self.pitch_threshold:
            now = time.time()
            if now - self.last_distraction_alert > self.alert_cooldown:
                alerts.append("DISTRACTION ALERT")
                self.last_distraction_alert = now

        return alerts
