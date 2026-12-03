import cv2
from ultralytics import YOLO


class CourtLineDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        if self.model.task != "pose":
            raise ValueError(
                f"CourtLineDetector requires a YOLO pose model; got {self.model.task!r}"
            )

    def predict(self, frame):
        result = self.model.predict(frame, verbose=False)[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            return None

        detection_index = 0
        if result.boxes is not None and len(result.boxes) > 0:
            detection_index = int(result.boxes.conf.argmax().item())

        keypoints = result.keypoints.data[detection_index].cpu().numpy()
        if keypoints.shape != (14, 3):
            raise ValueError(
                f"Expected 14 (x, y, confidence) keypoints, got {keypoints.shape}"
            )
        return keypoints

    def draw_keypoints(self, frame, keypoints, visibility_threshold=0.8):
        if keypoints is None:
            return frame
        if keypoints.shape != (14, 3):
            raise ValueError(f"Expected keypoints with shape (14, 3), got {keypoints.shape}")

        height, width = frame.shape[:2]
        for x, y, confidence in keypoints:
            if confidence <= visibility_threshold:
                continue
            if not (0 <= x < width and 0 <= y < height):
                continue

            cv2.circle(frame, (int(x), int(y)), 6, (0, 0, 255), -1)

        return frame

    def draw_keypoints_on_video(self, video_frames, keypoints):
        return [
            self.draw_keypoints(frame, keypoints)
            for frame in video_frames
        ]
