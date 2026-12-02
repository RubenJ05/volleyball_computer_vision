from ultralytics import YOLO
import cv2
import pickle
from pathlib import Path

class ball_tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)  # load a manually trained model

    def track_balls(self, video_path, save_path):
        result = self.model.predict(video_path, save=True)
        print(result)
        return result

    def detect_frames(self,frames,read_from_stub = False, stub_path = None):
        if read_from_stub:
            if stub_path is None:
                raise ValueError("stub_path is required when read_from_stub is True.")
            with open(stub_path, 'rb') as f:
                ball_detections = pickle.load(f)
            if any(ball_detections):
                return ball_detections

        ball_detections = []
        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detections.append(ball_dict)

        if stub_path is not None:
            stub_file = Path(stub_path)
            stub_file.parent.mkdir(parents=True, exist_ok=True)
            with stub_file.open('wb') as f:
                pickle.dump(ball_detections, f)

        return ball_detections

    def detect_frame(self,frame):
        result = self.model.track(frame, show=True, persist=True)[0]
        id_boxes_dict = result.names

        ball_detections = []
        for box_index, box in enumerate(result.boxes):
            bbox = box.xyxy.tolist()[0]

            objects_cls_id = int(box.cls.item())

            objects_cls_name = id_boxes_dict[objects_cls_id]

            if objects_cls_name.lower() in {'ball', 'volleyball-ball'}:
                ball_id = int(box.id.item()) if box.id is not None else box_index
                ball_detections.append((ball_id, bbox))

                print(f"Ball ID: {ball_id}, Bounding Box: {bbox}, Class ID: {objects_cls_id}")
        return ball_detections

    def draw_bboxes(self,video_frames, ball_detections):
        for frame, detection in zip(video_frames, ball_detections):
            for ball_id, bbox in detection:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID: {ball_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return video_frames