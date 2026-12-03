from ultralytics import YOLO

model = YOLO('models/court/keypoints_model.pth')  # load a manually trained model

result = model.track('input_videos/fr_jp_fragment.mp4', save=True)
print(result)