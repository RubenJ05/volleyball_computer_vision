import cv2

def read_video(video_path):
    """
    Reads a video file and returns a list of frames.

    Args:
        video_path (str): Path to the video file.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames

def save_video(frames, output_path, fps=30):
    """
    Saves a list of frames as a video file.

    Args:
        frames (list): List of frames to save.
        output_path (str): Path to save the video file.
        fps (int): Frames per second for the output video.
    """
    if not frames:
        raise ValueError("No frames to save.")

    height, width, layers = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in frames:
        out.write(frame)

    out.release()