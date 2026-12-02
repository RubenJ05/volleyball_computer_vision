from utils import (read_video, 
                   save_video)

from trackers import player_tracker as PlayerTracker
from trackers.ball_tracker import ball_tracker as BallTracker

def main():
    input_video_path = 'input_videos/fr_jp_fragment.mp4'
    video_frames = read_video(input_video_path)

    player_tracker = PlayerTracker('models/players/best.pt')
    ball_tracker = BallTracker('models/ball/best.pt')

    player_detections = player_tracker.detect_frames(video_frames,read_from_stub=True, stub_path = "tracker_stubs/player_detections.pkl")
    ball_detections = ball_tracker.detect_frames(video_frames,read_from_stub=True, stub_path = "tracker_stubs/ball_detections.pkl")

    video_frames = player_tracker.draw_bboxes(video_frames, player_detections)
    video_frames = ball_tracker.draw_bboxes(video_frames, ball_detections)

    save_video(video_frames, 'output_videos/output_video.mp4', fps=30)

if __name__ == "__main__":
    main()