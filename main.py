from utils import (read_video, 
                   save_video)

from trackers import player_tracker as PlayerTracker

def main():
    input_video_path = 'input_videos/fr_jp_fragment.mp4'
    video_frames = read_video(input_video_path)

    tracker = PlayerTracker('models/players/best.pt')

    player_detections = tracker.detect_frames(video_frames)

    video_frames = tracker.draw_bboxes(video_frames, player_detections)

    save_video(video_frames, 'output_videos/output_video.mp4', fps=30)

if __name__ == "__main__":
    main()