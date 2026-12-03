from utils import (read_video, 
                   save_video)

from trackers import player_tracker as PlayerTracker
from trackers.ball_tracker import ball_tracker as BallTracker
from impact_detector import ImpactDetector
from court_lines_detector import CourtLineDetector

def main():
    input_video_path = 'input_videos/fr_jp_fragment.mp4'
    video_frames = read_video(input_video_path)
    if not video_frames:
        raise ValueError(f"No frames could be read from {input_video_path}")

    court_line_detector = CourtLineDetector('models/court/yolo_pose_best.pt')
    player_tracker = PlayerTracker('models/players/best.pt')
    ball_tracker = BallTracker('models/ball/best.pt')

    player_detections = player_tracker.detect_frames(video_frames,read_from_stub=True, stub_path = "tracker_stubs/player_detections.pkl")
    ball_detections = ball_tracker.detect_frames(video_frames,read_from_stub=True, stub_path = "tracker_stubs/ball_detections.pkl")
    # court_keypoints = court_line_detector.predict(video_frames[0])
    impact_detector = ImpactDetector()
    impact_events = impact_detector.detect_impacts(ball_detections, player_detections)
    

    for event in impact_events:
        print(
            f"Candidate ball impact by player {event.player_id} "
            f"at frame {event.frame_index} (direction change "
            f"{event.direction_change_degrees:.1f} degrees)"
        )

    video_frames = player_tracker.draw_bboxes(video_frames, player_detections)
    video_frames = ball_tracker.draw_bboxes(video_frames, ball_detections)
    video_frames = impact_detector.draw_impacts(
        video_frames, impact_events, fps=25, hold_seconds=1.0
    )
    # video_frames = court_line_detector.draw_keypoints_on_video(video_frames, court_keypoints)

    save_video(video_frames, 'output_videos/impact_review.mp4', fps=25)

if __name__ == "__main__":
    main()