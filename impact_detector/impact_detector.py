from dataclasses import dataclass
import math

import cv2


@dataclass(frozen=True)
class ImpactEvent:
    frame_index: int
    ball_id: int
    player_id: int
    point: tuple[int, int]
    direction_change_degrees: float
    speed_ratio: float


class ImpactDetector:
    def __init__(
        self,
        direction_change_degrees=45.0,
        min_speed_pixels_per_frame=5.0,
        speed_ratio_threshold=2.0,
        min_speed_change_pixels_per_frame=8.0,
        player_proximity_ratio=0.15,
        max_observation_gap=2,
        event_cooldown_frames=6,
    ):
        self.direction_change_degrees = direction_change_degrees
        self.min_speed_pixels_per_frame = min_speed_pixels_per_frame
        self.speed_ratio_threshold = speed_ratio_threshold
        self.min_speed_change_pixels_per_frame = min_speed_change_pixels_per_frame
        self.player_proximity_ratio = player_proximity_ratio
        self.max_observation_gap = max_observation_gap
        self.event_cooldown_frames = event_cooldown_frames

    def detect_impacts(self, ball_detections, player_detections):
        if len(ball_detections) != len(player_detections):
            raise ValueError(
                "Ball and player detections must contain one entry per video frame."
            )

        ball_tracks = {}
        for frame_index, detections in enumerate(ball_detections):
            for ball_id, bbox in detections:
                ball_tracks.setdefault(ball_id, []).append(
                    (frame_index, self._center(bbox), bbox)
                )

        candidates = []
        for ball_id, observations in ball_tracks.items():
            observations.sort(key=lambda observation: observation[0])
            for previous, current, following in zip(
                observations, observations[1:], observations[2:]
            ):
                previous_frame, previous_point, _ = previous
                frame_index, point, ball_bbox = current
                next_frame, next_point, _ = following
                previous_gap = frame_index - previous_frame
                next_gap = next_frame - frame_index
                if (
                    previous_gap > self.max_observation_gap
                    or next_gap > self.max_observation_gap
                ):
                    continue

                velocity_before = self._velocity(
                    previous_point, point, previous_gap
                )
                velocity_after = self._velocity(point, next_point, next_gap)
                speed_before = self._magnitude(velocity_before)
                speed_after = self._magnitude(velocity_after)
                if max(speed_before, speed_after) < self.min_speed_pixels_per_frame:
                    continue

                direction_change = self._direction_change(
                    velocity_before, velocity_after
                )
                speed_ratio = (max(speed_before, speed_after) + 1e-6) / (
                    min(speed_before, speed_after) + 1e-6
                )
                speed_change = abs(speed_after - speed_before)
                trajectory_changed = (
                    direction_change >= self.direction_change_degrees
                    or (
                        speed_ratio >= self.speed_ratio_threshold
                        and speed_change >= self.min_speed_change_pixels_per_frame
                    )
                )
                if not trajectory_changed:
                    continue

                nearby_player = self._nearby_player(
                    point, ball_bbox, player_detections[frame_index]
                )
                if nearby_player is None:
                    continue

                player_id, _ = nearby_player
                candidates.append(
                    ImpactEvent(
                        frame_index=frame_index,
                        ball_id=ball_id,
                        player_id=player_id,
                        point=(round(point[0]), round(point[1])),
                        direction_change_degrees=direction_change,
                        speed_ratio=speed_ratio,
                    )
                )

        return self._suppress_duplicate_events(candidates)

    def draw_impacts(self, video_frames, impact_events, fps=25, hold_seconds=1.0):
        if fps <= 0 or hold_seconds < 0:
            raise ValueError("fps must be positive and hold_seconds cannot be negative.")

        events_by_frame = {}
        for event in impact_events:
            if 0 <= event.frame_index < len(video_frames):
                events_by_frame.setdefault(event.frame_index, []).append(event)

        hold_frame_count = round(fps * hold_seconds)
        output_frames = []
        for frame_index, frame in enumerate(video_frames):
            events = events_by_frame.get(frame_index, [])
            for event_index, event in enumerate(events):
                x, y = event.point
                cv2.circle(frame, (x, y), 12, (0, 0, 255), 3)
                cv2.putText(
                    frame,
                    f"CANDIDATE HIT - Player {event.player_id}",
                    (max(0, x - 100), max(25, y - 18 - 24 * event_index)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            output_frames.append(frame)
            if events:
                for _ in range(hold_frame_count):
                    held_frame = frame.copy()
                    cv2.putText(
                        held_frame,
                        "PAUSED FOR IMPACT REVIEW",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    output_frames.append(held_frame)

        return output_frames

    @staticmethod
    def _center(bbox):
        x1, y1, x2, y2 = map(float, bbox)
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @staticmethod
    def _velocity(start, end, frame_gap):
        return (
            (end[0] - start[0]) / frame_gap,
            (end[1] - start[1]) / frame_gap,
        )

    @staticmethod
    def _magnitude(vector):
        return math.hypot(vector[0], vector[1])

    @classmethod
    def _direction_change(cls, before, after):
        before_speed = cls._magnitude(before)
        after_speed = cls._magnitude(after)
        if before_speed == 0 or after_speed == 0:
            return 0.0
        cosine = (
            before[0] * after[0] + before[1] * after[1]
        ) / (before_speed * after_speed)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    def _nearby_player(self, point, ball_bbox, player_detections):
        ball_x1, ball_y1, ball_x2, ball_y2 = map(float, ball_bbox)
        ball_padding = max(ball_x2 - ball_x1, ball_y2 - ball_y1) / 2
        nearby = []
        for player_id, bbox in player_detections:
            x1, y1, x2, y2 = map(float, bbox)
            padding_x = max((x2 - x1) * self.player_proximity_ratio, ball_padding)
            padding_y = max((y2 - y1) * self.player_proximity_ratio, ball_padding)
            expanded = (
                x1 - padding_x,
                y1 - padding_y,
                x2 + padding_x,
                y2 + padding_y,
            )
            if expanded[0] <= point[0] <= expanded[2] and expanded[1] <= point[1] <= expanded[3]:
                distance = self._point_to_bbox_distance(point, (x1, y1, x2, y2))
                nearby.append((distance, player_id))

        if not nearby:
            return None
        distance, player_id = min(nearby)
        return player_id, distance

    @staticmethod
    def _point_to_bbox_distance(point, bbox):
        x, y = point
        x1, y1, x2, y2 = bbox
        dx = max(x1 - x, 0.0, x - x2)
        dy = max(y1 - y, 0.0, y - y2)
        return math.hypot(dx, dy)

    def _suppress_duplicate_events(self, events):
        events.sort(key=lambda event: (event.ball_id, event.frame_index))
        filtered = []
        for event in events:
            previous = next(
                (
                    candidate
                    for candidate in reversed(filtered)
                    if candidate.ball_id == event.ball_id
                ),
                None,
            )
            if (
                previous is not None
                and event.frame_index - previous.frame_index
                < self.event_cooldown_frames
            ):
                previous_score = self._event_score(previous)
                event_score = self._event_score(event)
                if event_score > previous_score:
                    filtered[filtered.index(previous)] = event
                continue
            filtered.append(event)
        return sorted(filtered, key=lambda event: event.frame_index)

    @staticmethod
    def _event_score(event):
        return event.direction_change_degrees + 20 * math.log(max(event.speed_ratio, 1.0))
