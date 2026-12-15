"""Ball tracking for 01_detection.ipynb and the full volleyball pipeline."""

from collections import deque, namedtuple
import json
import math
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from ultralytics import YOLO


DEFAULTS = {
    "ball_imgsz": 1280,
    "ball_conf": 0.15,
    "ball_max_gap_s": 0.16,
    "ball_fast_gap_s": 0.96,
    "ball_fast_speed": 18,     # pixels per frame at 1280 x 720 and 25 fps
}

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv"}
DETECTION_COLUMNS = ["frame", "time_seconds", "x", "y", "confidence", "source"]
BALL_COLUMNS = DETECTION_COLUMNS + ["Fast_Moving", "tracking_status"]

# Named fields make the position calculations easier to read.
Point = namedtuple("Point", ["frame", "x", "y", "confidence"])


def default_weights(root):
    path = Path(root) / "models" / "ball_yolov8n.pt"
    return path if path.is_file() else Path(root) / "yolov8n.pt"


def load_ball_model(path):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(f"Missing or incomplete volleyball weights at {path}")

    model = YOLO(str(path))
    names = {int(i): str(name).strip().lower() for i, name in model.names.items()}
    classes = [i for i, name in names.items() if "ball" in name]

    if "person" in names.values() or not classes:
        raise ValueError("Use the trained volleyball weights in the project root.")
    return model, classes


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video {path}. Check that the full video is downloaded.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid frame rate for {path}")
    return cap, fps


def find_video_cuts(video_path, max_seconds=None):
    """Find the first frame of each new camera shot."""
    cap, fps = open_video(video_path)
    previous = None
    colour_similarity = []
    brightness_changes = []
    number = 0

    try:
        while max_seconds is None or number / fps < max_seconds:
            ok, frame = cap.read()
            if not ok:
                break

            # Compare small copies so we can check the whole video quickly.
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if previous is not None:
                old_hist, old_grey = previous
                colour_similarity.append(cv2.compareHist(old_hist, hist, cv2.HISTCMP_CORREL))
                brightness_changes.append(cv2.absdiff(grey, old_grey).mean())

            previous = hist, grey
            number += 1
    finally:
        cap.release()

    if not brightness_changes:
        return []

    # Both colour and brightness should change suddenly at a cut.
    threshold = max(15, 4 * np.median(brightness_changes))
    found = []
    for frame, change in enumerate(brightness_changes, start=1):
        if change > threshold and colour_similarity[frame - 1] < 0.85:
            found.append(frame)

    # Edited rally videos can include a list of known start times.
    video = Path(video_path)
    table = video.with_name(video.stem + "_sources.csv")
    if table.is_file():
        for t in pd.read_csv(table).get("test_start_s", []):
            if np.isfinite(t) and 0 < round(t * fps) < number:
                found.append(round(t * fps))

    cuts = []
    for frame in sorted(set(found)):
        if not cuts or frame - cuts[-1] > 3:
            cuts.append(frame)
    return cuts


def _candidates(frame, model, class_ids, config, number, fps):
    """Get the centre and confidence of each possible ball in this frame."""
    custom = config.get("ball_function")
    if custom is not None:
        row = custom(frame, model, class_ids, config, number, fps)
        if len(row) != len(DETECTION_COLUMNS) or row[0] != number:
            raise ValueError("The custom detector must return six values for this frame.")
        if pd.isna(row[2]) or pd.isna(row[3]):
            return []
        if pd.isna(row[4]) or not 0 <= row[4] <= 1:
            raise ValueError("A measurement needs a confidence between 0 and 1.")
        return [Point(number, float(row[2]), float(row[3]), float(row[4]))]

    # Keep faint detections for a second look once both ends of a gap are known.
    result = model.predict(
        frame,
        classes=class_ids,
        conf=min(config["ball_conf"], 0.06),
        imgsz=config["ball_imgsz"],
        max_det=10,
        verbose=False,
    )[0]

    candidates = []
    if result.boxes is not None:
        for x1, y1, x2, y2, score, *_ in result.boxes.data.cpu().tolist():
            x = (x1 + x2) / 2
            y = (y1 + y2) / 2
            candidates.append(Point(number, x, y, score))
    return candidates


def _match_distance(flight, point, step):
    """A smaller distance means the detection fits the previous motion better."""
    last = flight[-1]
    frames = point.frame - last.frame
    distance = math.hypot(point.x - last.x, point.y - last.y)

    # One ball cannot match two boxes in the same frame.
    if frames <= 0 or distance > 100 * step * frames:
        return math.inf

    if len(flight) == 1:
        return distance

    # Use the last two measurements to predict where the ball is going.
    before = flight[-2]
    elapsed = last.frame - before.frame
    vx = (last.x - before.x) / elapsed
    vy = (last.y - before.y) / elapsed
    expected_x = last.x + vx * frames
    expected_y = last.y + vy * frames
    error = math.hypot(point.x - expected_x, point.y - expected_y)

    # Start a new group after a sharp turn. We check for a hit later.
    if error > 40 * step * math.sqrt(frames):
        return math.inf
    return error


def _good_flight(points, width, height, fps):
    """Remove isolated boxes and objects that drift slowly as the camera pans."""
    if len(points) < 3:
        return False

    xs = [p.x for p in points]
    ys = [p.y for p in points]
    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    travel = math.hypot(x_range, y_range)

    if travel < 0.01 * width:
        return False

    # A net marking can move sideways with the camera for many frames.
    # Keep fast, nearly horizontal balls that actually cross midcourt.
    seconds = (points[-1].frame - points[0].frame) / fps
    midcourt = 0.25 * width < np.median(xs) < 0.75 * width
    flat = y_range < 0.02 * height
    if midcourt and flat and travel / seconds < 0.24 * width:
        return False

    return True


def _find_flights(boxes, start, stop, width, height, fps, cfg):
    """Group detections within one camera shot using the last two positions."""
    step = (width / 1280) * (25 / fps)
    max_gap = int(cfg["ball_max_gap_s"] * fps)
    flights = []
    active = []

    for frame in range(start, stop):
        # Stop extending a group once the ball has been missing too long.
        active = [group for group in active if frame - group[-1].frame <= max_gap + 1]

        for point in boxes[frame]:
            if point.confidence < cfg["ball_conf"]:
                continue

            closest = None
            best_distance = math.inf
            for group in active:
                distance = _match_distance(group, point, step)
                if distance < best_distance:
                    best_distance = distance
                    closest = group

            # The net often triggers weak detections as the camera pans.
            # Require more evidence to start a track there. A blurred ball
            # can still continue a track near its predicted position.
            midcourt = 0.25 * width < point.x < 0.75 * width
            start_confidence = 0.50 if midcourt else 0.35
            if point.confidence < start_confidence and best_distance > 12 * width / 1280:
                continue

            if closest is None:
                closest = []
                flights.append(closest)
                active.append(closest)
            closest.append(point)

    return _select_flights(flights, width, height, fps)


def _select_flights(flights, width, height, fps):
    """Give the best supported flight first choice when two overlap."""
    flights.sort(key=lambda group: sum(p.confidence for p in group), reverse=True)
    occupied = set()
    selected = []

    for group in flights:
        # Only keep the part outside an already confirmed flight.
        free = [p for p in group if p.frame not in occupied]
        if not _good_flight(free, width, height, fps):
            continue

        # Never draw a line across another ball's path.
        if any(f in occupied for f in range(free[0].frame, free[-1].frame + 1)):
            continue

        selected.append(free)
        occupied.update(range(free[0].frame, free[-1].frame + 1))

    return sorted(selected, key=lambda group: group[0].frame)


def _speed(a, b, width, fps):
    """Compare speeds on the same scale as a 1280 px video at 25 fps."""
    distance = math.hypot(b.x - a.x, b.y - a.y)
    per_frame = distance / (b.frame - a.frame)
    return per_frame * (1280 / width) * (fps / 25)


def _can_join(before, after, width, height, fps, cfg):
    """Check whether two groups could be the same ball after a missed hit."""
    a = before[-1]
    b = after[0]
    missing = b.frame - a.frame - 1
    speed = _speed(a, b, width, fps)

    if speed > 100:
        return False
    if missing > cfg["ball_fast_gap_s"] * fps:
        return False
    if missing <= cfg["ball_max_gap_s"] * fps:
        return True

    # Avoid drawing a path across the screen when the ball went out of view.
    if min(a.y, b.y) < 0.025 * height:
        return False

    left = a.x < 0.30 * width
    right = a.x > 0.70 * width
    near_net = 0.25 * width <= a.x <= 0.75 * width
    above_players = a.y < 0.52 * height

    # The toss can disappear near its highest point, before the serve speeds up.
    if speed < cfg["ball_fast_speed"]:
        rising = a.y < before[-3].y
        falling = b.y < after[2].y
        same_side = abs(b.x - a.x) < 0.15 * width
        short_toss = missing <= 0.44 * fps
        toss = (left or right) and above_players and same_side
        return toss and short_toss and rising and falling

    # A serve moves in from either end. A spike usually moves down from the net.
    serve = (left and b.x > a.x) or (right and b.x < a.x)
    spike = near_net and b.y >= a.y - 0.04 * height

    # We may also lose a fast ball halfway across the court.
    previous = before[-3]
    already_fast = _speed(previous, a, width, fps) >= cfg["ball_fast_speed"]
    same_direction = (a.x - previous.x) * (b.x - a.x) > 0

    return above_players and (serve or spike or (already_fast and same_direction))


def _fill_gap(a, b, boxes, width, height, fps, fast):
    """Use both ends of a flight to estimate the positions in between."""
    duration = (b.frame - a.frame) / fps
    # The y coordinate increases downwards. Subtracting a small curve
    # gives a toss a higher middle point. Fast hits travel on a flatter arc.
    gravity = height * (0.32 if fast else 0.64)
    estimates = []
    matches = []

    for frame in range(a.frame + 1, b.frame):
        elapsed = (frame - a.frame) / fps
        fraction = elapsed / duration
        x = a.x + (b.x - a.x) * fraction
        y = a.y + (b.y - a.y) * fraction
        y = max(0, y - 0.5 * gravity * elapsed * (duration - elapsed))
        estimates.append(Point(frame, x, y, np.nan))

        # Only use a faint YOLO box if its centre is within about one ball
        # radius of the expected path. Otherwise leave confidence blank.
        match = None
        closest = 10 * width / 1280
        for candidate in boxes[frame]:
            distance = math.hypot(candidate.x - x, candidate.y - y)
            if distance < closest:
                closest = distance
                match = candidate
        matches.append(match)

    # A single weak box in the middle of a gap can be a net marking.
    # It needs another match beside it or a confirmed endpoint.
    for i, match in enumerate(matches):
        beside_start = i == 0 or matches[i - 1] is not None
        beside_end = i == len(matches) - 1 or matches[i + 1] is not None
        if match and (match.confidence >= 0.50 or beside_start or beside_end):
            yield match
        else:
            yield estimates[i]


def _tracking_status(measured, cuts):
    """Mark the first detection after each loss, starting fresh at each cut."""
    status = []
    state = "searching"

    for frame, found in enumerate(measured):
        if frame in cuts:
            state = "searching"

        if found:
            state = "reacquired" if state == "lost" else "tracked"
        elif state != "searching":
            state = "lost"

        status.append(state)

    return status


def _join_flights(boxes, cuts, width, height, fps, cfg):
    """Check for a serve or spike when the ball comes back into view."""
    flights = []
    boundaries = [0] + sorted(cuts) + [len(boxes)]

    for start, stop in zip(boundaries, boundaries[1:]):
        # Reset at every cut so two different rallies never get joined.
        groups = _find_flights(boxes, start, stop, width, height, fps, cfg)
        current = []

        for group in groups:
            if not current or not _can_join(current, group, width, height, fps, cfg):
                current = []
                flights.append(current)
            current.extend(group)

    return flights


def _timelines(boxes, cuts, width, height, fps, cfg):
    """Build one measured row per frame and a second table with estimates."""
    flights = _join_flights(boxes, cuts, width, height, fps, cfg)
    count = len(boxes)
    positions = np.full((count, 3), np.nan)
    track = np.zeros(count, dtype=int)
    fast_moving = np.zeros(count, dtype=bool)

    for track_id, flight in enumerate(flights, start=1):
        track[flight[0].frame:flight[-1].frame + 1] = track_id
        for point in flight:
            positions[point.frame] = point.x, point.y, point.confidence

        # Use the speed between measurements, including time the ball was lost.
        for a, b in zip(flight, flight[1:]):
            fast = _speed(a, b, width, fps) >= cfg["ball_fast_speed"]
            if fast:
                fast_moving[a.frame:b.frame + 1] = True
            if b.frame > a.frame + 1:
                for gap in _fill_gap(a, b, boxes, width, height, fps, fast):
                    positions[gap.frame] = gap.x, gap.y, gap.confidence

    # A guessed position belongs only in the cleaned CSV. Keep the original
    # loss and the next real detection visible in both tables.
    measured = np.isfinite(positions[:, 2])
    frames = np.arange(count)
    ball = pd.DataFrame({
        "frame": frames,
        "time_seconds": frames / fps,
        "x": positions[:, 0],
        "y": positions[:, 1],
        "confidence": positions[:, 2],
        "source": np.where(measured, "detected", "missing"),
        "Fast_Moving": fast_moving,
        "tracking_status": _tracking_status(measured, cuts),
    })

    clean = ball.loc[track > 0].copy()
    clean["track"] = track[track > 0]
    clean.loc[clean.confidence.isna(), "source"] = "interpolated"
    ball.loc[~measured, ["x", "y"]] = np.nan

    return ball, clean.reset_index(drop=True)


def track_ball(video_path, ball_path, config, cuts, expected_frames=None, progress=None):
    """Read the video once for detections, then work out the path in memory."""
    cfg = {**DEFAULTS, **config}
    if not 0 < cfg["ball_conf"] <= 1 or cfg["ball_imgsz"] <= 0:
        raise ValueError("Check ball_conf (0 to 1) and ball_imgsz.")
    if cfg["ball_fast_speed"] <= 0 or not 0 <= cfg["ball_max_gap_s"] <= cfg["ball_fast_gap_s"]:
        raise ValueError("Check the speed and gap settings. The fast gap must cover the normal gap.")

    model, class_ids = load_ball_model(ball_path)
    cap, fps = open_video(video_path)
    boxes = []

    try:
        total = expected_frames or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if not boxes:
                height, width = frame.shape[:2]
            candidates = _candidates(frame, model, class_ids, cfg, len(boxes), fps)
            boxes.append(candidates)

            if progress and total > 0:
                progress(min(len(boxes) / total, 1.0))
    finally:
        cap.release()

    if not boxes:
        raise ValueError("The input video has no readable frames.")
    if expected_frames is not None and len(boxes) != expected_frames:
        raise ValueError("Player and ball passes read different numbers of frames.")

    cuts = {frame for frame in cuts if 0 < frame < len(boxes)}
    ball, clean = _timelines(boxes, cuts, width, height, fps, cfg)
    return ball, clean, fps


def save_tracks(folder, ball, clean, cuts, fps):
    ball.to_csv(folder / "ball.csv", index=False)
    clean.to_csv(folder / "ball_clean.csv", index=False)
    data = {"cuts_frame": cuts, "cuts_s": [frame / fps for frame in cuts]}
    (folder / "cuts.json").write_text(json.dumps(data, indent=2))


def _draw_ball(image, point, trail):
    if point is None:
        trail.clear()
        return

    # Never draw a line from the last shot to the next one.
    if trail and trail[-1][0] != point.track:
        trail.clear()

    centre = round(point.x), round(point.y)
    trail.append((point.track, centre))
    radius = max(6, round(image.shape[1] / 100))

    # Green means measured and amber means estimated.
    color = (70, 225, 100) if point.source == "detected" else (0, 185, 255)
    for i in range(1, len(trail)):
        start = trail[i - 1][1]
        end = trail[i][1]
        cv2.line(image, start, end, (255, 210, 35), 2, cv2.LINE_AA)

    cv2.circle(image, centre, radius, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.circle(image, centre, radius, color, 2, cv2.LINE_AA)

    if point.Fast_Moving:
        # Keep the label in one corner so it never covers the ball at the net.
        corner = (max(5, image.shape[1] - 75), 30)
        cv2.putText(image, "FAST", corner, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 5)
        cv2.putText(image, "FAST", corner, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def _video_writer(output_path, image, fps):
    """Save a browser-friendly MP4 at the original resolution and frame rate."""
    height, width = image.shape[:2]
    even_size = width % 2 == 0 and height % 2 == 0

    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p" if even_size else "yuv444p",
        macro_block_size=1,
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)  # Start the encoder before sending the first frame.
    return writer


def render_video(video_path, output_path, clean, expected_frames, overlay=None, progress=None):
    """Draw the ball and any player or event labels supplied by the pipeline."""
    points = {row.frame: row for row in clean.itertuples()}
    cap, fps = open_video(video_path)
    trail = deque(maxlen=max(2, round(0.4 * fps)))
    writer = None
    count = 0

    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if writer is None:
                writer = _video_writer(output_path, image, fps)

            if overlay:
                overlay(image, count)
            _draw_ball(image, points.get(count), trail)

            writer.send(image)
            count += 1
            if progress:
                progress(min(count / expected_frames, 1.0))
    finally:
        cap.release()
        if writer is not None:
            writer.close()

    if count != expected_frames:
        raise ValueError("The source video changed between tracking and rendering.")

    exported, _ = open_video(output_path)
    try:
        written = int(exported.get(cv2.CAP_PROP_FRAME_COUNT))
        if not exported.grab() or (written > 0 and written != count):
            raise ValueError(f"Incomplete video export. Expected {count} frames, found {written}.")
    finally:
        exported.release()
