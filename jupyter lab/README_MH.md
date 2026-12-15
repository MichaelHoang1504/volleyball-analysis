# Pipeline notebook (Hai Minh Hoang)

`pipeline.ipynb` runs the whole system on one video: tracking and teams, ball detection, action events, statistics and charts, then the annotated video. The Gradio app (`06_app.ipynb`) loads the same functions, so a change here reaches the app too.

## Run it

For the ball alone, use [01_detection.ipynb](../01_detection.ipynb) with [requirements-ball.txt](../requirements-ball.txt) and choose **Run All**. See the [standalone instructions](../README.md#run-ball-tracking-on-its-own). Both notebooks use the same tracker.

1. Install the packages: `pip install -r requirements.txt` (this folder).
2. Run `00_setup.ipynb` once. It creates `input_video/`, `models/`, `player_models/` and `outputs/` in the repository root, copies the ball weights to `models/ball_yolov8n.pt`, and checks the action models.
3. For action recognition, copy Ben's action models from the shared Drive (`volleyball/action/checkpoints/temporal/`) to `action/checkpoints/temporal/` in the repository root. To run just player and ball tracking, set `CONFIG["enable_actions"] = False` before calling `run_pipeline()`.
4. Put exactly one video in `input_video/`.
5. Open `pipeline.ipynb`, run every cell, then uncomment the two lines of the last code cell and run it.

Each run is saved to `outputs/<video>_<date>_<time>/`: `players.csv`, `ball.csv`, `ball_clean.csv`, `events.csv`, `cuts.json`, `stats.json`, `stats_table.csv`, `charts/`, `annotated.mp4` and `run_config.json` (every setting used, plus the team colours found).

## Settings (`CONFIG` in the first code cell)

| Key | Value | Why |
| --- | --- | --- |
| `ball_imgsz`, `ball_conf` | 1280, 0.15 | Image size and confidence threshold for matching. Fainter boxes can confirm a known path. |
| `ball_max_gap_s` | 0.16 | Maximum ordinary gap in seconds |
| `ball_fast_gap_s` | 0.96 | Upper limit in seconds for linking a fast flight to a reliable return in the same shot |
| `ball_fast_speed` | 18 | Speed threshold in pixels per frame, scaled from a 1280 px wide video at 25 fps |
| `imgsz`, `player_conf` | 640, 0.25 | Person detection and tracking, as Sean tested |
| `tracking_method` | `byte_buffer60` | Chosen from Sean's six-tracker comparison |
| `team_method` | `general` | `general_teams.py`: jersey colours learned from the playing area, tied to court sides. `colour_groups` = the earlier two-group method |
| `enable_actions` | `True` | `False` runs tracking only, with no events |
| `ball_function` | `None` | Use all YOLO ball candidates by default. An optional custom detector can return one row per frame. |

## Modules it imports (all in this folder)

- `ball_tracking.py` links detections and saves `Fast_Moving` and `tracking_status` in both CSVs. Green circles show measurements and amber circles show estimates. **FAST** marks fast movement.
- `action_events.py` (Ben, generated from `03c_events.ipynb`): touch proposals and the CNN. The CNN runs in a separate process, because TensorFlow and PyTorch crash in one process.
- `match_stats.py` (Bisola, generated from `04_stats.ipynb`): rallies, statistics, charts.
- `general_teams.py` (team assignment).

Edit the event and statistics notebooks to update their generated modules. Edit `ball_tracking.py` directly to change the tracker.

## Pending

- IDF1: needs more hand-labelled tracking frames (Sean's tracking notebook).

The list of changes made on 13 December is in `Hai_Changes.md`.
