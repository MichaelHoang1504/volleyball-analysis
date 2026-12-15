# Pipeline notebook (Hai Minh Hoang)

`pipeline.ipynb` runs the whole system on one video: tracking and teams, ball detection, action events, statistics and charts, then the annotated video. The Gradio app (`06_app.ipynb`) loads the same functions, so a change here reaches the app too.

## Run it

1. Install the packages: `pip install -r requirements.txt` (this folder).
2. Run `00_setup.ipynb` once. It creates `input_video/`, `models/`, `player_models/` and `outputs/` in the repository root, copies the ball weights to `models/ball_yolov8n.pt`, and checks the action models.
3. Copy Ben's action models from the shared Drive (`volleyball/action/checkpoints/temporal/`: `action_model_info.json` and the two `.keras` files it names) to `action/checkpoints/temporal/` in the repository root.
4. Put exactly one video in `input_video/`.
5. Open `pipeline.ipynb`, run every cell, then uncomment the two lines of the last code cell and run it.

Each run is saved to `outputs/<video>_<date>_<time>/`: `players.csv`, `ball.csv`, `ball_clean.csv`, `events.csv`, `cuts.json`, `stats.json`, `stats_table.csv`, `charts/`, `annotated.mp4` and `run_config.json` (every setting used, plus the team colours found).

## Settings (`CONFIG` in the first code cell)

| Key | Value | Why |
| --- | --- | --- |
| `ball_imgsz`, `ball_conf` | 1280, 0.15 | The broadcast ball is small and blurred; these find it in 70–79% of frames on the test videos (the reported results use them) |
| `imgsz`, `player_conf` | 640, 0.25 | Person detection and tracking, as Sean tested |
| `tracking_method` | `byte_buffer60` | Chosen from Sean's six-tracker comparison |
| `team_method` | `general` | `general_teams.py`: jersey colours learned from the playing area, tied to court sides. `colour_groups` = the earlier two-group method |
| `enable_actions` | `True` | `False` runs tracking only, with no events |
| `ball_function` | `None` | Slot for Luka's ball detector once his notebook is shared: a function `(frame, model, class_ids, config, frame_number, fps)` returning `[frame, time_seconds, x, y, confidence, source]` |

## Modules it imports (all in this folder)

- `action_events.py` (Ben, generated from `03c_events.ipynb`): touch proposals and the CNN. The CNN runs in a separate process, because TensorFlow and PyTorch crash in one process.
- `match_stats.py` (Bisola, generated from `04_stats.ipynb`): rallies, statistics, charts.
- `general_teams.py` (team assignment).

Change those notebooks, not the generated `.py` files, then export them again.

## Pending

- Luka's ball detector (`ball_function`).
- IDF1: needs more hand-labelled tracking frames (Sean's tracking notebook).

The list of changes made on 13 December is in `Hai_Changes.md`.
