# Volleyball video analytics

COMP-3704 Neural Networks, Red River College Polytechnic (fall 2026).
Team: Hai Minh Hoang (pipeline), Luka Stepic (detection), Sean Rivers (tracking and teams), Ben Thompson (action CNN), Bisola Adebija (statistics and evaluation), Anthony Carter (web app).

The system takes a broadcast volleyball video and produces player tracks with team labels, the ball track, a list of touches (serve, set, spike, dig, block) with team and player, match statistics with charts, and an annotated video.

## Pipeline

| Stage | What it does | Code | Output |
|---|---|---|---|
| 1. Ball tracking | Fine-tuned YOLO detections linked into flights | `01_detection.ipynb`, `jupyter lab/ball_tracking.py` | `ball.csv`, `ball_clean.csv`, `annotated.mp4` |
| 2. Tracking and teams | ByteTrack/BoT-SORT player tracks, ID stitching, team by jersey colour | `02_tracking_teams.ipynb`, `jupyter lab/general_teams.py` | `players.csv` |
| 3. Actions | EfficientNetB0 features + GRU over 16 frames classifies each touch | `03a`, `03_actions`, `03b`, `03c_events.ipynb` → `jupyter lab/action_events.py` | `events.csv` |
| 4. Statistics | Rallies, per-team and per-player counts, charts | `04_stats.ipynb` → `jupyter lab/match_stats.py` | `stats.json`, charts |
| 5. Evaluation | Touches and counts against the reference labels | `05_evaluation.ipynb` | `results/evaluation/` |
| App | Gradio front end over the pipeline | `jupyter lab/06_app.ipynb` | browser UI |

`jupyter lab/pipeline.ipynb` runs stages 1–4 end to end and renders the annotated video. Its `CONFIG` holds the settings behind the reported results: ball detection at `ball_imgsz` 1280 px with `ball_conf` 0.15, person tracking at `imgsz` 640 with `tracking_method` "byte_buffer60", and `team_method` "general" (`jupyter lab/general_teams.py`). To run it, put one video in `input_video/`, then uncomment the two lines of its last code cell. Each run is saved to `outputs/<video>_<date>_<time>/`; `05_evaluation.ipynb` uses the newest such folder when `outputs/<video>/` doesn't exist.

## Run ball tracking on its own

Use Python 3.11. From the project root in PowerShell, install the packages once and open the notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r "jupyter lab/requirements.txt"
.\.venv\Scripts\python.exe -m jupyterlab 01_detection.ipynb
```

If you already have the environment, use just the last command. In VS Code, open `01_detection.ipynb` and select `.venv\Scripts\python.exe` as the kernel.

1. Put one raw MP4, MOV, AVI or MKV in `input_video/`, or set `VIDEO_FILE` in the notebook to a project-relative or absolute path.
2. Keep the trained `yolov8n.pt` in the project root. The tracker prefers `models/ball_yolov8n.pt` if present. The file under `player_models/` detects people.
3. Choose **Restart Kernel**, then **Run All** to pick up changes to the tracker. The notebook shows frame counts, the first 15 gaps with fast plays first, a height plot and a video preview. You can skip `00_setup`, the player tracker and the action checkpoints for this run.

Each run creates `outputs/<video>_ball_<timestamp>/`.

| File | Contents |
| --- | --- |
| `annotated.mp4` | Silent video with a trail. Green circles show detections, amber circles show estimates and **FAST** marks fast movement. |
| `ball.csv` | One row per original frame starting at zero. Positions are in pixels from the top left. Misses have blank coordinates and confidence. |
| `ball_clean.csv` | Positions grouped by flight. Estimates are marked `interpolated` with blank confidence. Frames with no reliable position are omitted. |
| `cuts.json`, `run_config.json` | Shot boundaries, input path, frame rate and tracker settings. |

Both CSVs include `Fast_Moving` and `tracking_status`. The tracker starts each shot `searching`, marks measurements `tracked`, and switches to `lost` on a miss. It marks the first measurement after a gap `reacquired`. A position can be estimated while the detector is still `lost`.

The tracker checks movement across several frames to reject flickering net markings. A clear detection starts a flight. Weaker boxes can continue it or confirm a position near the estimated path. Ordinary gaps can last up to 0.16 seconds. A rising toss that reappears falling on the same side can bridge up to 0.44 seconds. A fast serve or spike can bridge up to 0.96 seconds when the next reliable position fits the flight. Estimates stop at camera cuts.

`ball_fast_speed` defaults to 18 pixels per frame at 1280 px wide and 25 fps. The tracker scales this threshold for other videos. `Fast_Moving` describes speed in the image. It does not classify actions. Check the amber sections in the preview, especially if a pass or block occurred while the ball was hidden.

To add players, run `02_tracking_teams.ipynb` on the same raw video. It finds the newest matching `ball.csv`. Alternatively, the full pipeline runs the tracker itself. With the pipeline functions loaded, use `run_pipeline(config={"enable_actions": False})` to track players and the ball without the action models.

## Repository layout

| Path | What it is |
| --- | --- |
| `01_detection.ipynb` (root) | Standalone ball tracking and video preview |
| `03a`, `03_actions`, `03b`, `03c`, `04`, `05` notebooks (root) | Action dataset, CNN models, events, statistics, evaluation (Colab) |
| `02_tracking_teams.ipynb` (root) | Tracking and teams, group integration version: the tracker comparison and IDF1 code |
| `jupyter lab/tracking/02_tracking_teams.ipynb` | Sean's working copy, with interactive widgets to pick a video, model and tracker, plus the label templates |
| `jupyter lab/` | `pipeline.ipynb`, `00_setup.ipynb`, the app, and the modules the pipeline imports |
| `labels/` | Hand-counted ground truth and tracking labels |
| `results/` | Action CNN and tracking results |
| `tracking_runs/` | Sean's six-tracker comparison on test video 1 |
| `legacy/` | The first script version (`main.py` and its helpers), kept for reference |
| `*.pt` (root) | YOLO weights from the detection experiments; `yolov8n.pt` is the ball model the pipeline uses |

## Full pipeline setup

```
pip install -r "jupyter lab/requirements.txt"
```
Then run `jupyter lab/00_setup.ipynb`. It creates `input_video/`, `models/`, `player_models/` and `outputs/`, and checks the model files:

| Model | Where it goes | Where to get it |
|---|---|---|
| Person detector (COCO YOLOv8n) | `player_models/yolov8n.pt` | in the repo |
| Ball detector (fine-tuned YOLOv8n) | `models/ball_yolov8n.pt` | copied from the root `yolov8n.pt` by `00_setup` |
| Action models | `action/checkpoints/temporal/` (`action_model_info.json` + two `.keras` files) | shared Google Drive, `volleyball/action/checkpoints/temporal/` |

Training notebooks (`03a`, `03_actions`, `03b`) and the evaluation notebooks (`03c`, `04`, `05`) are written for Google Colab with the team Drive mounted at `/content/drive/MyDrive/volleyball`. Set `BASE_DIR` to run them elsewhere.

## Data

- **Training:** the Volleyball Dataset (Ibrahim et al., 55 videos), clips cut around labelled player actions: 4,452 train, 2,610 validation, 2,735 test.
- **Unseen test video:** two cuts of Bulgaria vs Japan, VNL 2025 (side-on broadcast camera, replays removed): `vnl2025_bul_jpn_rallies.mp4` (97.6 s, 46 touches) and `vnl2025_bul_jpn_rallies_part2.mp4` (84.2 s, 42 touches). On Drive in `volleyball/videos/`.
- **Reference labels:** `labels/ground_truth_rallies*.csv` (time, action, team), 88 touches merged from two independent counts by team members and cross-checked against the ball track and the rules of volleyball; `labels/ground_truth_checks.csv` gives each touch's source, how its time was set, and the ball-track check.

## Results

| | Result |
|---|---|
| Action CNN, Volleyball Dataset test set | macro-F1 **0.805** (GRU, 16 frames; 0.793 ± 0.005 over 3 seeds) vs 0.740 single-frame baseline |
| Hyperparameter grid (12 GRU settings) | validation macro-F1 0.773–0.785; no setting reliably better than the original |
| Unseen VNL video, touch found (±1 s) | F1 **0.643** (rule-based baseline 0.391) |
| Unseen VNL video, action label | macro-F1 **0.340** over the four classifier actions; **0.272** over all five (baseline 0.153) |
| Team of each matched touch | **93.3%** correct |
| Total count error | **8.2%** (baseline 68.6%) |
| Rallies detected | 7 in video 1 (8 real rallies), 9 in part 2 (13 shots) |

Details: `results/action/` (CNN), `results/tracking/metrics.csv` (trackers), Drive `volleyball/results/evaluation/` (unseen video).

### Ball detector (Luka), trained on Volleyvision (~17,000 train / ~5,000 validation images, 100 epochs, SGD, lr 0.01, batch 16)

| Model | Precision | Recall |
|---|---|---|
| YOLOv8n | 92.5 | 81.4 |
| YOLOv9t | 92.2 | 80.8 |
| YOLOv10n | 93.3 | 78.9 |
| YOLOv11n | 92.8 | 80.4 |
| YOLOv12n | 92.4 | 79.2 |
| YOLOv8s | 94.3 | 85.7 |
| YOLOv9s | 93.7 | 84.3 |
| YOLOv10s | 93.1 | 84.1 |
| YOLOv11s | 93.0 | 85.2 |
| YOLOv12s | 94.0 | 82.9 |
| YOLOv26s | 95.4 | 87.7 |
| YOLOv8m | 93.7 | 87.4 |
| YOLOv11m | 94.5 | 87.2 |

## Known limitations

- Only about half of the real touches are found on broadcast video; the CNN labels about 60% of the found ones correctly.
- Player IDs fragment (hundreds of IDs for 12 players); IDF1 is not measured yet.
- Team A is the team on the left in the first shot; it is not tied to a country.
