> **Historical note.** This file records the pipeline changes made on 13 December 2026. Some steps below have since changed: the pipeline now uses `general_teams.py` for teams and 1280 px / 0.15 for the ball, and `match_stats.py` now defines `TEAM_COL` and `ACT_COL` itself. For the current setup see `README_MH.md`.

# Hai: exact changes

Reviewed GitHub commit: 75e7573

Cell numbers below count every notebook cell, including Markdown, starting at 1; line numbers refer to the code inside that cell, not the execution counter.

| Original file/cell | Original line to find | Change |
|---|---|---|
| pipeline.ipynb, cell 3, line 10 | `CONFIG = {` | Use the new imports and CONFIG with root paths and real Ben/Bisola functions. |
| pipeline.ipynb, cell 3, line 17 | `"events_function": None` | Use the new imports and CONFIG with root paths and real Ben/Bisola functions. |
| pipeline.ipynb, cell 3, line 18 | `"stats_function": None` | Use the new imports and CONFIG with root paths and real Ben/Bisola functions. |
| pipeline.ipynb, cell 5, line 1 | `def load_models` | Use preflight checks and optional no-court Sean helpers. |
| pipeline.ipynb, cell 5, line 6 | `def check_corners` | Use preflight checks and optional no-court Sean helpers. |
| pipeline.ipynb, cell 7, line 1 | `def assign_team` | Replace the basic player functions with Sean’s tracking, jersey teams and stitching. |
| pipeline.ipynb, cell 7, line 8 | `def detect_players` | Replace the basic player functions with Sean’s tracking, jersey teams and stitching. |
| pipeline.ipynb, cell 9, line 1 | `def detect_ball` | Select only trained ball classes and keep one row per frame. |
| pipeline.ipynb, cell 11, line 1 | `def detect_events` | Use Ben’s module, pass its cleaned track/cuts to Bisola, and render after final IDs exist. |
| pipeline.ipynb, cell 11, line 7 | `def compute_stats` | Use Ben’s module, pass its cleaned track/cuts to Bisola, and render after final IDs exist. |
| pipeline.ipynb, cell 11, line 12 | `def draw_frame` | Use Ben’s module, pass its cleaned track/cuts to Bisola, and render after final IDs exist. |
| pipeline.ipynb, cell 13, line 1 | `def run_pipeline` | Replace the whole run_pipeline function with the updated stage order. |
| pipeline.ipynb, cell 13, line 17 | `areas = check_corners` | Replace the whole run_pipeline function with the updated stage order. |
| pipeline.ipynb, cell 13, line 39 | `rows = detect_players` | Replace the whole run_pipeline function with the updated stage order. |
| pipeline.ipynb, cell 13, line 55 | `events_df = detect_events` | Replace the whole run_pipeline function with the updated stage order. |
| pipeline.ipynb, cell 13, line 57 | `stats = compute_stats` | Replace the whole run_pipeline function with the updated stage order. |
| pipeline.ipynb, cell 17, line 1 | `# court_corners =` | Use outputs = run_pipeline() with no video path edits or court clicks. |
| pipeline.ipynb, cell 17, line 2 | `outputs = run_pipeline` | Use outputs = run_pipeline() with no video path edits or court clicks. |

## Updated notebook locations

| Updated cell | Purpose |
|---|---|
| 3 | `from pathlib import Path` |
| 5 | `def resolve_path(value, config):` |
| 7 | `def validate_courts(corners, width, height):` |
| 8 | `def court_team(box, courts, margin=15):` |
| 9 | `def jersey_histogram(frame, box):` |
| 10 | `def make_tracker_configs(folder='tracker_configs'):` |
| 11 | `def track_players(video_path, model_path, tracker_path, court_corners,` |
| 12 | `def assign_teams(players_df, frames=None, calibration_seconds=5.0, min_samples=4):` |
| 13 | `def stitch_tracks(players_df, max_gap_seconds=1.0, max_distance_px=70, max_colour_distance=.25):` |
| 14 | `def find_video_cuts(video_path, max_seconds=None):` |
| 16 | `def detect_ball(frame, model, class_ids, config, frame_number, fps):` |
| 18 | `def render_final_video(video_path, players, ball, events, output_path, fps, progress=None):` |
| 20 | `def run_pipeline(video_path=None, court_corners=None, config=None, progress=None):` |
| 22 | `# RUN THIS CELL to process the video; leave commented when importing this notebook with %run.` |

## Apply the files

1. Keep a backup of your existing pipeline and setup notebooks.
2. Put pipeline_updated.ipynb and 00_setup_updated.ipynb inside jupyter lab.
3. Keep the current action_events.py and match_stats.py beside them.
4. Put one raw video in the repository root input_video folder.
5. Run the setup notebook and obtain Ben’s trained temporal model folder if it is missing.
6. Run the pipeline function cells, then uncomment the two run lines in the example cell.
7. After testing, rename the updated files to pipeline.ipynb and 00_setup.ipynb if the UI uses those names.

## Main changes

- run_pipeline(video_path=None, court_corners=None, config=None, progress=None) keeps the original positional API and adds automatic video selection.
- The pipeline uses one chosen tracker; Sean’s six-way experiment stays in Sean’s notebook.
- Processing order is tracking → jersey teams → stitching → ball detection → action events → statistics/charts → annotated video.
- Final video labels use final IDs; events are regenerated after stitching.
- Ball cleaning and camera cuts from EVENTS_CONTEXT are saved before statistics.
- TensorFlow action inference stays in Ben’s separate worker process.
- Empty actions occur only when enable_actions=False; the run is labelled tracking-only.
- The current no-court mode cannot use Ben’s near-net rule for rule-based spikes; CNN spikes still use Ben’s model.
- Automatic colour grouping can label nonplayers and miss liberos; inspect output and verify A/B against manual labels.
- The root ball weights must never be copied into the person model path.

## Things still needed

- Your real video, trained ball weights and Ben’s trained action models.
- Working TensorFlow in the Python environment used by Ben’s subprocess.
- Sean’s manually evaluated IDF1 and Bisola’s manual action labels remain separate evaluation inputs.
- End-to-end real-model inference is not claimed without these assets.

## Requirements

Use the repaired volleyball environment with NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.2, opencv-python below 4.12, ultralytics, pandas, matplotlib, pyyaml and lap; Ben’s worker additionally needs his model-compatible TensorFlow/Keras versions.

## Setup notebook changes

| Original setup cell | Change |
|---|---|
| 2 | Resolve ROOT and create input_video, outputs, models and player_models there. |
| 4 | Use real shared assets; no guessed Drive links are inserted. |
| 5, lines 3–5 | Replace YOLO("yolov8n.pt") and copying that root file with YOLO(str(ROOT / "player_models" / "yolov8n.pt")), then check that class 0 is person. |

## Additional integration fix

The repository export match_stats.py omits TEAM_COL and ACT_COL used by its chart functions; the pipeline adapter supplies the exact dictionaries from notebook 04 when those attributes are absent.

## Verification

A generated 40-frame test video was processed using mocked model inference and real video reading/writing plus the actual Bisola statistics and chart functions. Checks passed for final IDs before events, preserved raw IDs, clean-ball context, chart files, video frame count, progress completion and an explicitly labelled tracking-only run. Real YOLO and TensorFlow inference still require the team's assets.

## Luka notebook

The current main snapshot contains no 01 detection notebook, so its final filename and callable interface must be confirmed before replacing the basic ball stage with Luka's implementation.

## Luka is finished locally but has not shared the notebook

The pipeline now lists the planned filename 01_detection.ipynb in STAGE_NOTEBOOKS and CONFIG["detection_notebook"]. Rename that entry if Luka chooses another filename. This registration does not execute or integrate unseen code.

CONFIG["ball_function"] is currently None, so the existing basic ball detector is explicitly recorded as the fallback in run_config.json. After receiving Luka’s file, copy only his approved final functions into the pipeline and add an adapter accepting (frame, model, class_ids, config, frame_number, fps), returning one row [frame, time_seconds, x, y, confidence, source]. Set CONFIG["ball_function"] to that adapter. His smoothing function must be integrated separately once its actual input and output are known. Do not run his entire training/experiment notebook from inside the pipeline.
