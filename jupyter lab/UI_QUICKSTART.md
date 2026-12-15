# Running the volleyball GUI

Open `06_app.ipynb` in `jupyter lab` using the volleyball environment (Python 3.11). Use `pipeline.ipynb`, `action_events.py` and `match_stats.py` from the repository.

## Setup

Use Hai's environment setup in `00_setup.ipynb` / `Hai_Changes.md` if the dependencies are missing. The GUI also uses Gradio 6.5.1, `nbformat` and `imageio-ffmpeg`. Install only missing packages in the project kernel and restart it.

Model paths (relative to the repo root):

- Ball: `models/ball_yolov8n.pt` or the trained `yolov8n.pt` in the root.
- Person: `player_models/yolov8n.pt` (COCO weights).
- Actions: `action/checkpoints/temporal/`, containing Ben's `action_model_info.json` and the two `.keras` files named in it.

Full analysis requires TensorFlow and Keras in the project environment. The tested versions are TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6 and scikit-learn 1.5.2. The action stage loads TensorFlow in a separate process.

## Using the app

1. Run all cells in `06_app.ipynb` and open the local Gradio link.
2. Upload a short original volleyball clip (MP4 or MOV). Check the first frame. Teams are assigned automatically by jersey colour; court clicks are not needed.
3. Select Full analysis or Tracking only, then click Analyze. Tracking only skips action recognition; its action counts are unavailable.
4. Review the annotated video, tracking, events, statistics and charts. Download the results from the Downloads tab.

Load saved example displays the older repository tracking output without running models. It needs `outputs/volleyball_tracking_2.mp4` and `outputs/player_tracks_2.csv`.

Leave `SHARE_PUBLICLY = False` for local use. If the app fails to load, check the printed error in section 2. Do not run the pipeline's example cell separately when launching the GUI.

## Notes

Tracking-only and full analysis were successfully tested on Windows using a 10-second original volleyball video and real model inference.

Team labels, track IDs and action counts are estimates. Keep generated runs, local paths, videos and model weights out of Git.
