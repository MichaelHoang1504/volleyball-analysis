# Running the volleyball GUI

Open `06_app.ipynb` in the `jupyter lab` folder next to `pipeline.ipynb`.

## Setup

Use Python 3.11. If you haven't installed the dependencies yet, run this in a notebook cell and restart the kernel:

```python
%pip install gradio==6.5.1 opencv-python pandas numpy imageio-ffmpeg nbformat "ultralytics>=8.3" lap
```

Check the model paths in section 2 of the notebook. The ball and person detectors use separate weights. In the older repo layout, the ball model is `yolov8n.pt` in the repo root and the person model is `player_models/yolov8n.pt`.

## Using the app

1. Run all cells and open the local Gradio link. Leave `SHARE_PUBLICLY = False` for local use.
2. Upload a short volleyball video (MP4 or MOV). Use original footage from a fixed camera for live analysis.
3. Click the four floor corners of Team A's half in order around the boundary, then the four corners of Team B's half. The two corners under the net should be the same for both halves. Use Undo or Reset if needed.
4. Click Analyze uploaded video. Once it finishes, check the results tabs or download the output files.

To try the app without loading the models, set `ENABLE_LIVE = False`, restart the kernel and run all cells. Load saved example opens results from a previous run, not the uploaded video.

## Testing so far

Tested locally on Windows with Python 3.11.18 and Gradio 6.5.1 on Dec 11. Video upload, court selection, playback and CSV downloads worked. A five-second CPU test on previously annotated footage (125 frames) also produced all six pipeline output files.

Action recognition and statistics were not connected in the pipeline used for that test (main commit `8738378`). The test checked that the app worked, not how accurate the predictions were.

Keep generated runs (`outputs/ui_runs/`), local paths, test videos and new model weights out of Git.
