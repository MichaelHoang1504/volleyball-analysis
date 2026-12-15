"""Action events for the volleyball pipeline (Ben). Generated from 03c_events.ipynb: do not edit by hand, change the notebook.

In pipeline.ipynb:
    from action_events import events_function, EVENTS_CONTEXT
    CONFIG["events_function"] = events_function
    CONFIG["action_model_dir"] = "<path to action/checkpoints/temporal>"
The CNN runs in a separate process (see classify_in_worker): TensorFlow and the pipeline's PyTorch models crash in one process.
"""
from pathlib import Path
MODEL_DIR = Path("action/checkpoints/temporal")      # default; set CONFIG["action_model_dir"] instead

import os, sys, json, time

from pathlib import Path

import numpy as np, pandas as pd, cv2

import matplotlib.pyplot as plt

EV_CFG = dict(
    static_cell_px=12, static_min_frames=6,      # a spot hit this often without moving isn't the ball
    link_px_per_frame=70, link_max_gap=4,        # join detections into one flight if close in space and time
    min_track_len=5, min_track_travel_px=40,     # a flight lasts 5+ detections and actually moves
    min_conf_track=0.30,                          # ... with a decent median confidence
    fill_gap=6,                                   # interpolate gaps up to this many frames inside a flight
    turn_deg=40, min_speed_px=4,                  # touch = a direction change above this angle while the ball moves
    junction_max_gap_s=0.6,                       # one flight ends, another starts within this = touch in between
    apex_speedup=1.6,                             # rising -> falling with less speed-up than this = top of the arc, not a touch
    top_margin_px=40,                             # ...unless the ball just left/entered at the top of the frame
    merge_s=0.4,                                  # proposals closer than this are one touch
    cut_hist=0.90, cut_diff_x=4.0,                # camera cut: colour correlation below 0.9, or 4x the usual frame change
    player_reach=1.6,                             # ball within this many box-heights of the player's upper body
    min_conf=0.5,                                 # CNN confidence needed to keep an event
    rally_gap_s=2.0,                              # no ball for longer than this = dead ball (serve rule)
    shots_start_with_serve=False,                 # True for videos cut at rally boundaries (each shot starts before the serve)
    serve_speed_px=18,                            # a serve sends the ball off fast (pixels per frame, mean over spike_window_s)
    spike_speed_px=18, spike_window_s=0.6, net_band_px=80,   # spike rule
)

def clean_ball(ball, cfg=EV_CFG):
    det = ball[ball.x.notna()].copy()
    cell = (det.x // cfg["static_cell_px"]).astype(int).astype(str) + "_" + (det.y // cfg["static_cell_px"]).astype(int).astype(str)
    det = det[cell.map(cell.value_counts()) < cfg["static_min_frames"]].sort_values("frame")
    track_id, last, next_id = [], {}, 0
    for r in det.itertuples():
        best, best_d = None, None
        for tid, (f, x, y) in last.items():
            gap = r.frame - f
            if 1 <= gap <= cfg["link_max_gap"]:
                d = np.hypot(r.x - x, r.y - y)
                if d <= cfg["link_px_per_frame"] * gap and (best_d is None or d < best_d): best, best_d = tid, d
        if best is None: best = next_id; next_id += 1
        last[best] = (r.frame, r.x, r.y); track_id.append(best)
        last = {t: v for t, v in last.items() if r.frame - v[0] <= cfg["link_max_gap"]}
    det["track"] = track_id
    ok = det.groupby("track").filter(lambda t: len(t) >= cfg["min_track_len"]
        and np.hypot(t.x.max() - t.x.min(), t.y.max() - t.y.min()) >= cfg["min_track_travel_px"]
        and t.confidence.median() >= cfg["min_conf_track"])
    parts = []
    for tid, t in ok.groupby("track"):
        t2 = pd.DataFrame({"frame": np.arange(t.frame.min(), t.frame.max() + 1)}).merge(
            t[["frame", "x", "y", "confidence"]], on="frame", how="left")
        gaps = t2.x.isna(); run = (gaps != gaps.shift()).cumsum()
        fillable = gaps & (gaps.groupby(run).transform("sum") <= cfg["fill_gap"])
        t2[["x", "y"]] = t2[["x", "y"]].interpolate(limit_area="inside")
        t2.loc[gaps & ~fillable, ["x", "y"]] = np.nan
        t2["source"] = np.where(gaps, "interpolated", "detected"); t2["track"] = tid
        parts.append(t2)
    fps = float(ball.frame.max() / ball.time_seconds.max())
    clean = (pd.concat(parts).dropna(subset=["x"]).sort_values("frame") if parts
             else pd.DataFrame(columns=["frame", "x", "y", "confidence", "source", "track"]))
    clean["time_seconds"] = clean.frame / fps
    return clean.reset_index(drop=True), fps

def find_cuts(video, cfg=EV_CFG, skip_top_px=40):
    cap = cv2.VideoCapture(str(video)); prev_h = prev_g = None; corr, diff = [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        small = cv2.resize(f[skip_top_px:], (160, 90))
        h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256]); cv2.normalize(h, h)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_h is not None:
            corr.append(cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL)); diff.append(np.abs(g - prev_g).mean())
        prev_h, prev_g = h, g
    corr, diff = np.array(corr), np.array(diff)
    is_cut = (corr < cfg["cut_hist"]) | (diff > cfg["cut_diff_x"] * np.median(diff))
    found = (np.where(is_cut)[0] + 1).tolist()            # first frame of each new shot
    # videos we cut from a broadcast come with a table of where each rally starts (<video>_sources.csv): use those joins too,
    # since two rallies filmed from the same camera position can look continuous
    table = Path(video).with_name(Path(video).stem + "_sources.csv")
    if table.exists():
        fps_v = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 25.0
        known = [int(round(s * fps_v)) for s in pd.read_csv(table).test_start_s.tolist()[1:]]
        found = sorted(set(found) | {k for k in known if all(abs(k - f) > 2 for f in found)})
    merged = []                                            # a cut spread over 2-3 frames counts once
    for f in found:
        if not merged or f - merged[-1] > 3: merged.append(f)
    return merged

def ball_velocity(clean, frame, side, n=4):
    s = clean[clean.frame < frame].tail(n) if side == "before" else clean[clean.frame > frame].head(n)
    if len(s) < 2: return None
    return np.array([s.x.iloc[-1] - s.x.iloc[0], s.y.iloc[-1] - s.y.iloc[0]]) / max(s.frame.iloc[-1] - s.frame.iloc[0], 1)

def is_apex(clean, frame, cfg=EV_CFG):
    a, b = ball_velocity(clean, frame - 1, "before"), ball_velocity(clean, frame + 1, "after")
    if a is None or b is None: return False
    return a[1] < 0 and b[1] > 0 and np.sign(a[0]) == np.sign(b[0]) and np.hypot(*b) < cfg["apex_speedup"] * np.hypot(*a)

def propose_touches(clean, fps, cfg=EV_CFG, cuts=()):
    cands = []
    for tid, t in clean.groupby("track"):
        t = t.sort_values("frame")
        if len(t) < 5: continue
        x = t.x.rolling(3, center=True, min_periods=1).mean().to_numpy(); y = t.y.rolling(3, center=True, min_periods=1).mean().to_numpy()
        vx, vy = np.gradient(x), np.gradient(y); speed = np.hypot(vx, vy); ang = np.degrees(np.arctan2(vy, vx))
        for i in range(2, len(t) - 2):
            turn = abs((ang[i + 2] - ang[i - 2] + 180) % 360 - 180)
            if turn >= cfg["turn_deg"] and speed[i - 2] >= cfg["min_speed_px"] and speed[i + 2] >= cfg["min_speed_px"]:
                cands.append(dict(frame=int(t.frame.iloc[i]), x=float(t.x.iloc[i]), y=float(t.y.iloc[i]), turn=float(turn), kind="turn"))
    ends = clean.groupby("track").agg(f0=("frame", "min"), f1=("frame", "max")).sort_values("f0")
    for (ta, ra), (tb, rb) in zip(ends.iloc[:-1].iterrows(), ends.iloc[1:].iterrows()):
        if any(ra.f1 < cut <= rb.f0 for cut in cuts):
            continue
        if 0 <= (rb.f0 - ra.f1) / fps <= cfg["junction_max_gap_s"]:
            pa = clean[(clean.track == ta) & (clean.frame == ra.f1)].iloc[0]; pb = clean[(clean.track == tb) & (clean.frame == rb.f0)].iloc[0]
            if min(pa.y, pb.y) <= cfg["top_margin_px"]: continue          # ball left/entered at the top edge
            cands.append(dict(frame=int((ra.f1 + rb.f0) // 2), x=float((pa.x + pb.x) / 2), y=float((pa.y + pb.y) / 2), turn=180.0, kind="junction"))
    cands = [c for c in cands if not is_apex(clean, c["frame"], cfg)]
    if not cands: return pd.DataFrame(columns=["frame", "x", "y", "turn", "kind", "time_seconds"])
    keep, last_f = [], -10**9
    for r in pd.DataFrame(cands).sort_values("frame").to_dict("records"):
        if keep and r["frame"] - last_f <= cfg["merge_s"] * fps:
            if r["turn"] > keep[-1]["turn"]: keep[-1] = r
        else:
            keep.append(r); last_f = r["frame"]
    out = pd.DataFrame(keep); out["time_seconds"] = out.frame / fps
    return out.reset_index(drop=True)

def contact_sheet(video, touches, out_path, cols=6):
    cap = cv2.VideoCapture(str(video)); tiles = []
    for i, r in touches.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, f = cap.read()
        if not ok: continue
        H, W = f.shape[:2]; x, y = int(r.x), int(r.y)
        cv2.circle(f, (x, y), 14, (0, 0, 255), 2)
        x0, y0 = max(0, min(W - 400, x - 200)), max(0, min(H - 300, y - 120))
        crop = f[y0:y0 + 300, x0:x0 + 400].copy()
        cv2.rectangle(crop, (0, 0), (400, 26), (0, 0, 0), -1)
        cv2.putText(crop, f"#{i} t={r.time_seconds:.2f}s {r.kind}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(crop)
    if not tiles: return None
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(str(out_path), cv2.resize(sheet, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path

def square_crop(img, x, y, w, h, scale=1.3, out=112):                 # identical to 03a
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * scale
    s = max(int(round(s)), 2)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    big = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(big[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s], (out, out), interpolation=cv2.INTER_AREA)

def nearest_player(players, frame, bx, by, cfg=EV_CFG, search=3):
    p = players[(players.frame >= frame - search) & (players.frame <= frame + search)]
    # Teams from shirt colour (team_source "jersey") are only given to players, so then referees, benches, crowd and
    # camera crew can be skipped. Court-half teams leave most real players "unknown" when the camera pans: keep everyone.
    if "team_source" in p and (players.team_source == "jersey").any():
        p = p[p.team.isin(["A", "B"])]
    if p.empty: return None
    h = (p.y2 - p.y1).clip(lower=1)
    d = np.hypot((p.x1 + p.x2) / 2 - bx, p.y1 + 0.3 * h - by) / h
    p = p.assign(d=d, df=(p.frame - frame).abs()).sort_values(["d", "df"])
    return p.iloc[0] if p.iloc[0].d <= cfg["player_reach"] else None

def load_action_models(model_dir):
    import tensorflow as tf                                   # imported here, not at the top: see classify_in_worker
    info = json.load(open(Path(model_dir) / "action_model_info.json"))
    ext = tf.keras.models.load_model(Path(model_dir) / info["feature_extractor"])
    seq = tf.keras.models.load_model(Path(model_dir) / info["sequence_model_file"])
    return ext, seq, info

def shot_window(frame, cuts, n_frames, before=8, total=16):
    s0 = max([0] + [c for c in cuts if c <= frame]); s1 = min([n_frames] + [c for c in cuts if c > frame])
    if s1 - s0 < total: return None                     # shot too short for a 16-frame clip
    return int(min(max(frame - before, s0), s1 - total))

def flight_speeds(clean):
    # ball speed (pixels per frame) measured inside each flight only: two flights' points are never joined
    parts = []
    for _, t in clean.sort_values("frame").groupby("track"):
        v = np.hypot(np.diff(t.x), np.diff(t.y)) / np.maximum(np.diff(t.frame), 1)
        parts.append(t.assign(speed=pd.Series(np.r_[v[:1] if len(v) else [0], v], index=t.index).rolling(3, min_periods=1).mean()))
    return pd.concat(parts).sort_values("frame") if parts else clean.assign(speed=[])

def find_serves(touches, clean, cuts, fps, n_frames, cfg=EV_CFG):
    # Videos whose shots start before the serve (cut at rally boundaries). In each shot the serve is where the first fast
    # flight begins: the ball leaves the server fast (serve_speed_px) and travels far (250 px+). It must start at least
    # 1 s into the shot: shots that begin with the ball already flying fast are mid-rally and get no serve.
    # The serve hit itself is often not a touch proposal (the toss leaves the frame), so the flight start is used.
    # Returns a list of serves (frame, x, y) and the indexes of touches at the serve itself.
    # (Dropping every touch before the serve was tried and removed: when a mid-rally attack is taken for the serve,
    #  it throws away real rally touches.)
    if not cfg.get("shots_start_with_serve") or clean.empty: return [], set()
    sp = flight_speeds(clean); bounds = [0] + list(cuts) + [n_frames]; serves, pre = [], set()
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        shot = sp[(sp.frame >= s0) & (sp.frame < s1)]
        for _, t in shot.groupby("track", sort=False):
            fast = t[t.speed >= cfg["serve_speed_px"]]
            if len(fast) < 3: continue
            f0 = fast.iloc[0]
            run = t[t.frame >= f0.frame]
            if np.hypot(run.x.iloc[-1] - f0.x, run.y.iloc[-1] - f0.y) < 250: continue
            if f0.frame - s0 >= 1.0 * fps:
                serves.append((int(f0.frame), float(f0.x), float(f0.y)))
                if not touches.empty:                   # only a touch right at the serve is the serve itself (not sent to the CNN)
                    pre |= set(touches.index[(touches.frame >= f0.frame - 0.3 * fps) & (touches.frame < f0.frame + 2)])
            break                                       # only the first fast flight of a shot can be the serve
    return serves, pre

def read_clip(cap, start, total=16):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start)); frames = []
    for _ in range(total):
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    while frames and len(frames) < total: frames.append(frames[-1])
    return frames

def make_clip(frames, box):                                   # 16 BGR frames + player box -> 16x112x112 RGB clip, as in 03a
    x1, y1, x2, y2 = box
    return np.stack([cv2.cvtColor(square_crop(f, x1, y1, x2 - x1, y2 - y1), cv2.COLOR_BGR2RGB) for f in frames])

def predict_clips(clips, ext, seq, info):                     # list of clips -> class probabilities (n x classes)
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
    out = []
    for clip in clips:
        feats = ext.predict(eff_pre(clip.astype("float32")), verbose=0)
        out.append(seq.predict(feats[info["frame_indices"]][None], verbose=0)[0])
    return np.array(out).reshape(len(clips), len(info["classes"]))

def classify_clip(frames, box, ext, seq, info):
    clip = make_clip(frames, box); p = predict_clips([clip], ext, seq, info)[0]
    return info["classes"][int(p.argmax())], float(p.max()), clip

def rule_events(touches, clean, players, fps, run_cfg, cfg=EV_CFG, cuts=(), n_frames=None):
    corners = run_cfg.get("court_corners") or {}
    net = None                      # the net lies between the two halves; works for end-line (net across) and side-on (net upright) views
    if "A" in corners and "B" in corners:
        A, B = np.array(corners["A"], float), np.array(corners["B"], float)
        u = B.mean(0) - A.mean(0); u /= np.linalg.norm(u)          # direction from A's half to B's half
        net = (u, ((A @ u).max() + (B @ u).min()) / 2)               # net position along that direction
    times = clean.time_seconds.to_numpy()
    out = []
    serves, pre_serve = find_serves(touches, clean, cuts, fps, n_frames or int(clean.frame.max()) + 1, cfg)
    for f, x, y in serves:                               # the server: nearest player to where the fast flight starts
        pl = nearest_player(players, f, x, y, {**cfg, "player_reach": cfg["player_reach"] * 2})
        out.append(dict(frame=f, action="serve", team=pl.team if pl is not None else "unknown",
                        player_id=int(pl.player_id) if pl is not None else -1, confidence=1.0))
    speeds = flight_speeds(clean)
    for i, t in touches.iterrows():
        pl = nearest_player(players, int(t.frame), t.x, t.y, cfg)
        if pl is None or i in pre_serve: continue
        # ball seen in the window [t - rally_gap_s, t - 0.3 s]? if not, the ball was dead: this touch starts a rally
        seen = ((times >= t.time_seconds - cfg["rally_gap_s"]) & (times < t.time_seconds - 0.3)).any()
        after_cut = t.time_seconds <= cfg["rally_gap_s"] or any(t.time_seconds - cfg["rally_gap_s"] <= c / fps <= t.time_seconds for c in cuts)  # video start counts as a cut
        if not seen and not after_cut and not cfg.get("shots_start_with_serve"):   # after a cut (highlight video) we can't tell a serve from mid-rally
            out.append(dict(frame=int(t.frame), action="serve", team=pl.team, player_id=int(pl.player_id), confidence=1.0)); continue
        after = speeds[(speeds.time_seconds > t.time_seconds) & (speeds.time_seconds <= t.time_seconds + cfg["spike_window_s"])]
        near_net = net is not None and abs(np.array([(pl.x1 + pl.x2) / 2, pl.y2]) @ net[0] - net[1]) <= cfg["net_band_px"]
        if len(after) >= 3 and near_net:
            if after.speed.mean() >= cfg["spike_speed_px"]:   # speed inside each flight (no jumps between flights)
                out.append(dict(frame=int(t.frame), action="spike", team=pl.team, player_id=int(pl.player_id), confidence=1.0))
    r = pd.DataFrame(out, columns=["frame", "action", "team", "player_id", "confidence"])
    r["time_seconds"] = (r.frame / fps).round(2); r["source"] = "rules"
    return r

EVENT_COLUMNS = ["event_id", "frame", "time_seconds", "action", "team", "player_id", "confidence", "source"]

def clip_sheet(kept_clips, decisions, out_path, cols=4):
    tiles = []
    for i, label, conf, clip in kept_clips:
        t = np.hstack([clip[j] for j in (2, 8, 14)])[:, :, ::-1].copy()
        t = cv2.copyMakeBorder(t, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        tt = decisions.loc[decisions.touch == i, "time_seconds"].iloc[0]
        cv2.putText(t, f"#{i} {tt:.1f}s {label} {conf:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(t)
    if not tiles: return None
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out_path), np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_path

_MODELS = {}

EVENTS_CONTEXT = {}            # filled by events_function for the stats step (cleaned ball track, camera cuts)

def classify_in_worker(clips, model_dir):
    # TensorFlow (this CNN) and PyTorch (the pipeline's YOLO models) crash when both run their models in one Python
    # process (each loads its own copy of the LLVM compiler library). So inside the pipeline the CNN runs in a separate
    # process: this module started as a script, which loads only TensorFlow. Returns (probabilities, class names).
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "clips.npz", Path(tmp) / "probs.npz"
        np.savez_compressed(src, clips=np.stack(clips).astype(np.uint8))
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--classify", str(src), str(dst), str(model_dir)], check=True)
        with np.load(dst, allow_pickle=False) as r:
            return r["probs"], [str(c) for c in r["classes"]]

def events_function(players_df, ball_df, video_path, config):
    cfg = {**EV_CFG, **{k: v for k, v in config.items() if k in EV_CFG}}
    model_dir = config.get("action_model_dir", str(MODEL_DIR))
    if config.get("ball_clean") is not None:
        clean, fps = config["ball_clean"], config["ball_fps"]
    else:
        clean, fps = clean_ball(ball_df, cfg)
    cuts = config.get("ball_cuts")
    if cuts is None:
        cuts = find_cuts(video_path, cfg)
    touches = propose_touches(clean, fps, cfg, cuts)
    EVENTS_CONTEXT.clear()
    EVENTS_CONTEXT.update(video=str(video_path), ball_clean=clean, cuts_s=[round(c / fps, 2) for c in cuts])   # for the stats step
    if "shots_start_with_serve" not in config:
        cfg["shots_start_with_serve"] = Path(video_path).with_name(Path(video_path).stem + "_sources.csv").exists()
    cap = cv2.VideoCapture(str(video_path)); n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); rows = []
    serves, pre_serve = find_serves(touches, clean, cuts, fps, n_frames, cfg)
    todo, clips = [], []
    for i, t in touches.iterrows():
        if i in pre_serve: continue
        pl = nearest_player(players_df, int(t.frame), t.x, t.y, cfg)
        start = None if pl is None else shot_window(int(t.frame), cuts, n_frames)
        if start is None: continue
        todo.append((t, pl)); clips.append(make_clip(read_clip(cap, start), (pl.x1, pl.y1, pl.x2, pl.y2)))
    if clips:
        # in a notebook without YOLO the models run here; imported as a module (the pipeline), in a separate process
        in_module = "__file__" in globals() and Path(globals()["__file__"]).suffix == ".py"
        if in_module and config.get("cnn_in_worker", True):
            probs, classes = classify_in_worker(clips, model_dir)
        else:
            if model_dir not in _MODELS: _MODELS[model_dir] = load_action_models(model_dir)
            ext, seq, info = _MODELS[model_dir]; probs, classes = predict_clips(clips, ext, seq, info), info["classes"]
        for (t, pl), p in zip(todo, probs):
            label, conf = classes[int(p.argmax())], float(p.max())
            if label != "other" and conf >= cfg["min_conf"]:
                rows.append(dict(frame=int(t.frame), time_seconds=round(float(t.time_seconds), 2), action=label, team=pl.team,
                                 player_id=int(pl.player_id), confidence=round(conf, 3), source="clip_cnn"))
    corners = config.get("court_corners")
    if not isinstance(corners, dict):                    # not in config: the pipeline's run_config.json for this video has them
        found = sorted(Path(config.get("outputs_dir", "outputs")).glob("*/run_config.json"), key=lambda p: p.stat().st_mtime)
        for f in reversed(found):
            rc = json.load(open(f))
            if Path(rc.get("video_path", "")).name == Path(video_path).name and isinstance(rc.get("court_corners"), dict):
                corners = rc["court_corners"]; break
    run_cfg = {"court_corners": corners} if isinstance(corners, dict) else {}
    ev = pd.concat([pd.DataFrame(rows), rule_events(touches, clean, players_df, fps, run_cfg, cfg, cuts, n_frames)], ignore_index=True)
    if ev.empty: return pd.DataFrame(columns=EVENT_COLUMNS)
    ev = ev.sort_values(["time_seconds", "source"]).reset_index(drop=True)
    ev.insert(0, "event_id", range(1, len(ev) + 1))
    return ev[EVENT_COLUMNS]


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--classify":
    # worker mode (used by classify_in_worker): clips.npz in, probs.npz out; only TensorFlow is loaded in this process
    clips = np.load(sys.argv[2])["clips"]
    ext, seq, info = load_action_models(sys.argv[4])
    np.savez(sys.argv[3], probs=predict_clips(list(clips), ext, seq, info), classes=np.array(info["classes"]))
