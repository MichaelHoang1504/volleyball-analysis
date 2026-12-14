"""Match statistics for the volleyball pipeline (Bisola). Generated from 04_stats.ipynb: do not edit by hand, change the notebook.

In pipeline.ipynb (after importing action_events):
    from match_stats import compute_match_stats
    CONFIG["stats_function"] = lambda p, b, e: compute_match_stats(p, b, e, {"ball_for_rallies": EVENTS_CONTEXT.get("ball_clean"),
                                                                             "rally_cuts_s": EVENTS_CONTEXT.get("cuts_s", [])})
"""

import os, sys, json, math

from pathlib import Path

import numpy as np, pandas as pd

import matplotlib

import matplotlib.pyplot as plt

STATS_CFG = dict(
    rally_gap_s=2.0,          # no ball for longer than this = the rally has ended
    min_rally_s=3.0,          # ignore "rallies" shorter than this (detection noise)
    min_ball_points=10,       # ... or with fewer ball detections than this
    event_gap_s=6.0,          # fallback when there's no ball track: split rallies on gaps between events
    min_player_s=2.0,         # hide player IDs seen for less than this (tracker flicker), unless they made an action
    top_players=12,           # players shown in the player chart
    actions=["serve", "set", "spike", "dig", "block"],
    teams=["A", "B"],
    # events.csv can hold several methods (source column); stats count each action from ONE method, first available here.
    # The CNN has no serve class, so serves come from the rule baseline (or Luka's YOLO detector).
    action_sources=dict(serve=["yolo_actions", "rules"], set=["clip_cnn", "yolo_actions", "rules"],
                        spike=["clip_cnn", "yolo_actions", "rules"], dig=["clip_cnn", "yolo_actions", "rules"],
                        block=["clip_cnn", "yolo_actions", "rules"]),
    rally_cuts_s=[],          # camera cuts (s) also end a rally; filled from cuts.json written by 03c_events
)

def load_run(run_dir):
    run_dir = Path(run_dir)
    players = pd.read_csv(run_dir / "players.csv")
    ball = pd.read_csv(run_dir / "ball.csv")
    ev_path = run_dir / "events.csv"
    events = pd.read_csv(ev_path) if ev_path.exists() and ev_path.stat().st_size > 0 else pd.DataFrame()
    if events.empty:
        events = pd.DataFrame(columns=["event_id", "frame", "time_seconds", "action", "team", "player_id", "confidence", "source"])
    cfg_path = run_dir / "run_config.json"
    run_cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
    # 03c_events also writes the cleaned ball track (false detections removed) and the camera cuts; rallies are better with both
    if (run_dir / "ball_clean.csv").exists():
        run_cfg["ball_for_rallies"] = pd.read_csv(run_dir / "ball_clean.csv")
    if (run_dir / "cuts.json").exists():
        run_cfg["rally_cuts_s"] = json.load(open(run_dir / "cuts.json")).get("cuts_s", [])
    return players, ball, events, run_cfg

def select_events(events, cfg=STATS_CFG):
    # one method per action (cfg["action_sources"]); files without a source column, or DEMO events, are used as they are
    if events.empty or "source" not in events or events.source.nunique() <= 1: return events
    keep = []
    for action, prefs in cfg["action_sources"].items():
        ea = events[events.action == action]
        for src in prefs:
            if (events.source == src).any():           # the method ran in this file (even if it found none of this action)
                if src == "clip_cnn" and action == "serve": continue
                keep.append(ea[ea.source == src]); break
    return pd.concat(keep).sort_values("time_seconds") if keep else events.iloc[:0]

def demo_events(players, ball, seed=0):
    # TEST ONLY: random actions at random ball-detection moments, credited to the nearest tracked player.
    rng = np.random.default_rng(seed)
    b = ball.dropna(subset=["x", "y"])
    if b.empty: return pd.DataFrame()
    pick = b.sample(min(25, len(b)), random_state=seed).sort_values("time_seconds")
    rows = []
    for r in pick.itertuples():
        p = players[players.frame == r.frame]
        if p.empty: continue
        q = p.iloc[int(np.argmin(np.hypot((p.x1 + p.x2) / 2 - r.x, p.y1 - r.y)))]
        rows.append(dict(frame=r.frame, time_seconds=r.time_seconds, action=rng.choice(STATS_CFG["actions"]),
                         team=q.team, player_id=int(q.player_id), confidence=0.0, source="DEMO"))
    ev = pd.DataFrame(rows); ev.insert(0, "event_id", range(1, len(ev) + 1)); return ev

def find_rallies(ball, events, cfg=STATS_CFG):
    events = select_events(events, cfg)
    t = np.sort(ball.loc[ball.x.notna(), "time_seconds"].to_numpy(dtype=float))
    segs = []
    if len(t):
        # a rally ends when the ball is missing for rally_gap_s, or at a camera cut
        brk = (np.diff(t) > cfg["rally_gap_s"]) | np.array([any(a < c <= b for c in cfg.get("rally_cuts_s", [])) for a, b in zip(t[:-1], t[1:])], dtype=bool)
        cuts = np.where(brk)[0]
        starts, ends = np.r_[0, cuts + 1], np.r_[cuts, len(t) - 1]
        segs = [(t[a], t[b], b - a + 1) for a, b in zip(starts, ends)]
        segs = [(a, b) for a, b, n in segs if b - a >= cfg["min_rally_s"] and n >= cfg["min_ball_points"]]
    elif len(events):
        te = np.sort(events.time_seconds.to_numpy(dtype=float))
        cuts = np.where(np.diff(te) > cfg["event_gap_s"])[0]
        segs = [(te[a], te[b]) for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(te) - 1])]
    serves = events[events.action == "serve"].time_seconds.to_numpy(dtype=float) if len(events) else np.array([])
    rallies = []
    for i, (a, b) in enumerate(segs, start=1):
        near = serves[(serves >= a - 1.5) & (serves <= a + 1.5)]
        start = float(min(a, near.min())) if len(near) else float(a)
        rallies.append(dict(rally_id=i, start_s=round(start, 2), end_s=round(float(b), 2), duration_s=round(float(b) - start, 2)))
    r = pd.DataFrame(rallies, columns=["rally_id", "start_s", "end_s", "duration_s"])
    ev = events.copy()
    ev["rally_id"] = pd.Series(dtype="Int64")
    for x in r.itertuples():
        ev.loc[(ev.time_seconds >= x.start_s - 1.0) & (ev.time_seconds <= x.end_s + 1.0) & ev.rally_id.isna(), "rally_id"] = x.rally_id
    counts = ev.dropna(subset=["rally_id"]).groupby("rally_id").size()
    r["n_actions"] = r.rally_id.map(counts).fillna(0).astype(int)
    first_serve = ev[ev.action == "serve"].sort_values("time_seconds").dropna(subset=["rally_id"]).groupby("rally_id").team.first()
    r["serving_team"] = r.rally_id.map(first_serve)
    return r, ev

def player_table(players, events_r, rallies, fps, cfg=STATS_CFG):
    frames = np.sort(players.frame.unique())
    step = int(np.median(np.diff(frames))) if len(frames) > 1 else 1      # pipeline's frame_skip
    seen = players.groupby("player_id").agg(team=("team", lambda s: s.mode().iat[0] if len(s.mode()) else "unknown"),
                                            rows=("frame", "size"))
    seen["seconds_on_screen"] = (seen.rows * step / fps).round(1)
    tab = seen.drop(columns="rows")
    acts = events_r.dropna(subset=["player_id"]).copy()
    acts["player_id"] = acts.player_id.astype(int)
    counts = acts.groupby(["player_id", "action"]).size().unstack(fill_value=0).reindex(columns=cfg["actions"], fill_value=0)
    tab = tab.join(counts, how="outer").fillna({a: 0 for a in cfg["actions"]})
    for a in cfg["actions"]: tab[a] = tab[a].astype(int)
    tab["team"] = tab["team"].fillna(acts.groupby("player_id").team.first())
    tab["total_actions"] = tab[cfg["actions"]].sum(axis=1)
    n_r = max(len(rallies), 1)
    inv = acts.dropna(subset=["rally_id"]).groupby("player_id").rally_id.nunique()
    tab["rallies_involved"] = tab.index.map(inv).fillna(0).astype(int)
    tab["involvement_share"] = (tab.rallies_involved / n_r).round(3)
    keep = (tab.seconds_on_screen.fillna(0) >= cfg["min_player_s"]) | (tab.total_actions > 0)
    return tab[keep].sort_values(["total_actions", "seconds_on_screen"], ascending=False).reset_index().rename(columns={"index": "player_id"})

def team_table(events_r, cfg=STATS_CFG):
    t = events_r.groupby(["team", "action"]).size().unstack(fill_value=0) if len(events_r) else pd.DataFrame()
    t = t.reindex(index=cfg["teams"], columns=cfg["actions"], fill_value=0)
    t["total"] = t.sum(axis=1)
    return t

def _py(x):
    if isinstance(x, dict): return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_py(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else float(x)
    if isinstance(x, float) and math.isnan(x): return None
    if x is pd.NA: return None
    return x

def compute_match_stats(players_df, ball_df, events_df, cfg=None):
    cfg = {**STATS_CFG, **(cfg or {})}
    ev = events_df if events_df is not None and len(events_df) else pd.DataFrame(columns=["time_seconds", "action", "team", "player_id"])
    fps = float(players_df.frame.max() / players_df.time_seconds.max()) if len(players_df) and players_df.time_seconds.max() > 0 else 25.0
    ball_r = cfg.get("ball_for_rallies")                 # cleaned track from 03c, if given; raw ball.csv otherwise
    rallies, ev_r = find_rallies(ball_df if ball_r is None else ball_r, ev, cfg)
    teams = team_table(ev_r, cfg)
    ptab = player_table(players_df, ev_r, rallies, fps, cfg) if len(players_df) else pd.DataFrame()
    duration = float(max(ball_df.time_seconds.max() if len(ball_df) else 0, players_df.time_seconds.max() if len(players_df) else 0))
    status = "ok" if len(ev) else "no events yet: rallies only (connect Ben's events_function)"
    return _py({
        "status": status,
        "summary": {"video_seconds": round(duration, 1), "rallies": len(rallies),
                    "mean_rally_seconds": round(float(rallies.duration_s.mean()), 2) if len(rallies) else None,
                    "longest_rally_seconds": round(float(rallies.duration_s.max()), 2) if len(rallies) else None,
                    "actions": int(len(ev_r)), "players_tracked": int(players_df.player_id.nunique()) if len(players_df) else 0,
                    "ball_detected_share": round(float(ball_df.x.notna().mean()), 3) if len(ball_df) else None},
        "team_totals": {team: {a: int(teams.loc[team, a]) for a in cfg["actions"] + ["total"]} for team in teams.index},
        "player_totals": ptab.to_dict("records"),
        "rallies": rallies.to_dict("records"),
        "settings": {k: v for k, v in cfg.items() if k != "ball_for_rallies"},
    })

TEAM_COL = {"A": "#2F6DB5", "B": "#E07B28", "unknown": "#9A9A9A"}

ACT_COL = {"serve": "#6C5BB8", "set": "#2A9D8F", "spike": "#D1495B", "dig": "#E9A23B", "block": "#3D405B"}

def _title(ax, text, demo):
    ax.set_title(("DEMO DATA: " if demo else "") + text, loc="left", fontsize=12, fontweight="bold")

def chart_team_actions(stats, path, demo=False):
    acts = stats["settings"]["actions"]; teams = list(stats["team_totals"])
    fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.38; x = np.arange(len(acts))
    for i, t in enumerate(teams):
        v = [stats["team_totals"][t][a] for a in acts]
        bars = ax.bar(x + (i - 0.5) * w, v, w, color=TEAM_COL.get(t, "#999"), label=f"Team {t}")
        ax.bar_label(bars, fontsize=9, padding=2)
    ax.set_xticks(x, acts); ax.set_ylabel("count"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _title(ax, "Actions per team", demo); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def chart_player_actions(stats, path, demo=False, top=STATS_CFG["top_players"]):
    acts = stats["settings"]["actions"]
    p = pd.DataFrame(stats["player_totals"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if p.empty or p.get("total_actions", pd.Series(dtype=int)).sum() == 0:
        ax.text(0.5, 0.5, "No actions detected yet", ha="center", va="center", fontsize=12, color="#666"); ax.axis("off")
    else:
        p = p[p.total_actions > 0].head(top).iloc[::-1]
        left = np.zeros(len(p))
        for a in acts:
            ax.barh(range(len(p)), p[a], left=left, color=ACT_COL[a], label=a); left += p[a].to_numpy()
        ax.set_yticks(range(len(p)), [f"Player {int(r.player_id)} ({r.team})" for r in p.itertuples()])
        ax.set_xlabel("actions"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
    _title(ax, "Actions per player (top players)", demo); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def chart_court_heatmap(players, run_cfg, path, demo=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    fx, fy = (players.x1 + players.x2) / 2, players.y2                     # foot point = bottom-centre of the box
    for t in ["A", "B"]:
        m = players.team == t
        if m.any(): ax.scatter(fx[m], fy[m], s=4, alpha=0.08, color=TEAM_COL[t], label=f"Team {t}", rasterized=True)
    for t, poly in (run_cfg.get("court_corners") or {}).items():
        poly = np.array(poly, dtype=float)
        ax.add_patch(plt.Polygon(poly, fill=False, ec=TEAM_COL.get(t, "#555"), lw=2))
    ax.invert_yaxis(); ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x (pixels)"); ax.set_ylabel("y (pixels)")
    leg = ax.legend(frameon=False, markerscale=4)
    for h in leg.legend_handles: h.set_alpha(1)
    _title(ax, "Where players stood (video coordinates, court outlined)", demo)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def chart_rally_timeline(stats, events_r, path, demo=False):
    r = pd.DataFrame(stats["rallies"]); fig, ax = plt.subplots(figsize=(10, 3))
    for x in r.itertuples():
        ax.axvspan(x.start_s, x.end_s, color="#DDE6F2", zorder=0)
        ax.text((x.start_s + x.end_s) / 2, 2.35, f"rally {x.rally_id}", ha="center", fontsize=8, color="#555")
    ymap = {"A": 1, "B": 0}
    for a, g in events_r.groupby("action"):
        ax.scatter(g.time_seconds, g.team.map(ymap), color=ACT_COL.get(a, "#333"), s=40, label=a, zorder=3, edgecolor="white")
    ax.set_yticks([0, 1], ["Team B", "Team A"]); ax.set_ylim(-0.6, 2.6); ax.set_xlabel("time (s)")
    ax.set_xlim(0, max([stats["summary"]["video_seconds"] or 1] + [x.end_s for x in r.itertuples()]))
    if len(events_r): ax.legend(ncol=5, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 1.32))
    ax.spines[["top", "right", "left"]].set_visible(False)
    _title(ax, "Rallies and actions over time", demo); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

def make_charts(stats, players, events_r, run_cfg, out_dir, demo=False):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.png" for name in ["team_actions", "player_actions", "court_heatmap", "rally_timeline"]}
    chart_team_actions(stats, paths["team_actions"], demo)
    chart_player_actions(stats, paths["player_actions"], demo)
    chart_court_heatmap(players, run_cfg, paths["court_heatmap"], demo)
    chart_rally_timeline(stats, events_r, paths["rally_timeline"], demo)
    return {k: str(v) for k, v in paths.items()}

def stats_table(stats):
    rows = [dict(level="team", team=t, player_id="", action=a, count=v)
            for t, d in stats["team_totals"].items() for a, v in d.items()]
    for p in stats["player_totals"]:
        rows += [dict(level="player", team=p.get("team"), player_id=p["player_id"], action=a, count=p.get(a, 0))
                 for a in stats["settings"]["actions"] + ["total_actions"]]
    return pd.DataFrame(rows)

def write_stats_outputs(run_dir, cfg=None, demo_events=False):
    players, ball, events, run_cfg = load_run(run_dir)
    demo = False
    if events.empty and demo_events:
        events, demo = demo_events_fn(players, ball), True
    cfg = {**(cfg or {}), "rally_cuts_s": run_cfg.get("rally_cuts_s", []), "ball_for_rallies": run_cfg.get("ball_for_rallies")}
    stats = compute_match_stats(players, ball, events, cfg)
    _, events_r = find_rallies(run_cfg.get("ball_for_rallies", ball), events, {**STATS_CFG, **cfg})
    run_dir = Path(run_dir)
    out = {}
    if not demo:                                       # never overwrite real outputs with demo numbers
        (run_dir / "stats.json").write_text(json.dumps(stats, indent=2)); out["stats.json"] = str(run_dir / "stats.json")
        stats_table(stats).to_csv(run_dir / "stats_table.csv", index=False); out["stats_table.csv"] = str(run_dir / "stats_table.csv")
    out["charts"] = make_charts(stats, players, events_r, run_cfg, run_dir / ("charts_DEMO" if demo else "charts"), demo)
    return out

demo_events_fn = demo_events

from IPython.display import Image, display
