# General team assignment from shirt colour: no team colours are hard-coded.
# 1. Only people whose feet are in the playing area (from the court corners, or estimated from the players' feet
#    when there are none) are used, so officials, benches and crowd
#    don't shape the colours.
# 2. Their shirt colours are grouped into K colour groups (k-means on an HSV colour histogram of the torso).
# 3. In every frame the players are split at the median x into a left and a right half (pan-proof: the net is
#    roughly in the middle of the players). Colour groups that are always on the same side as the largest group are
#    its team; groups always on the other side are the other team; groups found on both sides (referees) stay unknown.
#    This is checked per shot, so it still works if the teams change ends between sets.
# 4. A = the team on the LEFT in the first shot of the video, B = the other team.
# 5. One team per track (majority vote); tracks mostly outside the playing area stay unknown; tracks never seen
#    clearly fall back to the court-half team the pipeline gave them.
import cv2, json, sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

H_BINS, S_BINS, K = 12, 3, 5

def shirt_hist(img, box):
    x1, y1, x2, y2 = map(int, box); w, h = x2 - x1, y2 - y1
    t = img[max(0, y1 + int(0.18 * h)):y1 + int(0.50 * h), max(0, x1 + int(0.25 * w)):x1 + int(0.75 * w)]
    if t.size < 30: return None
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grey = S < 50                                           # white / grey / black: described by brightness only
    f = np.zeros(H_BINS * S_BINS + 3)
    c = ~grey
    if c.any():
        hb = np.minimum(H[c] * H_BINS // 180, H_BINS - 1); sb = np.minimum((S[c] - 50) * S_BINS // 206, S_BINS - 1)
        np.add.at(f, hb * S_BINS + sb, 1)
    vb = np.digitize(V[grey], [70, 170]); np.add.at(f, H_BINS * S_BINS + vb, 1)
    return np.sqrt(f / f.sum())                             # Hellinger: distances behave better for histograms

def play_area_y(corners, top=30, bottom=90, players=None, fps=25):
    """Feet-y band of the playing area. From the court corners when given; otherwise estimated from the people who
    stay in view for at least 2 s (players), ignoring the 10% highest and lowest feet (benches, crowd, camera crew)."""
    if corners:
        ys = [pt[1] for side in corners.values() for pt in side]
        return min(ys) - top, max(ys) + bottom
    life = players.groupby("raw_track_id").frame.agg(lambda f: f.max() - f.min())
    feet = np.sort(players[players.raw_track_id.isin(life[life >= 2 * fps].index)].y2.to_numpy())
    n = max(1, int(.4 * len(feet)))                     # narrowest band holding 40% of the long-lived people's feet:
    i = int(np.argmin(feet[n - 1:] - feet[:len(feet) - n + 1]))   # the court, where players spend the rally
    lo, hi = feet[i], feet[i + n - 1]
    return float(lo - top), float(hi + bottom)

def assign_teams_general(players_df, video, court_corners=None, cuts_frames=None, k=K, sample_every=2, fps=25):
    """players_df needs frame, raw_track_id, team, x1, y1, x2, y2. Returns (players_df with team/team_source, info)."""
    p = players_df.copy().reset_index(drop=True)
    if "team" not in p: p["team"] = "unknown"           # no court-half team to fall back on
    y0, y1 = play_area_y(court_corners, players=p, fps=fps)
    cuts_frames = sorted(cuts_frames or [])
    p["in_play"] = (p.y2 >= y0) & (p.y2 <= y1)
    # colour histogram of each in-play player (every 2nd frame is plenty)
    want = p[p.in_play & (p.frame % sample_every == 0)]
    feats = {}; cap = cv2.VideoCapture(str(video)); by_frame = want.groupby("frame").groups; f, img = -1, None
    for fr in sorted(by_frame):
        while f < fr:
            ok, img = cap.read(); f += 1
            if not ok: break
        for i in by_frame[fr]:
            h = shirt_hist(img, p.loc[i, ["x1", "y1", "x2", "y2"]].values)
            if h is not None: feats[i] = h
    idx = np.array(list(feats)); X = np.stack([feats[i] for i in idx])
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    s = p.loc[idx, ["frame", "x1", "x2"]].copy(); s["group"] = km.labels_
    s["cx"] = (s.x1 + s.x2) / 2; s["left"] = s.cx < s.groupby("frame").cx.transform("median")
    s["shot"] = np.searchsorted(cuts_frames, s.frame, side="right")
    side = s.groupby(["shot", "group"]).left.agg(["mean", "size"]).reset_index()
    side = side[side["size"] >= 20]
    ref = s.group.value_counts().idxmax()                   # the most common shirt colour belongs to a team for sure
    ref_side = side[side.group == ref].set_index("shot")["mean"]
    group_team, report = {}, []
    for g in range(k):
        d = side[side.group == g].set_index("shot")
        d = d.join(ref_side.rename("ref"), how="inner")
        d = d[(d.ref - .5).abs() > .2]                      # only shots where the reference colour is clearly on one side
        if d.empty: group_team[g] = None; continue
        same = np.sign(d["mean"] - .5) == np.sign(d.ref - .5)
        clear = (d["mean"] - .5).abs().mean()               # referees sit in the middle: about half left, half right
        agree = np.average(same, weights=d["size"])
        group_team[g] = "same" if (agree >= .75 and clear >= .2) else "other" if (agree <= .25 and clear >= .2) else None
        report.append(dict(group=g, share=round((s.group == g).mean(), 3), agree_with_main=round(float(agree), 2),
                           side_clarity=round(float(clear), 2), team=group_team[g]))
    # name the teams: A = the team on the left in the first shot where the main colour is clearly placed
    first = ref_side[(ref_side - .5).abs() > .2]
    ref_is_A = bool(first.iloc[0] > .5) if len(first) else True
    name = {"same": "A" if ref_is_A else "B", "other": "B" if ref_is_A else "A", None: None}
    s["team_guess"] = s.group.map(lambda g: name[group_team[g]])
    track = p.loc[s.index, "raw_track_id"]
    vote = s.dropna(subset=["team_guess"]).groupby(track).team_guess.agg(lambda v: v.value_counts().idxmax())
    court_team = p.team.copy()
    p["team"] = p.raw_track_id.map(vote).fillna("unknown")
    p["team_source"] = np.where(p.team != "unknown", "jersey", "unknown")
    court_vote = court_team[court_team != "unknown"].groupby(p.raw_track_id).agg(lambda v: v.value_counts().idxmax())
    use = (p.team == "unknown") & p.raw_track_id.isin(court_vote.index)
    p.loc[use, "team"] = p.loc[use, "raw_track_id"].map(court_vote); p.loc[use, "team_source"] = "court"
    in_play_share = p.in_play.groupby(p.raw_track_id).mean()
    p.loc[p.raw_track_id.map(in_play_share) < .5, ["team", "team_source"]] = "unknown"
    p = p.drop(columns="in_play")
    info = dict(k=k, play_area_y=[float(y0), float(y1)], play_area_from="court corners" if court_corners else "estimated from player feet",
                groups=report, main_group=int(ref), main_group_team=name["same"])
    return p, info

def assign(run_dir, video, cuts_frames=None, k=K, sample_every=2):
    """Run-folder version: reads players_court.csv (or players.csv), run_config.json and cuts.json; writes players.csv
    and team_colours.json."""
    run_dir = Path(run_dir)
    p = pd.read_csv(run_dir / ("players_court.csv" if (run_dir / "players_court.csv").exists() else "players.csv"))
    cfg = json.load(open(run_dir / "run_config.json")) if (run_dir / "run_config.json").exists() else {}
    if cuts_frames is None and (run_dir / "cuts.json").exists():
        c = json.load(open(run_dir / "cuts.json"))         # 03c writes "cuts_frame", Hai's pipeline "cuts_frames"
        cuts_frames = c.get("cuts_frames", c.get("cuts_frame", []))
    p, info = assign_teams_general(p, video, cfg.get("court_corners"), cuts_frames, k, sample_every)
    p.to_csv(run_dir / "players.csv", index=False)
    json.dump(info, open(run_dir / "team_colours.json", "w"), indent=1)
    return p, info["groups"]

# In pipeline.ipynb, instead of assign_teams(...):
#     from general_teams import assign_teams_general
#     players, team_info = assign_teams_general(players, video_path, court_corners=None, cuts_frames=cuts)
if __name__ == "__main__":
    p, rep = assign(sys.argv[1], sys.argv[2])
    print(pd.DataFrame(rep).to_string(index=False)); print(p.team.value_counts().to_dict())
