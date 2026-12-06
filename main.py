"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of at most 10 game ids to /output/<id>.out: the games under
25,000 total visits expected to pass 100,000 visits within the 30 days
after the snapshot, likeliest first. An empty list is a valid answer and
is what the program writes when the snapshot looks like a week in which
nothing breaks out.

Method: a gradient-boosted tree ensemble, fitted on the contest's twelve
public practice snapshots, scores every eligible game with a breakout
probability from its last fourteen days of visits (recent rates, growth,
acceleration, spikiness, consistency), its favorites share and average
session length (staying power), its age, and the distance it still has to
climb. A platform-drift feature summarises the whole snapshot's week.
The probabilities are turned into a list by expected contest score: for
each list length 0..10 the program averages the contest's DCG-style score
over outcome sets simulated from its own probabilities and keeps the best
length, so quiet weeks get short lists and dead weeks get an empty one.

Standard library only, deterministic, no network.
"""

import json
import math
import os
import random
import sys

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
with open(MODEL_PATH, "r", encoding="utf-8") as fh:
    MODEL = json.load(fh)

WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
# DEN[k][t]: the score denominator for a list of length k when the week
# has t breakouts (t already capped at 10).
DEN = [[sum(WEIGHTS[: max(k, min(t, 10))]) for t in range(11)] for k in range(11)]


def platform_drift(games):
    """Median log growth (last 7 days vs the 7 before) of established games."""
    vals = []
    for g in games:
        if g["visits"] >= 25000:
            d = [float(x) for x in g["daily_visits"]]
            n = len(d)
            last7 = sum(d[-7:]) / min(7, n)
            head = d[: max(1, n - 7)]
            first7 = sum(head) / len(head)
            vals.append(math.log((last7 + 5.0) / (first7 + 5.0)))
    if not vals:
        return 0.0
    vals.sort()
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def game_features(g, plat):
    """The 24 features the ensemble was fitted on, in the fitted order."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    last1 = d[-1]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / min(7, n)
    head = d[: max(1, n - 7)]
    first7 = sum(head) / len(head)
    # least-squares slope of log1p(daily) against the day index
    xs_mean = (n - 1) / 2.0
    ys = [math.log1p(x) for x in d]
    ys_mean = sum(ys) / n
    num = sum((i - xs_mean) * (y - ys_mean) for i, y in enumerate(ys))
    den = sum((i - xs_mean) ** 2 for i in range(n))
    slope = num / den if den else 0.0
    growth = math.log((last7 + 5.0) / (first7 + 5.0))
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else last3
    accel = math.log((last3 + 5.0) / (prev3 + 5.0))
    tail = d[-7:]
    s7 = sum(tail)
    spike = (max(tail) / s7) if s7 > 0 else 1.0
    if last7 > 0:
        var = sum((x - last7) ** 2 for x in tail) / len(tail)
        cv = math.sqrt(var) / last7
        consist = sum(1 for x in tail if x >= 0.5 * last7) / len(tail)
    else:
        cv = 0.0
        consist = 0.0
    fav = float(g["favorites"]) / max(visits, 1.0)
    sess = float(g["avg_session_min"])
    age = float(g["days_since_release"])
    need = max(100000.0 - visits, 1.0)
    return [
        math.log10(visits + 1.0),
        math.log1p(last1),
        math.log1p(last3),
        math.log1p(last7),
        growth,
        slope * 10.0,
        accel,
        spike,
        cv,
        consist,
        fav,
        sess,
        math.log10(age + 1.0),
        math.log10(need / max(last7, 1.0)),
        math.log1p(last7) * growth,
        fav * max(growth, 0.0),
        plat,
        1.0 if age <= 14 else 0.0,
        fav * sess,
        last1 / max(max(d), 1.0),
        sum(1 for x in tail if x > 0) / len(tail),
        math.log1p(last3) - math.log1p(last7),
        sess * max(growth, 0.0),
        math.log10(need / max(last3, 1.0)),
    ]


def bin_index(edges, x):
    """np.searchsorted(edges, x, side='left') by hand."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def tree_value(node, xb):
    """Walk one fitted tree (nested lists) down to its leaf value."""
    while node[0] == 1:
        node = node[3] if xb[node[1]] <= node[2] else node[4]
    return node[1]


def predict_probs(feat_rows):
    """Average breakout probability over the fitted ensemble members."""
    totals = [0.0] * len(feat_rows)
    for member in MODEL["members"]:
        edges = member["edges"]
        binned = [
            [bin_index(edges[f], row[f]) for f in range(len(row))]
            for row in feat_rows
        ]
        lr = member["lr"]
        for i, xb in enumerate(binned):
            f_score = member["base"]
            for tree in member["trees"]:
                f_score += lr * tree_value(tree, xb)
            totals[i] += 1.0 / (1.0 + math.exp(-f_score))
    m = float(len(MODEL["members"]))
    return [t / m for t in totals]


def choose_list(probs, ids, sims=600, seed=20261206):
    """Pick the list length 0..10 with the best expected contest score.

    Outcome sets are simulated from the model's own probabilities with a
    fixed seed, so the choice is deterministic. Length 0 (an empty list)
    wins exactly when the week looks dead enough that naming anything is
    more likely to hurt than to help.
    """
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    cand = [ids[i] for i in order]
    top = cand[:10]
    top_set = set(top)
    rng = random.Random(seed)
    exp_score = [0.0] * 11
    for _ in range(sims):
        hits = []
        total = 0
        for j, pj in enumerate(probs):
            if rng.random() < pj:
                total += 1
                if ids[j] in top_set:
                    hits.append(ids[j])
        hit_rank = [1 if t in hits else 0 for t in top]
        tcap = min(total, 10)
        exp_score[0] += 1.0 if total == 0 else 0.0
        num = 0.0
        for k in range(1, 11):
            if k <= len(top) and hit_rank[k - 1]:
                num += WEIGHTS[k - 1]
            if k <= len(top):
                exp_score[k] += num / DEN[k][tcap]
    best_k = max(range(0, min(10, len(top)) + 1), key=lambda k: exp_score[k])
    return top[:best_k]


def rank_snapshot(snap):
    games = snap["games"]
    plat = platform_drift(games)
    rows, ids = [], []
    for g in games:
        if g["visits"] < 25000:
            rows.append(game_features(g, plat))
            ids.append(g["id"])
    if not rows:
        return []
    probs = predict_probs(rows)
    return choose_list(probs, ids)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
