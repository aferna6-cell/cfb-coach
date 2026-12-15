"""Chronological game-level validation of D0-D5 (prequential: fit on games < g, score every snap of game g).

    python3 -m cfb_coach.cfb_def_bayes.validate --db /path/to/copy.db --out out_dir [--min-train 1]

Opens the DB read-only. Human games only (CFB 27 defense is logged vs human opponents). Reconciliation = the
defensive v2 rule (data.reconcile_v2). Intervals: game-clustered bootstrap (few clusters — wide and unstable by
construction) AND snap-level bootstrap; both are reported, neither is a substitute for prospective data.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any, Callable, Sequence

from cfb_coach.cfb_def_bayes import data as dm
from cfb_coach.cfb_def_bayes import models as mm

BOOT = 2000
MODEL_ORDER = ("D0", "D1", "D2", "D3", "D4", "D5")


def logloss(ps, ys):
    return -sum(y * math.log(mm.clip(p)) + (1 - y) * math.log(1 - mm.clip(p)) for p, y in zip(ps, ys)) / len(ys)


def brier(ps, ys):
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ys)


def auc(ps, ys):
    pos = [p for p, y in zip(ps, ys) if y]
    neg = [p for p, y in zip(ps, ys) if not y]
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return s / (len(pos) * len(neg))


def calibration(ps, ys):
    """Logistic recalibration y ~ a + b*logit(p): (intercept a, slope b). None when degenerate."""
    z = [mm.logit(p) for p in ps]
    if max(z) - min(z) < 1e-6:
        r = mm.map_logit([[1.0] for _ in z], ys, [10.0], z)
        return r["beta"][0], None
    r = mm.map_logit([[1.0, zi] for zi in z], ys, [10.0, 10.0])
    return r["beta"][0], r["beta"][1]


def ece(ps, ys, bins=5):
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(ps) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            tot += len(idx) * abs(sum(ps[i] for i in idx) / len(idx) - sum(ys[i] for i in idx) / len(idx))
    return tot / len(ps)


def metrics(ps, ys) -> dict[str, Any]:
    a, b = calibration(ps, ys)
    return {"n": len(ys), "logloss": logloss(ps, ys), "brier": brier(ps, ys), "auc": auc(ps, ys),
            "cal_intercept": a, "cal_slope": b, "ece": ece(ps, ys), "mean_p": sum(ps) / len(ps),
            "obs_rate": sum(ys) / len(ys)}


def _pct(v: list[float], q: float) -> float:
    v = sorted(v)
    i = (len(v) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def boot(units: list[list[int]], stat: Callable[[list[int]], float | None], reps: int = BOOT, seed: int = 27):
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        idx = [i for _ in units for i in units[rng.randrange(len(units))]]
        v = stat(idx)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            out.append(v)
    return (_pct(out, 0.025), _pct(out, 0.975)) if len(out) > 20 else (None, None)


def human_games(ds: dm.DefDataset) -> list[str]:
    return [g["game_id"] for g in ds.games if g["env"] == "human" and g["def_snaps"] > 0]


def prequential(ds: dm.DefDataset, *, min_train: int = 1, models: Sequence[str] = MODEL_ORDER) -> list[dict[str, Any]]:
    obs = dm.modelable(ds.obs)
    gs = human_games(ds)
    rows = []
    for k in range(min_train, len(gs)):
        train = [o for o in obs if o["game_id"] in gs[:k]]
        test = [o for o in obs if o["game_id"] == gs[k]]
        fitted = {m: mm.MODELS[m]().fit(train) for m in models}
        for o in test:
            rows.append({"snap_id": o["snap_id"], "game_id": gs[k], "fold": k, "y": o["success"],
                         "n_train": len(train), **{m: fitted[m].predict(o) for m in models}})
    return rows


def summarize(rows: list[dict[str, Any]], models: Sequence[str] = MODEL_ORDER, reps: int = BOOT) -> dict[str, Any]:
    ys = [r["y"] for r in rows]
    games = sorted({r["game_id"] for r in rows}, key=lambda g: min(r["fold"] for r in rows if r["game_id"] == g))
    gunits = [[i for i, r in enumerate(rows) if r["game_id"] == g] for g in games]
    sunits = [[i] for i in range(len(rows))]
    out: dict[str, Any] = {"n_snaps": len(rows), "n_games": len(games), "models": {}}
    for m in models:
        ps = [r[m] for r in rows]
        res = metrics(ps, ys)
        ll = lambda idx, m=m: logloss([rows[i][m] for i in idx], [rows[i]["y"] for i in idx])  # noqa: E731
        dll = lambda idx, m=m: (logloss([rows[i][m] for i in idx], [rows[i]["y"] for i in idx])  # noqa: E731
                                - logloss([rows[i]["D0"] for i in idx], [rows[i]["y"] for i in idx]))

        def slope(idx, m=m):
            try:
                return calibration([rows[i][m] for i in idx], [rows[i]["y"] for i in idx])[1]
            except Exception:  # noqa: BLE001
                return None

        def au(idx, m=m):
            return auc([rows[i][m] for i in idx], [rows[i]["y"] for i in idx])
        res["logloss_ci_game"] = boot(gunits, ll, reps)
        res["logloss_ci_snap"] = boot(sunits, ll, reps)
        res["brier_ci_snap"] = boot(sunits, lambda idx, m=m: brier([rows[i][m] for i in idx], [rows[i]["y"] for i in idx]), reps)
        res["auc_ci_snap"] = boot(sunits, au, reps)
        res["cal_slope_ci_snap"] = boot(sunits, slope, max(200, reps // 5))
        if m != "D0" and "D0" in models:
            res["dLL_vs_D0"] = ll(list(range(len(rows)))) - logloss([r["D0"] for r in rows], ys)
            res["dLL_vs_D0_ci_game"] = boot(gunits, dll, reps)
            res["dLL_vs_D0_ci_snap"] = boot(sunits, dll, reps)
        res["per_game_logloss"] = {g: logloss([rows[i][m] for i in u], [rows[i]["y"] for i in u]) for g, u in zip(games, gunits)}
        out["models"][m] = res
    return out


def run(db: str, out_dir: str | None = None, *, min_train: int = 1, reps: int = BOOT) -> dict[str, Any]:
    ds = dm.load(db)
    rows = prequential(ds, min_train=min_train)
    res = {"protocol": "CFB27-DEF-P1-EVAL v1.0 (retrospective chronological replay; NOT prospective)",
           "min_train": min_train, "summary": summarize(rows, reps=reps)}
    if out_dir:
        import os
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"def_prequential_min{min_train}.json"), "w") as f:
            json.dump({"rows": rows, **res}, f, indent=1, default=str)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-train", type=int, default=1)
    ap.add_argument("--reps", type=int, default=BOOT)
    a = ap.parse_args(argv)
    res = run(a.db, a.out, min_train=a.min_train, reps=a.reps)
    for m, x in res["summary"]["models"].items():
        print(f"{m}: LL {x['logloss']:.4f} Brier {x['brier']:.4f} AUC {x['auc']} slope {x['cal_slope']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
