"""Chronological game-level backtest + off-policy diagnostics for the CFB 27 Bayesian engine.

    CFB_DB=/path/to/coach_copy.db python3 -m cfb_coach.cfb_bayes.validate --out results_phase2

Opens the DB read-only. For every game g after the first MIN_TRAIN games (games = reconciled sessions in start
order) every model is trained ONLY on games < g and scored on game g (prequential; no future leakage). All
intervals are game-clustered bootstrap 95% intervals (games resampled with replacement).

Predictive accuracy on the plays that were actually called is reported separately from policy value. Policy value
is only estimated off-policy (self-normalised IPS) inside the logged policy's support, with propensity checks and
effective sample size; nothing here claims a policy is better unless the interval says so.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes import controls as ct
from cfb_coach.cfb_bayes import data as dm
from cfb_coach.cfb_bayes import experiments as ex
from cfb_coach.cfb_bayes import outcomes as oc
from cfb_coach.cfb_bayes import telemetry as tm
from cfb_coach.cfb_bayes.engine import HierarchicalBayesEngine, ctx_of
from cfb_coach.cfb_bayes.policy import HumanCompetePolicy

MIN_TRAIN = 3
BOOT = 1000
LOCAL_TZ = timezone(timedelta(hours=-5))   # cfb27_civil_calls.ts is the laptop's naive local time (ET)
BAYES = "Bayes hierarchical engine (new)"
M4 = "M4 EB situational + shrunk play/formation SOE (Phase-1 benchmark)"


# ------------------------------------------------------------------ metrics
def logloss(ps, ys):
    return -statistics.mean(y * math.log(p) + (1 - y) * math.log(1 - p) for p, y in zip(ps, ys))


def brier(ps, ys):
    return statistics.mean((p - y) ** 2 for p, y in zip(ps, ys))


def auc(ps, ys):
    pairs = sorted(zip(ps, ys))
    n1 = sum(ys)
    n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        r = (i + 1 + j) / 2
        rank_sum += r * sum(y for _, y in pairs[i:j])
        i = j
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(ps, ys, bins=10):
    b = defaultdict(list)
    for p, y in zip(ps, ys):
        b[min(bins - 1, int(p * bins))].append((p, y))
    return sum(len(v) / len(ps) * abs(statistics.mean(p for p, _ in v) - statistics.mean(y for _, y in v)) for v in b.values())


def cal_slope(ps, ys, iters=50):
    """(intercept, slope) of y ~ logistic(a + b*logit(p)) by Newton-Raphson. Slope 1 = well calibrated spread."""
    x = [math.log(p / (1 - p)) for p in ps]
    a, b = 0.0, 1.0
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for xi, yi in zip(x, ys):
            q = 1 / (1 + math.exp(-(a + b * xi)))
            w = q * (1 - q)
            ga += yi - q
            gb += (yi - q) * xi
            haa += w
            hab += w * xi
            hbb += w * xi * xi
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        a += (hbb * ga - hab * gb) / det
        b += (haa * gb - hab * ga) / det
    return a, b


def cal_bins(ps, ys, bins=8):
    b = defaultdict(list)
    for p, y in zip(ps, ys):
        b[min(bins - 1, int(p * bins))].append((p, y))
    return [{"bin": k, "n": len(v), "pred": round(statistics.mean(p for p, _ in v), 4),
             "obs": round(statistics.mean(y for _, y in v), 4)} for k, v in sorted(b.items())]


def boot_ci(games: list[str], per_game: dict[str, list], stat: Callable[[list], float | None], reps=BOOT, seed=11):
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        pick = [x for g in (rng.choice(games) for _ in games) for x in per_game[g]]
        if pick:
            v = stat(pick)
            if v is not None:
                vals.append(v)
    vals.sort()
    if not vals:
        return None
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]


# ------------------------------------------------------------------ live-call join (logged traces)
def join_live_calls(db_path: str, rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    con = dm.connect_ro(db_path)
    try:
        q = con.execute("SELECT id, ts, session_id, call_id, trace_json FROM cfb27_civil_calls WHERE side='offense' "
                        "AND session_id IS NOT NULL ORDER BY id").fetchall()
    except Exception:  # noqa: BLE001
        return {}
    calls = defaultdict(list)
    for cid, ts, sid, vid, tr in q:
        try:
            calls[sid].append((cid, datetime.fromisoformat(ts), vid, json.loads(tr) if tr else None))
        except (TypeError, ValueError):
            continue
    used, out = set(), {}
    for r in sorted(rows, key=lambda r: (r["session_id"], r["snap_seq"] or 0)):
        t = datetime.fromisoformat(r["ts"]).astimezone(LOCAL_TZ).replace(tzinfo=None)
        c = [x for x in calls.get(r["session_id"], []) if x[2] == r["setup_id"] and x[1] <= t and x[0] not in used]
        if c:
            used.add(c[-1][0])
            out[r["snap_id"]] = {"call_row": c[-1][0], "trace": c[-1][3]}
    return out


# ------------------------------------------------------------------ main backtest
def run(db_path: str, out_dir: str, *, min_train: int = MIN_TRAIN, reps: int = BOOT,
        reconcile: str = dm.DEFAULT_RECONCILE) -> dict[str, Any]:
    t_start = datetime.now()
    ds = dm.load(db_path, reconcile=reconcile)
    rows = dm.modelable(ds.obs)
    order = [g["game_id"] for g in ds.games]
    gidx = {g: i for i, g in enumerate(order)}
    live = join_live_calls(db_path, rows)
    for r in rows:
        j = live.get(r["snap_id"])
        r["trace"] = j["trace"] if j else None
        r["live_p"] = ct.live_coach_p(r["trace"]) if r["trace"] else None
    res: dict[str, Any] = {"db": os.path.basename(db_path), "generated": t_start.isoformat(timespec="seconds"),
                           "min_train_games": min_train, "bootstrap_reps": reps}
    if reconcile != dm.DEFAULT_RECONCILE:          # v1.0 output stays byte-identical
        res["reconcile_version"] = reconcile
    # ---------------- audit (phase 2 view)
    off = ds.obs
    res["audit"] = {
        "sessions": len(ds.sessions), "games_reconciled": len(ds.games), "merges": ds.merges, "notes": ds.notes,
        "games": [{**g, "game_idx": i, "env": "cpu" if g["opponent_id"] == "cpu" else "human"} for i, g in enumerate(ds.games)],
        "offense_snaps": len(off), "modelable_snaps": len(rows),
        "excluded": dict(Counter("no executed setup" if not o["setup_id"] else
                                 ("no success label" if o["success"] is None else "missing down/distance/yardline")
                                 for o in off if o not in rows)),
        "kinds": dict(Counter(o["kind"] for o in off)), "buckets": dict(Counter(o["bucket"] for o in rows)),
        "env_snaps": dict(Counter(o["env"] for o in rows)),
        "execution": dict(Counter(f"{o['executed_status']}|{o['executed_verification']}|{o['accepted']}" for o in off)),
        "rec_ne_exec": sum(1 for o in off if o["setup_id"] and o["recommended_id"] and o["recommended_id"] != o["setup_id"]),
        "yards_derived_td": sum(1 for o in off if o["yards_derived"]),
        "distinct_setups_called": len({o["setup_id"] for o in rows}),
        "live_calls_joined": sum(1 for r in rows if r["trace"]),
        "date_range_utc": [ds.games[0]["start"], ds.games[-1]["start"]] if ds.games else None,
    }
    # ---------------- prequential predictions
    names = ["M0 global rate", "M1 down-and-distance baseline", "M2 raw setup mean", "M3 raw base-play mean", M4,
             "M6 L2 logistic (situation, field, human, M4 effect)", BAYES, "Bayes + ebook situation claims (test)",
             "Existing live coach (logged utility)"]
    P = {n: [] for n in names}
    Y, G, ROWS = [], [], []
    dists, epas, to_base, cell_base = [], [], [], []
    engines = {}
    for gi, g in enumerate(order):
        if gi < min_train:
            continue
        tr = [r for r in rows if gidx[r["game_id"]] < gi]
        te = [r for r in rows if r["game_id"] == g]
        if not te or not tr:
            continue
        eng = HierarchicalBayesEngine().fit(tr)
        engc = HierarchicalBayesEngine(use_ebook_claims=True).fit(tr)
        engines[g] = eng
        fm = {"M0 global rate": ct.global_rate(tr), "M1 down-and-distance baseline": ct.down_distance(tr),
              "M2 raw setup mean": ct.raw_setup(tr), "M3 raw base-play mean": ct.raw_play(tr), M4: ct.eb_m4(tr),
              "M6 L2 logistic (situation, field, human, M4 effect)": ct.l2_logistic(tr)}
        marg = [0.0] * oc.NB
        for r in tr:
            if r["bucket"]:
                marg[oc.IDX[r["bucket"]]] += 1
        marg = [(m + 0.5) / (sum(marg) + 0.5 * oc.NB) for m in marg]
        mean_epa = statistics.mean(r["epa"] for r in tr if r["epa"] is not None)
        for r in te:
            c = ctx_of(r)
            pr = eng.predict(r["setup_id"], c)
            for n, f in fm.items():
                P[n].append(ct.clip(f(r)))
            P[BAYES].append(ct.clip(pr.p_success))
            P["Bayes + ebook situation claims (test)"].append(ct.clip(engc.predict(r["setup_id"], c).p_success))
            P["Existing live coach (logged utility)"].append(r["live_p"])
            Y.append(r["success"])
            G.append(g)
            ROWS.append(r)
            dists.append(pr.dist)
            epas.append((pr.exp_epa, mean_epa, r["epa"]))
            to_base.append(marg)
            cell_base.append(eng.cell_dist(cx.dist_cell(r["yardline"], r["down"])))
    games = sorted(set(G))
    res["test"] = {"snaps": len(Y), "games": len(games), "success_rate": round(statistics.mean(Y), 4)}
    # ---------------- success metrics + game-clustered CIs
    sm = {}
    base_ll = None
    for n in names:
        idx = [i for i, p in enumerate(P[n]) if p is not None]
        ps = [P[n][i] for i in idx]
        ys = [Y[i] for i in idx]
        per = defaultdict(list)
        for i in idx:
            per[G[i]].append((P[n][i], Y[i]))
        gs = sorted(per)
        if len(ps) < 2 or len(set(ys)) < 2:
            sm[n] = {"n": len(ps), "note": "no logged predictions for this model on the test games"}
            continue
        a, b = cal_slope(ps, ys)
        m = {"n": len(ps), "logloss": round(logloss(ps, ys), 4), "brier": round(brier(ps, ys), 4),
             "auc": round(auc(ps, ys) or float("nan"), 4), "ece": round(ece(ps, ys), 4),
             "cal_intercept": round(a, 3), "cal_slope": round(b, 3),
             "mean_pred": round(statistics.mean(ps), 4), "mean_obs": round(statistics.mean(ys), 4),
             "logloss_ci": boot_ci(gs, per, lambda v: logloss([p for p, _ in v], [y for _, y in v]), reps),
             "brier_ci": boot_ci(gs, per, lambda v: brier([p for p, _ in v], [y for _, y in v]), reps),
             "auc_ci": boot_ci(gs, per, lambda v: auc([p for p, _ in v], [y for _, y in v]), reps),
             "ece_ci": boot_ci(gs, per, lambda v: ece([p for p, _ in v], [y for _, y in v]), reps)}
        sm[n] = m
    # paired differences vs M4 (positive = better than M4), same rows only
    for n in names:
        idx = [i for i in range(len(Y)) if P[n][i] is not None and P[M4][i] is not None]
        if not idx or "logloss" not in sm[n]:
            continue
        per = defaultdict(list)
        for i in idx:
            l4 = -(Y[i] * math.log(P[M4][i]) + (1 - Y[i]) * math.log(1 - P[M4][i]))
            ln = -(Y[i] * math.log(P[n][i]) + (1 - Y[i]) * math.log(1 - P[n][i]))
            per[G[i]].append((l4 - ln, (P[M4][i] - Y[i]) ** 2 - (P[n][i] - Y[i]) ** 2))
        gs = sorted(per)
        allv = [x for g in gs for x in per[g]]
        sm[n]["d_logloss_vs_M4"] = round(statistics.mean(v[0] for v in allv), 4)
        sm[n]["d_logloss_vs_M4_ci"] = boot_ci(gs, per, lambda v: statistics.mean(x[0] for x in v), reps)
        sm[n]["d_brier_vs_M4"] = round(statistics.mean(v[1] for v in allv), 4)
        sm[n]["d_brier_vs_M4_ci"] = boot_ci(gs, per, lambda v: statistics.mean(x[1] for x in v), reps)
    res["success_models"] = sm
    res["calibration_bins"] = {n: cal_bins([p for p in P[n] if p is not None], [y for p, y in zip(P[n], Y) if p is not None])
                               for n in (BAYES, M4, "M1 down-and-distance baseline", "Existing live coach (logged utility)")
                               if any(p is not None for p in P[n])}
    # ---------------- success over expected by predicted tier (does the ranking carry signal?)
    soe = {}
    for n in (BAYES, M4):
        eff = [(P[n][i] - P["M1 down-and-distance baseline"][i], Y[i] - P["M1 down-and-distance baseline"][i], G[i]) for i in range(len(Y))]
        cut = sorted(e for e, _, _ in eff)
        t1, t2 = cut[len(cut) // 3], cut[2 * len(cut) // 3]
        tiers = {}
        for name, lo, hi in (("bottom third", -9, t1), ("middle third", t1, t2), ("top third", t2, 9)):
            per = defaultdict(list)
            for e, s, g in eff:
                if lo <= e < hi or (name == "top third" and e >= t2):
                    per[g].append(s)
            v = [x for g in per for x in per[g]]
            tiers[name] = {"n": len(v), "soe": round(statistics.mean(v), 4) if v else None,
                           "ci": boot_ci(sorted(per), per, lambda x: statistics.mean(x), reps)}
        soe[n] = tiers
    res["success_over_expected_by_predicted_tier"] = soe
    # ---------------- outcome distribution, turnover risk, provisional EPA
    def mlog(dist_list):
        v = [(-math.log(max(1e-9, d[oc.IDX[r["bucket"]]])), g) for d, r, g in zip(dist_list, ROWS, G) if r["bucket"]]
        per = defaultdict(list)
        for x, g in v:
            per[g].append(x)
        return {"n": len(v), "mlogloss": round(statistics.mean(x for x, _ in v), 4),
                "ci": boot_ci(sorted(per), per, lambda x: statistics.mean(x), reps)}
    def to_metrics(probs):
        v = [(pp, int(r["bucket"] == "turnover"), g) for pp, r, g in zip(probs, ROWS, G) if r["bucket"]]
        per = defaultdict(list)
        for pp, y, g in v:
            per[g].append((min(0.99, max(0.001, pp)), y))
        ps, ys = [min(0.99, max(0.001, pp)) for pp, _, _ in v], [y for _, y, _ in v]
        return {"n": len(v), "events": sum(ys), "mean_pred": round(statistics.mean(ps), 4), "obs_rate": round(statistics.mean(ys), 4),
                "brier": round(brier(ps, ys), 5), "logloss": round(logloss(ps, ys), 4),
                "auc": None if auc(ps, ys) is None else round(auc(ps, ys), 3),
                "logloss_ci": boot_ci(sorted(per), per, lambda x: logloss([p for p, _ in x], [y for _, y in x]), reps)}
    ti = oc.IDX["turnover"]
    res["outcome_distribution"] = {"bayes": mlog(dists), "global_marginal": mlog(to_base), "situation_cell": mlog(cell_base)}
    res["turnover_risk"] = {"bayes": to_metrics([d[ti] for d in dists]), "global_rate": to_metrics([b[ti] for b in to_base]),
                            "situation_cell": to_metrics([b[ti] for b in cell_base])}
    ev = [(a, b, c, g) for (a, b, c), g in zip(epas, G) if c is not None]
    per = defaultdict(list)
    for a, b, c, g in ev:
        per[g].append((a, b, c))
    def corr(v):
        xs, ys = [a for a, _, _ in v], [c for _, _, c in v]
        if len(xs) < 3 or statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
            return None
        return statistics.correlation(xs, ys)
    res["provisional_epa"] = {
        "label": "PROVISIONAL: generic EP surface, not calibrated to CFB 27",
        "n": len(ev), "realized_mean": round(statistics.mean(c for _, _, c, _ in ev), 4),
        "mae_bayes": round(statistics.mean(abs(a - c) for a, _, c, _ in ev), 4),
        "mae_train_mean": round(statistics.mean(abs(b - c) for _, b, c, _ in ev), 4),
        "corr_bayes": round(corr([(a, b, c) for a, b, c, _ in ev]) or float("nan"), 4),
        "corr_bayes_ci": boot_ci(sorted(per), per, corr, reps),
        "mean_pred_bayes": round(statistics.mean(a for a, _, _, _ in ev), 4)}
    # ---------------- CPU vs human transfer
    tr_res = []
    for g in games:
        if not g.startswith("") or ds.games[gidx[g]]["opponent_id"] == "cpu":
            continue
        tr_all = [r for r in rows if gidx[r["game_id"]] < gidx[g]]
        tr_cpu = [r for r in tr_all if r["env"] == "cpu"]
        te = [r for r in rows if r["game_id"] == g]
        if not tr_cpu or not te:
            continue
        e_all = HierarchicalBayesEngine().fit(tr_all)
        e_cpu = HierarchicalBayesEngine().fit(tr_cpu)
        ys = [r["success"] for r in te]
        tr_res.append({"game": g, "opponent": ds.games[gidx[g]]["opponent_id"], "n": len(te),
                       "logloss_all_prior": round(logloss([ct.clip(e_all.predict(r["setup_id"], ctx_of(r)).p_success) for r in te], ys), 4),
                       "logloss_cpu_only_prior": round(logloss([ct.clip(e_cpu.predict(r["setup_id"], ctx_of(r)).p_success) for r in te], ys), 4),
                       "obs": round(statistics.mean(ys), 3)})
    full = HierarchicalBayesEngine().fit(rows)
    fullc = HierarchicalBayesEngine(use_ebook_claims=True).fit(rows)
    claim_lv = next(lv for lv in fullc.levels if lv.name == "ebook_situation_claim")
    res["cpu_human"] = {"human_game_transfer": tr_res, "full_fit_hyper": full.hyper(),
                        "env_level_logit": {k: [round(e_, 4), n_] for lv in full.levels if lv.name == "env"
                                            for k in lv.sums for e_, n_ in [lv.effect(k)]},
                        "by_env": {e: {"n": sum(1 for r in rows if r["env"] == e),
                                       "success": round(statistics.mean(r["success"] for r in rows if r["env"] == e), 4)}
                                   for e in ("cpu", "human")}}
    res["ebook_claims"] = {"situation_claim_effect_full_fit_logit": {k: [round(e_, 4), n_] for k in claim_lv.sums for e_, n_ in [claim_lv.effect(k)]},
                           "claim_level_k": round(claim_lv.k, 1),
                           "coverage_seen_snaps": sum(1 for o in off if o.get("coverage_seen")),
                           "coverage_claims": ("not testable yet: no snap carries a PRE-snap shell observation; the "
                                               f"{sum(1 for o in off if o.get('coverage_seen'))} offensive snaps with an optional post-snap "
                                               "coverage tag are too few and are outcome-adjacent, so coverage claims stay at zero weight")}
    # ---------------- off-policy diagnostics
    res["ope"] = ope(rows, engines, ds, reps)
    # ---------------- experiment queue from the full data
    q = ex.build_queue(full, rows)
    res["queue_top"] = [{k: it.get(k) for k in ("exp_id", "type", "title", "priority", "expected_info_gain_nats", "status")}
                        for it in q["items"][:10]]
    res["elapsed_s"] = round((datetime.now() - t_start).total_seconds(), 1)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, "backtest_phase2.json").write_text(json.dumps(res, indent=1, default=str))
    Path(out_dir, "cpu_experiment_queue.json").write_text(ex.dumps(q))
    Path(out_dir, "engine_hyper_full.json").write_text(json.dumps(full.hyper(), indent=1))
    preds_dump = [{"game": g, "y": y, **{n: (None if P[n][i] is None else round(P[n][i], 4)) for n in names}}
                  for i, (g, y) in enumerate(zip(G, Y))]
    Path(out_dir, "prequential_predictions.json").write_text(json.dumps(preds_dump))
    return res


def ope(rows, engines, ds, reps):
    """Propensity checks, support and SNIPS inside the logged support for the human-compete policy."""
    pol = HumanCompetePolicy()
    out: dict[str, Any] = {}
    logged = [r for r in rows if r.get("trace") and r["game_id"] in engines]
    chk = Counter()
    recs = []
    support_mass = []
    agree = 0
    for r in logged:
        tr = r["trace"]
        mix = tr.get("mix") if isinstance(tr.get("mix"), dict) else None
        sv = {"mix": mix, "variant_id": r["setup_id"]}
        p_log = tm.live_propensity(sv)
        if not mix or not mix.get("pool"):
            chk["no_pool_logged"] += 1
            continue
        pool = [k for k, _ in mix["pool"]]
        chk["pool_logged"] += 1
        drawn = (mix.get("sibling_mix") or {}).get("play_drawn") or r["setup_id"]
        chk["executed_in_pool" if drawn in pool else "executed_outside_pool"] += 1
        chk["family_draw_logged" if mix.get("p_run") is not None else "family_draw_missing"] += 1
        if p_log is None:
            chk["propensity_uncomputable"] += 1
            continue
        cands = [c for c in (tr.get("candidates") or []) if c]
        eng = engines[r["game_id"]]
        cands = [c for c in cands if c in eng.kb.setups] or pool
        dec = pol.decide(eng, cands, ctx_of(r), (), rng=random.Random(r["snap_id"]))
        mass = sum(dec.prob(a) for a in pool)
        support_mass.append(mass)
        if dec.chosen == r["setup_id"]:
            agree += 1
        # restricted target: the same policy renormalised over the logged pool (family + sibling draws held fixed)
        sub = {a: dec.prob(a) for a in pool}
        if sum(sub.values()) <= 0:
            preds = {a: eng.predict(a, ctx_of(r)) for a in pool if a in eng.kb.setups}
            sc = {a: p.utility - pol.kappa * p.sd_utility for a, p in preds.items()}
            m = max(sc.values())
            sub = {a: math.exp((v - m) / 0.12) for a, v in sc.items()}
        z = sum(sub.values())
        pw = {k: float(w) for k, w in mix["pool"]}
        zl = sum(pw.values())
        if drawn not in sub or drawn not in pw:
            continue
        w = (sub[drawn] / z) / (pw[drawn] / zl)
        recs.append((r["game_id"], w, r["success"], r["epa"]))
    out["checks"] = dict(chk)
    out["n_logged_snaps"] = len(logged)
    out["standing_attestation"] = ("every executed setup equals the recommendation (attested by default): overrides "
                                   "cannot be distinguished from compliance in historical logs")
    out["seeded_sampler"] = ("live picks are a seeded draw (hash of session, call count, situation): pseudo-random with "
                             "respect to outcomes, but the logged pool weights cannot be independently replayed")
    if support_mass:
        sm = sorted(support_mass)
        out["full_policy_support"] = {"mean_mass_on_logged_pool": round(statistics.mean(sm), 4),
                                      "median": round(sm[len(sm) // 2], 4),
                                      "share_snaps_mass_lt_0.5": round(sum(1 for x in sm if x < 0.5) / len(sm), 3),
                                      "agreement_with_live_pick": round(agree / len(sm), 4)}
    if recs:
        ws = [w for _, w, _, _ in recs]
        num = sum(w * y for _, w, y, _ in recs)
        den = sum(ws)
        per = defaultdict(list)
        for g, w, y, e in recs:
            per[g].append((w, y))
        gs = sorted(per)
        def snips(v):
            d = sum(w for w, _ in v)
            return sum(w * y for w, y in v) / d if d else None
        logged_y = defaultdict(list)
        for g, _, y, _ in recs:
            logged_y[g].append(y)
        diff_per = {g: [(w, y) for w, y in per[g]] for g in gs}
        def diff(v):
            d = sum(w for w, _ in v)
            return (sum(w * y for w, y in v) / d - statistics.mean(y for _, y in v)) if d else None
        out["restricted_snips"] = {
            "n": len(recs), "ess": round(den * den / sum(w * w for w in ws), 1), "max_weight": round(max(ws), 2),
            "target_success": round(num / den, 4), "target_ci": boot_ci(gs, per, snips, reps),
            "logged_success": round(statistics.mean(y for _, _, y, _ in recs), 4),
            "logged_ci": boot_ci(gs, logged_y, lambda v: statistics.mean(v), reps),
            "diff": round(num / den - statistics.mean(y for _, _, y, _ in recs), 4),
            "diff_ci": boot_ci(gs, diff_per, diff, reps)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=os.environ.get("CFB_DB"), help="coach.db COPY (opened read-only); env CFB_DB")
    ap.add_argument("--out", default="results_phase2")
    ap.add_argument("--min-train", type=int, default=MIN_TRAIN)
    ap.add_argument("--reps", type=int, default=BOOT)
    ap.add_argument("--reconcile", choices=dm.RECONCILE_VERSIONS, default=dm.DEFAULT_RECONCILE,
                    help="game reconciliation: v1.0 (frozen default) or the v1.1 amendment")
    a = ap.parse_args(argv)
    if not a.db:
        raise SystemExit("pass --db or set CFB_DB to a coach.db copy")
    res = run(a.db, a.out, min_train=a.min_train, reps=a.reps, reconcile=a.reconcile)
    for n, m in res["success_models"].items():
        if "logloss" not in m:
            print(f"{n[:58]:58s} n={m['n']}  (no logged predictions)")
            continue
        print(f"{n[:58]:58s} n={m['n']:4d} LL={m['logloss']:.4f} {m['logloss_ci']} Brier={m['brier']:.4f} AUC={m['auc']} "
              f"ECE={m['ece']:.3f} slope={m['cal_slope']} dLL_vs_M4={m['d_logloss_vs_M4']} {m['d_logloss_vs_M4_ci']}")
    print(json.dumps(res["ope"], indent=1)[:1500])
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
