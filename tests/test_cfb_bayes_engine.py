"""Phase 2 Bayesian engine (cfb_coach.cfb_bayes): math, outcomes, policies, queue. Synthetic data only."""
from __future__ import annotations

import math
import random

import pytest

from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes import experiments as ex
from cfb_coach.cfb_bayes import hier
from cfb_coach.cfb_bayes import kb as kbm
from cfb_coach.cfb_bayes import outcomes as oc
from cfb_coach.cfb_bayes.engine import HierarchicalBayesEngine, PlayTree, node_path
from cfb_coach.cfb_bayes.policy import AdaptationDetector, CpuLabPolicy, HumanCompetePolicy
from cfb_coach.cfb_scheme import book as bk


@pytest.fixture(scope="module")
def kb():
    return kbm.load()


def _setups(kb, family=None, n=None):
    out = [s for s in kb.setups.values() if family is None or s.family == family]
    return out[:n] if n else out


def obs(setup, success, *, down=1, distance=10, yardline=35, env="cpu", bucket=None, yards=None, opp=None):
    if bucket is None:
        bucket = "medium" if success else "zero"
    if yards is None:
        yards = {"medium": 7, "zero": 0, "td": 20, "turnover": None, "short": 2, "long": 15, "sack": -7}.get(bucket, 3)
    return {"setup_id": setup.setup_id, "success": success, "down": down, "distance": distance, "yardline": yardline,
            "env": env, "bucket": bucket, "yards": yards, "opponent_id": opp or ("cpu" if env == "cpu" else "cfb27civ_x"),
            "formation": setup.formation, "play": setup.base_play}


# ------------------------------------------------------------------ knowledge base
def test_kb_has_every_book_setup_with_unique_ids_and_unchanged_content(kb):
    books = bk.load()
    assert len(kb) == bk.EXPECTED_VARIANTS == 267
    assert len({s.setup_id for s in kb.setups.values()}) == 267
    for v in books.variants:
        s = kb.get(v.variant_id)
        assert (s.formation, s.base_play, s.family) == (v.formation, v.base_play, v.play_family)
        assert s.adjustments == tuple(str(a.get("guide_text") or "") for a in v.adjustments)
        assert s.reads == v.guide_tips
        assert s.claimed_coverages == tuple(v.coverage_tags)
    assert len(kb.defense_calls) == bk.EXPECTED_DEFENSE_CALLS
    gun = [s for s in kb.setups.values() if s.formation.startswith("Gun")]
    assert gun and all(s.shotgun_index is not None for s in gun)


def test_coverage_claim_is_none_without_an_observed_shell(kb):
    s = next(s for s in kb.setups.values() if s.claimed_coverages)
    assert kbm.coverage_claim_hit(s, None) is None


# ------------------------------------------------------------------ outcome coding
@pytest.mark.parametrize("result,yards,down,dist,bucket,succ", [
    ("+7", 7, 1, 10, "medium", 1), ("+3", 3, 1, 10, "short", 0), ("incomplete", None, 2, 5, "zero", 0),
    ("td", None, 1, 10, "td", 1), ("int", None, 3, 4, "turnover", 0), ("sack", -6, 2, 8, "sack", 0),
    ("-2", -2, 1, 10, "negative", 0), ("+25", 25, 3, 20, "explosive", 1), ("+12", 12, 3, 15, "long", 0)])
def test_outcome_buckets_and_success_rule(result, yards, down, dist, bucket, succ):
    k = oc.kind_of(result)
    y = yards if yards is not None else (0 if k == "incomplete" else None)
    assert oc.bucket_of(k, y) == bucket
    assert oc.success_of(k, y, down, dist) == succ


def test_unknown_outcome_is_never_guessed():
    assert oc.bucket_of("gain", None) is None
    assert oc.success_of("other", 5, 1, 10) is None
    assert oc.epa_after(None, 10, 25, "gain", 5) is None


def test_provisional_epa_signs():
    assert oc.epa_after(1, 10, 50, "td", None) > 3
    assert oc.epa_after(1, 10, 50, "int", None) < -2
    assert oc.epa_after(3, 2, 50, "gain", 5) > 0 > oc.epa_after(3, 8, 50, "gain", 1)


# ------------------------------------------------------------------ shrinkage primitives
def test_map_lambda_shrinks_more_when_groups_agree():
    rng = random.Random(1)
    same = [(rng.gauss(0, 0.2) * 20 * 0.24, 20 * 0.24) for _ in range(30)]
    diff = [((1.2 if i % 2 else -1.2) * 20 * 0.24, 20 * 0.24) for i in range(30)]
    k_same = hier.map_lambda(same, 0.24, k0=25)[1]
    k_diff = hier.map_lambda(diff, 0.24, k0=25)[1]
    assert k_same > 50 > k_diff


def test_mom_k_reference_estimator():
    assert hier.mom_k([(0.0, 10), (0.0, 10)], 0.24)[0] == hier.K_MAX
    assert hier.mom_k([(8.0, 10), (-8.0, 10), (8.0, 10), (-8.0, 10)], 0.24)[0] < 5


def test_eb_alpha_prefers_large_concentration_for_homogeneous_groups():
    parent = [0.25, 0.25, 0.25, 0.25]
    homo = [([5, 5, 5, 5], parent)] * 20
    hetero = [([20, 0, 0, 0], parent), ([0, 20, 0, 0], parent), ([0, 0, 20, 0], parent), ([0, 0, 0, 20], parent)] * 5
    assert hier.eb_alpha(homo) > hier.eb_alpha(hetero)


# ------------------------------------------------------------------ exact play tree (no double counting)
def test_single_chain_posterior_matches_closed_form(kb):
    s = _setups(kb, n=1)[0]
    t = PlayTree(kb)
    t.wbar = 0.25
    t.k = {lv: 100.0 for lv in t.k}
    for _ in range(40):
        t.add(s.setup_id, "cpu", 0.5 * 0.25, 0.25)            # working logit residual m = 0.5
    W = 40 * 0.25
    prior_var = sum(t.tau2(lv) for lv in t.k)
    mean, var = t.effect(s, "cpu")
    assert mean == pytest.approx(0.5 * prior_var / (prior_var + 1 / W), rel=1e-6)
    assert var == pytest.approx(1 / (1 / prior_var + W), rel=1e-6)


def test_unseen_sibling_inherits_play_posterior_with_more_variance(kb):
    play = next(p for p in {(s.formation, s.base_play) for s in kb.setups.values()}
                if len([s for s in kb.setups.values() if (s.formation, s.base_play) == p]) >= 2)
    a, b = [s for s in kb.setups.values() if (s.formation, s.base_play) == play][:2]
    t = PlayTree(kb)
    for _ in range(30):
        t.add(a.setup_id, "cpu", 0.2, 0.24)
    ma, va = t.effect(a, "cpu")
    mb, vb = t.effect(b, "cpu")
    mp, vp = t.node(("play",) + a.keys[2])
    assert 0 < mb < ma
    assert mb == pytest.approx(mp)
    assert vb > va
    assert vb == pytest.approx(vp + t.tau2("setup") + t.tau2("env"))


def test_env_leaves_are_separate_but_share_the_setup_prior(kb):
    s = _setups(kb, n=1)[0]
    t = PlayTree(kb)
    for _ in range(30):
        t.add(s.setup_id, "cpu", 0.24, 0.24)          # CPU: strongly positive
    m_cpu, _ = t.effect(s, "cpu")
    m_hum, v_hum = t.effect(s, "human")               # no human data: borrows the shared setup posterior only
    m_set, v_set = t.node(("setup", s.setup_id))
    assert m_hum == pytest.approx(m_set)
    assert m_cpu > m_hum > 0
    assert v_hum == pytest.approx(v_set + t.tau2("env"))


# ------------------------------------------------------------------ engine: fit, uncertainty, distributions, updates
def _synthetic(kb, n_good=60, n_bad=60, seed=3):
    rng = random.Random(seed)
    passes = _setups(kb, "pass")
    good = passes[0]
    bad = next(s for s in passes if s.formation != good.formation)
    rows = []
    for _ in range(n_good):
        rows.append(obs(good, int(rng.random() < 0.85)))
    for _ in range(n_bad):
        rows.append(obs(bad, int(rng.random() < 0.35)))
    for s in _setups(kb, "run", 5):
        for _ in range(10):
            ok = rng.random() < 0.6
            rows.append(obs(s, int(ok), bucket="short" if ok else "negative", yards=4 if ok else -2))
    return rows, good, bad


def test_engine_ranks_the_better_setup_and_reports_uncertainty(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    c = cx.Ctx(1, 10, 35)
    pg, pb = e.predict(good.setup_id, c), e.predict(bad.setup_id, c)
    assert pg.p_success > pb.p_success
    assert 0.35 < pb.p_success < pg.p_success < 0.85          # shrunk toward the baseline, not raw
    unseen = next(s for s in kb.setups.values() if s.family == "rpo")
    assert e.predict(unseen.setup_id, c).sd_success > pg.sd_success
    lo, hi = pg.ci90
    assert lo < pg.p_success < hi


def test_outcome_distribution_is_a_distribution_and_situation_aware(kb):
    rows, good, _ = _synthetic(kb)
    rng = random.Random(9)
    for _ in range(60):
        rows.append(obs(good, 1, yardline=88, bucket="td", yards=12) if rng.random() < 0.5 else obs(good, 0, yardline=88))
    e = HierarchicalBayesEngine(kb).fit(rows)
    d_own = e.predict(good.setup_id, cx.Ctx(1, 10, 30)).dist
    d_rz = e.predict(good.setup_id, cx.Ctx(1, 10, 88)).dist
    for d in (d_own, d_rz):
        assert len(d) == oc.NB and abs(sum(d) - 1) < 1e-9 and min(d) > 0
    assert d_rz[oc.IDX["td"]] > d_own[oc.IDX["td"]]
    run = _setups(kb, "run", 1)[0]
    assert e.predict(run.setup_id, cx.Ctx(1, 10, 30)).p("sack") < e.predict(good.setup_id, cx.Ctx(1, 10, 30)).p("sack")


def test_cpu_and_human_estimates_are_separate(kb):
    rows, good, _ = _synthetic(kb)
    rows += [obs(good, 0, env="human") for _ in range(40)]
    e = HierarchicalBayesEngine(kb).fit(rows)
    assert e.predict(good.setup_id, cx.Ctx(1, 10, 35, env="cpu")).p_success > \
        e.predict(good.setup_id, cx.Ctx(1, 10, 35, env="human")).p_success


def test_incremental_update_moves_the_posterior_and_rejects_unusable_snaps(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    c = cx.Ctx(1, 10, 35)
    before = e.predict(bad.setup_id, c).p_success
    n0 = e.n
    for _ in range(25):
        assert e.update(obs(bad, 1))
    assert e.predict(bad.setup_id, c).p_success > before
    assert e.n == n0 + 25
    assert e.update({"setup_id": "not_in_book", "success": 1, "down": 1, "distance": 10, "yardline": 30}) is False
    assert e.update({"setup_id": bad.setup_id, "success": None, "down": 1, "distance": 10, "yardline": 30}) is False


def test_protect_state_penalises_turnover_risk(kb):
    rows, good, _ = _synthetic(kb)
    rows += [obs(good, 0, bucket="turnover", yards=None) for _ in range(15)]
    e = HierarchicalBayesEngine(kb).fit(rows)
    normal = e.predict(good.setup_id, cx.Ctx(2, 7, 50, quarter=2, score_us=14, score_them=7)).utility
    protect = e.predict(good.setup_id, cx.Ctx(2, 7, 50, quarter=4, score_us=14, score_them=7)).utility
    assert protect < normal


def test_empty_engine_still_predicts(kb):
    e = HierarchicalBayesEngine(kb).fit([])
    p = e.predict(_setups(kb, n=1)[0].setup_id, cx.Ctx(1, 10, 25))
    assert 0 < p.p_success < 1 and abs(sum(p.dist) - 1) < 1e-9


# ------------------------------------------------------------------ policies
def test_ttts_splits_between_leader_and_challenger(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    pol = CpuLabPolicy(floor=10.0)
    preds = e.rank([good.setup_id, bad.setup_id], cx.Ctx(1, 10, 35))
    probs, p1 = pol.ttts(preds, random.Random(1))
    if min(p1.values()) > 0:
        assert probs[good.setup_id] == pytest.approx(0.5, abs=1e-9)
    assert abs(sum(probs.values()) - 1) < 1e-9


def test_cpu_lab_respects_viability_floor_and_queue(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    cands = [s.setup_id for s in kb.setups.values()]
    pol = CpuLabPolicy(floor=0.15)
    d = pol.decide(e, cands, cx.Ctx(1, 10, 35), rng=random.Random(2))
    best = max(r["utility"] for r in d.table)
    assert all(e.predict(k, cx.Ctx(1, 10, 35)).utility >= best - 0.15 - 1e-9 for k in d.probs)
    assert abs(sum(d.probs.values()) - 1) < 1e-9 and d.chosen in d.probs
    arm = d.table[-1]["setup_id"]
    dq = pol.decide(e, cands, cx.Ctx(1, 10, 35), rng=random.Random(2), queue_arms=[arm])
    assert dq.prob(arm) >= pol.queue_mix - 1e-9
    hl = pol.decide(e, cands, cx.Ctx(4, 2, 60), rng=random.Random(2), queue_arms=[arm])
    assert hl.meta["high_leverage"] and hl.meta["queue_mix"] == 0.0 and hl.meta["floor"] == pol.tight_floor


def test_human_compete_mixes_and_penalises_repetition(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    cands = [s.setup_id for s in kb.setups.values()]
    pol = HumanCompetePolicy()
    c = cx.Ctx(1, 10, 35, env="human", opponent_id="cfb27civ_x")
    d0 = pol.decide(e, cands, c, rng=random.Random(4))
    assert d0.meta["eligible"] >= 2 and abs(sum(d0.probs.values()) - 1) < 1e-9
    top = max(d0.probs, key=d0.probs.get)
    s = kb.get(top)
    hist = [{"setup_id": top, "formation": s.formation, "play": s.base_play, "success": 1, "p_pred": 0.6}] * 3
    d1 = pol.decide(e, cands, c, hist, rng=random.Random(4))
    assert d1.prob(top) < d0.prob(top)


def test_human_compete_never_uses_an_unobserved_or_observed_shell(kb):
    rows, *_ = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    cands = [s.setup_id for s in kb.setups.values()]
    pol = HumanCompetePolicy()
    a = pol.decide(e, cands, cx.Ctx(2, 6, 40, env="human"), rng=random.Random(5))
    b = pol.decide(e, cands, cx.Ctx(2, 6, 40, env="human", shell="two_high"), rng=random.Random(5))
    assert a.probs == b.probs


def test_adaptation_detector_flags_a_concept_that_stopped_working():
    det = AdaptationDetector()
    hist = [{"formation": "Gun Bunch", "play": "Mesh", "success": 0, "p_pred": 0.75}] * 3
    flags = det.scan(hist)
    assert flags[("formation", "Gun Bunch")]["flag"]
    ok = det.scan([{"formation": "Gun Bunch", "play": "Mesh", "success": 1, "p_pred": 0.75}] * 3)
    assert not ok[("formation", "Gun Bunch")]["flag"]


def test_adaptation_penalty_lowers_the_flagged_concept(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    cands = [good.setup_id, bad.setup_id]
    pol = HumanCompetePolicy(rep_penalty=0.0)
    c = cx.Ctx(1, 10, 35, env="human")
    d0 = pol.decide(e, cands, c, rng=random.Random(1))
    hist = [{"setup_id": "x", "formation": good.formation, "play": good.base_play, "success": 0, "p_pred": 0.8}] * 3
    d1 = pol.decide(e, cands, c, hist, rng=random.Random(1))
    assert d1.meta["adaptation_flags"]
    assert d1.prob(good.setup_id) < d0.prob(good.setup_id)


# ------------------------------------------------------------------ experiment queue
def test_queue_items_have_stopping_rules_and_skip_established(kb):
    rows, good, bad = _synthetic(kb, n_good=120, n_bad=10)
    e = HierarchicalBayesEngine(kb).fit(rows)
    q = ex.build_queue(e, rows)
    assert q["items"] and all("stopping" in it and "priority" in it for it in q["items"])
    assert q["n_untested_setups"] == 267 - len({r["setup_id"] for r in rows})
    est = {x["setup_id"] for x in q["established"]}
    assert good.setup_id in est                       # 120 snaps: exploit, do not spend lab snaps on it
    assert not est & ex.active_arms(q)
    pri = [it["priority"] for it in q["items"]]
    assert pri == sorted(pri, reverse=True)
    blocked = [it for it in q["items"] if it["type"] == "ebook_coverage_claim"]
    assert all(it["status"] == "blocked" for it in blocked)


def test_queue_progress_applies_stopping_rules(kb):
    rows, good, bad = _synthetic(kb)
    e = HierarchicalBayesEngine(kb).fit(rows)
    q = {"items": [{"exp_id": "t1", "status": "active", "arms": [{"setup_id": good.setup_id}, {"setup_id": bad.setup_id}]}]}
    for _ in range(300):
        e.update(obs(good, 1))
        e.update(obs(bad, 0))
    q = ex.progress(q, e, [obs(good, 1)] * 20 + [obs(bad, 0)] * 20)
    assert q["items"][0]["status"] == "done" and "P(best)" in q["items"][0]["stop_reason"]
