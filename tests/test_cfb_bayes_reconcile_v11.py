"""CFB27-P3-EVAL v1.1 amendment: session reconciliation only (synthetic sessions; no real game data).

v1.0 (cfb_bayes.data.reconcile_games) stays the frozen default; these tests pin the v1.1 rule and its telemetry, and
an env-gated test pins v1.0 + defensive v2 output on the 2026-12-13 snapshots byte-for-byte."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cfb_coach.cfb_bayes import data as dm

T0 = datetime(2026, 12, 13, 22, 0, tzinfo=timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


class _Fix:
    """Tiny builder: sessions in chronological order with their snaps (quarter, us, them)."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {}
        self.snaps: list[dict] = []
        self.t = T0

    def add(self, sid: str, *, snaps: list[tuple[int | None, int | None, int | None]], minutes: float = 25.0,
            gap_s: float = 0.0, opp: str = "cpu", result: str | None = None, score: str | None = None,
            explicit: bool | None = None, final_source: str | None = None, game_key: str | None = None) -> "_Fix":
        start = self.t + timedelta(seconds=gap_s)
        end = start + timedelta(minutes=minutes)
        row = {"session_id": sid, "opponent_id": opp, "dynasty": "civil", "started_ts": _iso(start),
               "ended_ts": _iso(end), "result_wl": result, "score": score,
               "score_reconcile": ("match" if explicit else None)}
        if final_source is not None:
            row["final_source"] = final_source
        if game_key is not None:
            row["game_key"] = game_key
        self.sessions[sid] = row
        for i, (q, us, them) in enumerate(snaps, 1):
            self.snaps.append({"session_id": sid, "snap_seq": i, "quarter": q, "score_for": us, "score_against": them})
        self.t = end
        return self

    def v11(self):
        return dm.reconcile_games_v11(self.sessions, self.snaps)

    def v10(self):
        return dm.reconcile_games(self.sessions, self.snaps)


FULL = [(1, 0, 0), (2, 7, 0), (3, 14, 7), (4, 21, 7)]


def test_genuine_restart_is_merged():
    f = _Fix().add("a", snaps=[(1, 0, 0), (2, 7, 3)], minutes=10, result="win", score="7-3")      # exit-inferred close
    f.add("b", snaps=[(2, 7, 3), (3, 14, 3), (4, 21, 10)], gap_s=20, result="win", score="21-10", explicit=True)
    game_of, merges, bnd, finals, empties = f.v11()
    assert game_of == {"a": "a", "b": "a"} and merges == [("a", "b")] and empties == []
    assert finals["a"]["source"] == "explicit_end_game" and finals["a"]["score"] == "21-10"
    assert f.v10()[0] == {"a": "a", "b": "a"}                     # v1.0 agrees on a genuine restart


def test_genuine_restart_with_missing_scores_is_merged():
    """Missing quarter/score is no evidence either way (the restart-at-kickoff case)."""
    f = _Fix().add("a", snaps=[(1, None, None)] * 3, minutes=2).add("b", snaps=[(1, None, None), (2, 14, 21)], gap_s=1)
    assert f.v11()[0] == {"a": "a", "b": "a"}


@pytest.mark.parametrize("marker", ["score_reconcile", "final_source"])
def test_back_to_back_completed_games_5s_apart_stay_distinct(marker):
    kw = {"explicit": True} if marker == "score_reconcile" else {"final_source": "end_game"}
    f = _Fix().add("g1", snaps=FULL, result="win", score="28-7", **kw)
    f.add("g2", snaps=FULL, gap_s=5, result="win", score="28-7", **kw)
    game_of, merges, bnd, _, _ = f.v11()
    assert game_of == {"g1": "g1", "g2": "g2"} and merges == []
    assert "previous session recorded an explicit final" in bnd[0]["reasons"]
    assert f.v10()[1] == [("g1", "g2")]                           # the v1.0 defect this amendment fixes


def test_explicit_final_alone_splits_even_without_continuity_evidence():
    """A later session never merges into a completed game, even 5 s later with no quarter/score data."""
    f = _Fix().add("g1", snaps=[(None, None, None)] * 3, result="win", score="10-3", final_source="end_game")
    f.add("g2", snaps=[(None, None, None)] * 3, gap_s=5)
    assert f.v11()[0] == {"g1": "g1", "g2": "g2"}


def test_inferred_close_is_not_a_final():
    """result_wl filled by the exit handler / recovery is not evidence of game over."""
    f = _Fix().add("a", snaps=[(2, 7, 0)], result="win", score="7-0", final_source="exit_inferred")
    f.add("b", snaps=[(2, 7, 0), (3, 10, 0)], gap_s=30)
    assert f.v11()[0] == {"a": "a", "b": "a"}


def test_empty_intermediary_session_is_neither_a_game_nor_a_bridge():
    # a: game in progress, then an empty session, then b opening at kickoff: different games under v1.1
    f = _Fix().add("a", snaps=FULL, result="win", score="21-7")
    f.add("e", snaps=[], minutes=0.5, gap_s=5)
    f.add("b", snaps=[(1, 0, 0), (1, 0, 7)], gap_s=20)
    game_of, merges, bnd, finals, empties = f.v11()
    assert empties == ["e"] and "e" not in game_of and set(game_of.values()) == {"a", "b"}
    assert merges == [] and bnd[0]["empty_between"] == ["e"]
    assert f.v10()[1] == [("a", "e"), ("e", "b")]                # v1.0 chains a -> e -> b into one game


def test_empty_session_does_not_extend_the_restart_window():
    """a and b are 4 min apart; an empty session in between must not turn that into two 'quick' restarts."""
    f = _Fix().add("a", snaps=[(2, 7, 0)], minutes=10)
    f.add("e", snaps=[], minutes=1, gap_s=90).add("b", snaps=[(2, 0, 0)], gap_s=90)
    game_of, *_ = f.v11()
    assert game_of["a"] != game_of["b"] and "e" not in game_of


def test_empty_session_before_the_first_snap_is_not_a_game():
    f = _Fix().add("e", snaps=[], minutes=0.4).add("g", snaps=FULL, gap_s=6, result="loss", score="30-28", explicit=True)
    game_of, merges, _, _, empties = f.v11()
    assert game_of == {"g": "g"} and empties == ["e"] and merges == []


def test_mid_game_restart_with_score_continuity_is_merged_and_regression_splits():
    f = _Fix().add("a", snaps=[(1, 0, 0), (3, 21, 14)], minutes=15)
    f.add("b", snaps=[(3, 21, 14), (4, 28, 14)], gap_s=600)            # 10 min later, score carried over
    assert f.v11()[0] == {"a": "a", "b": "a"}
    g = _Fix().add("a", snaps=[(1, 0, 0), (3, 21, 14)], minutes=15)
    g.add("b", snaps=[(3, 14, 14), (4, 28, 14)], gap_s=30)             # our score went down: not the same game
    game_of, _, bnd, _, _ = g.v11()
    assert game_of["b"] == "b" and any("score regressed" in r for r in bnd[0]["reasons"])
    h = _Fix().add("a", snaps=[(1, 0, 0), (3, 21, 14)], minutes=15)
    h.add("b", snaps=[(2, 21, 14)], gap_s=30)                          # quarter went backwards
    assert h.v11()[0]["b"] == "b"


def test_q4_to_q1_kickoff_after_a_finished_game_is_a_new_game():
    f = _Fix().add("a", snaps=FULL).add("b", snaps=[(1, None, None), (1, 0, 0)], gap_s=10)
    game_of, _, bnd, _, _ = f.v11()
    assert game_of["b"] == "b" and "previous ended in Q4/OT, next opens in Q1" in bnd[0]["reasons"]


def test_final_recorded_in_follow_up_empty_session_l3_case():
    """L3 shape: game logged to 27-14 and closed without Game over (result inferred 27-14), an empty session 5 s
    later records Game over 33-14 (score_reconcile 'unknown'), the next game opens 22 s after that at Q1 0-7."""
    f = _Fix().add("l3", snaps=[(1, None, None), (3, 20, 14), (4, 27, 14)], result="win", score="27-14")
    f.sessions["l3"]["score_reconcile"] = None
    f.add("e", snaps=[], minutes=0.9, gap_s=5, result="win", score="33-14")
    f.sessions["e"]["score_reconcile"] = "unknown"
    f.add("l4", snaps=[(1, 0, 7), (4, 14, 35)], gap_s=22, result="loss", score="35-21", explicit=True)
    game_of, merges, bnd, finals, empties = f.v11()
    assert game_of == {"l3": "l3", "l4": "l4"} and merges == [] and empties == ["e"]
    fl3 = finals["l3"]
    assert (fl3["result"], fl3["score"], fl3["source"], fl3["session"]) == ("win", "33-14", "explicit_followup_empty_session", "e")
    assert fl3["superseded"] == {"session": "l3", "result": "win", "score": "27-14"}
    assert finals["l4"]["score"] == "35-21" and finals["l4"]["source"] == "explicit_end_game"
    v10_game_of, v10_merges = f.v10()
    assert set(v10_game_of.values()) == {"l3"} and v10_merges == [("l3", "e"), ("e", "l4")]


def test_follow_up_final_inconsistent_with_logged_score_is_not_used():
    f = _Fix().add("a", snaps=[(4, 27, 14)], result="win", score="27-14")
    f.add("e", snaps=[], minutes=0.5, gap_s=5, result="win", score="20-14", explicit=True)
    finals = f.v11()[3]
    assert finals["a"]["score"] == "27-14" and finals["a"]["source"] == "inferred_at_close"
    assert finals["a"]["candidate"]["rejected"]


def test_follow_up_final_never_overrides_an_explicit_final():
    f = _Fix().add("a", snaps=[(4, 27, 14)], result="win", score="34-14", explicit=True)
    f.add("e", snaps=[], minutes=0.5, gap_s=5, result="win", score="40-14", explicit=True)
    finals = f.v11()[3]
    assert finals["a"]["score"] == "34-14" and finals["a"]["source"] == "explicit_end_game"


def test_explicit_game_key_wins_when_both_sessions_carry_one():
    f = _Fix().add("a", snaps=FULL, game_key="k1", final_source="end_game").add("b", snaps=[(1, 0, 0)], gap_s=900, game_key="k1")
    assert f.v11()[0] == {"a": "a", "b": "a"}
    g = _Fix().add("a", snaps=[(2, 7, 0)], game_key="k1").add("b", snaps=[(2, 7, 0)], gap_s=5, game_key="k2")
    assert g.v11()[0] == {"a": "a", "b": "b"}


def test_different_opponents_never_merge():
    f = _Fix().add("a", snaps=[(2, 7, 0)]).add("b", snaps=[(2, 7, 0)], gap_s=5, opp="cfb27civ_x")
    assert f.v11()[0] == {"a": "a", "b": "b"}


def test_load_default_is_v10_and_rejects_unknown_versions(tmp_path):
    import inspect
    assert inspect.signature(dm.load).parameters["reconcile"].default == "v1.0" == dm.DEFAULT_RECONCILE
    with pytest.raises(ValueError):
        dm.load(str(tmp_path / "missing.db"), reconcile="v2")


def test_final_source_telemetry_is_additive(tmp_path):
    from cfb_coach.db import CoachDB
    from cfb_coach.session import close_open_session, start_session
    db = CoachDB(tmp_path / "c.db")
    s1 = start_session("cpu", dynasty="civil", db=db)
    db.end_game_session(s1.session_id, play_count=0, result_wl="win", score="21-7", recovered=False, final_source="end_game")
    s2 = start_session("cpu", dynasty="civil", db=db)
    assert close_open_session(db, s2.session_id) is True               # exit-handler style close
    s3 = start_session("cpu", dynasty="civil", db=db)
    db.end_game_session(s3.session_id, play_count=0)                   # legacy call: column stays NULL
    rows = {r["session_id"]: dict(r) for r in db.conn.execute("SELECT * FROM game_sessions")}
    assert rows[s1.session_id]["final_source"] == "end_game"
    assert rows[s2.session_id]["final_source"] == "exit_inferred"
    assert rows[s3.session_id]["final_source"] is None
    assert dm.explicit_final(rows[s1.session_id]) and not dm.explicit_final(rows[s2.session_id])


# ------------------------------------------------------------------ v1.0 + defensive v2 byte-identical on 12/13 snapshots
# DB SHA-256 -> (offensive v1.0 dm.load digest, defensive v2 ddm.load digest), computed at 1f412be before the amendment.
GOLDEN = {
    "526cea26ac875744a9184de367a0303d59db10a56ec0dd55e5bcc2a059bd799e":
        ("e88372c1dd1f432a6aa7391f334dfd7e9b9c2c81cdc0d62cc6101bcd6d44aa6f", "8fef5f25a4ad0132261707382785bd3ea0826dc9b0987a1c55d265d9cbe9fed4"),
    "6eb5ccde6a7efa071f98bde5db09b2c9ae3c12fe7c6670baac8fa8f486a2ce02":
        ("ec60a410cb039ae7afb188c3f507e9db0f3171e01ec7a21ed280bf471ae56b23", "28289f982f10c25bc5276bcabc7baec2e609e9618dd0c6c92d911caaad3426af"),
    "6a316bdf3ab46cc932a44208a8cfb4974855fbdc3fb1cf6590bec572927f331c":
        ("3246de0a07dfa9ef8fa219304dda1a4064a0357d7e9b432412ff18c16953b190", "7ee229834f5decadbcf0581afbf644a8cb7c936eac7da4e7b476077f8f4df871"),
}


def _off_digest(path: str) -> str:
    ds = dm.load(path)
    payload = {"games": ds.games, "merges": [list(m) for m in ds.merges], "notes": ds.notes,
               "obs": [(o["snap_id"], o["session_id"], o["game_id"]) for o in ds.obs],
               "obs_full": hashlib.sha256(json.dumps(ds.obs, sort_keys=True, default=str).encode()).hexdigest(),
               "sessions": ds.sessions, "session_game": ds.session_game, "n_obs": len(ds.obs)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _def_digest(path: str) -> str:
    from cfb_coach.cfb_def_bayes import data as ddm
    ds = ddm.load(path)
    payload = {k: (v if isinstance(v, (int, float, str, list, dict, type(None))) else repr(v)) for k, v in vars(ds).items()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


SNAPSHOTS = [p for p in os.environ.get("CFB27_RECONCILE_SNAPSHOTS", "").split(os.pathsep) if p]


@pytest.mark.skipif(not SNAPSHOTS, reason="set CFB27_RECONCILE_SNAPSHOTS to the 2026-12-13 coach.db snapshot copies")
@pytest.mark.parametrize("path", SNAPSHOTS)
def test_v10_and_defensive_v2_unchanged_on_1213_snapshots(path):
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert sha in GOLDEN, f"not a pinned 12/13 snapshot: {sha}"
    assert (_off_digest(path), _def_digest(path)) == GOLDEN[sha]


def test_v10_protocol_text_is_untouched_and_amendment_is_separate():
    root = Path(__file__).resolve().parents[1] / "docs"
    v10 = (root / "cfb27_phase3_eval_protocol.md").read_bytes()
    assert hashlib.sha256(v10).hexdigest() == "41254afe8551e18a5efa78ea88e58f3ea538212e753257667e4cf5a6e6126b25"
    am = (root / "cfb27_phase3_eval_protocol_v1_1_amendment.md").read_text()
    assert "CFB27-P3-EVAL v1.1" in am and "session reconciliation only" in am and "exploratory" in am
    assert "2026-12-13 19:50 ET" in am and dm.V11_EFFECTIVE_UTC == "2026-12-14T00:50:00+00:00"
