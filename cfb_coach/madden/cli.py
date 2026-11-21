"""`--game madden27` command handlers. CFB handlers in cfb_coach.cli stay untouched."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from cfb_coach.db import CoachDB
from cfb_coach.games import GAMES, MADDEN27
from cfb_coach.madden.data import load_seed
from cfb_coach.madden.franchise import (
    doctrine_line,
    get_session_profile,
    load_config,
    profile_config,
    save_config,
    set_session_profile,
    team_label,
)
from cfb_coach.madden.playcaller import active_pivot, make_call
from cfb_coach.madden.situation import format_heard, parse_madden_situation
from cfb_coach.madden.human_opponents import ensure_madden_opponent, resolve_madden_opponent
from cfb_coach.opponents import is_cpu_opponent

PROFILE = GAMES[MADDEN27]


def _maybe_shadow(
    db: CoachDB,
    sit: Any,
    call: Any,
    opponent_id: str,
    *,
    game_id: str | None = None,
    session_id: str | None = None,
    tracker: Any | None = None,
) -> int | None:
    """Seal snap identity then shadow-score or commit experimental decision.

    Shared by HTML (via controller), terminal, and one-shot paths. Experimental
    decisions produced in ``make_call`` are committed here with real ids —
    never as anonymous rows.
    """
    try:
        from cfb_coach.madden.model import inference as ml_inference
        from cfb_coach.madden.model.identity import LiveDecisionTracker, next_seq_from_db
        from cfb_coach.madden.model.schema import CoachingMode
        from cfb_coach.session import start_session

        mode = ml_inference.resolve_mode(db)
        pending = getattr(call, "_pending_ml_decision", None)
        if mode is CoachingMode.HEURISTIC and pending is None:
            return None
        if mode not in (CoachingMode.SHADOW, CoachingMode.EXPERIMENTAL) and pending is None:
            return None
        # Prefer an explicit game/session; never use opponent_id as game_id.
        gid = game_id or session_id
        if not gid:
            sess = start_session(opponent_id, dynasty=get_session_profile(db), db=db, notes="ml-oneshot")
            gid = sess.session_id
        try:
            from cfb_coach.madden.model.call_outcome_log import record_session_run_config

            record_session_run_config(db, gid)
        except Exception:  # noqa: BLE001 — logging must not break live coaching
            pass
        tr = tracker or LiveDecisionTracker.from_session(gid, next_seq=next_seq_from_db(db, gid))
        snap_id, seq, _key, is_new = tr.seal_call(
            side=getattr(call, "side", "offense") or "offense",
            formation=getattr(call, "formation", None),
            play=getattr(call, "play", None),
            situation_raw=getattr(sit, "raw", None),
        )
        row_id = None
        if pending is not None and is_new:
            from cfb_coach.madden.model.experimental_live import commit_experimental_decision

            row_id = commit_experimental_decision(
                db,
                call,
                game_id=gid,
                snap_id=snap_id,
                snap_seq=seq,
                session_id=gid,
            )
        elif mode is CoachingMode.SHADOW and is_new:
            _decision, row_id = ml_inference.evaluate_live_shadow(
                db=db,
                situation=sit,
                call=call,
                opponent_id=opponent_id,
                game_id=gid,
                snap_id=snap_id,
                snap_seq=seq,
                session_id=gid,
                run=is_new,
            )
        tr.bind_decision_row(row_id)
        try:
            from cfb_coach.madden.model.call_outcome_log import apply_seal_logging

            apply_seal_logging(
                db, tr, decision_id=row_id, sit=sit, call=call, is_new=is_new,
            )
        except Exception:  # noqa: BLE001 — logging must not break live coaching
            pass
        return row_id
    except Exception:  # noqa: BLE001 — ML must never break live coaching
        return None


def _html_shadow_hook(db: CoachDB, opponent_id: str):
    """Closure for LivePlayController.shadow_evaluate."""

    def _hook(sit, call, *, game_id, snap_id, snap_seq, session_id, is_new):
        from cfb_coach.madden.model import inference as ml_inference

        _decision, row_id = ml_inference.evaluate_live_shadow(
            db=db,
            situation=sit,
            call=call,
            opponent_id=opponent_id,
            game_id=game_id,
            snap_id=snap_id,
            snap_seq=snap_seq,
            session_id=session_id,
            run=is_new,
        )
        return row_id

    return _hook


def open_db(explicit: str | None = None) -> CoachDB:
    """Open the Madden database for the CLI and the live server.

    ``--db`` names the file. Otherwise the path is ``madden_db_path()``
    (``CFB_COACH_MADDEN_DB``, else ``madden27.db``). Madden rows are not
    written to ``coach.db``.
    """
    from cfb_coach.madden.model.inference import resolve_live_db_path

    path = resolve_live_db_path(explicit)
    db = CoachDB(path, seed=load_seed())
    try:  # stored Active 8 selections migrate in place; the live loadout is 8 offense + 8 defense
        from cfb_coach.madden.macros import migrate_all_selections

        migrate_all_selections(db)
    except Exception:  # noqa: BLE001 — never block opening the DB
        pass
    return db


def _require_opponent(raw: str, db: Any = None) -> str:
    oid = resolve_madden_opponent(raw, db)
    if not oid:
        print(f"Unknown opponent: {raw!r}\n\n{format_opponents()}", file=sys.stderr)
        raise SystemExit(2)
    return oid


def _open_opponent(args: argparse.Namespace) -> tuple[str, CoachDB]:
    """Resolve the opponent, open the DB, and register a missing cold start.

    Team-keyed leagues (``--franchise online`` / ``--franchise titans`` /
    ``--franchise giants`` / ``--franchise bucs``): no gamertag. The opponent is the NFL team:
    ``opponent_id`` is ``online_<team>`` (Chiefs), ``titans_<team>`` (Titans),
    ``giants_<team>`` (Giants), or ``bucs_<team>`` (Bucs), registered once as a neutral cold-start
    human, so every game vs one team is one bucket and two teams never share
    one. An ``--opponent`` name, if given, is a display label only
    (``args.opponent_label``); it never keys data.
    """
    db = open_db(getattr(args, "db", None))
    try:
        from cfb_coach.madden.franchise import is_team_keyed_profile

        keyed = is_team_keyed_profile(getattr(args, "franchise", None))
        if keyed and (
                getattr(args, "opponent_team", None) or not getattr(args, "opponent", None)):
            from cfb_coach.madden.human_opponents import ensure_team_opponent
            from cfb_coach.madden.online_league import resolve_opponent_team, team_opponent_id

            try:
                me, spec = _team_keyed_user(args, getattr(args, "franchise", None))
                team = resolve_opponent_team(getattr(args, "opponent_team", None), me)
            except ValueError as exc:
                print(f"Refusing to start: {exc}", file=sys.stderr)
                raise SystemExit(2) from None
            label = getattr(args, "opponent", None)
            args.opponent_label = str(label).strip() if label and str(label).strip() else None
            args.opponent_team = team
            args.opponent = team_opponent_id(team, prefix=spec["id_prefix"])
            try:
                existed = bool(db.get_opponent(args.opponent))
                prof = ensure_team_opponent(db, args.opponent, display_name=team)
            except ValueError as exc:
                print(f"Cannot register opponent team {team!r}: {exc}", file=sys.stderr)
                raise SystemExit(2) from None
            if not existed:
                print(f"New {spec['label'].lower()} opponent team registered: {prof['id']} ({team})")
        elif keyed and not resolve_madden_opponent(args.opponent, db):
            # legacy (447b5e3) gamertag-only call, e.g. postgame for an older session
            from cfb_coach.madden.human_opponents import register_cold_start

            try:
                prof = register_cold_start(db, args.opponent, display_name=str(args.opponent).strip())
            except ValueError as exc:
                print(f"Cannot register online opponent {args.opponent!r}: {exc}", file=sys.stderr)
                raise SystemExit(2) from None
            print(f"New online-league opponent registered as cold start: {prof['id']}")
        elif not getattr(args, "opponent", None):
            print("--opponent / -o is required (only --franchise online, titans, giants, and bucs "
                  "games are keyed by --opponent-team alone).", file=sys.stderr)
            raise SystemExit(2)
        oid = _require_opponent(args.opponent, db)
    except SystemExit:
        db.close()
        raise
    ensure_madden_opponent(db, oid)
    return oid, db


def _profile_arg(args: argparse.Namespace, db: CoachDB) -> str:
    return set_session_profile(db, getattr(args, "franchise", None) or get_session_profile(db))


def _profile_header(pid: str) -> str:
    cfg = profile_config(pid)
    exp = " [experimental]" if cfg["experimental_badge"] else ""
    return f"Madden 27 Franchise — {cfg['label']} ({cfg['mode']}){exp} — team: {cfg['team_label']}"


def _active_after_prep(db: CoachDB, oid: str, pid: str) -> dict[str, list[str]]:
    """Custom Adjustments from the last prep. Without one, rank defense only (no offense book yet)."""
    from cfb_coach.madden.macro_select import select_loadout
    from cfb_coach.madden.macros import legacy_picks, load_selection

    del pid
    stored = load_selection(db, oid)
    if stored:
        return stored
    prof = db.get_opponent(oid) or {}
    pick = select_loadout(oid, db=db, archetype=prof.get("archetype") or "", offense_only=is_cpu_opponent(oid),
                          previous=legacy_picks(db, oid))
    return {"offense": list(pick["offense"]), "defense": list(pick["defense"])}


def _book_line(label: str, caller: str, rec: dict[str, Any] | None) -> str:
    rec = rec or {}
    line = (f"{label}: caller {caller} · book {rec.get('name')} rev {rec.get('rev', '?')} · "
            f"{len(rec.get('formations') or {})} formations")
    if rec.get("architect_proposal_id"):
        line += f" · architect proposal {rec['architect_proposal_id']} ({rec.get('inventory_fingerprint')})"
    return line


def _active_line(active: dict[str, list[str]], cpu: bool) -> str:
    if cpu:
        o = ", ".join(active.get("offense") or []) or "none"
        return (f"Active macros (from last prep): O {len(active.get('offense') or [])}: {o} | "
                "D off (CPU)")
    o = ", ".join(active.get("offense") or []) or "none"
    d = ", ".join(active.get("defense") or []) or "none"
    return (f"Active macros (from last prep): O {len(active.get('offense') or [])}: {o} | "
            f"D {len(active.get('defense') or [])}: {d}")


# ---------------------------------------------------------------------------
# opponents / config
# ---------------------------------------------------------------------------

def format_opponents() -> str:
    seed = load_seed()
    lines = [
        "Madden 27 Franchise — shared personas (same cast as CFB)",
        "ID          Display        Archetype              Persona  Madden film",
        "-" * 74,
    ]
    for oid, o in seed["opponents"].items():
        lines.append(
            f"{oid:<12}{o['display_name']:<15}{o['archetype']:<23}"
            f"{o['persona_confidence']:<9}{o['confidence']}"
        )
    lines.append("")
    from cfb_coach.madden.human_opponents import builtin_profiles

    lines.append("Madden-only cold start (no shared film, neutral priors):")
    for oid, profile in builtin_profiles():
        lines.append(
            f"{oid:<12}{profile['display_name']:<15}{'unknown':<23}{'none':<9}none"
        )
    lines.append("")
    lines.append("CPU = offense-only (adjustments). User personas = O + D (8 offense + 8 defense).")
    lines.append("Cold-start humans learn in game. They do not borrow another profile.")
    return "\n".join(lines)


def cmd_opponents(_args: argparse.Namespace) -> int:
    print(format_opponents())
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    """Human-mode gate. Does not change coaching mode or the locked book."""
    from cfb_coach.madden.preflight import format_preflight, run_human_preflight

    if getattr(args, "mode", None) != "human":
        print("preflight requires --mode human.", file=sys.stderr)
        return 2
    db = open_db(getattr(args, "db", None))
    try:
        report = run_human_preflight(db, args.opponent)
        print(format_preflight(report))
        return 0 if report.get("ok") else 2
    finally:
        db.close()


def _session_live_macros(args: argparse.Namespace) -> bool:
    """``--no-macros`` forces this session off. Otherwise the config decides."""
    from cfb_coach.madden.macro_policy import resolve_live_macros

    if getattr(args, "no_macros", False):
        return False
    return resolve_live_macros(None)


def cmd_config(args: argparse.Namespace) -> int:
    if getattr(args, "no_macros", False) and getattr(args, "macros", False):
        raise SystemExit("Pass only one of --no-macros or --macros.")
    if getattr(args, "experimental_macros", False) and getattr(args, "no_experimental_macros", False):
        raise SystemExit("Pass only one of --experimental-macros or --no-experimental-macros.")
    if getattr(args, "no_vod_prior", False) and getattr(args, "vod_prior", False):
        raise SystemExit("Pass only one of --no-vod-prior or --vod-prior.")
    if getattr(args, "freeze_vod_book", False) and getattr(args, "unfreeze_vod_book", False):
        raise SystemExit("Pass only one of --freeze-vod-book or --unfreeze-vod-book.")
    live_macros = None
    if getattr(args, "no_macros", False):
        live_macros = False
    elif getattr(args, "macros", False):
        live_macros = True
    experimental = None
    if getattr(args, "no_experimental_macros", False):
        experimental = False
    elif getattr(args, "experimental_macros", False):
        experimental = True
    vod_prior = None
    if getattr(args, "no_vod_prior", False):
        vod_prior = False
    elif getattr(args, "vod_prior", False):
        vod_prior = True
    vod_freeze = None
    if getattr(args, "freeze_vod_book", False):
        vod_freeze = True
    elif getattr(args, "unfreeze_vod_book", False):
        vod_freeze = False
    changing = any(
        getattr(args, k, None)
        for k in ("primary_team", "lab_team", "online_team", "clear_primary", "clear_lab", "o_book", "d_book",
                  "swap_macro", "unswap_macro", "vod_models")
    ) or live_macros is not None or experimental is not None or vod_prior is not None or vod_freeze is not None
    if changing:
        try:
            _, warnings = save_config(
                primary_team=args.primary_team,
                lab_team=args.lab_team,
                online_team=getattr(args, "online_team", None),
                clear_primary=bool(args.clear_primary),
                clear_lab=bool(args.clear_lab),
                offense_book=getattr(args, "o_book", None),
                defense_book=getattr(args, "d_book", None),
                live_macros=live_macros,
                experimental_macros=experimental,
                swap_macro=getattr(args, "swap_macro", None),
                unswap_macro=getattr(args, "unswap_macro", None),
                vod_prior=vod_prior,
                vod_freeze_book=vod_freeze,
                vod_models_dir=getattr(args, "vod_models", None),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        for w in warnings:
            print(f"warning: {w}")
    cfg = load_config()
    from cfb_coach.madden.franchise import config_path

    print(f"Madden 27 Franchise config → {config_path()}")
    print(f"  primary team (franchise_primary): {team_label(cfg.get('primary_team'))}")
    print(f"  lab team     (franchise_lab):     {team_label(cfg.get('lab_team'))}")
    from cfb_coach.madden.franchise import DEFAULT_ONLINE_TEAM

    print(f"  online team  (online league):     {cfg.get('online_team') or DEFAULT_ONLINE_TEAM}"
          " — play --franchise online --opponent-team <NFL team>")
    from cfb_coach.madden.franchise import DEFAULT_GIANTS_TEAM, DEFAULT_TITANS_TEAM
    print(f"  titans team  (titans franchise):  {DEFAULT_TITANS_TEAM}"
          " — play --franchise titans --opponent-team <NFL team>")
    print(f"  giants team  (giants franchise):  {DEFAULT_GIANTS_TEAM}"
          " — play --franchise giants --opponent-team <NFL team>")
    from cfb_coach.madden.franchise import DEFAULT_BUCS_TEAM
    print(f"  bucs team    (bucs franchise):    {DEFAULT_BUCS_TEAM}"
          " — play --franchise bucs --opponent-team <NFL team>")
    from cfb_coach.madden.franchise import DEFAULT_START_BOOK

    for side, key in (("offense", "offense_book"), ("defense", "defense_book")):
        val = cfg.get(key) or "auto"
        note = (f" (research picks each prep; starts on stock {DEFAULT_START_BOOK[side]})" if val == "auto" else "")
        print(f"  {side} book: {val}{note}")
    macros_on = bool(cfg.get("live_macros", True))
    print("  live macros: " + ("on" if macros_on else "off")
          + (" — play --game madden27 --no-macros turns off one session;"
             " config --macros turns them back on" if not macros_on else
             " — a matching look, repeated tendency, or red zone / clock / score; config --no-macros turns them off"))
    exp_on = bool(cfg.get("experimental_macros"))
    swaps = [str(x).upper() for x in (cfg.get("experimental_swaps") or [])]
    exp_line = "on" if exp_on else "off"
    if swaps:
        exp_line += " — swapped in: " + ", ".join(swaps)
    else:
        exp_line += " — O-RPO and HEAT stay benched (config --swap-macro O-RPO, or --experimental-macros)"
    print(f"  experimental macros: {exp_line}")
    vod_on = cfg.get("vod_prior", True) is not False
    frozen = bool(cfg.get("vod_freeze_book"))
    models = cfg.get("vod_models_dir") or "(CFB_COACH_VOD_MODELS, or unset)"
    print("  VOD prior: " + ("on" if vod_on else "off")
          + (" — book frozen" if frozen and vod_on else "")
          + ("" if vod_on else " — no call-quality prior and no playbook edits"))
    print(f"  VOD models: {models}")
    print("  VOD weights: quality 1.0 (CFB_COACH_VOD_QUALITY_WEIGHT), log nudge 0.25 (CFB_COACH_VOD_LOG_NUDGE)")
    if not cfg.get("primary_team"):
        print("  Set: config --game madden27 --primary-team \"Detroit Lions\"")
    return 0


def cmd_macro_settings(args: argparse.Namespace) -> int:
    """Show the research-built defense macros (every editor field + source) and the Xbox buttons.
    Madden macro settings come from the research DB (daily routine) — not typed in by hand."""
    from cfb_coach.madden import research_db as rdb
    from cfb_coach.madden.adjustments import controls_table
    from cfb_coach.madden.macro_pool import pool_ids
    from cfb_coach.madden.macros import copy_block, macro_detail

    if args.settings or args.clear or args.xbox_name:
        raise SystemExit("Madden 27 macro settings are research-built (research DB, refreshed daily) — they "
                         "aren't entered by hand. CFB 27 settings: macro-settings --game cfb27 NAME --set ...")
    rdb.load(pull=not getattr(args, "offline", False))
    print(rdb.status()["line"])
    if args.macro:
        det = macro_detail(args.macro.upper())
        if not det["settings"]:
            raise SystemExit(f"{args.macro}: not in the research DB (known: {', '.join(pool_ids('defense'))})")
        print(copy_block(det))
        print("Sources:")
        for s_ in det["sources"]:
            print(f"  - {s_['title']} — {s_['url']}")
        return 0
    print("Defense macros (research-built; fields no source names = Default):")
    for mid in pool_ids("defense"):
        det = macro_detail(mid)
        print(f"  {mid:<16} {det['n_researched']:>2}/{det['n_fields']} fields researched — fire: {det['buttons']}")
    print("Xbox pre-snap controls:")
    for c in controls_table():
        print(f"  {c['side']:<8} {c['action']:<20} {c['buttons']}  [{c['confidence']}]")
    return 0


# ---------------------------------------------------------------------------
# prep / call / postgame / promote
# ---------------------------------------------------------------------------

def cmd_prep(args: argparse.Namespace) -> int:
    from cfb_coach.madden.prep import build_prep_plan, format_delta_text, mark_applied
    from cfb_coach.madden.prep_browser import generate_and_open

    from cfb_coach.madden.playbook import parse_choice

    try:
        parse_choice("offense", args.o_book)
        parse_choice("defense", args.d_book)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    db = open_db()
    try:
        oid = _require_opponent(args.opponent, db)
        ensure_madden_opponent(db, oid)
        pid = _profile_arg(args, db)
        if getattr(args, "text", False):
            plan = build_prep_plan(
                oid, db=db, persist=True, profile=pid,
                offline=args.offline, refresh_meta=args.refresh_meta,
                o_book=args.o_book, d_book=args.d_book, apply_books=args.mark_applied,
                opp_team=getattr(args, "opp_team", None),
                n_gameplan=getattr(args, "gameplan", 8),
            )
            if args.mark_applied:
                mark_applied(db, oid, plan["proposed_deltas"])
                print(f"Marked {len(plan['proposed_deltas'])} deltas applied for {oid}.")
            print(_profile_header(pid))
            print(doctrine_line(profile_config(pid)["team"]))
            print(format_delta_text(plan))
            return 0
        path, plan = generate_and_open(
            oid, db=db, persist=True, open_browser=not args.no_open,
            mark=args.mark_applied, profile=pid,
            offline=args.offline, refresh_meta=args.refresh_meta,
            o_book=args.o_book, d_book=args.d_book,
            opp_team=getattr(args, "opp_team", None),
            n_gameplan=getattr(args, "gameplan", 8),
        )
        n = len(plan.get("shown_deltas") or [])
        print(f"Prep (Madden 27 Franchise) vs {plan['display_name']} → {path}")
        for side in ("offense",) if plan["offense_only"] else ("offense", "defense"):
            bp = plan["playbook"][side]
            state = "LOCKED" if bp.get("status") != "pending" else "PENDING until --mark-applied"
            print(f"{side.title()} book: {bp['record']['name']} [{bp['record']['mode']}] {state} — {bp['reason']}")
            if bp["checklist"]:
                print(f"  BUILD CUSTOM {side.upper()} BOOK — {len(bp['checklist'])} formations (see browser / playbook --game madden27)")
        print(_profile_header(pid))
        print(doctrine_line(profile_config(pid)["team"]))
        sel = plan.get("macro_selection") or {}
        if plan["offense_only"]:
            print(
                f"Custom Adjustments: {len(sel.get('offense') or [])} offense "
                "(CPU — defense off). Create & Share → Custom Adjustments, LB in game."
            )
        else:
            print(
                f"Custom Adjustments: {len(sel.get('offense') or [])} offense + "
                f"{len(sel.get('defense') or [])} defense (Create & Share → Custom Adjustments, LB in game)."
            )
        for warning in plan.get("playbook_warnings") or []:
            print(warning if str(warning).startswith("WARNING:") else f"WARNING: {warning}")
        if plan["offense_only"]:
            print("CPU opponent — offense macros only (no D calls, no D macros).")
        if args.mark_applied:
            print(f"Marked proposed deltas applied for {oid}.")
        elif n == 0:
            print("No playbook changes — keep the active book (tips in browser).")
        else:
            print(f"{n} adjustment(s) shown (deltas only).")
        scout = plan.get("meta_scout") or {}
        if scout.get("available"):
            tag = "cached" if scout.get("from_cache") else "live"
            print(f"Meta scout ({tag}, conf={scout.get('confidence', '?')}): "
                  f"{len(scout.get('suggestions') or [])} book suggestion(s).")
        else:
            print(scout.get("message") or "Scout unavailable — using baseline madden27-2026-09")
    finally:
        db.close()
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    oid, db = _open_opponent(args)
    try:
        pid = get_session_profile(db)
        sit = parse_madden_situation(args.situation, default_side=args.side or "offense")
        if args.side:
            sit.side = args.side
        from cfb_coach.madden.model.inference import bind_opp_look

        bind_opp_look(sit, raw=args.situation)
        from cfb_coach.game_score import absorb_and_stamp, context_from_args

        absorb_and_stamp(sit, context_from_args(args))
        from cfb_coach.madden.playbook import NoActivePlaybook

        try:
            call = make_call(
                sit, oid, db, active_macros=_active_after_prep(db, oid, pid),
                live_macros=_session_live_macros(args),
            )
        except NoActivePlaybook as exc:
            print(str(exc).replace("<opp>", oid), file=sys.stderr)
            return 2
        _maybe_shadow(db, sit, call, oid)
        print(call.format())
        if args.why:
            print(f"  ({call.rationale})")
    finally:
        db.close()
    return 0


def cmd_playbook(args: argparse.Namespace) -> int:
    from cfb_coach.madden.playbook import format_book, load_books, load_pending

    db = open_db()
    try:
        locked = load_books(db)
        pending = load_pending(db)
        sides = (args.side,) if args.side else ("offense", "defense")
        print("Madden 27 playbook of record (live calls are locked to these formations/plays)")
        for side in sides:
            if side in locked:
                print("LOCKED " + format_book(locked[side]))
            else:
                print(f"{side.title()}: no book locked — run `prep --game madden27 -o <opp>` first")
            if side in pending:
                print("PENDING (build it, then prep --mark-applied) " + format_book(pending[side]))
    finally:
        db.close()
    return 0


def cmd_postgame(args: argparse.Namespace) -> int:
    from cfb_coach.madden.postgame import summary

    oid, db = _open_opponent(args)
    try:
        pid = _profile_arg(args, db)
        print(summary(db, oid, pid))
    finally:
        db.close()
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    from cfb_coach.madden.postgame import format_promotions, promote

    db = open_db()
    try:
        if args.accept_all or args.target:
            res = promote(db, target=args.target, kind=args.kind, accept_all=bool(args.accept_all))
            acc = res.get("accepted") or []
            print(f"Accepted {len(acc)} promotion(s) for the primary Franchise profile."
                  if acc else "No matching pending promotions to accept.")
        print(format_promotions(db))
    finally:
        db.close()
    return 0


# ---------------------------------------------------------------------------
# play (typed live + overlay)
# ---------------------------------------------------------------------------

def _overlay_path(args: argparse.Namespace) -> Path | None:
    from cfb_coach.copilot import default_overlay_path

    if getattr(args, "no_overlay", False):
        return None
    if getattr(args, "overlay", None):
        return Path(args.overlay)
    return default_overlay_path(PROFILE.overlay_filename)


def _write_overlay(path: Path | None, text: str, short: str) -> None:
    if path is None:
        return
    from cfb_coach.copilot import write_overlay_html

    write_overlay_html(
        str(path), None, [], call_text=text, short_line=short, mode="play",
        brand=PROFILE.brand, play_cmd="cfb-coach play --game madden27",
    )


def _route_aware_text(call) -> str:
    """Route-aware (or preview) lines for the terminal loop; empty unless that ranker is selected."""
    from cfb_coach.madden.model.offense_route_ranker import format_lines, info_of

    return "\n".join(format_lines(info_of(call)))


def _confirm_heuristic_offense(args: argparse.Namespace, opponent_id: str) -> bool:
    """True when a human session may start on the heuristic offense caller."""
    print(
        f"WARNING: human opponent {opponent_id!r} has no explicit offense mode.\n"
        "This session would call HEURISTIC offense. That is not the experimental play-caller.\n"
        "Pass --ml-human-control for the EXPERIMENTAL offense model,\n"
        "or --heuristic-offense to confirm the heuristic caller.",
        file=sys.stderr,
    )
    interactive = bool(sys.stdin.isatty()) and not getattr(args, "once", None)
    if not interactive:
        print(
            "Refusing to start. Re-run with --ml-human-control or --heuristic-offense.",
            file=sys.stderr,
        )
        return False
    print("Type YES to start with HEURISTIC offense:", file=sys.stderr)
    try:
        answer = input().strip()
    except EOFError:
        answer = ""
    if answer != "YES":
        print("Not confirmed. Not starting.", file=sys.stderr)
        return False
    return True


def _team_keyed_user(args: argparse.Namespace, profile: str | None) -> tuple[str, dict[str, str]]:
    """Resolve the per-run user team for a team-keyed franchise. Does not write config."""
    from cfb_coach.madden.franchise import resolve_nfl_team, team_keyed_spec

    spec = team_keyed_spec(profile)
    me = spec["user_team"]
    raw = getattr(args, "user_team", None)
    if not raw or not str(raw).strip():
        return me, spec
    name, known = resolve_nfl_team(str(raw))
    if not known or name != me:
        raise ValueError(
            f"--user-team {raw!r} does not match --franchise {spec['league']} "
            f"(expected {me}). For the Titans franchise use --franchise titans; "
            "for the Giants franchise use --franchise giants; "
            "for the Bucs franchise use --franchise bucs; "
            "for the Chiefs online league use --franchise online."
        )
    return me, spec


def _online_league_context(
    args: argparse.Namespace, db: CoachDB, oid: str, pid: str, cpu: bool
) -> dict[str, Any] | None | bool:
    """Team-keyed league: require + resolve --opponent-team. False = refuse to start."""
    from cfb_coach.madden.franchise import is_team_keyed_profile

    raw = getattr(args, "opponent_team", None)
    if not is_team_keyed_profile(pid):
        if raw:
            print(
                "--opponent-team is only for team-keyed leagues: add --franchise online, "
                "--franchise titans, --franchise giants, or --franchise bucs (Franchise primary/lab games are "
                "not tagged by NFL team).",
                file=sys.stderr,
            )
            return False
        return None
    from cfb_coach.madden.online_league import league_context

    try:
        me, spec = _team_keyed_user(args, pid)
        return league_context(
            db, oid, raw, cpu=cpu, opponent_label=getattr(args, "opponent_label", None),
            user=me, league=spec["league"],
        )
    except ValueError as exc:
        print(f"Refusing to start: {exc}", file=sys.stderr)
        return False


def cmd_league(args: argparse.Namespace) -> int:
    """Team-keyed league data: `league teams` inventory, `league scout --opponent-team X`."""
    from cfb_coach.madden import online_league as ol
    from cfb_coach.madden.franchise import is_team_keyed_profile, team_keyed_spec

    action = getattr(args, "league_action", None) or "teams"
    pid = getattr(args, "franchise", None) or "online"
    if not is_team_keyed_profile(pid):
        print("--franchise for league must be online, titans, giants, or bucs.", file=sys.stderr)
        return 2
    db = open_db(getattr(args, "db", None))
    try:
        try:
            me, spec = _team_keyed_user(args, pid)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if action == "teams":
            print(ol.format_inventory(db, me))
            return 0
        if action == "scout":
            try:
                team = ol.resolve_opponent_team(getattr(args, "opponent_team", None), me)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            print(ol.format_scout(ol.scout_report(db, team, me, league=spec["league"])))
            return 0
        print(f"unknown league action {action!r} (teams | scout)", file=sys.stderr)
        return 2
    finally:
        db.close()


RAVENS_CIVIL_DEFENSE_BANNER = (
    "PATRIOTS_EVEN_61_CIVIL (4-3 Even 6-1 + Nickel 2-4 Wide; "
    "scheme dataset = legal book; 6-1 macros unverified; outcome model UNTRAINED_PRIOR_ONLY; "
    "NO_LEGAL_RAVENS_CALL on failure, no fallback to the old defensive caller)"
)


def _apply_online_civil_modes(args: argparse.Namespace) -> dict[str, bool]:
    """--franchise online / titans / giants / bucs: civil offense + Patriots 6-1 civil defense for THIS process.

    Env-only (never a DB write, never `ml ... enable`). ``--unrestricted-offense`` /
    ``--previous-defense`` opt the session out of either side.
    """
    from cfb_coach.madden.online_league import ENV_CIVIL_PROFILE
    from cfb_coach.madden.ravens_defense import mode as rmode
    from cfb_coach.madden.scheme import mode as smode

    os.environ[ENV_CIVIL_PROFILE] = "1"
    offense = not bool(getattr(args, "unrestricted_offense", False))
    defense = not bool(getattr(args, "previous_defense", False))
    if offense:
        os.environ[smode.ENV_MODE] = smode.CIVIL
    if defense:
        os.environ[rmode.ENV_MODE] = rmode.RAVENS
    return {"offense": offense, "defense": defense}


def _ravens_scheme_book_record() -> dict[str, Any]:
    from cfb_coach.madden.ravens_defense import catalog as rc

    cat = rc.catalog_for_defense_session(None, None, {}, None)
    label = (cat.raw or {}).get("label") or "Patriots 4-3 Even 6-1 + Nickel 2-4 Wide civil defense"
    return {"name": label, "mode": "scheme dataset",
            "rev": cat.version(), "formations": rc.scheme_book(cat)}


def _online_book_info(info: dict[str, Any], books: dict[str, Any] | None) -> dict[str, Any]:
    """HTML book panel for the online civil profile: show the scheme book actually used."""
    if not books:
        return info
    forms = {f: ps for f, ps in (info.get("formations") or {}).items() if not str(f).startswith("D · ")}
    if (books.get("offense") or {}).get("mode") == "scheme dataset" and not forms:
        info["confirmed"] = True
    d = books.get("defense")
    if d:
        forms.update({f"D · {f}": ps for f, ps in (d.get("formations") or {}).items()})
    names = [f"O {(books.get('offense') or {}).get('name')}"] + ([f"D {d['name']}"] if d else [])
    info.update({"formations": forms, "name": " · ".join(names)})
    return info


def cmd_play(args: argparse.Namespace) -> int:
    oid, db = _open_opponent(args)
    pid = _profile_arg(args, db)
    cpu = is_cpu_opponent(oid)
    league_ctx = _online_league_context(args, db, oid, pid, cpu)
    if league_ctx is False:
        db.close()
        return 2
    online_civil = _apply_online_civil_modes(args) if league_ctx else {"offense": False, "defense": False}
    if online_civil["defense"] and (getattr(args, "ml_defense_control", False)
                                    or getattr(args, "defense_model", None)):
        print("Refusing to start: online and Titans sessions call the Patriots 6-1 civil defense. "
              "Add --previous-defense to use --ml-defense-control / --defense-model instead.",
              file=sys.stderr)
        db.close()
        return 2
    active = _active_after_prep(db, oid, pid)
    # CPU games stay offense-only unless this session explicitly opts in.
    # Team-keyed league games always get defense calls (civil offense AND defense).
    cpu_defense = (bool(getattr(args, "cpu_defense", False)) or bool(league_ctx)) and cpu
    offense_only = cpu and not cpu_defense
    human_ml_control = bool(getattr(args, "ml_human_control", False)) and not cpu
    explicit_heuristic = bool(getattr(args, "heuristic_offense", False)) and not cpu
    defense_model = getattr(args, "defense_model", None)
    defense_model_path = getattr(args, "defense_model_path", None)
    explicit_defense_v1 = defense_model == "v1" and not offense_only
    human_defense_ml = (
        bool(getattr(args, "ml_defense_control", False)) or explicit_defense_v1
    ) and not offense_only
    if not cpu and human_ml_control and explicit_heuristic:
        print(
            "Refusing to start: pass only one of --ml-human-control or --heuristic-offense.",
            file=sys.stderr,
        )
        db.close()
        return 2
    if not cpu and not human_ml_control and not explicit_heuristic and not online_civil["offense"]:
        if not _confirm_heuristic_offense(args, oid):
            db.close()
            return 2
        explicit_heuristic = True
    if human_ml_control:
        from cfb_coach.madden.model import inference as ml_inference
        from cfb_coach.madden.model.schema import CoachingMode

        if ml_inference.resolve_mode(db) is not CoachingMode.EXPERIMENTAL:
            print(
                "Human offensive ML requires experimental mode. Run "
                "`python -m cfb_coach ml experimental` only when offense.json is already installed.",
                file=sys.stderr,
            )
            db.close()
            return 2
    if human_defense_ml and not explicit_defense_v1:
        from cfb_coach.madden.model import defense_coordinator as defense_mode

        if defense_mode.mode(db) != "experimental":
            print(
                "Human defensive ML requires experimental defense mode. "
                "Run `python -m cfb_coach ml defense-experimental --enable --db <absolute>` "
                "only when a trained defense artifact is already installed. "
                "To use the offline defense v1 file without that mode, pass --defense-model v1.",
                file=sys.stderr,
            )
            db.close()
            return 2
    overlay = _overlay_path(args)

    print(f"LIVE PLAY — Madden 27 Franchise vs {oid}  (db: {db.path})")
    offense_controller = "EXPERIMENTAL" if human_ml_control else "HEURISTIC"
    try:
        from cfb_coach.madden.playcaller import _civil_scheme_only

        if _civil_scheme_only(db):
            offense_controller = "CIVIL_SCHEME_ONLY (26 pass variants + 12 designed runs + red-zone plays only; no fallback)"
            from cfb_coach.madden.scheme.coordinator import warm_up

            warm_up(db)   # model + geometry load before the first snap (latency target 150 ms)
    except Exception:  # noqa: BLE001 — banner only
        pass
    from cfb_coach.madden.playcaller import _ravens_defense_ml

    ravens_on = _ravens_defense_ml(db)
    civil_on = offense_controller.startswith("CIVIL_SCHEME_ONLY")
    if offense_only:
        defense_controller = "OFF"
    elif ravens_on:
        defense_controller = RAVENS_CIVIL_DEFENSE_BANNER
    elif human_defense_ml:
        defense_controller = "EXPERIMENTAL"
    else:
        defense_controller = "HEURISTIC"
    print(f"OFFENSE CONTROLLER: {offense_controller}")
    print(f"DEFENSE CONTROLLER: {defense_controller}")
    if human_ml_control:
        print("HUMAN OFFENSE ML PILOT: ON for this play session only (opt-in).")
        print("  A human must confirm each call: accepted stays unknown until verify is touched.")
        print("  Instant rollback for next call: python -m cfb_coach ml heuristic")
    elif not cpu and not civil_on:
        print("HUMAN OFFENSE ML PILOT: OFF (heuristic offense; --heuristic-offense).")
    if defense_model == "v1" and offense_only:
        print("HUMAN DEFENSE V1: ignored (CPU games are offense-only; add --cpu-defense to opt in).")
    if cpu_defense:
        print("CPU DEFENSE: ON for this play session only (--cpu-defense).")
    if explicit_defense_v1:
        from cfb_coach.madden.model.defense_v1 import resolve_artifact_path

        v1_path = resolve_artifact_path(defense_model_path)
        print("HUMAN DEFENSE V1: ON for this play session only (opt-in, logged_unverified_v1).")
        print("  Offline eval did not beat the situation baseline. Calls are labeled EXPERIMENTAL or HEURISTIC.")
        print(f"  Artifact: {v1_path}")
        print("  A missing, invalid, illegal, slow, or failed artifact falls back to the established caller.")
        print("  Rollback: run play again without --defense-model v1 and without --ml-defense-control.")
        print("  Offense is unchanged. Rollback of offense stays `python -m cfb_coach ml heuristic`.")
    elif human_defense_ml:
        print("HUMAN DEFENSE PILOT: ON for this play session only (opt-in).")
        print("  A human must confirm each call: accepted stays unknown until verify is touched.")
        print("  An empty prior uses the defense v1 file when it is present; otherwise the call is HEURISTIC.")
        print("  Instant rollback for the next defensive call: "
              "python -m cfb_coach ml defense-experimental --disable --db \"$CFB_COACH_MADDEN_DB\"")
    elif not offense_only and not ravens_on:
        print("HUMAN DEFENSE PILOT: OFF (established defensive caller; use --ml-defense-control to opt in).")
    if ravens_on and not offense_only:
        print("  Civil defense is an untrained prior-only caller (0 verified Ravens executions). It picks by scheme")
        print("  legality + priors and logs every call so a later retrain learns per opponent team.")
        print("  USER shows UNVERIFIED until you verify it in-game. Needs the Ravens defensive book (Nickel 2-4 Wide,")
        print("  Dime 2-3 Odd) and the 24 Base + DB Fire macros installed in this league.")
    print(_profile_header(pid))
    if league_ctx:
        from cfb_coach.madden.online_league import format_scout

        label = f", name {league_ctx['opponent_label']!r}" if league_ctx.get("opponent_label") else ""
        from cfb_coach.madden.franchise import BUCS, GIANTS, TITANS
        if pid == TITANS:
            banner = "TITANS FRANCHISE"
        elif pid == GIANTS:
            banner = "GIANTS FRANCHISE"
        elif pid == BUCS:
            banner = "BUCS FRANCHISE"
        else:
            banner = "ONLINE LEAGUE"
        print(f"{banner}: {league_ctx['user_team']} vs {league_ctx['opponent_team']} "
              f"(logged as {oid}{label}, {league_ctx['opponent_type']}) — every game and snap is keyed by "
              "this team, never by a gamertag.")
        print(format_scout(league_ctx["_report"]))
        if civil_on:
            from cfb_coach.madden.model.call_outcome_log import git_revision
            from cfb_coach.madden.scheme.coordinator import offense_book_line

            print(offense_book_line(pid, git_revision()[0]))
    print(doctrine_line(profile_config(pid)["team"]))
    from cfb_coach.madden.playbook import NoActivePlaybook, active_books, load_pending

    need = ("offense",) if offense_only else ("offense", "defense")
    # Scheme datasets are the legal book for online civil offense (t337u/t351u) and for any
    # ravens_defense_ml session, including Lions ``--ravens-defense`` (t366u). A missing or
    # non-Ravens locked Lions defensive book must not block the session or every D call.
    scheme_sides = {s for s in need if (s == "defense" and ravens_on) or
                    (league_ctx and s == "offense" and civil_on)}
    try:
        from cfb_coach.madden.playbook import load_books

        if scheme_sides:
            have = load_books(db)
            hard = tuple(s for s in need if s not in scheme_sides)
            books = active_books(db, hard) if hard else {}
            for s in need:
                if s in have and s not in books and s != "defense":
                    books[s] = have[s]
            if "defense" in scheme_sides:
                books["defense"] = _ravens_scheme_book_record()
            if "offense" in scheme_sides and "offense" not in books:
                books["offense"] = {"name": "civil scheme catalog (t337u: scheme plays are the book)",
                                    "mode": "scheme dataset", "formations": {}}
        else:
            books = active_books(db, need)
    except NoActivePlaybook as exc:
        print(str(exc).replace("<opp>", oid), file=sys.stderr)
        db.close()
        return 2
    if ravens_on and not offense_only:
        o = ", ".join(active.get("offense") or []) or "none"
        print(f"Active macros (from last prep): O {len(active.get('offense') or [])}: {o} | "
              "D: Ravens civil only — each call shows its own 24 Base / DB Fire (and Zone It when chosen)")
    else:
        print(_active_line(active, offense_only))
    print(f"Locked book: O = {books['offense']['name']} [{books['offense']['mode']}]"
          + ("" if offense_only else f" · D = {books['defense']['name']} [{books['defense']['mode']}]")
          + " — calls stay inside it (playbook --game madden27 to list)")
    effective_offense = offense_controller
    if cpu and not civil_on:
        from cfb_coach.madden.model import inference as _inference
        from cfb_coach.madden.model.schema import CoachingMode as _Mode

        effective_offense = ("EXPERIMENTAL (CPU games use ML mode)"
                             if _inference.resolve_mode(db) is _Mode.EXPERIMENTAL else "HEURISTIC")
    print(_book_line("OFFENSE", effective_offense, books.get("offense")))
    if not offense_only:
        print(_book_line("DEFENSE", defense_controller, books.get("defense")))
    for side, rec in load_pending(db).items():
        if side == "offense" or not offense_only:
            print(f"  note: {side} custom book rev {rec.get('rev')} is PENDING — build it, then "
                  f"`prep --game madden27 -o {oid} --mark-applied` to switch live calls to it")
    if offense_only:
        print("CPU opponent — OFFENSE-ONLY coaching (no defense calls / no D macros).")
        print("Commands: result <text> | why | quit  (side d disabled)")
    else:
        print("User game — O + D. Prefix 'd ' for defense. Commands: side o|d | result <text> | why | quit")
    print("  Type D&D (+ yl) + previous play/coverage name, e.g. '2&7 my 35 stick wheel' | '1&10 cover 3 match'")
    print("  No game-clock or pre-snap showing input required. Prior look/outcome is optional.")
    print("  A play or result with no down (mesh, 4 verts, cover 2, +7, td, int) is the last snap, not a new call. undo removes it.")
    print("  Score (optional, us-them): --score 21-14, or `score 21-14` / `score clear` mid-game.")
    print("  Quarter is optional: --quarter 4, `quarter 4`, or `q4` on the sit line.")
    macros_on = _session_live_macros(args)

    def _active_now() -> dict:
        """Re-read the stored macros so a book edit during this session is the next snap's list."""
        from cfb_coach.madden.macros import load_selection

        return load_selection(db, oid) or active

    if macros_on:
        print("  Live macros: on. A stored macro shows when its trigger matches (live look, repeated")
        print("  tendency, red zone, two-minute, protecting a lead). --no-macros turns them off.")
    else:
        print("  Live macros: OFF. Plays still come out; no Custom Adjustment is suggested.")

    from cfb_coach.game_score import absorb_and_stamp, context_from_args, interpret_live_command, sit_prompt

    live_ctx = context_from_args(args)
    if live_ctx.describe():
        print(f"  Game situation: {live_ctx.describe()} (sticks until you update it)")

    if getattr(args, "once", None):
        sit = parse_madden_situation(args.once, default_side="offense")
        from cfb_coach.madden.model.inference import bind_opp_look

        bind_opp_look(sit, raw=args.once)
        absorb_and_stamp(sit, live_ctx)
        heard = format_heard(sit)
        print(heard)
        call = make_call(
            sit, oid, db, active_macros=_active_now(), live_macros=macros_on,
            allow_human_ml=human_ml_control,
            allow_human_defense_ml=human_defense_ml,
            defense_model=defense_model,
            defense_model_path=defense_model_path,
            cpu_defense=cpu_defense,
        )
        _maybe_shadow(db, sit, call, oid)
        if not getattr(call, "ravens_defense", None):  # ravens card already starts with PLAY
            print(call.headline())
        print(call.format())
        if _route_aware_text(call):
            print(_route_aware_text(call))
        if args.why:
            print(f"  ({call.rationale})")
        _write_overlay(overlay, call.format() if getattr(call, "ravens_defense", None)
                       else call.headline() + "\n" + call.format(), heard)
        if overlay is not None:
            print(f"  overlay → {overlay}")
        db.close()
        return 0

    use_html = not bool(getattr(args, "terminal", False) or getattr(args, "no_html", False))
    if use_html:
        from cfb_coach.live_server import LivePlayController, run_live_server
        from cfb_coach.madden.playbook import live_apply, live_book_info

        def _make(sit, **kwargs):
            kwargs.setdefault("live_macros", macros_on)
            kwargs.setdefault("active_macros", _active_now())
            kwargs.setdefault("allow_human_ml", human_ml_control)
            kwargs.setdefault("allow_human_defense_ml", human_defense_ml)
            kwargs.setdefault("defense_model", defense_model)
            kwargs.setdefault("defense_model_path", defense_model_path)
            kwargs.setdefault("cpu_defense", cpu_defense)
            return make_call(sit, oid, db, **kwargs)

        def _learn():
            from cfb_coach.madden.postgame import summary

            return summary(db, oid, profile=pid)

        ctrl = LivePlayController(
            db=db,
            opponent_id=oid,
            make_call=_make,
            parse_situation=parse_madden_situation,
            learn_summary=_learn,
            brand="Madden 27 Franchise",
            play_cmd="cfb-coach play --game madden27",
            dynasty=pid,
            dynasty_label=(
                f"{profile_config(pid)['label']} — {league_ctx['user_team']} vs {league_ctx['opponent_team']}"
                if league_ctx else profile_config(pid)["label"]
            ),
            league_context=league_ctx or None,
            cpu_only=offense_only,
            book_info=lambda: _online_book_info(
                live_book_info(db, cpu=offense_only, profile_label=profile_config(pid)["label"]),
                books if scheme_sides else None),
            book_apply=lambda rev: live_apply(db, rev),
            live_score=live_ctx.score,
            quarter=live_ctx.quarter,
            shadow_evaluate=_html_shadow_hook(db, oid),
            enable_execution_verify=True,
            # Owner's standing commitment: completed, reported snaps follow
            # the final recommended formation/play and any displayed action.
            # An explicit per-snap deviation always overrides this assumption.
            standing_execution_attestation=True,
            # Online civil defense: the same standing commitment covers the displayed Ravens call
            # (formation, play and its required / optional macro) on a completed, reported snap.
            standing_defense_attestation=bool(league_ctx and ravens_on),
        )
        print("HTML live input ON (default). Use --terminal / --no-html for classic sit> loop.")
        try:
            return run_live_server(
                ctrl,
                port=getattr(args, "html_port", None),
                open_browser=True,
            )
        finally:
            db.close()

    if overlay is not None:
        from cfb_coach.prep_browser import open_prep_html

        _write_overlay(overlay, "waiting for sit> …", f"Madden 27 vs {oid}")
        open_prep_html(overlay, open_browser=True)
        print(f"Overlay ON → {overlay}  (--no-overlay to disable)")
    else:
        print("Overlay OFF (--no-overlay)")
    print("-" * 60)

    side = "offense"
    last_call = last_sit = None
    last_cov: str | None = None
    last_concept: str | None = None
    shown_defense: list[tuple[str, str]] = []
    from cfb_coach.last_snap import LastSnapBook
    from cfb_coach.session import (
        arm_session_exit,
        close_armed_sessions,
        recover_unclosed_sessions,
        start_session,
    )

    try:
        recover_unclosed_sessions(db)
    except Exception:  # noqa: BLE001 — a failed recovery must not block the new game
        pass
    term_sess = start_session(oid, dynasty=pid, db=db, notes="terminal-live", league=league_ctx or None)
    try:
        arm_session_exit(db, term_sess.session_id)
    except Exception:  # noqa: BLE001 — the typed loop still runs if the handler cannot arm
        pass
    try:
        from cfb_coach.madden.model.call_outcome_log import record_session_run_config

        record_session_run_config(db, term_sess.session_id)
    except Exception:  # noqa: BLE001 — logging must not break live coaching
        pass
    snap_book = LastSnapBook(
        db, oid, parse_madden_situation, session_id=term_sess.session_id,
    )
    if live_ctx.score is not None:
        snap_book.spot.score_us = live_ctx.score.us
        snap_book.spot.score_them = live_ctx.score.them
    try:
        while True:
            try:
                raw = input(sit_prompt(side, live_ctx)).strip()
            except EOFError:
                print()
                break
            if not raw:
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                break
            if low in ("o", "side o", "offense"):
                side = "offense"
                print("  side → offense")
                continue
            if low in ("d", "side d", "defense"):
                if offense_only:
                    print("  CPU = offense-only — defense calls disabled")
                else:
                    side = "defense"
                    print("  side → defense")
                continue
            if low == "why" and last_call:
                print(f"  ({last_call.rationale})")
                continue
            if low in ("undo", "undo last"):
                print(snap_book.undo())
                if snap_book.spot.score_us is not None:
                    from cfb_coach.game_score import GameScore

                    live_ctx.score = GameScore(snap_book.spot.score_us, snap_book.spot.score_them or 0)
                continue
            score_msg = interpret_live_command(raw, live_ctx)
            if score_msg is not None:
                print(score_msg)
                if live_ctx.score is not None:
                    snap_book.spot.score_us = live_ctx.score.us
                    snap_book.spot.score_them = live_ctx.score.them
                continue
            note_raw = raw.split(" ", 1)[1].strip() if low.startswith(("result ", "log ")) else raw
            noted = snap_book.handle(note_raw)
            if noted is not None:
                print(noted)
                if snap_book.concept and last_call and last_call.side == "defense":
                    last_concept = snap_book.concept
                if snap_book.coverage and last_call and last_call.side == "offense":
                    last_cov = snap_book.coverage
                if snap_book.spot.score_us is not None:
                    from cfb_coach.game_score import GameScore

                    live_ctx.score = GameScore(snap_book.spot.score_us, snap_book.spot.score_them or 0)
                if snap_book.wrote:
                    for s in ("offense", "defense"):
                        tip = active_pivot(db, oid, s)
                        if tip and (s == "offense" or not offense_only):
                            print(f"  {tip}")
                continue

            sit = parse_madden_situation(raw, default_side=side)
            from cfb_coach.madden.model.inference import bind_opp_look

            bind_opp_look(sit, raw=raw)
            logged_look = (sit.extras or {}).get("opp_look")
            snap_book.stamp_situation(sit)
            absorb_and_stamp(sit, live_ctx)
            if str(getattr(sit, "side", "") or "").startswith("d"):
                if not isinstance(sit.extras, dict):
                    sit.extras = {}
                sit.extras["session_id"] = term_sess.session_id
                sit.extras["snap_seq"] = len(shown_defense) + 1
                sit.extras["defense_v1_recent"] = list(shown_defense)
            heard = format_heard(sit)
            print(heard)
            from cfb_coach.last_snap import snap_conflict_warning

            conflict = snap_conflict_warning(snap_book, sit)
            if conflict:
                print(conflict)
            call = make_call(
                sit, oid, db, active_macros=_active_now(), live_macros=macros_on,
                allow_human_ml=human_ml_control,
                allow_human_defense_ml=human_defense_ml,
                defense_model=defense_model,
                defense_model_path=defense_model_path,
                cpu_defense=cpu_defense,
                last_coverage=last_cov if sit.side == "offense" else None,
                last_concept=last_concept if sit.side == "defense" else None,
            )
            snap_book.assign_drive(sit)
            _maybe_shadow(db, sit, call, oid, session_id=term_sess.session_id)
            if not getattr(call, "ravens_defense", None):  # ravens card already starts with PLAY
                print(call.headline())
            print(call.format())
            if _route_aware_text(call):
                print(_route_aware_text(call))
            _write_overlay(overlay, call.format() if getattr(call, "ravens_defense", None)
                       else call.headline() + "\n" + call.format(), heard)
            last_call, last_sit = call, sit
            snap_book.remember_call(call, sit, opp_look=logged_look)
            if str(getattr(sit, "side", "") or "").startswith("d"):
                shown_defense.append((str(call.formation), str(call.play)))
                shown_defense = shown_defense[-20:]
            if sit.coverage_hint and sit.side == "offense":
                last_cov = sit.coverage_hint
            if sit.concept_hint and sit.side == "defense":
                last_concept = sit.concept_hint
    finally:
        try:
            close_armed_sessions(term_sess.session_id)
        except Exception:  # noqa: BLE001 — still close the database
            pass
        db.close()
    return 0
