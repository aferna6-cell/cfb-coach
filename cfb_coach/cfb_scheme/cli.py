"""`cfb-coach play --game cfb27 --civil-scheme-only` (CFB 27 civil dynasty) entry point."""
from __future__ import annotations

import argparse
from typing import Any

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.cfb_scheme.live import CPU_OPPONENT, CivilSchemeSession, ensure_opponent, opponent_id_for
from cfb_coach.cfb_scheme.mode import load_config, resolve_team


def _commit() -> str | None:
    try:
        from cfb_coach.madden.model.call_outcome_log import git_revision

        commit, branch = git_revision()
        return f"{commit[:9]} ({branch})" if commit else None
    except Exception:  # noqa: BLE001
        return None


def _summary(db: Any, oid: str, game_type: str) -> str:
    rows = db.conn.execute(
        "SELECT side, COUNT(*) AS n FROM cfb27_civil_calls WHERE opponent_id = ? AND game_type = ? GROUP BY side",
        (oid, game_type),
    ).fetchall()
    parts = [f"{r['side']} {r['n']}" for r in rows]
    return f"CFB 27 civil calls logged vs {oid} ({game_type}): " + (", ".join(parts) or "none")


def book_info(books: Any, *, cpu: bool, team: str | None) -> dict[str, Any]:
    """Live-window book panel in the Madden ``live_book_info`` shape, for the CFB civil books."""
    forms: dict[str, list[str]] = {}
    for v in books.callable_variants:
        plays = forms.setdefault(v.formation, [])
        if v.base_play not in plays:
            plays.append(v.base_play)
    names = [f"O {books.offense_meta.get('book_label')} [civil book]"]
    if not cpu:
        names.append(f"D {books.defense_meta.get('book_label')} [civil book]")
        for c in books.defense:
            plays = forms.setdefault(f"D · {c.formation}", [])
            p = "3 Double Cloud" if c.call_id == "h3_run_d" else c.play
            if p not in plays:
                plays.append(p)
    return {"dynasty": team or "CFB 27 Dynasty", "context_label": "Dynasty", "game_label": "CFB 27",
            "name": " · ".join(names), "callable_rev": 1, "confirmed": True, "pending_rev": None,
            "pending_edits": 0, "pending_text": "", "formations": forms, "empty_text": ""}


def bayes_off_line(args: argparse.Namespace) -> str:
    if (getattr(args, "bayes_policy", None) or "shadow") == "off":
        return "BAYES ENGINE: OFF (--bayes-policy off) — the pre-Phase-2 live coach only"
    return "BAYES ENGINE: unavailable this session — live coach unchanged"


def make_bayes_sidecar(args: argparse.Namespace, db: Any, oid: str, *, team: str | None) -> Any:
    """Phase 2 Bayesian sidecar. shadow (default) never changes a call; cpu-lab / human-compete only when passed.

    A wrong mode for the game type stops before the first snap; any other start-up error leaves the live coach alone."""
    mode = getattr(args, "bayes_policy", None) or "shadow"
    if mode == "off" or db is None:
        return None
    from cfb_coach.cfb_bayes.shadow import BayesSidecar, check_mode

    game_type = "cpu" if oid == CPU_OPPONENT else "human"
    try:
        check_mode(mode, game_type)
    except ValueError as exc:
        raise SystemExit(str(exc))
    try:
        return BayesSidecar(db, opponent_id=oid, game_type=game_type, mode=mode, team=team,
                            season=getattr(args, "season", None), cpu_difficulty=getattr(args, "cpu_difficulty", None),
                            roster_context=getattr(args, "roster_note", None), code_version=_commit(),
                            attestation=True)
    except Exception as exc:  # noqa: BLE001 — the live coach runs without the sidecar
        print(f"BAYES ENGINE: failed to start ({exc.__class__.__name__}: {exc}) — live coach unchanged")
        return None


def def_bayes_off_line(args: argparse.Namespace, defense_on: bool) -> str:
    if not defense_on:
        return "DEF BAYES ENGINE: not started (no defensive calls this session)"
    if (getattr(args, "def_bayes_policy", None) or "shadow") == "off":
        return "DEF BAYES ENGINE: OFF (--def-bayes-policy off) — the pre-Phase-1 defensive coach only"
    return "DEF BAYES ENGINE: unavailable this session — live defensive coach unchanged"


def make_def_bayes_sidecar(args: argparse.Namespace, db: Any, oid: str, *, defense_on: bool) -> Any:
    """Defensive Phase 1 shadow sidecar (shadow by default; off = rollback). It has no active mode."""
    mode = getattr(args, "def_bayes_policy", None) or "shadow"
    if mode == "off" or db is None or not defense_on:
        return None
    from cfb_coach.cfb_def_bayes.shadow import DefBayesSidecar, check_mode
    try:
        check_mode(mode)
    except ValueError as exc:
        raise SystemExit(str(exc))
    try:
        return DefBayesSidecar(db, opponent_id=oid, game_type="cpu" if oid == CPU_OPPONENT else "human", mode=mode,
                               code_version=_commit())
    except Exception as exc:  # noqa: BLE001 — the live coach runs without the defensive sidecar
        print(f"DEF BAYES ENGINE: failed to start ({exc.__class__.__name__}: {exc}) — live defensive coach unchanged")
        return None


def resolve_defense_scheme(requested: str | None, cpu: bool) -> tuple[str | None, str]:
    """(scheme passed to CivilSchemeSession or None for the 4-2-5 scheme, how it was chosen)."""
    if requested == "425":
        return None, "--defense-scheme 425 (rollback)"
    if requested == "p2-nwt":
        return "p2-nwt", "--defense-scheme p2-nwt"
    if cpu:
        return None, "CPU game default (unchanged)"
    return "p2-nwt", "default for human games"


def cmd_play_civil(args: argparse.Namespace) -> int:
    from cfb_coach.cli import _call_db
    from cfb_coach.game_score import absorb_and_stamp, context_from_args, interpret_live_command, sit_prompt
    from cfb_coach.situation import format_heard, parse_situation

    raw_opp = getattr(args, "opponent", None) or getattr(args, "opponent_team", None)
    if not raw_opp:
        raise SystemExit("play: --opponent / -o is required (the opponent's CFB team, or cpu)")
    if getattr(args, "civil_defense", False) and getattr(args, "no_civil_defense", False):
        raise SystemExit("choose one of --civil-defense / --no-civil-defense")
    try:
        books = bk.load()
    except bk.BookError as exc:
        raise SystemExit(f"CFB 27 civil book failed its contract — not calling plays: {exc}")
    oid = opponent_id_for(raw_opp)
    db = _call_db(getattr(args, "db", None))
    cfg = load_config()
    team, team_src = resolve_team(db, getattr(args, "team", None))
    ensure_opponent(db, oid, raw_opp.strip())
    cpu = oid == CPU_OPPONENT
    defense_on = not getattr(args, "no_civil_defense", False)
    bayes = make_bayes_sidecar(args, db, oid, team=team)
    requested = getattr(args, "defense_scheme", None)
    if requested == "p2-nwt" and getattr(args, "bayes_policy", "shadow") == "cpu-lab":
        raise SystemExit("--defense-scheme p2-nwt is not allowed with --bayes-policy cpu-lab (CPU lab v2 stays offense-only)")
    # Default: p2-nwt for human opponents, the unchanged 4-2-5 scheme for CPU. "425" = explicit rollback to the 4-2-5 scheme.
    defense_scheme, scheme_src = resolve_defense_scheme(requested, cpu)
    session = CivilSchemeSession(db, oid, dynasty=cfg["dynasty_id"], team=team,
                                 cpu_defense=bool(getattr(args, "cpu_defense", False)), defense_on=defense_on,
                                 bayes=bayes, defense_scheme=defense_scheme)
    # the 4-2-5 shadow sidecar models the 4-2-5 scheme only; it is not started for the opt-in Phase 2 defense
    session.def_bayes = (None if session.p2 is not None
                         else make_def_bayes_sidecar(args, db, oid, defense_on=session.defense_on))
    offense_only = not session.defense_on
    defense_tag = "OFF" if offense_only else ("DEF2-NWT (Nickel Wide + 3-4 Tite)" if session.p2 is not None else "4-2-5 Zone Pressure")
    print(f"LIVE PLAY — CFB 27 civil dynasty — {team} vs {raw_opp.strip()} [{oid}]  (db: {db.path})")
    print(f"Team: {team} ({team_src}) · game type: {session.game_type} (logged separately per opponent)")
    print(bk.banner_line(books, _commit()))
    print(bayes.banner() if bayes is not None else bayes_off_line(args))
    if session.p2 is not None and session.defense_on:
        print("DEF BAYES ENGINE: not used with the p2-nwt defense (4-2-5 shadow model only; P2 snaps log to cfb27_def2_nwt_snaps)")
    else:
        print(session.def_bayes.banner() if session.def_bayes is not None else def_bayes_off_line(args, session.defense_on))
    print("OFFENSE CONTROLLER: CIVIL_SCHEME_ONLY (Madden civil coordinator — run-pass mix, sibling mix, "
          "trailing-late, coverage beater — on the CFB 27 custom offense book)")
    if session.p2 is not None and session.defense_on:
        from cfb_coach import cfb_def2_nwt
        print("DEFENSE SCHEME: p2-nwt — " + cfb_def2_nwt.LABEL + f" ({scheme_src}); roll back with --defense-scheme 425")
        print("DEFENSE CONTROLLER: " + cfb_def2_nwt.LABEL + " — Nickel Wide + 3-4 Tite, catalog v1.0")
    else:
        print("DEFENSE SCHEME: " + ("OFF" if not session.defense_on else f"4-2-5 Zone Pressure, 17 calls ({scheme_src})"))
        print("DEFENSE CONTROLLER: " + ("OFF" if not session.defense_on else
              "RAVENS_DEFENSE_ML path (Madden --ravens-defense coordinator, untrained prior-only) on 4-2-5 Zone Pressure"))
    if offense_only:
        why = "CPU game — add --cpu-defense for defensive calls" if cpu else "--no-civil-defense"
        print(f"DEFENSE: OFF ({why}) — offense-only coaching")
    elif session.p2 is not None:
        print("DEFENSE: ON — CFB27-DEF2-NWT (Nickel Wide + 3-4 Tite, rules-based). Prefix 'd ' for defense; "
              "optional looks: 2x2 | trips | 4x1 | empty | bunch | rpo | qb run | i-form | slot left/right | hb left/right")
    else:
        print("DEFENSE: ON — 4-2-5 Zone Pressure only, every call with its adjustments. Prefix 'd ' for defense.")
        print("  Add the look on the sit line for the right card: bunch | trips | 2x2 | empty | rpo | qb run")
    print("Shorthand: 1&10 | 2&7 | 3&8 | rz 3&2 | my 35 | opp 40 · score 21-14 · q4 · result <text> · quit")

    live_ctx = context_from_args(args)
    if live_ctx.describe():
        print(f"  Game situation: {live_ctx.describe()} (sticks until you update it)")

    if getattr(args, "once", None):
        sit = parse_situation(args.once, default_side=getattr(args, "side", None) or "offense")
        absorb_and_stamp(sit, live_ctx)
        print(format_heard(sit))
        call = session(sit)
        if not getattr(call, "ravens_defense", None) and not getattr(call, "p2_nwt", None):
            print(call.headline())
        print(call.format())
        db.close()
        return 0

    use_html = not bool(getattr(args, "terminal", False) or getattr(args, "no_html", False))
    if use_html:
        from cfb_coach.live_server import LivePlayController, run_live_server

        # Aidan t526u: the Madden live page and flow (same layout, call display, verify, logging), CFB books.
        ctrl = LivePlayController(
            db=db, opponent_id=oid, make_call=session, parse_situation=parse_situation,
            learn_summary=lambda: _summary(db, oid, session.game_type),
            brand="CFB 27 Dynasty · civil book", play_cmd="cfb-coach play --game cfb27 --civil-scheme-only",
            dynasty=cfg["dynasty_id"], dynasty_label=f"{team} (civil book) vs {raw_opp.strip()} · defense: {defense_tag}",
            dynasty_source=team_src, cpu_only=offense_only,
            book_info=lambda: book_info(books, cpu=offense_only, team=team), book_apply=None,
            live_score=live_ctx.score, quarter=live_ctx.quarter,
            enable_execution_verify=True, standing_execution_attestation=True,
            standing_defense_attestation=not offense_only, layout="madden",
        )
        print("HTML live input ON (default). Use --terminal / --no-html for classic sit> loop.")
        try:
            return run_live_server(ctrl, port=getattr(args, "html_port", None), open_browser=True)
        finally:
            db.close()

    from cfb_coach.last_snap import LastSnapBook
    from cfb_coach.madden.model.inference import bind_opp_look

    from cfb_coach.cfb_scheme import tags as snap_tags

    snap_book = LastSnapBook(db, oid, parse_situation)
    print("Optional one-word tag after a result (never required): defense -> run rpo screen quick mesh cross "
          "flood verts · offense -> c0 c1 c2 c2m c3 c4 c6 c9 tampa blitz  (or on the result line: '+7 c3')")
    pending_tag: str | None = None
    default_side = "offense"
    last_call = None
    last_cov = last_concept = None
    try:
        while True:
            try:
                raw = input(sit_prompt(default_side, live_ctx)).strip()
            except EOFError:
                print()
                break
            if not raw:
                continue
            low = raw.lower()
            if low in ("q", "quit", "exit"):
                break
            if low in ("o", "side o", "offense"):
                default_side = "offense"
                print("  side → offense")
                continue
            if low in ("d", "side d", "defense"):
                if offense_only:
                    print("  defense calls are off this session")
                else:
                    default_side = "defense"
                    print("  side → defense")
                continue
            if low == "why" and last_call is not None:
                print(f"  ({last_call.rationale})")
                continue
            if low in ("undo", "undo last"):
                print(snap_book.undo())
                continue
            msg = interpret_live_command(raw, live_ctx)
            if msg is not None:
                print(msg)
                continue
            tag_side = getattr(snap_book.call, "side", None) or default_side
            tag_word = raw.split(" ", 1)[1].strip() if low.startswith(("t ", "tag ")) else raw
            if snap_book.call is not None and snap_tags.is_tag(tag_word, tag_side):
                if snap_book.logged_id is not None:
                    stored = snap_tags.tag_snap(db, snap_book.logged_id, tag_side, tag_word, oid, snap_book.sit)
                    print(f"  tagged last snap: {stored}")
                else:
                    pending_tag = tag_word
                    print(f"  tag '{snap_tags.expand(tag_word, tag_side)}' saved — it lands with the result")
                continue
            note_raw = raw.split(" ", 1)[1].strip() if low.startswith(("result ", "log ")) else raw
            note_raw = snap_tags.expand_result_tail(note_raw, tag_side)
            noted = snap_book.handle(note_raw)
            if noted is not None:
                print(noted)
                if pending_tag and snap_book.logged_id is not None:
                    stored = snap_tags.tag_snap(db, snap_book.logged_id, tag_side, pending_tag, oid, snap_book.sit)
                    print(f"  tagged: {stored}")
                pending_tag = None
                continue
            sit = parse_situation(raw, default_side=default_side)
            bind_opp_look(sit, raw=raw)
            logged_look = (sit.extras or {}).get("opp_look")
            snap_book.stamp_situation(sit)
            absorb_and_stamp(sit, live_ctx)
            print(format_heard(sit))
            call = session(sit, last_coverage=last_cov if sit.side == "offense" else None,
                           last_concept=last_concept if sit.side == "defense" else None)
            if not getattr(call, "ravens_defense", None) and not getattr(call, "p2_nwt", None):   # those cards already start with the call
                print(call.headline())
            print(call.format())
            last_call = call
            if sit.coverage_hint and sit.side == "offense":
                last_cov = sit.coverage_hint
            if sit.concept_hint and sit.side == "defense":
                last_concept = sit.concept_hint
            snap_book.remember_call(call, sit, opp_look=logged_look)
            pending_tag = None
            print(snap_tags.hint_line(sit.side))
    finally:
        db.close()
    return 0
