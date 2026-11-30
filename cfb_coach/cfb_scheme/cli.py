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
    session = CivilSchemeSession(db, oid, dynasty=cfg["dynasty_id"], team=team,
                                 cpu_defense=bool(getattr(args, "cpu_defense", False)), defense_on=defense_on)
    offense_only = not session.defense_on
    print(f"LIVE PLAY — CFB 27 civil dynasty — {team} vs {raw_opp.strip()} [{oid}]  (db: {db.path})")
    print(f"Team: {team} ({team_src}) · game type: {session.game_type} (logged separately per opponent)")
    print(bk.banner_line(books, _commit()))
    if offense_only:
        why = "CPU game — add --cpu-defense for defensive calls" if cpu else "--no-civil-defense"
        print(f"DEFENSE: OFF ({why}) — offense-only coaching")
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
        print(call.format())
        db.close()
        return 0

    use_html = not bool(getattr(args, "terminal", False) or getattr(args, "no_html", False))
    if use_html:
        from cfb_coach.live_server import LivePlayController, run_live_server

        ctrl = LivePlayController(
            db=db, opponent_id=oid, make_call=session, parse_situation=parse_situation,
            learn_summary=lambda: _summary(db, oid, session.game_type),
            brand="CFB Coach · civil book", play_cmd="cfb-coach play --civil-scheme-only",
            dynasty=cfg["dynasty_id"], dynasty_label=f"{team} (civil book)", dynasty_source=team_src,
            cpu_only=offense_only, book_info=None, book_apply=None,
            live_score=live_ctx.score, quarter=live_ctx.quarter,
        )
        print("HTML live input ON (default). Use --terminal / --no-html for classic sit> loop.")
        try:
            return run_live_server(ctrl, port=getattr(args, "html_port", None), open_browser=True)
        finally:
            db.close()

    from cfb_coach.last_snap import LastSnapBook
    from cfb_coach.madden.model.inference import bind_opp_look

    snap_book = LastSnapBook(db, oid, parse_situation)
    default_side = "offense"
    last_call = None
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
            note_raw = raw.split(" ", 1)[1].strip() if low.startswith(("result ", "log ")) else raw
            noted = snap_book.handle(note_raw)
            if noted is not None:
                print(noted)
                continue
            sit = parse_situation(raw, default_side=default_side)
            bind_opp_look(sit, raw=raw)
            logged_look = (sit.extras or {}).get("opp_look")
            snap_book.stamp_situation(sit)
            absorb_and_stamp(sit, live_ctx)
            print(format_heard(sit))
            call = session(sit)
            print(call.format())
            last_call = call
            snap_book.remember_call(call, sit, opp_look=logged_look)
    finally:
        db.close()
    return 0
