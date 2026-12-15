"""CFB 27 civil dynasty config (team is a config value, not hard-coded)."""
from __future__ import annotations

import json
from typing import Any

from cfb_coach.cfb_scheme.book import DATA_DIR

CONFIG_FILE = DATA_DIR / "dynasty.json"
TEAM_META_KEY = "cfb27_civil_team"
CIVIL_DYNASTY_CHOICES = ("civil", "utah", "custom")


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def is_civil_dynasty(raw: str | None) -> bool:
    return (raw or "").strip().lower().replace("-", "_") in CIVIL_DYNASTY_CHOICES


def resolve_team(db: Any, explicit: str | None) -> tuple[str, str]:
    """(team, source). --team wins and is saved; else the saved team; else the config default."""
    if explicit and explicit.strip():
        team = explicit.strip()
        if db is not None:
            db.set_meta(TEAM_META_KEY, team)
        return team, "--team"
    if db is not None:
        saved = db.get_meta(TEAM_META_KEY)
        if saved:
            return saved, "saved"
    cfg = load_config()
    return cfg["team"], "config" + ("" if cfg.get("team_confirmed") else " (unconfirmed)")
