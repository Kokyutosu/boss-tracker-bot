from __future__ import annotations

import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Отсутствует обязательная переменная окружения: {name}")
    return value


def _require_int_env(name: str) -> int:
    raw = _require_env(name)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}") from exc


def _optional_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    discord_token: str
    gemini_api_key: str
    screenshot_channel_id: int
    notify_channel_id: int
    ping_role_id: int | None = None
    guild_id: int | None = None
    game_timezone: str = "Europe/Kyiv"
    remind_before_minutes: int = 5
    grace_period_minutes: int = 10
    db_path: str = "boss_timers.db"
    seed_path: str = "bosses_seed.json"
    gemini_primary_model: str = "gemini-2.5-flash"
    gemini_fallback_model: str = "gemini-2.5-flash-lite"
    vision_rate_limit_seconds: float = 4.0
    log_level: str = "INFO"

    @classmethod
    def load(cls, env_file: str | None = None) -> "Config":
        load_dotenv(dotenv_path=env_file)

        tz_name = os.getenv("GAME_TIMEZONE", "Europe/Kyiv").strip() or "Europe/Kyiv"
        # Проверяем корректность часового пояса при старте
        ZoneInfo(tz_name)

        return cls(
            discord_token=_require_env("DISCORD_TOKEN"),
            gemini_api_key=_require_env("GEMINI_API_KEY"),
            screenshot_channel_id=_require_int_env("SCREENSHOT_CHANNEL_ID"),
            notify_channel_id=_require_int_env("NOTIFY_CHANNEL_ID"),
            ping_role_id=_optional_int_env("PING_ROLE_ID"),
            guild_id=_optional_int_env("GUILD_ID"),
            game_timezone=tz_name,
            remind_before_minutes=int(os.getenv("REMIND_BEFORE_MINUTES", "5")),
            grace_period_minutes=int(os.getenv("GRACE_PERIOD_MINUTES", "10")),
            db_path=os.getenv("DB_PATH", "boss_timers.db").strip() or "boss_timers.db",
            seed_path=os.getenv("SEED_PATH", "bosses_seed.json").strip() or "bosses_seed.json",
            gemini_primary_model=os.getenv("GEMINI_PRIMARY_MODEL", "gemini-2.5-flash").strip(),
            gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip(),
            vision_rate_limit_seconds=float(os.getenv("VISION_RATE_LIMIT_SECONDS", "4.0")),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        )