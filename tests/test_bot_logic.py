from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from database import Boss, Database, compute_auto_extend
from matcher import find_best_boss, search_bosses
from vision import parse_kill_time


# --- Тесты парсинга времени и перехода через полночь ---

def test_parse_kill_time_full_date_ddmmyyyy() -> None:
    """Приоритетный формат DD.MM.YYYY HH:MM со скриншотов «Клан -> Боссы»."""
    tz = ZoneInfo("Europe/Kyiv")
    ts_kill = parse_kill_time("05.11.2026 07:42", tz_name="Europe/Kyiv")
    ts_resp = parse_kill_time("05.11.2026 13:42", tz_name="Europe/Kyiv", allow_future=True)

    assert datetime.fromtimestamp(ts_kill, tz=tz) == datetime(2026, 11, 5, 7, 42, 0, tzinfo=tz)
    assert datetime.fromtimestamp(ts_resp, tz=tz) == datetime(2026, 11, 5, 13, 42, 0, tzinfo=tz)
    assert ts_resp - ts_kill == 360 * 60


def test_parse_kill_time_midnight_rollover() -> None:
    tz = ZoneInfo("Europe/Kyiv")
    now_local = datetime(2026, 5, 10, 0, 3, 0, tzinfo=tz)
    now_utc = now_local.astimezone(timezone.utc)

    ts = parse_kill_time("23:55", tz_name="Europe/Kyiv", now_utc=now_utc)
    assert datetime.fromtimestamp(ts, tz=tz) == datetime(2026, 5, 9, 23, 55, 0, tzinfo=tz)


def test_parse_kill_time_ddmm_format_and_new_year() -> None:
    tz = ZoneInfo("Europe/Kyiv")
    now_local = datetime(2026, 1, 1, 0, 15, 0, tzinfo=tz)
    ts = parse_kill_time("31.12 23:50", tz_name="Europe/Kyiv", now_utc=now_local.astimezone(timezone.utc))
    assert datetime.fromtimestamp(ts, tz=tz) == datetime(2025, 12, 31, 23, 50, 0, tzinfo=tz)


def test_parse_kill_time_invalid() -> None:
    with pytest.raises(ValueError):
        parse_kill_time("25:99")
    with pytest.raises(ValueError):
        parse_kill_time("32.13.2026 10:00")


# --- Тесты автопродления и защиты от дублей/устаревших киллов ---

def test_compute_auto_extend_multiple_cycles() -> None:
    next_ts = 1_700_000_000
    respawn_min = 360
    respawn_sec = respawn_min * 60
    grace = 600

    now_ts = next_ts + 2 * respawn_sec + grace + 10
    new_ts, missed, extended = compute_auto_extend(
        next_respawn_ts=next_ts,
        respawn_minutes=respawn_min,
        missed_cycles=0,
        now_ts=now_ts,
        grace_period_seconds=grace,
    )
    assert extended is True
    assert missed == 3
    assert new_ts == next_ts + 3 * respawn_sec


@pytest.mark.asyncio
async def test_database_stale_kill_protection_and_screen_respawn(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "test.db"), seed_path=None)
    await db.connect()
    try:
        boss = await db.add_boss(
            region="Гиран",
            name_ru="Бегемот",
            name_en="Behemot",
            respawn_minutes=360,
            aliases=["Чудовище"],
        )

        # Свежий килл со скрина #1 (07:42 -> респ 13:42)
        kill_new = parse_kill_time("05.11.2026 07:42", tz_name="Europe/Kyiv")
        resp_new = parse_kill_time("05.11.2026 13:42", tz_name="Europe/Kyiv", allow_future=True)
        timer, updated = await db.upsert_timer(
            boss.id, kill_new, boss.respawn_minutes, next_respawn_ts=resp_new, force=False
        )
        assert updated is True
        assert timer.next_respawn_ts == resp_new

        # Старый килл при скролле со скрина #2 (01:42 -> 07:42): должен быть пропущен
        kill_old = parse_kill_time("05.11.2026 01:42", tz_name="Europe/Kyiv")
        resp_old = parse_kill_time("05.11.2026 07:42", tz_name="Europe/Kyiv", allow_future=True)
        timer_after, updated_old = await db.upsert_timer(
            boss.id, kill_old, boss.respawn_minutes, next_respawn_ts=resp_old, force=False
        )
        assert updated_old is False
        assert timer_after.last_kill_ts == kill_new
        assert timer_after.next_respawn_ts == resp_new

        # Тот же самый дубль (07:42): тоже пропускается
        _, updated_dup = await db.upsert_timer(
            boss.id, kill_new, boss.respawn_minutes, next_respawn_ts=resp_new, force=False
        )
        assert updated_dup is False

        # Принудительная правка вручную (force=True): перезаписывает даже более ранним временем
        timer_forced, updated_forced = await db.upsert_timer(
            boss.id, kill_old, boss.respawn_minutes, force=True
        )
        assert updated_forced is True
        assert timer_forced.last_kill_ts == kill_old
        assert timer_forced.next_respawn_ts == kill_old + 360 * 60
    finally:
        await db.close()


# --- Тесты разделения Пробужденных и обычных боссов ---

@pytest.fixture
def sample_bosses() -> list[Boss]:
    return [
        Boss(1, "Глудио", "Руины Отчаяния", "Келсус", "Kelsus", ["Кельсус"], 360),
        Boss(2, "Дион", "Пасека", "Фелис", "Felis", ["Фелиция"], 240),
        Boss(3, "Дион", "Пасека", "Пробужденная Фелис", "Awakened Felis", [], 120),
        Boss(4, "Дион", "Земля Казненных", "Гарет", "Gareth", [], 360),
        Boss(5, "Дион", "Земля Казненных", "Пробужденный Гарет", "Awakened Gareth", [], 360),
        Boss(6, "Гиран", "Укрепление Брека", "Брека", "Breka", [], 240),
    ]


def test_matcher_awakened_strict_isolation(sample_bosses: list[Boss]) -> None:
    # Обычная Фелис <-> Пробужденная Фелис
    normal, _ = find_best_boss("Фелис", sample_bosses)
    awakened, _ = find_best_boss("Пробужденная Фелис", sample_bosses)
    assert normal is not None and normal.id == 2
    assert awakened is not None and awakened.id == 3

    # Пробужденный Брека отсутствует в списке sample_bosses -> НЕ должен сматчиться на обычного Бреку!
    missing_aw, score = find_best_boss("Пробужденный Брека", sample_bosses)
    assert missing_aw is None
    assert score == 0.0

    # И английский вариант тоже строго изолирован
    missing_en, _ = find_best_boss("Awakened Breka", sample_bosses)
    assert missing_en is None

    # Обычный запрос не должен матчиться на Пробужденного, если обычного нет в базе
    only_awakened = [b for b in sample_bosses if b.id == 3]
    should_be_none, _ = find_best_boss("Фелис", only_awakened)
    assert should_be_none is None


def test_matcher_kelsus_alias(sample_bosses: list[Boss]) -> None:
    boss, score = find_best_boss("Кельсус", sample_bosses)
    assert boss is not None and boss.name_ru == "Келсус"
    assert score == 100.0


def test_autocomplete_awakened_search(sample_bosses: list[Boss]) -> None:
    # Короткий префикс "проб" находит пробужденных для удобства автокомплита
    res = search_bosses("проб", sample_bosses)
    assert any(b.name_ru == "Пробужденная Фелис" for b in res)
    assert any(b.name_ru == "Пробужденный Гарет" for b in res)