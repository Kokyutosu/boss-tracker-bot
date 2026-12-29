from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from database import Boss, Database, compute_auto_extend
from matcher import find_best_boss, search_bosses
from vision import build_vision_prompt, parse_kill_time

SEED_FILE = Path(__file__).resolve().parent.parent / "bosses_seed.json"


# --- Тесты справочника bosses_seed.json (53 босса) ---

@pytest.mark.asyncio
async def test_seed_contains_exact_53_bosses_and_new_fields(tmp_path: Path) -> None:
    raw = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    assert len(raw) == 53

    db = Database(db_path=str(tmp_path / "seed_test.db"), seed_path=str(SEED_FILE))
    await db.connect()
    try:
        bosses = await db.get_all_bosses()
        assert len(bosses) == 53

        by_name = {b.name_ru: b for b in bosses}
        # Пробужденные боссы не должны быть отдельными записями
        assert "Пробужденная Фелис" not in by_name
        assert "Пробужденный Гарет" not in by_name
        assert "Пробужденный Брека" not in by_name
        assert "Тромба" not in by_name

        # Проверка новых атрибутов
        assert by_name["Глаки"].is_purple is True
        assert by_name["Глаки"].spawn_chance == 100
        assert by_name["Глаки"].after_restart_minutes == 840

        assert by_name["Фаробос"].region == "Глудио"
        assert by_name["Фаробос"].respawn_minutes == 270
        assert by_name["Фаробос"].name_en == ""
        assert "Тромба" in by_name["Фаробос"].aliases

        assert by_name["Буря"].name_en == "Tempest"
        assert by_name["Буря"].location == "Хранилище Трупов"

        assert by_name["Олукт"].spawn_chance == 33
        assert by_name["Олукт"].is_purple is True
        assert "Олкут" in by_name["Олукт"].aliases

        # Промпт корректно собирается даже с пустыми name_en
        prompt = build_vision_prompt(bosses)
        assert "- Фаробос | алиасы: Тромба, Tromba (Глудио)" in prompt
        assert " /  " not in prompt
    finally:
        await db.close()


# --- Тесты матчинга пробужденных, Тромбы и старых названий ---

@pytest.fixture
def seeded_bosses() -> list[Boss]:
    raw = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    return [
        Boss(
            id=idx,
            region=item["region"],
            location=item.get("location", ""),
            name_ru=item["name_ru"],
            name_en=item.get("name_en", ""),
            aliases=item.get("aliases", []),
            respawn_minutes=item["respawn_minutes"],
            spawn_chance=item.get("spawn_chance", 100),
            after_restart_minutes=item.get("after_restart_minutes"),
            is_purple=bool(item.get("is_purple", False)),
        )
        for idx, item in enumerate(raw, start=1)
    ]


def test_matcher_awakened_merges_into_normal_bosses(seeded_bosses: list[Boss]) -> None:
    for query, expected in [
        ("Пробужденная Фелис", "Фелис"),
        ("Пробуждённая Фелис", "Фелис"),
        ("Awakened Felis", "Фелис"),
        ("Фелис", "Фелис"),
        ("Пробужденный Гарет", "Гарет"),
        ("Awakened Gareth", "Гарет"),
        ("Awakened Gahareth", "Гарет"),
        ("Гарет", "Гарет"),
        ("Пробужденный Брека", "Брека"),
        ("Awakened Breka", "Брека"),
        # Даже пробужденная версия другого босса не путается с Гаретом/Фелис/Брекой
        ("Пробужденный Кельсус", "Кельсус"),
        ("Пробужденный Матура", "Матура"),
    ]:
        boss, score = find_best_boss(query, seeded_bosses)
        assert boss is not None, f"Не найден босс для запроса {query!r}"
        assert boss.name_ru == expected, f"{query!r} сматчился на {boss.name_ru!r} вместо {expected!r}"
        assert score >= 95.0


def test_matcher_tromba_and_renamed_bosses(seeded_bosses: list[Boss]) -> None:
    for query, expected in [
        ("Тромба", "Фаробос"),
        ("Tromba", "Фаробос"),
        ("Фаробос", "Фаробос"),
        ("Василиск", "Базил"),
        ("Келсус", "Кельсус"),
        ("Шабан", "Сабан"),
        ("Зараженная Крума", "Зараженный Крума"),
        ("Ядро", "Сусцептор Ядра"),
        ("Черная Лили", "Черная Лилия"),
        ("Бегемот", "Чудовище"),
        ("Олкут", "Олукт"),
        ("Stan", "Каменук"),
        ("Sharka", "Шарка"),
        ("Mutant Cruma", "Мутант Крума"),
        ("Барон", "Барон"),
        ("Сайракс", "Сайракс"),
    ]:
        boss, _ = find_best_boss(query, seeded_bosses)
        assert boss is not None and boss.name_ru == expected

    # Автокомплит находит и по старому имени, и по "Пробужденный"
    ac_tromba = search_bosses("тромба", seeded_bosses)
    assert ac_tromba and ac_tromba[0].name_ru == "Фаробос"
    ac_aw = search_bosses("пробужденный гарет", seeded_bosses)
    assert ac_aw and ac_aw[0].name_ru == "Гарет"


# --- Тесты парсинга времени ---

def test_parse_kill_time_full_date_and_midnight() -> None:
    tz = ZoneInfo("Europe/Kyiv")
    ts_kill = parse_kill_time("05.11.2026 07:42", tz_name="Europe/Kyiv")
    ts_resp = parse_kill_time("05.11.2026 13:42", tz_name="Europe/Kyiv", allow_future=True)
    assert ts_resp - ts_kill == 360 * 60

    now_local = datetime(2026, 5, 10, 0, 3, 0, tzinfo=tz)
    ts_mid = parse_kill_time("23:55", tz_name="Europe/Kyiv", now_utc=now_local.astimezone(timezone.utc))
    assert datetime.fromtimestamp(ts_mid, tz=tz) == datetime(2026, 5, 9, 23, 55, 0, tzinfo=tz)


# --- Тесты защиты от дублей и автопродления ---

@pytest.mark.asyncio
async def test_database_upsert_same_boss_awakened_and_normal(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "test.db"), seed_path=str(SEED_FILE))
    await db.connect()
    try:
        bosses = await db.get_all_bosses()
        aw_felis, _ = find_best_boss("Пробужденная Фелис", bosses)
        norm_felis, _ = find_best_boss("Фелис", bosses)
        assert aw_felis is not None and norm_felis is not None
        assert aw_felis.id == norm_felis.id

        # Сначала более свежий килл (06:46), затем старый (02:43) -> старый пропускается
        t_new = parse_kill_time("05.11.2026 06:46", tz_name="Europe/Kyiv")
        r_new = parse_kill_time("05.11.2026 08:46", tz_name="Europe/Kyiv", allow_future=True)
        t_old = parse_kill_time("05.11.2026 02:43", tz_name="Europe/Kyiv")

        timer1, upd1 = await db.upsert_timer(
            aw_felis.id, t_new, aw_felis.respawn_minutes, next_respawn_ts=r_new, force=False
        )
        assert upd1 is True
        assert timer1.boss.name_ru == "Фелис"
        assert timer1.next_respawn_ts == r_new

        timer2, upd2 = await db.upsert_timer(
            norm_felis.id, t_old, norm_felis.respawn_minutes, force=False
        )
        assert upd2 is False
        assert timer2.last_kill_ts == t_new
    finally:
        await db.close()


def test_compute_auto_extend_multiple_cycles() -> None:
    next_ts = 1_700_000_000
    new_ts, missed, extended = compute_auto_extend(
        next_respawn_ts=next_ts,
        respawn_minutes=360,
        missed_cycles=0,
        now_ts=next_ts + 2 * 360 * 60 + 610,
        grace_period_seconds=600,
    )
    assert extended is True
    assert missed == 3
    assert new_ts == next_ts + 3 * 360 * 60


from database import format_duration_minutes


def test_ukrainian_duration_and_time_error_messages() -> None:
    assert format_duration_minutes(360) == "6 год"
    assert format_duration_minutes(150) == "2 год 30 хв"
    assert format_duration_minutes(45) == "45 хв"

    with pytest.raises(ValueError, match="Години мають бути від 00 до 23"):
        parse_kill_time("25:99")

    with pytest.raises(ValueError, match="Неправильний формат часу"):
        parse_kill_time("неправильно")