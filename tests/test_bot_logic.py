from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from bot import _format_timer_line, _merge_aliases
from database import (
    Boss,
    Database,
    TimerEntry,
    compute_auto_extend,
    format_duration_minutes,
    group_timers_into_chains,
)
from matcher import find_best_boss, search_bosses
from ui import build_kill_embed, build_multi_kill_embed
from vision import build_vision_prompt, parse_kill_time

SEED_FILE = Path(__file__).resolve().parent.parent / "bosses_seed.json"


# --- Тести довідника bosses_seed.json (53 боси) ---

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
        assert "Пробужденная Фелис" not in by_name
        assert "Пробужденный Гарет" not in by_name
        assert "Пробужденный Брека" not in by_name
        assert "Тромба" not in by_name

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

        prompt = build_vision_prompt(bosses)
        assert "- Фаробос | алиасы: Тромба, Tromba (Глудио)" in prompt
        assert " /  " not in prompt
    finally:
        await db.close()


# --- Тести матчингу пробуджених, Тромби та старих назв ---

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
        ("Пробужденный Кельсус", "Кельсус"),
        ("Пробужденный Матура", "Матура"),
    ]:
        boss, score = find_best_boss(query, seeded_bosses)
        assert boss is not None, f"Не знайдено боса для запиту {query!r}"
        assert boss.name_ru == expected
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

    ac_tromba = search_bosses("тромба", seeded_bosses)
    assert ac_tromba and ac_tromba[0].name_ru == "Фаробос"
    ac_aw = search_bosses("пробужденный гарет", seeded_bosses)
    assert ac_aw and ac_aw[0].name_ru == "Гарет"


# --- Тести парсингу часу та українських форматів ---

def test_parse_kill_time_full_date_and_midnight() -> None:
    tz = ZoneInfo("Europe/Kyiv")
    ts_kill = parse_kill_time("05.11.2026 07:42", tz_name="Europe/Kyiv")
    ts_resp = parse_kill_time("05.11.2026 13:42", tz_name="Europe/Kyiv", allow_future=True)
    assert ts_resp - ts_kill == 360 * 60

    now_local = datetime(2026, 5, 10, 0, 3, 0, tzinfo=tz)
    ts_mid = parse_kill_time("23:55", tz_name="Europe/Kyiv", now_utc=now_local.astimezone(timezone.utc))
    assert datetime.fromtimestamp(ts_mid, tz=tz) == datetime(2026, 5, 9, 23, 55, 0, tzinfo=tz)


def test_ukrainian_duration_and_time_error_messages() -> None:
    assert format_duration_minutes(360) == "6 год"
    assert format_duration_minutes(150) == "2 год 30 хв"
    assert format_duration_minutes(45) == "45 хв"

    with pytest.raises(ValueError, match="Години мають бути від 00 до 23"):
        parse_kill_time("25:99")

    with pytest.raises(ValueError, match="Неправильний формат часу"):
        parse_kill_time("неправильно")


# --- Тести захисту від дублів та автопродовження ---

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


# --- Тести групування у чейни ---

def _make_timer(boss_id: int, name: str, next_ts: int) -> TimerEntry:
    boss = Boss(
        id=boss_id,
        region="Глудио",
        location="Южная пустошь",
        name_ru=name,
        name_en="",
        aliases=[],
        respawn_minutes=240,
        spawn_chance=50,
    )
    return TimerEntry(
        boss=boss,
        last_kill_ts=next_ts - 240 * 60,
        next_respawn_ts=next_ts,
        reminded=0,
        is_estimated=0,
        missed_cycles=0,
    )


def test_group_timers_into_chains() -> None:
    assert group_timers_into_chains([]) == []

    base = 1_700_000_000
    t1 = _make_timer(1, "Базил", base)
    t2 = _make_timer(2, "Чертуба", base + 20 * 60)      # +20 хв від t1
    t3 = _make_timer(3, "Фаробос", base + 45 * 60)      # +25 хв від t2
    t4 = _make_timer(4, "Кельсус", base + 95 * 60)      # +50 хв від t3
    t5 = _make_timer(5, "Сабан", base + 200 * 60)       # +105 хв від t4

    # Одиночний таймер
    assert len(group_timers_into_chains([t1], gap_minutes=30)) == 1
    assert len(group_timers_into_chains([t1], gap_minutes=30)[0]) == 1

    # Інтервал 30 хв: [t1, t2, t3], [t4], [t5]
    chains_30 = group_timers_into_chains([t1, t2, t3, t4, t5], gap_minutes=30)
    assert [[e.boss.id for e in g] for g in chains_30] == [[1, 2, 3], [4], [5]]

    # Інтервал 60 хв: [t1, t2, t3, t4], [t5]
    chains_60 = group_timers_into_chains([t1, t2, t3, t4, t5], gap_minutes=60)
    assert [[e.boss.id for e in g] for g in chains_60] == [[1, 2, 3, 4], [5]]


# --- Тести /restart (apply_server_restart) та /clear_timers (clear_all_timers) ---

@pytest.mark.asyncio
async def test_apply_server_restart_clear_and_keep(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "restart.db"), seed_path=str(SEED_FILE))
    await db.connect()
    try:
        bosses = await db.get_all_bosses()
        with_restart = [b for b in bosses if b.after_restart_minutes is not None]
        no_restart_boss = next(b for b in bosses if b.after_restart_minutes is None)

        old_kill_ts = 1_700_000_000
        await db.upsert_timer(no_restart_boss.id, old_kill_ts, no_restart_boss.respawn_minutes, force=True)

        restart_ts = 1_700_010_000

        # 1. clear_others=False -> старий таймер зберігається, інші оновлюються
        updated_keep = await db.apply_server_restart(restart_ts, clear_others=False)
        assert len(updated_keep) == len(with_restart)
        assert await db.get_timer(no_restart_boss.id) is not None
        assert await db.count_active_timers() == len(with_restart) + 1

        for entry in updated_keep:
            assert entry.last_kill_ts == restart_ts
            assert entry.boss.after_restart_minutes is not None
            assert entry.next_respawn_ts == restart_ts + entry.boss.after_restart_minutes * 60
            assert entry.reminded == 0
            assert entry.is_estimated == 0
            assert entry.missed_cycles == 0

        # 2. clear_others=True -> старий таймер видаляється
        updated_clear = await db.apply_server_restart(restart_ts + 60, clear_others=True)
        assert len(updated_clear) == len(with_restart)
        assert await db.get_timer(no_restart_boss.id) is None
        assert await db.count_active_timers() == len(with_restart)

        all_timers = await db.get_all_upcoming_timers()
        assert [t.next_respawn_ts for t in all_timers] == sorted(t.next_respawn_ts for t in all_timers)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_clear_all_timers_keeps_bosses(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "clear.db"), seed_path=str(SEED_FILE))
    await db.connect()
    try:
        bosses = await db.get_all_bosses()
        assert len(bosses) == 53

        for boss in bosses[:5]:
            await db.upsert_timer(boss.id, 1_700_000_000, boss.respawn_minutes, force=True)

        assert await db.count_active_timers() == 5
        deleted = await db.clear_all_timers()
        assert deleted == 5
        assert await db.count_active_timers() == 0
        assert await db.get_all_upcoming_timers() == []
        assert len(await db.get_all_bosses()) == 53
    finally:
        await db.close()


# --- Тести компактного UI (без регіонів та локацій) ---

def test_compact_ui_hides_region_and_location() -> None:
    boss = Boss(
        id=24,
        region="Глудио",
        location="Муравейник (3-й этаж)",
        name_ru="Королева Муравьев",
        name_en="Queen Ant",
        aliases=["ак", "qa"],
        respawn_minutes=360,
        spawn_chance=33,
        after_restart_minutes=840,
        is_purple=True,
    )
    timer = TimerEntry(
        boss=boss,
        last_kill_ts=1_700_000_000,
        next_respawn_ts=1_700_000_000 + 360 * 60,
        reminded=0,
        is_estimated=0,
        missed_cycles=0,
    )

    embed = build_kill_embed(boss, timer, source_text="Введено вручну: Тестер")
    embed_dump = " ".join(
        [
            embed.title or "",
            embed.description or "",
            embed.footer.text or "",
            *[f"{f.name} {f.value}" for f in embed.fields],
        ]
    )
    assert "Глудио" not in embed_dump
    assert "Муравейник" not in embed_dump
    assert "Локація" not in embed_dump
    assert "🟣" in embed_dump
    assert "33%" in embed_dump
    assert "14 год" in embed_dump

    multi = build_multi_kill_embed(
        [(boss, timer, False)],
        source_text="Скриншот від Тестер",
    )
    assert "Глудио" not in (multi.description or "")
    assert "Муравейник" not in (multi.description or "")
    assert "🟣" in (multi.description or "")

    line = _format_timer_line(timer)
    assert "Глудио" not in line
    assert "Муравейник" not in line
    assert "🟣 **Королева Муравьев**" in line
    assert "🎲 33%" in line


# --- Тести редагування імен та аліасів боса (/boss_edit) ---

@pytest.mark.asyncio
async def test_update_boss_names_preserves_active_timer(tmp_path: Path) -> None:
    db = Database(db_path=str(tmp_path / "edit_names.db"), seed_path=str(SEED_FILE))
    await db.connect()
    try:
        bosses = await db.get_all_bosses()
        target = next(b for b in bosses if b.name_ru == "Базил")

        kill_ts = 1_700_000_000
        expected_respawn_ts = kill_ts + target.respawn_minutes * 60
        await db.upsert_timer(
            boss_id=target.id,
            last_kill_ts=kill_ts,
            respawn_minutes=target.respawn_minutes,
            force=True,
        )

        # Оновлення name_ru та name_en
        updated = await db.update_boss(
            target.id,
            name_ru="Базил Оновлений",
            name_en="Basila Updated",
        )
        assert updated is not None
        assert updated.name_ru == "Базил Оновлений"
        assert updated.name_en == "Basila Updated"
        assert updated.full_name == "Базил Оновлений (Basila Updated)"

        timer = await db.get_timer(target.id)
        assert timer is not None
        assert timer.last_kill_ts == kill_ts
        assert timer.next_respawn_ts == expected_respawn_ts
        assert timer.boss.name_ru == "Базил Оновлений"
        assert timer.boss.name_en == "Basila Updated"

        # Очищення name_en до ""
        cleared_en = await db.update_boss(target.id, name_en="")
        assert cleared_en is not None
        assert cleared_en.name_ru == "Базил Оновлений"
        assert cleared_en.name_en == ""
        assert cleared_en.full_name == "Базил Оновлений"

        timer_after_clear = await db.get_timer(target.id)
        assert timer_after_clear is not None
        assert timer_after_clear.last_kill_ts == kill_ts
        assert timer_after_clear.next_respawn_ts == expected_respawn_ts
        assert timer_after_clear.boss.name_en == ""
    finally:
        await db.close()


def test_merge_aliases_add_remove_replace_and_clear() -> None:
    # Жодних змін — повертає None
    assert _merge_aliases(["ак", "qa"]) is None

    # Додавання нових аліасів без дублів (регістронезалежно)
    assert _merge_aliases(
        ["Василиск", "вася"],
        add_raw="ВАСЯ, басила, Новий, новий",
    ) == ["Василиск", "вася", "басила", "Новий"]

    # Видалення існуючих аліасів (регістронезалежно)
    assert _merge_aliases(
        ["Василиск", "вася", "QA"],
        remove_raw="ВАСЯ, qa, неіснуючий",
    ) == ["Василиск"]

    # Повна заміна списку аліасів
    assert _merge_aliases(
        ["старий1", "старий2"],
        replace_raw="Альфа, Бета, альфа",
    ) == ["Альфа", "Бета"]

    # Очищення всіх аліасів через "-"
    assert _merge_aliases(["старий1", "старий2"], replace_raw="-") == []

    # Комбінація: спочатку база (replace_raw), потім add_raw і remove_raw
    assert _merge_aliases(
        ["старий"],
        replace_raw="Альфа, Бета",
        add_raw="Гамма, бета",
        remove_raw="АЛЬФА",
    ) == ["Бета", "Гамма"]

    # Очищення через "-" + додавання нових
    assert _merge_aliases(
        ["старий"],
        replace_raw="-",
        add_raw="НовийАліас",
    ) == ["НовийАліас"]
