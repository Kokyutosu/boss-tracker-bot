from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import aiosqlite

logger = logging.getLogger(__name__)


def format_duration_minutes(total_minutes: int) -> str:
    hours, minutes = divmod(total_minutes, 60)
    if hours and minutes:
        return f"{hours} год {minutes} хв"
    if hours:
        return f"{hours} год"
    return f"{minutes} хв"


@dataclass(slots=True)
class Boss:
    id: int
    region: str
    location: str
    name_ru: str
    name_en: str
    aliases: list[str]
    respawn_minutes: int
    spawn_chance: int = 100
    after_restart_minutes: int | None = None
    is_purple: bool = False

    @property
    def purple_badge(self) -> str:
        return "🟣 " if self.is_purple else ""

    @property
    def location_display(self) -> str:
        if self.location:
            return f"{self.region} — {self.location}"
        return self.region

    @property
    def full_name(self) -> str:
        if self.name_en and self.name_en.lower() != self.name_ru.lower():
            return f"{self.name_ru} ({self.name_en})"
        return self.name_ru

    @property
    def respawn_display(self) -> str:
        return format_duration_minutes(self.respawn_minutes)

    @property
    def after_restart_display(self) -> str | None:
        if self.after_restart_minutes is None:
            return None
        return format_duration_minutes(self.after_restart_minutes)


@dataclass(slots=True)
class TimerEntry:
    boss: Boss
    last_kill_ts: int
    next_respawn_ts: int
    reminded: int
    is_estimated: int
    missed_cycles: int


def compute_auto_extend(
    next_respawn_ts: int,
    respawn_minutes: int,
    missed_cycles: int,
    now_ts: int,
    grace_period_seconds: int,
) -> tuple[int, int, bool]:
    """
    Чиста функція розрахунку автопродовження таймера.
    Повертає (new_next_respawn_ts, new_missed_cycles, was_extended).
    """
    respawn_seconds = respawn_minutes * 60
    if respawn_seconds <= 0:
        return next_respawn_ts, missed_cycles, False

    extended = False
    while now_ts >= next_respawn_ts + grace_period_seconds:
        next_respawn_ts += respawn_seconds
        missed_cycles += 1
        extended = True

    return next_respawn_ts, missed_cycles, extended


def group_timers_into_chains(
    timers: Sequence[TimerEntry],
    gap_minutes: int = 30,
) -> list[list[TimerEntry]]:
    """
    Розбиває відсортовані за next_respawn_ts таймери на чейни.
    Новий таймер потрапляє в поточний чейн, якщо різниця з попереднім <= gap_minutes * 60.
    """
    if not timers:
        return []

    ordered = sorted(timers, key=lambda entry: entry.next_respawn_ts)
    gap_seconds = gap_minutes * 60
    chains: list[list[TimerEntry]] = [[ordered[0]]]

    for entry in ordered[1:]:
        prev = chains[-1][-1]
        if entry.next_respawn_ts - prev.next_respawn_ts <= gap_seconds:
            chains[-1].append(entry)
        else:
            chains.append([entry])

    return chains


def _parse_aliases_json(raw: str | None) -> list[str]:
    try:
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            return []
        return [str(a).strip() for a in data if str(a).strip()]
    except json.JSONDecodeError:
        return []


def _row_to_boss(row: aiosqlite.Row) -> Boss:
    return Boss(
        id=row["id"],
        region=row["region"],
        location=row["location"] or "",
        name_ru=row["name_ru"],
        name_en=row["name_en"] or "",
        aliases=_parse_aliases_json(row["aliases"]),
        respawn_minutes=row["respawn_minutes"],
        spawn_chance=row["spawn_chance"],
        after_restart_minutes=row["after_restart_minutes"],
        is_purple=bool(row["is_purple"]),
    )


def _row_to_timer(row: aiosqlite.Row) -> TimerEntry:
    boss = Boss(
        id=row["boss_id"],
        region=row["region"],
        location=row["location"] or "",
        name_ru=row["name_ru"],
        name_en=row["name_en"] or "",
        aliases=_parse_aliases_json(row["aliases"]),
        respawn_minutes=row["respawn_minutes"],
        spawn_chance=row["spawn_chance"],
        after_restart_minutes=row["after_restart_minutes"],
        is_purple=bool(row["is_purple"]),
    )
    return TimerEntry(
        boss=boss,
        last_kill_ts=row["last_kill_ts"],
        next_respawn_ts=row["next_respawn_ts"],
        reminded=row["reminded"],
        is_estimated=row["is_estimated"],
        missed_cycles=row["missed_cycles"],
    )


_BOSS_COLUMNS = (
    "id, region, location, name_ru, name_en, aliases, respawn_minutes, "
    "spawn_chance, after_restart_minutes, is_purple"
)

_TIMER_JOIN_SELECT = """
    SELECT
        t.boss_id, t.last_kill_ts, t.next_respawn_ts,
        t.reminded, t.is_estimated, t.missed_cycles,
        b.region, b.location, b.name_ru, b.name_en, b.aliases, b.respawn_minutes,
        b.spawn_chance, b.after_restart_minutes, b.is_purple
    FROM timers t
    JOIN bosses b ON b.id = t.boss_id
"""


class Database:
    def __init__(self, db_path: str, seed_path: str | None = "bosses_seed.json") -> None:
        self.db_path = db_path
        self.seed_path = seed_path
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("База данных не подключена. Вызовите await db.connect().")
        return self._conn

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        await self._conn.execute("PRAGMA journal_mode = WAL;")
        await self._init_schema()
        await self._seed_if_empty()
        logger.info("SQLite база данных инициализирована: %s", self.db_path)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            logger.info("Соединение с SQLite закрыто.")

    async def _init_schema(self) -> None:
        async with self._lock:
            await self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bosses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    region TEXT NOT NULL,
                    location TEXT NOT NULL DEFAULT '',
                    name_ru TEXT NOT NULL,
                    name_en TEXT NOT NULL DEFAULT '',
                    aliases TEXT NOT NULL DEFAULT '[]',
                    respawn_minutes INTEGER NOT NULL,
                    spawn_chance INTEGER NOT NULL DEFAULT 100,
                    after_restart_minutes INTEGER,
                    is_purple INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS timers (
                    boss_id INTEGER PRIMARY KEY REFERENCES bosses(id) ON DELETE CASCADE,
                    last_kill_ts INTEGER NOT NULL,
                    next_respawn_ts INTEGER NOT NULL,
                    reminded INTEGER NOT NULL DEFAULT 0,
                    is_estimated INTEGER NOT NULL DEFAULT 0,
                    missed_cycles INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            await self.conn.commit()

    async def _seed_if_empty(self) -> None:
        if not self.seed_path:
            return
        seed_file = Path(self.seed_path)
        if not seed_file.exists():
            logger.warning("Файл сидинга не найден: %s", seed_file)
            return

        async with self._lock:
            async with self.conn.execute("SELECT COUNT(*) AS cnt FROM bosses") as cursor:
                row = await cursor.fetchone()
                if row and row["cnt"] > 0:
                    return

            raw_text = await asyncio.to_thread(seed_file.read_text, encoding="utf-8")
            items = json.loads(raw_text)
            rows_to_insert = [
                (
                    item["region"].strip(),
                    item.get("location", "").strip(),
                    item["name_ru"].strip(),
                    (item.get("name_en") or "").strip(),
                    json.dumps(item.get("aliases", []), ensure_ascii=False),
                    int(item["respawn_minutes"]),
                    int(item.get("spawn_chance", 100)),
                    (
                        int(item["after_restart_minutes"])
                        if item.get("after_restart_minutes") is not None
                        else None
                    ),
                    1 if item.get("is_purple", False) else 0,
                )
                for item in items
            ]
            await self.conn.executemany(
                """
                INSERT INTO bosses (
                    region, location, name_ru, name_en, aliases, respawn_minutes,
                    spawn_chance, after_restart_minutes, is_purple
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            await self.conn.commit()
            logger.info("Загружено %d боссов из %s", len(rows_to_insert), seed_file)

    # --- CRUD для босів ---

    async def get_all_bosses(self, region: str | None = None) -> list[Boss]:
        if region:
            query = f"""
                SELECT {_BOSS_COLUMNS}
                FROM bosses
                WHERE LOWER(region) = LOWER(?)
                ORDER BY name_ru COLLATE NOCASE ASC
            """
            params: tuple = (region.strip(),)
        else:
            query = f"""
                SELECT {_BOSS_COLUMNS}
                FROM bosses
                ORDER BY respawn_minutes ASC, name_ru COLLATE NOCASE ASC
            """
            params = ()

        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_boss(row) for row in rows]

    async def get_regions(self) -> list[str]:
        async with self.conn.execute(
            "SELECT DISTINCT region FROM bosses ORDER BY region COLLATE NOCASE ASC"
        ) as cursor:
            rows = await cursor.fetchall()
        return [row["region"] for row in rows]

    async def get_boss_by_id(self, boss_id: int) -> Boss | None:
        async with self.conn.execute(
            f"SELECT {_BOSS_COLUMNS} FROM bosses WHERE id = ?",
            (boss_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_boss(row) if row else None

    async def add_boss(
        self,
        *,
        region: str,
        name_ru: str,
        respawn_minutes: int,
        name_en: str = "",
        location: str = "",
        aliases: Iterable[str] | None = None,
        spawn_chance: int = 100,
        after_restart_minutes: int | None = None,
        is_purple: bool = False,
    ) -> Boss:
        clean_aliases = [a.strip() for a in (aliases or []) if a.strip()]
        async with self._lock:
            cursor = await self.conn.execute(
                """
                INSERT INTO bosses (
                    region, location, name_ru, name_en, aliases, respawn_minutes,
                    spawn_chance, after_restart_minutes, is_purple
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    region.strip(),
                    location.strip(),
                    name_ru.strip(),
                    name_en.strip(),
                    json.dumps(clean_aliases, ensure_ascii=False),
                    int(respawn_minutes),
                    int(spawn_chance),
                    int(after_restart_minutes) if after_restart_minutes is not None else None,
                    1 if is_purple else 0,
                ),
            )
            boss_id = cursor.lastrowid
            await self.conn.commit()

        assert boss_id is not None
        boss = await self.get_boss_by_id(boss_id)
        assert boss is not None
        logger.info("Добавлен босс #%d: %s (%s)", boss.id, boss.name_ru, boss.region)
        return boss

    async def update_boss(
        self,
        boss_id: int,
        *,
        region: str | None = None,
        location: str | None = None,
        name_ru: str | None = None,
        name_en: str | None = None,
        aliases: Iterable[str] | None = None,
        respawn_minutes: int | None = None,
        spawn_chance: int | None = None,
        after_restart_minutes: int | None = None,
        clear_after_restart: bool = False,
        is_purple: bool | None = None,
    ) -> Boss | None:
        updates: list[str] = []
        values: list[object] = []

        if region is not None:
            updates.append("region = ?")
            values.append(region.strip())
        if location is not None:
            updates.append("location = ?")
            values.append(location.strip())
        if name_ru is not None:
            updates.append("name_ru = ?")
            values.append(name_ru.strip())
        if name_en is not None:
            updates.append("name_en = ?")
            values.append(name_en.strip())
        if aliases is not None:
            clean_aliases = [a.strip() for a in aliases if a.strip()]
            updates.append("aliases = ?")
            values.append(json.dumps(clean_aliases, ensure_ascii=False))
        if respawn_minutes is not None:
            updates.append("respawn_minutes = ?")
            values.append(int(respawn_minutes))
        if spawn_chance is not None:
            updates.append("spawn_chance = ?")
            values.append(int(spawn_chance))
        if clear_after_restart:
            updates.append("after_restart_minutes = NULL")
        elif after_restart_minutes is not None:
            updates.append("after_restart_minutes = ?")
            values.append(int(after_restart_minutes))
        if is_purple is not None:
            updates.append("is_purple = ?")
            values.append(1 if is_purple else 0)

        if not updates:
            return await self.get_boss_by_id(boss_id)

        values.append(boss_id)
        async with self._lock:
            await self.conn.execute(
                f"UPDATE bosses SET {', '.join(updates)} WHERE id = ?",
                tuple(values),
            )
            await self.conn.commit()

        updated = await self.get_boss_by_id(boss_id)
        if updated:
            logger.info("Обновлен босс #%d: %s", updated.id, updated.name_ru)
        return updated

    async def remove_boss(self, boss_id: int) -> Boss | None:
        boss = await self.get_boss_by_id(boss_id)
        if boss is None:
            return None
        async with self._lock:
            await self.conn.execute("DELETE FROM bosses WHERE id = ?", (boss_id,))
            await self.conn.commit()
        logger.info("Удален босс #%d: %s", boss.id, boss.name_ru)
        return boss

    # --- CRUD для таймерів ---

    async def upsert_timer(
        self,
        boss_id: int,
        last_kill_ts: int,
        respawn_minutes: int,
        *,
        next_respawn_ts: int | None = None,
        force: bool = False,
    ) -> tuple[TimerEntry, bool]:
        computed_next_ts = (
            next_respawn_ts
            if (next_respawn_ts is not None and next_respawn_ts > last_kill_ts)
            else last_kill_ts + respawn_minutes * 60
        )

        async with self._lock:
            if not force:
                async with self.conn.execute(
                    "SELECT last_kill_ts FROM timers WHERE boss_id = ?",
                    (boss_id,),
                ) as cursor:
                    existing = await cursor.fetchone()
                if existing is not None and existing["last_kill_ts"] >= last_kill_ts:
                    existing_timer = await self._get_timer_unlocked(boss_id)
                    assert existing_timer is not None
                    return existing_timer, False

            await self.conn.execute(
                """
                INSERT INTO timers (
                    boss_id, last_kill_ts, next_respawn_ts, reminded, is_estimated, missed_cycles
                )
                VALUES (?, ?, ?, 0, 0, 0)
                ON CONFLICT(boss_id) DO UPDATE SET
                    last_kill_ts = excluded.last_kill_ts,
                    next_respawn_ts = excluded.next_respawn_ts,
                    reminded = 0,
                    is_estimated = 0,
                    missed_cycles = 0
                """,
                (boss_id, last_kill_ts, computed_next_ts),
            )
            await self.conn.commit()
            updated_timer = await self._get_timer_unlocked(boss_id)

        assert updated_timer is not None
        return updated_timer, True

    async def _get_timer_unlocked(self, boss_id: int) -> TimerEntry | None:
        async with self.conn.execute(
            f"{_TIMER_JOIN_SELECT} WHERE t.boss_id = ?",
            (boss_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_timer(row) if row else None

    async def get_timer(self, boss_id: int) -> TimerEntry | None:
        return await self._get_timer_unlocked(boss_id)

    async def get_upcoming_timers(self, limit: int = 15) -> list[TimerEntry]:
        async with self.conn.execute(
            f"{_TIMER_JOIN_SELECT} ORDER BY t.next_respawn_ts ASC LIMIT ?",
            (limit,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_timer(row) for row in rows]

    async def get_all_upcoming_timers(self) -> list[TimerEntry]:
        """Повертає всі активні таймери без LIMIT, відсортовані за часом респу ASC."""
        async with self.conn.execute(
            f"{_TIMER_JOIN_SELECT} ORDER BY t.next_respawn_ts ASC"
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_timer(row) for row in rows]

    async def count_active_timers(self) -> int:
        async with self.conn.execute("SELECT COUNT(*) AS cnt FROM timers") as cursor:
            row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0

    async def clear_all_timers(self) -> int:
        """Видаляє всі активні таймери з таблиці timers, не чіпаючи довідник bosses."""
        async with self._lock:
            cursor = await self.conn.execute("DELETE FROM timers")
            deleted_count = (
                cursor.rowcount
                if cursor.rowcount is not None and cursor.rowcount >= 0
                else 0
            )
            await self.conn.commit()
        logger.info("Очищены все активные таймеры: %d", deleted_count)
        return deleted_count

    async def apply_server_restart(
        self,
        restart_ts: int,
        *,
        clear_others: bool = True,
    ) -> list[TimerEntry]:
        """
        Виставляє таймери для всіх босів із заданим after_restart_minutes
        в одній транзакції. Якщо clear_others=True — попередньо очищає всі старі таймери.
        Повертає список оновлених TimerEntry, відсортований за next_respawn_ts ASC.
        """
        async with self._lock:
            if clear_others:
                await self.conn.execute("DELETE FROM timers")

            async with self.conn.execute(
                "SELECT id, after_restart_minutes FROM bosses WHERE after_restart_minutes IS NOT NULL"
            ) as cursor:
                boss_rows = await cursor.fetchall()

            params = [
                (
                    row["id"],
                    restart_ts,
                    restart_ts + int(row["after_restart_minutes"]) * 60,
                )
                for row in boss_rows
            ]

            if params:
                await self.conn.executemany(
                    """
                    INSERT INTO timers (
                        boss_id, last_kill_ts, next_respawn_ts, reminded, is_estimated, missed_cycles
                    )
                    VALUES (?, ?, ?, 0, 0, 0)
                    ON CONFLICT(boss_id) DO UPDATE SET
                        last_kill_ts = excluded.last_kill_ts,
                        next_respawn_ts = excluded.next_respawn_ts,
                        reminded = 0,
                        is_estimated = 0,
                        missed_cycles = 0
                    """,
                    params,
                )

            await self.conn.commit()

            async with self.conn.execute(
                f"""
                {_TIMER_JOIN_SELECT}
                WHERE b.after_restart_minutes IS NOT NULL
                ORDER BY t.next_respawn_ts ASC, b.name_ru COLLATE NOCASE ASC
                """
            ) as cursor:
                updated_rows = await cursor.fetchall()

        updated = [_row_to_timer(row) for row in updated_rows]
        logger.info(
            "Применен рестарт сервера (ts=%d, clear_others=%s): обновлено %d таймеров",
            restart_ts,
            clear_others,
            len(updated),
        )
        return updated

    async def get_timers_to_remind(
        self,
        now_ts: int,
        remind_before_seconds: int,
    ) -> list[TimerEntry]:
        async with self.conn.execute(
            f"""
            {_TIMER_JOIN_SELECT}
            WHERE t.reminded = 0
              AND (t.next_respawn_ts - ?) > 0
              AND (t.next_respawn_ts - ?) <= ?
            ORDER BY t.next_respawn_ts ASC
            """,
            (now_ts, now_ts, remind_before_seconds),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_timer(row) for row in rows]

    async def mark_reminded(self, boss_id: int) -> None:
        async with self._lock:
            await self.conn.execute(
                "UPDATE timers SET reminded = 1 WHERE boss_id = ?",
                (boss_id,),
            )
            await self.conn.commit()

    async def auto_extend_timers(
        self,
        now_ts: int,
        grace_period_seconds: int,
    ) -> list[TimerEntry]:
        extended_entries: list[TimerEntry] = []

        async with self._lock:
            async with self.conn.execute(
                f"{_TIMER_JOIN_SELECT} WHERE ? >= t.next_respawn_ts + ?",
                (now_ts, grace_period_seconds),
            ) as cursor:
                rows = await cursor.fetchall()

            for row in rows:
                entry = _row_to_timer(row)
                new_next_ts, new_missed, changed = compute_auto_extend(
                    next_respawn_ts=entry.next_respawn_ts,
                    respawn_minutes=entry.boss.respawn_minutes,
                    missed_cycles=entry.missed_cycles,
                    now_ts=now_ts,
                    grace_period_seconds=grace_period_seconds,
                )
                if not changed:
                    continue

                await self.conn.execute(
                    """
                    UPDATE timers
                    SET next_respawn_ts = ?,
                        reminded = 0,
                        is_estimated = 1,
                        missed_cycles = ?
                    WHERE boss_id = ?
                    """,
                    (new_next_ts, new_missed, entry.boss.id),
                )
                entry.next_respawn_ts = new_next_ts
                entry.reminded = 0
                entry.is_estimated = 1
                entry.missed_cycles = new_missed
                extended_entries.append(entry)

            if extended_entries:
                await self.conn.commit()

        return extended_entries
