from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone

import discord
from discord import app_commands
from discord.ext import commands, tasks

from config import Config
from database import Boss, Database, TimerEntry
from matcher import find_best_boss, search_bosses
from ui import FixTimeButton, FixTimeView, build_kill_embed, build_multi_kill_embed
from vision import (
    BossKillItem,
    ScreenshotParseResult,
    ScreenshotTask,
    VisionProcessor,
    parse_kill_time,
)

logger = logging.getLogger("bossbot")

ALLOWED_MIME_TYPES = {
    "image/png": "image/png",
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/webp": "image/webp",
}


def setup_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _detect_image_mime(attachment: discord.Attachment) -> str | None:
    if attachment.content_type:
        base_mime = attachment.content_type.split(";")[0].strip().lower()
        if base_mime in ALLOWED_MIME_TYPES:
            return ALLOWED_MIME_TYPES[base_mime]

    filename_lower = attachment.filename.lower()
    if filename_lower.endswith(".png"):
        return "image/png"
    if filename_lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if filename_lower.endswith(".webp"):
        return "image/webp"
    return None


def _parse_aliases_csv(raw: str) -> list[str]:
    if raw.strip() in ("", "-"):
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _format_timer_line(entry: TimerEntry) -> str:
    boss = entry.boss
    restart_part = (
        f" • после рестарта {boss.after_restart_display}"
        if boss.after_restart_display
        else ""
    )
    est_suffix = (
        f" 🔄 *(автопродлен ×{entry.missed_cycles})*"
        if entry.is_estimated == 1
        else ""
    )
    return (
        f"{boss.purple_badge}**{boss.name_ru}** "
        f"(`{boss.location_display}` • 🎲 {boss.spawn_chance}%{restart_part}) — "
        f"<t:{entry.next_respawn_ts}:t> (<t:{entry.next_respawn_ts}:R>){est_suffix}"
    )


def _add_chunked_fields(
    embed: discord.Embed,
    title: str,
    lines: list[str],
) -> None:
    if not lines:
        embed.add_field(name=title, value="—", inline=False)
        return

    chunk: list[str] = []
    chunk_len = 0
    part_idx = 1
    for line in lines:
        if chunk and chunk_len + len(line) + 1 > 1000:
            field_name = title if part_idx == 1 else f"{title} (продолжение {part_idx})"
            embed.add_field(name=field_name, value="\n".join(chunk), inline=False)
            chunk = [line]
            chunk_len = len(line)
            part_idx += 1
        else:
            chunk.append(line)
            chunk_len += len(line) + 1

    if chunk:
        field_name = title if part_idx == 1 else f"{title} (продолжение {part_idx})"
        embed.add_field(name=field_name, value="\n".join(chunk), inline=False)


def _build_boss_info_embed(boss: Boss, *, title: str, color: discord.Color) -> discord.Embed:
    embed = discord.Embed(
        title=title,
        description=f"{boss.purple_badge}**{boss.full_name}** (ID: `{boss.id}`)",
        color=color,
    )
    embed.add_field(name="📍 Локация", value=boss.location_display, inline=True)
    embed.add_field(
        name="⏱️ Респ",
        value=f"{boss.respawn_minutes} мин ({boss.respawn_display})",
        inline=True,
    )
    embed.add_field(name="🎲 Шанс", value=f"{boss.spawn_chance}%", inline=True)
    embed.add_field(
        name="🔁 После рестарта",
        value=boss.after_restart_display or "—",
        inline=True,
    )
    embed.add_field(name="🟣 Фиол", value="Да" if boss.is_purple else "Нет", inline=True)
    embed.add_field(name="\u200b", value="\u200b", inline=True)
    embed.add_field(
        name="Алиасы",
        value=", ".join(boss.aliases) if boss.aliases else "—",
        inline=False,
    )
    return embed


class BossTrackerBot(commands.Bot):
    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(command_prefix="!", intents=intents)

        self.config = config
        self.db = Database(db_path=config.db_path, seed_path=config.seed_path)
        self.vision = VisionProcessor(
            api_key=config.gemini_api_key,
            primary_model=config.gemini_primary_model,
            fallback_model=config.gemini_fallback_model,
            rate_limit_seconds=config.vision_rate_limit_seconds,
            get_bosses=self.db.get_all_bosses,
            on_result=self._handle_vision_result,
        )

    async def setup_hook(self) -> None:
        await self.db.connect()
        self.add_dynamic_items(FixTimeButton)
        self.vision.start()
        self.scheduler_loop.start()

        if self.config.guild_id:
            guild = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info(
                "Синхронизировано %d слэш-команд для сервера %s",
                len(synced),
                self.config.guild_id,
            )
        else:
            synced = await self.tree.sync()
            logger.info("Глобально синхронизировано %d слэш-команд", len(synced))

    async def close(self) -> None:
        if self.scheduler_loop.is_running():
            self.scheduler_loop.cancel()
        await self.vision.stop()
        await self.db.close()
        await super().close()

    async def on_ready(self) -> None:
        logger.info("Бот запущен как %s (ID: %s)", self.user, self.user.id if self.user else "?")

    # --- Обработка скриншотов ---

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if message.channel.id != self.config.screenshot_channel_id:
            return
        if not message.attachments:
            return

        image_attachments = [
            (att, mime)
            for att in message.attachments
            if (mime := _detect_image_mime(att)) is not None
        ]
        if not image_attachments:
            return

        try:
            await message.add_reaction("⏳")
        except discord.HTTPException:
            logger.warning("Не удалось поставить реакцию ⏳ на сообщение %s", message.id)

        for attachment, mime_type in image_attachments:
            try:
                image_bytes = await attachment.read()
                qsize = await self.vision.enqueue(
                    ScreenshotTask(
                        message=message,
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                        filename=attachment.filename,
                    )
                )
                logger.info(
                    "Скриншот %s от %s добавлен в очередь (позиция: %d)",
                    attachment.filename,
                    message.author,
                    qsize,
                )
            except Exception:
                logger.exception("Не удалось скачать вложение %s", attachment.filename)
                await self._mark_message_reaction(message, "❌")

    async def _mark_message_reaction(self, message: discord.Message, emoji: str) -> None:
        if self.user is not None:
            try:
                await message.remove_reaction("⏳", self.user)
            except discord.HTTPException:
                pass
        try:
            await message.add_reaction(emoji)
        except discord.HTTPException:
            pass

    async def _handle_vision_result(
        self,
        task: ScreenshotTask,
        result: ScreenshotParseResult | None,
        error: Exception | None,
    ) -> None:
        message = task.message

        if error is not None or result is None:
            await self._mark_message_reaction(message, "❌")
            await message.reply(
                "❌ Не удалось обработать скриншот из-за ошибки распознавания API. "
                "Пожалуйста, введите убийство вручную через `/kill`.",
                mention_author=False,
            )
            return

        if not result.kills:
            await self._mark_message_reaction(message, "❌")
            reason = result.notes or "Не найдено ни одной читаемой строки с боссами."
            await message.reply(
                f"❌ Не удалось распознать данные на скриншоте ({reason}).\n"
                "Введите убийство вручную командой `/kill`.",
                mention_author=False,
            )
            return

        bosses = await self.db.get_all_bosses()

        parsed_rows: list[tuple[int, int | None, Boss, BossKillItem]] = []
        unmatched_names: list[str] = []
        invalid_time_rows: list[str] = []

        for item in result.kills:
            boss, score = find_best_boss(item.boss_name, bosses)
            if boss is None:
                logger.info(
                    "Босс со скрина не найден в БД: %r (лучшее совпадение: %.1f%%)",
                    item.boss_name,
                    score,
                )
                if item.boss_name not in unmatched_names:
                    unmatched_names.append(item.boss_name)
                continue

            try:
                kill_ts = parse_kill_time(
                    item.kill_time,
                    tz_name=self.config.game_timezone,
                    allow_future=False,
                )
            except ValueError as exc:
                logger.warning(
                    "Некорректное kill_time=%r для босса %s: %s",
                    item.kill_time,
                    boss.name_ru,
                    exc,
                )
                invalid_time_rows.append(f"{boss.name_ru} (`{item.kill_time}`)")
                continue

            respawn_ts: int | None = None
            if item.respawn_time:
                try:
                    candidate_respawn = parse_kill_time(
                        item.respawn_time,
                        tz_name=self.config.game_timezone,
                        allow_future=True,
                    )
                    if candidate_respawn > kill_ts:
                        respawn_ts = candidate_respawn
                except ValueError:
                    logger.warning(
                        "Не удалось распарсить respawn_time=%r для %s, считаю по respawn_minutes",
                        item.respawn_time,
                        boss.name_ru,
                    )

            parsed_rows.append((kill_ts, respawn_ts, boss, item))

        # Сортируем от свежих к старым (при равном времени приоритет у строки с respawn_time)
        parsed_rows.sort(key=lambda row: (row[0], row[1] is not None), reverse=True)

        # Дедупликация внутри одного скриншота (например, Пробужденная Фелис + обычная Фелис)
        deduped_rows: list[tuple[int, int | None, Boss, BossKillItem]] = []
        seen_boss_ids: set[int] = set()
        skipped_duplicates = 0

        for row in parsed_rows:
            boss_id = row[2].id
            if boss_id in seen_boss_ids:
                skipped_duplicates += 1
                logger.info(
                    "Свернут дубль босса %s (ID=%d) на одном скриншоте (kill=%s)",
                    row[2].name_ru,
                    boss_id,
                    row[3].kill_time,
                )
                continue
            seen_boss_ids.add(boss_id)
            deduped_rows.append(row)

        updated_entries: list[tuple[Boss, TimerEntry, bool, BossKillItem]] = []

        for kill_ts, respawn_ts, boss, item in deduped_rows:
            timer, was_updated = await self.db.upsert_timer(
                boss_id=boss.id,
                last_kill_ts=kill_ts,
                respawn_minutes=boss.respawn_minutes,
                next_respawn_ts=respawn_ts,
                force=False,
            )
            if was_updated:
                used_screen_respawn = respawn_ts is not None
                updated_entries.append((boss, timer, used_screen_respawn, item))
                logger.info(
                    "Обновлен таймер со скрина: %s (распознано как %r) | kill=%s | respawn=%d (screen=%s)",
                    boss.name_ru,
                    item.boss_name,
                    item.kill_time,
                    timer.next_respawn_ts,
                    used_screen_respawn,
                )
            else:
                skipped_duplicates += 1
                logger.info(
                    "Пропущен дубль/устаревший килл: %s (kill=%s, ts=%d <= db=%d)",
                    boss.name_ru,
                    item.kill_time,
                    kill_ts,
                    timer.last_kill_ts,
                )

        source_text = f"Скриншот от {message.author.display_name}"

        # 1. Обновлен ровно 1 босс
        if len(updated_entries) == 1:
            boss, timer, used_screen_respawn, item = updated_entries[0]
            await self._mark_message_reaction(message, "✅")
            embed = build_kill_embed(
                boss,
                timer,
                source_text=source_text,
                confidence=item.confidence,
                notes=result.notes,
                skipped_duplicates=skipped_duplicates,
                used_screen_respawn=used_screen_respawn,
            )
            if unmatched_names:
                embed.add_field(
                    name="⚠️ Не найдены в справочнике",
                    value=", ".join(f"`{name}`" for name in unmatched_names),
                    inline=False,
                )
            await message.reply(
                embed=embed,
                view=FixTimeView(boss.id),
                mention_author=False,
            )
            return

        # 2. Обновлено несколько боссов
        if len(updated_entries) > 1:
            await self._mark_message_reaction(message, "✅")
            embed = build_multi_kill_embed(
                [(b, t, used) for b, t, used, _ in updated_entries],
                source_text=source_text,
                skipped_duplicates=skipped_duplicates,
                unmatched_names=unmatched_names,
            )
            await message.reply(
                embed=embed,
                view=FixTimeView([b for b, _, _, _ in updated_entries]),
                mention_author=False,
            )
            return

        # 3. Все распознанные строки оказались дублями/устаревшими
        if skipped_duplicates > 0:
            await self._mark_message_reaction(message, "✅")
            embed = discord.Embed(
                title="ℹ️ Новых убийств не найдено",
                description="Все распознанные боссы со скриншота уже имеют более свежее или такое же время в базе.",
                color=discord.Color.light_grey(),
            )
            if unmatched_names:
                embed.add_field(
                    name="⚠️ Не найдены в справочнике",
                    value=", ".join(f"`{name}`" for name in unmatched_names),
                    inline=False,
                )
            embed.set_footer(
                text=f"{source_text} • Пропущено устаревших/дублей: {skipped_duplicates}"
            )
            await message.reply(embed=embed, mention_author=False)
            return

        # 4. Ничего не удалось сопоставить или распарсить
        await self._mark_message_reaction(message, "❌")
        details: list[str] = []
        if unmatched_names:
            details.append(
                "Не найдены в базе: " + ", ".join(f"`{n}`" for n in unmatched_names)
            )
        if invalid_time_rows:
            details.append("Некорректное время: " + ", ".join(invalid_time_rows))
        details_text = "\n".join(details) if details else "Проверьте качество скриншота."
        await message.reply(
            f"❌ Не удалось обновить таймеры со скриншота.\n{details_text}\n"
            "Введите убийство вручную через `/kill` или добавьте нового босса через `/boss_add`.",
            mention_author=False,
        )

    # --- Фоновый планировщик ---

    async def _get_notify_channel(self) -> discord.abc.Messageable | None:
        channel = self.get_channel(self.config.notify_channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(self.config.notify_channel_id)
            except discord.HTTPException:
                logger.error(
                    "Не удалось получить канал уведомлений %s",
                    self.config.notify_channel_id,
                )
                return None
        if isinstance(channel, discord.abc.Messageable):
            return channel
        return None

    @tasks.loop(seconds=30)
    async def scheduler_loop(self) -> None:
        try:
            now_ts = int(time.time())

            # 1. Автопродление просроченных таймеров
            grace_seconds = self.config.grace_period_minutes * 60
            extended = await self.db.auto_extend_timers(now_ts, grace_seconds)
            for entry in extended:
                logger.info(
                    "Автопродлен таймер: %s | новый респ=%d | пропущено циклов=%d",
                    entry.boss.name_ru,
                    entry.next_respawn_ts,
                    entry.missed_cycles,
                )

            # 2. Отправка напоминаний
            remind_seconds = self.config.remind_before_minutes * 60
            due_timers = await self.db.get_timers_to_remind(now_ts, remind_seconds)
            if not due_timers:
                return

            channel = await self._get_notify_channel()
            if channel is None:
                return

            ping_text = f"<@&{self.config.ping_role_id}>" if self.config.ping_role_id else None

            for entry in due_timers:
                boss = entry.boss
                embed = discord.Embed(
                    title=f"🔔 Скоро респ: {boss.purple_badge}{boss.full_name}",
                    color=discord.Color.purple() if boss.is_purple else discord.Color.gold(),
                )
                embed.add_field(name="📍 Регион", value=boss.region, inline=True)
                embed.add_field(
                    name="🗺️ Локация",
                    value=boss.location or "Не указана",
                    inline=True,
                )
                embed.add_field(name="🎲 Шанс", value=f"{boss.spawn_chance}%", inline=True)
                embed.add_field(
                    name="⏰ Время респа",
                    value=f"<t:{entry.next_respawn_ts}:t> (<t:{entry.next_respawn_ts}:R>)",
                    inline=True,
                )
                if boss.after_restart_display:
                    embed.add_field(
                        name="🔁 После рестарта",
                        value=boss.after_restart_display,
                        inline=True,
                    )

                if entry.is_estimated == 1:
                    embed.set_footer(
                        text=f"🔄 Расчетное время (автопродлен ×{entry.missed_cycles})"
                    )

                await channel.send(content=ping_text, embed=embed)
                await self.db.mark_reminded(boss.id)
                logger.info("Отправлено напоминание о респе босса: %s", boss.name_ru)

        except Exception:
            logger.exception("Ошибка в фоновом планировщике")

    @scheduler_loop.before_loop
    async def _before_scheduler(self) -> None:
        await self.wait_until_ready()


# --- Вспомогательные функции для команд и автокомплита ---

async def _resolve_boss_arg(bot: BossTrackerBot, boss_arg: str) -> Boss | None:
    if boss_arg.isdigit():
        boss = await bot.db.get_boss_by_id(int(boss_arg))
        if boss is not None:
            return boss
    bosses = await bot.db.get_all_bosses()
    boss, _ = find_best_boss(boss_arg, bosses)
    return boss


async def boss_autocomplete(
    interaction: discord.Interaction,
    current: str,
) -> list[app_commands.Choice[str]]:
    bot: BossTrackerBot = interaction.client  # type: ignore[assignment]
    bosses = await bot.db.get_all_bosses()
    matches = search_bosses(current, bosses, limit=25)
    choices: list[app_commands.Choice[str]] = []
    for boss in matches:
        name_part = f"{boss.name_ru} / {boss.name_en}" if boss.name_en else boss.name_ru
        label = f"{boss.purple_badge}{name_part} [{boss.region}]"
        if len(label) > 100:
            label = label[:97] + "..."
        choices.append(app_commands.Choice(name=label, value=str(boss.id)))
    return choices


async def region_autocomplete(
    interaction: discord.Interaction,
    current: str,
) -> list[app_commands.Choice[str]]:
    bot: BossTrackerBot = interaction.client  # type: ignore[assignment]
    regions = await bot.db.get_regions()
    cur_lower = current.strip().lower()
    filtered = [r for r in regions if cur_lower in r.lower()] if cur_lower else regions
    return [app_commands.Choice(name=r, value=r) for r in filtered[:25]]


def register_commands(bot: BossTrackerBot) -> None:
    @bot.tree.error
    async def on_app_command_error(
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        if isinstance(error, app_commands.MissingPermissions):
            msg = "❌ Недостаточно прав. Требуется право **Управление сервером (`Manage Guild`)**."
        else:
            logger.exception("Ошибка при выполнении слэш-команды: %s", error)
            msg = "❌ Произошла непредвиденная ошибка при выполнении команды."

        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)

    # 1. /kill <boss> [time]
    @bot.tree.command(name="kill", description="Записать время убийства босса вручную")
    @app_commands.describe(
        boss="Название босса (RU / EN / алиас)",
        time="Время убийства (HH:MM, DD.MM HH:MM или DD.MM.YYYY HH:MM). Если пусто — сейчас",
    )
    @app_commands.autocomplete(boss=boss_autocomplete)
    async def cmd_kill(
        interaction: discord.Interaction,
        boss: str,
        time: str | None = None,
    ) -> None:
        found_boss = await _resolve_boss_arg(bot, boss)
        if found_boss is None:
            await interaction.response.send_message(
                f"❌ Босс `{boss}` не найден в базе. Проверьте название или используйте автокомплит.",
                ephemeral=True,
            )
            return

        if time:
            try:
                kill_ts = parse_kill_time(time, tz_name=bot.config.game_timezone)
            except ValueError as exc:
                await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
                return
        else:
            kill_ts = int(datetime.now(timezone.utc).timestamp())

        timer, _ = await bot.db.upsert_timer(
            boss_id=found_boss.id,
            last_kill_ts=kill_ts,
            respawn_minutes=found_boss.respawn_minutes,
            force=True,
        )
        embed = build_kill_embed(
            found_boss,
            timer,
            source_text=f"Введено вручную: {interaction.user.display_name}",
        )
        await interaction.response.send_message(embed=embed, view=FixTimeView(found_boss.id))
        logger.info(
            "Команда /kill: %s | user=%s | kill_ts=%d",
            found_boss.name_ru,
            interaction.user,
            kill_ts,
        )

    # 2. /respawns [limit=15] [group_by_hour=False]
    @bot.tree.command(name="respawns", description="Показать ближайшие респы боссов")
    @app_commands.describe(
        limit="Сколько ближайших боссов показать (от 1 до 20)",
        group_by_hour="Разбить список на блоки «В ближайший час» и «Позже»",
    )
    async def cmd_respawns(
        interaction: discord.Interaction,
        limit: app_commands.Range[int, 1, 20] = 15,
        group_by_hour: bool = False,
    ) -> None:
        timers = await bot.db.get_upcoming_timers(limit=limit)
        if not timers:
            embed = discord.Embed(
                title="📅 Расписание респов",
                description="Активных таймеров пока нет. Скиньте скриншот или используйте `/kill`.",
                color=discord.Color.blurple(),
            )
            await interaction.response.send_message(embed=embed)
            return

        embed = discord.Embed(
            title=f"📅 Ближайшие респы боссов (топ-{len(timers)})",
            color=discord.Color.blurple(),
        )

        if group_by_hour:
            now_ts = int(time.time())
            horizon_ts = now_ts + 3600
            within_hour = [_format_timer_line(t) for t in timers if t.next_respawn_ts <= horizon_ts]
            later = [_format_timer_line(t) for t in timers if t.next_respawn_ts > horizon_ts]
            _add_chunked_fields(embed, "🔥 В ближайший час", within_hour)
            _add_chunked_fields(embed, "⏳ Позже", later)
        else:
            lines = [f"{idx}. {_format_timer_line(t)}" for idx, t in enumerate(timers, start=1)]
            embed.description = "\n".join(lines)

        await interaction.response.send_message(embed=embed)

    # 3. /boss_add (только для админов)
    @bot.tree.command(name="boss_add", description="[Админ] Добавить нового босса в справочник")
    @app_commands.default_permissions(manage_guild=True)
    @app_commands.checks.has_permissions(manage_guild=True)
    @app_commands.describe(
        name_ru="Название на русском",
        respawn_minutes="Время респа в минутах (например, 240 или 360)",
        region="Регион (например, Дион)",
        name_en="Название на английском (опционально)",
        location="Подлокация (опционально)",
        aliases="Алиасы через запятую (опционально)",
        spawn_chance="Шанс появления в % (по умолчанию 100)",
        after_restart_minutes="Время после рестарта сервера в минутах (опционально, например 360/600/840)",
        is_purple="Фиол-босс (🟣)",
    )
    async def cmd_boss_add(
        interaction: discord.Interaction,
        name_ru: str,
        respawn_minutes: app_commands.Range[int, 1, 10080],
        region: str,
        name_en: str = "",
        location: str = "",
        aliases: str = "",
        spawn_chance: app_commands.Range[int, 1, 100] = 100,
        after_restart_minutes: app_commands.Range[int, 1, 10080] | None = None,
        is_purple: bool = False,
    ) -> None:
        alias_list = _parse_aliases_csv(aliases)
        boss = await bot.db.add_boss(
            region=region,
            name_ru=name_ru,
            name_en=name_en,
            respawn_minutes=respawn_minutes,
            location=location,
            aliases=alias_list,
            spawn_chance=spawn_chance,
            after_restart_minutes=after_restart_minutes,
            is_purple=is_purple,
        )
        embed = _build_boss_info_embed(boss, title="✅ Босс добавлен", color=discord.Color.green())
        await interaction.response.send_message(embed=embed)

    # 4. /boss_edit (только для админов)
    @bot.tree.command(name="boss_edit", description="[Админ] Редактировать параметры босса")
    @app_commands.default_permissions(manage_guild=True)
    @app_commands.checks.has_permissions(manage_guild=True)
    @app_commands.describe(
        boss="Выберите босса",
        respawn_minutes="Новое время респа в минутах",
        region="Новый регион",
        location="Новая подлокация (передайте '-' чтобы очистить)",
        aliases="Новые алиасы через запятую (передайте '-' чтобы очистить)",
        spawn_chance="Новый шанс появления в % (1–100)",
        after_restart_minutes="Время после рестарта в минутах (0 — очистить)",
        is_purple="Фиол-босс (True / False)",
    )
    @app_commands.autocomplete(boss=boss_autocomplete)
    async def cmd_boss_edit(
        interaction: discord.Interaction,
        boss: str,
        respawn_minutes: app_commands.Range[int, 1, 10080] | None = None,
        region: str | None = None,
        location: str | None = None,
        aliases: str | None = None,
        spawn_chance: app_commands.Range[int, 1, 100] | None = None,
        after_restart_minutes: app_commands.Range[int, 0, 10080] | None = None,
        is_purple: bool | None = None,
    ) -> None:
        target = await _resolve_boss_arg(bot, boss)
        if target is None:
            await interaction.response.send_message(f"❌ Босс `{boss}` не найден.", ephemeral=True)
            return

        if all(
            v is None
            for v in (
                respawn_minutes,
                region,
                location,
                aliases,
                spawn_chance,
                after_restart_minutes,
                is_purple,
            )
        ):
            await interaction.response.send_message(
                "ℹ️ Укажите хотя бы одно поле для обновления.",
                ephemeral=True,
            )
            return

        clean_location = "" if location == "-" else location
        clean_aliases = _parse_aliases_csv(aliases) if aliases is not None else None
        clear_restart = after_restart_minutes == 0
        restart_val = None if clear_restart else after_restart_minutes

        updated = await bot.db.update_boss(
            target.id,
            region=region,
            location=clean_location,
            aliases=clean_aliases,
            respawn_minutes=respawn_minutes,
            spawn_chance=spawn_chance,
            after_restart_minutes=restart_val,
            clear_after_restart=clear_restart,
            is_purple=is_purple,
        )
        assert updated is not None

        embed = _build_boss_info_embed(updated, title="✏️ Босс обновлен", color=discord.Color.blue())
        await interaction.response.send_message(embed=embed)

    # 5. /boss_remove (только для админов)
    @bot.tree.command(name="boss_remove", description="[Админ] Удалить босса из справочника")
    @app_commands.default_permissions(manage_guild=True)
    @app_commands.checks.has_permissions(manage_guild=True)
    @app_commands.describe(boss="Выберите босса для удаления")
    @app_commands.autocomplete(boss=boss_autocomplete)
    async def cmd_boss_remove(interaction: discord.Interaction, boss: str) -> None:
        target = await _resolve_boss_arg(bot, boss)
        if target is None:
            await interaction.response.send_message(f"❌ Босс `{boss}` не найден.", ephemeral=True)
            return

        removed = await bot.db.remove_boss(target.id)
        if removed is None:
            await interaction.response.send_message("❌ Босс уже был удален.", ephemeral=True)
            return

        await interaction.response.send_message(
            f"🗑️ Босс {removed.purple_badge}**{removed.full_name}** "
            f"(`{removed.location_display}`) и его таймер удалены из базы."
        )

    # 6. /boss_list [region] (только для админов)
    @bot.tree.command(name="boss_list", description="[Админ] Показать справочник боссов")
    @app_commands.default_permissions(manage_guild=True)
    @app_commands.checks.has_permissions(manage_guild=True)
    @app_commands.describe(region="Фильтр по региону (опционально)")
    @app_commands.autocomplete(region=region_autocomplete)
    async def cmd_boss_list(
        interaction: discord.Interaction,
        region: str | None = None,
    ) -> None:
        bosses = await bot.db.get_all_bosses(region=region)
        if not bosses:
            msg = (
                f"В регионе `{region}` боссы не найдены."
                if region
                else "Справочник боссов пуст."
            )
            await interaction.response.send_message(msg, ephemeral=True)
            return

        grouped: dict[str, list[str]] = {}
        for b in bosses:
            en_part = f" ({b.name_en})" if b.name_en else ""
            loc_part = f" — {b.location}" if b.location else ""
            restart_part = (
                f" • рест. {b.after_restart_display}"
                if b.after_restart_display
                else ""
            )
            line = (
                f"• {b.purple_badge}**{b.name_ru}**{en_part}{loc_part} | "
                f"`{b.respawn_display}` • 🎲 {b.spawn_chance}%{restart_part}"
            )
            grouped.setdefault(b.region, []).append(line)

        base_title = (
            f"📚 Справочник боссов — {region}"
            if region
            else f"📚 Справочник боссов ({len(bosses)})"
        )

        # Разбиваем на несколько Embed, если суммарный текст близок к лимиту Discord (6000 символов)
        embeds: list[discord.Embed] = []
        current_embed = discord.Embed(title=base_title, color=discord.Color.teal())

        for reg_name, lines in grouped.items():
            # Оцениваем длину блока региона
            block_len = sum(len(l) + 1 for l in lines) + len(reg_name) + 32
            if current_embed.fields and (len(current_embed) + block_len > 5400 or len(current_embed.fields) >= 20):
                embeds.append(current_embed)
                current_embed = discord.Embed(
                    title=f"{base_title} (продолжение)",
                    color=discord.Color.teal(),
                )
            _add_chunked_fields(current_embed, f"🗺️ {reg_name}", lines)

        if current_embed.fields:
            embeds.append(current_embed)

        await interaction.response.send_message(embeds=embeds[:10])


def main() -> None:
    config = Config.load()
    setup_logging(config.log_level)

    bot = BossTrackerBot(config=config)
    register_commands(bot)
    bot.run(config.discord_token, log_handler=None)


if __name__ == "__main__":
    main()