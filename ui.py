from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Sequence

import discord

from database import Boss, TimerEntry
from vision import parse_kill_time

if TYPE_CHECKING:
    from bot import BossTrackerBot

logger = logging.getLogger(__name__)


def build_kill_embed(
    boss: Boss,
    timer: TimerEntry,
    *,
    source_text: str,
    confidence: float | None = None,
    notes: str | None = None,
    skipped_duplicates: int = 0,
    used_screen_respawn: bool = False,
) -> discord.Embed:
    embed = discord.Embed(
        title=f"⚔️ {boss.purple_badge}{boss.full_name}",
        color=discord.Color.purple() if boss.is_purple else discord.Color.green(),
    )
    embed.add_field(name="⏱️ Респ", value=boss.respawn_display, inline=True)
    embed.add_field(name="🎲 Шанс", value=f"{boss.spawn_chance}%", inline=True)
    if boss.after_restart_display:
        embed.add_field(
            name="🔁 Після рестарту",
            value=boss.after_restart_display,
            inline=True,
        )
    else:
        embed.add_field(name="\u200b", value="\u200b", inline=True)

    embed.add_field(
        name="💀 Час вбивства",
        value=f"<t:{timer.last_kill_ts}:t> (<t:{timer.last_kill_ts}:d>)",
        inline=True,
    )
    respawn_tag = " *(зі скриншота)*" if used_screen_respawn else ""
    embed.add_field(
        name="🔔 Наступний респ",
        value=f"<t:{timer.next_respawn_ts}:t> (<t:{timer.next_respawn_ts}:R>){respawn_tag}",
        inline=True,
    )
    embed.add_field(name="\u200b", value="\u200b", inline=True)

    footer_parts = [source_text]
    if skipped_duplicates > 0:
        footer_parts.append(f"Пропущено застарілих/дублів: {skipped_duplicates}")
    if confidence is not None:
        footer_parts.append(f"Впевненість ШІ: {int(confidence * 100)}%")
    if notes:
        trimmed = notes.strip()
        if len(trimmed) > 120:
            trimmed = trimmed[:117] + "..."
        footer_parts.append(trimmed)

    embed.set_footer(text=" • ".join(footer_parts))
    return embed


def build_multi_kill_embed(
    updated_entries: Sequence[tuple[Boss, TimerEntry, bool]],
    *,
    source_text: str,
    skipped_duplicates: int = 0,
    unmatched_names: Sequence[str] = (),
) -> discord.Embed:
    has_purple = any(b.is_purple for b, _, _ in updated_entries)
    embed = discord.Embed(
        title=f"⚔️ Оновлено таймерів зі скриншота: {len(updated_entries)}",
        color=discord.Color.purple() if has_purple else discord.Color.green(),
    )

    lines: list[str] = []
    for boss, timer, used_screen_respawn in updated_entries:
        resp_note = " *(зі скриншота)*" if used_screen_respawn else ""
        restart_part = (
            f" • після рестарту {boss.after_restart_display}"
            if boss.after_restart_display
            else ""
        )
        lines.append(
            f"• {boss.purple_badge}**{boss.name_ru}** "
            f"(🎲 {boss.spawn_chance}%{restart_part})\n"
            f"  💀 Вбито: <t:{timer.last_kill_ts}:t> (<t:{timer.last_kill_ts}:d>) → "
            f"🔔 Респ: <t:{timer.next_respawn_ts}:t> (<t:{timer.next_respawn_ts}:R>){resp_note}"
        )

    embed.description = "\n".join(lines)

    if unmatched_names:
        embed.add_field(
            name="⚠️ Не знайдені в довіднику",
            value=", ".join(f"`{name}`" for name in unmatched_names),
            inline=False,
        )

    footer_parts = [source_text]
    if skipped_duplicates > 0:
        footer_parts.append(f"Пропущено застарілих/дублів: {skipped_duplicates}")
    embed.set_footer(text=" • ".join(footer_parts))
    return embed


class FixTimeModal(discord.ui.Modal, title="Виправити час вбивства"):
    time_input: discord.ui.TextInput = discord.ui.TextInput(
        label="Час вбивства (HH:MM або DD.MM.YYYY HH:MM)",
        placeholder="Наприклад: 07:42 або 05.11.2026 07:42",
        required=True,
        min_length=4,
        max_length=20,
    )

    def __init__(self, bot: "BossTrackerBot", boss_id: int) -> None:
        super().__init__()
        self.bot = bot
        self.boss_id = boss_id

    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw_time = self.time_input.value.strip()
        try:
            kill_ts = parse_kill_time(raw_time, tz_name=self.bot.config.game_timezone)
        except ValueError as exc:
            await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
            return

        boss = await self.bot.db.get_boss_by_id(self.boss_id)
        if boss is None:
            await interaction.response.send_message(
                "❌ Цього боса більше не знайдено в базі даних.",
                ephemeral=True,
            )
            return

        timer, _ = await self.bot.db.upsert_timer(
            boss_id=boss.id,
            last_kill_ts=kill_ts,
            respawn_minutes=boss.respawn_minutes,
            force=True,
        )
        embed = build_kill_embed(
            boss,
            timer,
            source_text=f"Виправлено вручну: {interaction.user.display_name}",
        )
        view = FixTimeView(boss.id)

        logger.info(
            "Время убийства босса %s исправлено пользователем %s на %s (ts=%d)",
            boss.name_ru,
            interaction.user,
            raw_time,
            kill_ts,
        )

        is_multi_message = False
        if interaction.message is not None:
            button_count = sum(
                len(row.children)
                for row in interaction.message.components
                if isinstance(row, discord.ActionRow)
            )
            is_multi_message = button_count > 1

        if interaction.message is not None and not is_multi_message:
            await interaction.response.edit_message(embed=embed, view=view)
        else:
            await interaction.response.send_message(embed=embed, view=view)


class FixTimeButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"fix_time:(?P<boss_id>[0-9]+)",
):
    """Персистентна кнопка «Виправити час» (працює навіть після перезапуску бота)."""

    def __init__(self, boss_id: int, label: str = "Виправити час") -> None:
        self.boss_id = boss_id
        if len(label) > 80:
            label = label[:77] + "..."
        super().__init__(
            discord.ui.Button(
                label=label,
                emoji="✏️",
                style=discord.ButtonStyle.secondary,
                custom_id=f"fix_time:{boss_id}",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Button,
        match: re.Match[str],
    ) -> "FixTimeButton":
        boss_id = int(match["boss_id"])
        return cls(boss_id=boss_id, label=item.label or "Виправити час")

    async def callback(self, interaction: discord.Interaction) -> None:
        bot: BossTrackerBot = interaction.client  # type: ignore[assignment]
        modal = FixTimeModal(bot=bot, boss_id=self.boss_id)
        await interaction.response.send_modal(modal)


class FixTimeView(discord.ui.View):
    def __init__(self, boss_or_bosses: int | Sequence[Boss]) -> None:
        super().__init__(timeout=None)
        if isinstance(boss_or_bosses, int):
            self.add_item(FixTimeButton(boss_id=boss_or_bosses))
        elif len(boss_or_bosses) == 1:
            self.add_item(FixTimeButton(boss_id=boss_or_bosses[0].id))
        else:
            for boss in boss_or_bosses[:25]:
                self.add_item(FixTimeButton(boss_id=boss.id, label=boss.name_ru))


class ConfirmClearTimersView(discord.ui.View):
    """Кнопки підтвердження очищення всіх активних таймерів."""

    def __init__(self, bot: "BossTrackerBot", author_id: int) -> None:
        super().__init__(timeout=60.0)
        self.bot = bot
        self.author_id = author_id

    @discord.ui.button(
        label="Очистити всі таймери",
        emoji="🗑️",
        style=discord.ButtonStyle.danger,
    )
    async def confirm_button(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button,
    ) -> None:
        if interaction.user.id != self.author_id:
            await interaction.response.send_message(
                "❌ Підтвердити очищення може лише автор команди.",
                ephemeral=True,
            )
            return

        count = await self.bot.db.clear_all_timers()
        self.stop()
        await interaction.response.edit_message(
            content=f"🧹 Очищено активних таймерів: **{count}**.",
            embed=None,
            view=None,
        )

    @discord.ui.button(
        label="Скасувати",
        style=discord.ButtonStyle.secondary,
    )
    async def cancel_button(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button,
    ) -> None:
        if interaction.user.id != self.author_id:
            await interaction.response.send_message(
                "❌ Скасувати дію може лише автор команди.",
                ephemeral=True,
            )
            return

        self.stop()
        await interaction.response.edit_message(
            content="❎ Очищення скасовано.",
            embed=None,
            view=None,
        )
