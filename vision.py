from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import discord
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from database import Boss

logger = logging.getLogger(__name__)

_TIME_FULL_RE = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})\.(\d{4})\s+(\d{1,2}):(\d{2})\s*$")
_TIME_DDMM_RE = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})\s+(\d{1,2}):(\d{2})\s*$")
_TIME_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


class BossKillItem(BaseModel):
    boss_name: str = Field(
        description=(
            "Название босса из строки таблицы (из списка известных или дословно как на скрине). "
            "Обязательно сохраняй слово «Пробужденный/Пробужденная», если оно есть."
        ),
    )
    kill_time: str = Field(
        description=(
            "Время убийства — верхняя (светлая) строка в правом столбце «Время убийства». "
            "Формат DD.MM.YYYY HH:MM (приоритетно) или HH:MM."
        ),
    )
    respawn_time: str | None = Field(
        default=None,
        description=(
            "Время появления — нижняя (тусклая/серая) строка под временем убийства, если она есть. "
            "Формат DD.MM.YYYY HH:MM или HH:MM, иначе null."
        ),
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Уверенность распознавания строки от 0.0 до 1.0.",
    )


class ScreenshotParseResult(BaseModel):
    kills: list[BossKillItem] = Field(
        default_factory=list,
        description="Все полностью читаемые строки боссов со скриншота (от 1 до 6+ строк).",
    )
    notes: str = Field(
        default="",
        description="Краткое примечание (например, если часть строк обрезана или нечитаема).",
    )


def parse_kill_time(
    time_str: str,
    tz_name: str = "Europe/Kyiv",
    now_utc: datetime | None = None,
    *,
    allow_future: bool = False,
) -> int:
    """
    Парсит время в Unix timestamp (UTC) с учетом GAME_TIMEZONE.
    Поддерживаемые форматы (в порядке приоритета):
      1. DD.MM.YYYY HH:MM (например, '05.11.2026 07:42')
      2. DD.MM HH:MM      (например, '05.11 07:42')
      3. HH:MM            (например, '23:55')

    Если allow_future=False и передано только HH:MM, а полученное время
    оказывается в будущем более чем на 5 минут относительно текущего момента —
    вычитаются 1 сутки (переход через полночь).
    """
    tz = ZoneInfo(tz_name)
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_local = now_utc.astimezone(tz)

    # 1. Полная дата: DD.MM.YYYY HH:MM (приоритетно)
    match_full = _TIME_FULL_RE.match(time_str)
    if match_full:
        day = int(match_full.group(1))
        month = int(match_full.group(2))
        year = int(match_full.group(3))
        hour = int(match_full.group(4))
        minute = int(match_full.group(5))
        try:
            dt_local = datetime(year, month, day, hour, minute, 0, tzinfo=tz)
        except ValueError as exc:
            raise ValueError(f"Некорректная дата или время: {time_str!r}") from exc
        return int(dt_local.astimezone(timezone.utc).timestamp())

    # 2. Дата без года: DD.MM HH:MM
    match_ddmm = _TIME_DDMM_RE.match(time_str)
    if match_ddmm:
        day = int(match_ddmm.group(1))
        month = int(match_ddmm.group(2))
        hour = int(match_ddmm.group(3))
        minute = int(match_ddmm.group(4))
        try:
            dt_local = datetime(now_local.year, month, day, hour, minute, 0, tzinfo=tz)
        except ValueError as exc:
            raise ValueError(f"Некорректная дата или время: {time_str!r}") from exc

        if not allow_future and (dt_local - now_local) > timedelta(days=180):
            dt_local = dt_local.replace(year=now_local.year - 1)
        return int(dt_local.astimezone(timezone.utc).timestamp())

    # 3. Только время: HH:MM
    match_hm = _TIME_HHMM_RE.match(time_str)
    if match_hm:
        hour = int(match_hm.group(1))
        minute = int(match_hm.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError("Часы должны быть от 00 до 23, минуты — от 00 до 59.")

        dt_local = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if not allow_future and (dt_local - now_local) > timedelta(minutes=5):
            dt_local -= timedelta(days=1)
        return int(dt_local.astimezone(timezone.utc).timestamp())

    raise ValueError(
        "Неверный формат времени. Используйте `DD.MM.YYYY HH:MM`, `DD.MM HH:MM` или `HH:MM`."
    )


def build_vision_prompt(bosses: list[Boss]) -> str:
    boss_lines: list[str] = []
    for boss in bosses:
        aliases_part = f" | алиасы: {', '.join(boss.aliases)}" if boss.aliases else ""
        boss_lines.append(f"- {boss.name_ru} / {boss.name_en}{aliases_part} ({boss.region})")

    bosses_text = "\n".join(boss_lines)
    return (
        "Ты анализируешь игровой скриншот вкладки «Клан → Боссы» (таблица со списком из 1–6 боссов).\n"
        "Каждая строка таблицы содержит: иконку и имя босса слева, иконки лута, кнопку «Участие», "
        "а в правом столбце — «Время убийства / Время появления».\n\n"
        "Список известных боссов:\n"
        f"{bosses_text}\n\n"
        "СТРОГИЕ ПРАВИЛА ИЗВЛЕЧЕНИЯ:\n"
        "1. Извлеки ВСЕ видимые и читаемые строки таблицы с боссами (обычно от 1 до 6 строк сверху вниз). "
        "Если крайняя верхняя или нижняя строка сильно обрезана и время не видно — пропусти её.\n"
        "2. В правом столбце:\n"
        "   - ВЕРХНЯЯ (светлая/белая) строка — это ВСЕГДА `kill_time` (Время убийства).\n"
        "   - НИЖНЯЯ (тусклая/серая) строка под ней, если она присутствует — это ВСЕГДА `respawn_time` (Время появления).\n"
        "   - НИКОГДА не путай `kill_time` и `respawn_time`. Если нижней тусклой строки нет — ставь `respawn_time: null`.\n"
        "3. Переписывай полную дату и время точно как на экране в формате `DD.MM.YYYY HH:MM` "
        "(например, `05.11.2026 07:42`). Если на скриншоте не таблица, а сообщение чата без даты — верни `HH:MM`.\n"
        "4. КРИТИЧЕСКИ ВАЖНО различать обычных и Пробужденных боссов: "
        "«Пробужденная Фелис» ≠ «Фелис», «Пробужденный Гарет» ≠ «Гарет», «Пробужденный Брека» ≠ «Брека». "
        "Всегда сохраняй слово «Пробужденный» / «Пробужденная» / «Awakened» точно как на скрине.\n"
        "5. Игнорируй посторонние числа в интерфейсе (HP/MP, алмазы, адена, количество лута, количество участников).\n"
        "6. Верни строго валидный JSON по заданной схеме."
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError):
        if getattr(exc, "code", None) == 429:
            return True
        status = str(getattr(exc, "status", "") or "").upper()
        if "RESOURCE_EXHAUSTED" in status:
            return True
    text = str(exc).upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text


@dataclass(slots=True)
class ScreenshotTask:
    message: discord.Message
    image_bytes: bytes
    mime_type: str
    filename: str


VisionCallback = Callable[
    [ScreenshotTask, ScreenshotParseResult | None, Exception | None],
    Awaitable[None],
]


class VisionProcessor:
    def __init__(
        self,
        *,
        api_key: str,
        primary_model: str,
        fallback_model: str,
        rate_limit_seconds: float,
        get_bosses: Callable[[], Awaitable[list[Boss]]],
        on_result: VisionCallback,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.rate_limit_seconds = rate_limit_seconds
        self._get_bosses = get_bosses
        self._on_result = on_result
        self._client = genai.Client(api_key=api_key)
        self._queue: asyncio.Queue[ScreenshotTask] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="vision-worker")
            logger.info(
                "Vision-воркер запущен (основная модель: %s, резервная: %s, пауза: %.1fс)",
                self.primary_model,
                self.fallback_model,
                self.rate_limit_seconds,
            )

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        try:
            await self._client.aio.aclose()
        except Exception:
            pass
        try:
            self._client.close()
        except Exception:
            pass
        logger.info("Vision-воркер остановлен.")

    async def enqueue(self, task: ScreenshotTask) -> int:
        await self._queue.put(task)
        return self._queue.qsize()

    async def _request_model(
        self,
        model: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> ScreenshotParseResult:
        response = await self._client.aio.models.generate_content(
            model=model,
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ScreenshotParseResult,
                temperature=0.1,
            ),
        )

        if getattr(response, "parsed", None) is not None and isinstance(
            response.parsed, ScreenshotParseResult
        ):
            return response.parsed

        raw_text = response.text
        if not raw_text:
            raise ValueError(f"Пустой ответ от модели {model}")
        return ScreenshotParseResult.model_validate_json(raw_text)

    async def parse_screenshot(
        self,
        image_bytes: bytes,
        mime_type: str,
    ) -> ScreenshotParseResult:
        bosses = await self._get_bosses()
        prompt = build_vision_prompt(bosses)

        try:
            return await self._request_model(
                model=self.primary_model,
                prompt=prompt,
                image_bytes=image_bytes,
                mime_type=mime_type,
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                logger.warning(
                    "Лимит RPM/RPD (429/ResourceExhausted) на модели %s. Переключаюсь на %s.",
                    self.primary_model,
                    self.fallback_model,
                )
                return await self._request_model(
                    model=self.fallback_model,
                    prompt=prompt,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                )
            raise

    async def _worker_loop(self) -> None:
        while True:
            task = await self._queue.get()
            try:
                logger.info(
                    "Обработка скриншота %s (сообщение %s, в очереди осталось: %d)",
                    task.filename,
                    task.message.id,
                    self._queue.qsize(),
                )
                result = await self.parse_screenshot(task.image_bytes, task.mime_type)
                await self._on_result(task, result, None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Ошибка при обработке скриншота %s: %s",
                    task.filename,
                    exc,
                    exc_info=True,
                )
                try:
                    await self._on_result(task, None, exc)
                except Exception:
                    logger.exception("Ошибка в обработчике результата Vision")
            finally:
                self._queue.task_done()
                await asyncio.sleep(self.rate_limit_seconds)