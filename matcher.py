from __future__ import annotations

import re
from typing import Sequence

from rapidfuzz import fuzz

from database import Boss

_APOSTROPHE_RE = re.compile(r"[’`´]")
_SPACE_RE = re.compile(r"\s+")
_AWAKENED_PREFIX_RE = re.compile(r"^(?:пробужденн(?:ый|ая|ое|ые)|awakened)\s+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = cleaned.replace("ё", "е")
    cleaned = _APOSTROPHE_RE.sub("'", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned)
    return cleaned


def strip_awakened_prefix(text_norm: str) -> str:
    """Срезает ведущий префикс 'пробужденный/пробужденная/awakened ' для чистого матчинга."""
    stripped = _AWAKENED_PREFIX_RE.sub("", text_norm).strip()
    return stripped or text_norm


def _boss_candidates(boss: Boss) -> list[str]:
    raw_items = [boss.name_ru, boss.name_en, *boss.aliases]
    seen: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        if not item or not item.strip():
            continue
        norm = normalize_text(item)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def _score_pair(query_norm: str, candidate_norm: str) -> float:
    if not query_norm or not candidate_norm:
        return 0.0

    # 1. Точное совпадение
    if query_norm == candidate_norm:
        return 100.0

    # 2. Совпадение без апострофов
    q_no_apos = query_norm.replace("'", "")
    c_no_apos = candidate_norm.replace("'", "")
    if q_no_apos == c_no_apos:
        return 99.0

    # 3. Префиксное совпадение
    if len(query_norm) >= 2 and candidate_norm.startswith(query_norm):
        return 90.0 + min(8.0, (len(query_norm) / len(candidate_norm)) * 8.0)

    # 4. Начало любого слова внутри названия
    if len(query_norm) >= 2:
        words = candidate_norm.split()
        if any(w.startswith(query_norm) for w in words):
            return 84.0 + min(6.0, (len(query_norm) / len(candidate_norm)) * 6.0)

    # 5. Нечеткое сравнение
    ratio = float(fuzz.ratio(q_no_apos, c_no_apos))
    token_sort = float(fuzz.token_sort_ratio(q_no_apos, c_no_apos))
    best = max(ratio, token_sort)

    if len(q_no_apos) >= 4:
        wratio = float(fuzz.WRatio(q_no_apos, c_no_apos))
        best = max(best, wratio * 0.95)

    return best


def score_boss(query: str, boss: Boss, *, for_autocomplete: bool = False) -> float:
    query_norm = normalize_text(query)
    if not query_norm:
        return 0.0

    candidates = _boss_candidates(boss)
    if not candidates:
        return 0.0

    query_base = strip_awakened_prefix(query_norm)
    has_awakened_prefix = query_base != query_norm

    best = 0.0
    for cand in candidates:
        # 1. Точное совпадение исходных строк (например, "пробужденный гарет" == алиас)
        if query_norm == cand:
            return 100.0

        cand_base = strip_awakened_prefix(cand)
        if has_awakened_prefix:
            # Если в запросе есть слово "пробужденный/awakened", сравниваем базовые имена,
            # чтобы общее слово "пробужденный" не давало ложного fuzzy-совпадения с другим боссом.
            score = _score_pair(query_base, cand_base)
        elif for_autocomplete:
            # В автокомплите разрешаем искать и по префиксу "проб..."
            score = max(_score_pair(query_norm, cand), _score_pair(query_norm, cand_base))
        else:
            score = _score_pair(query_norm, cand_base)

        if score > best:
            best = score

    return best


def find_best_boss(
    query: str,
    bosses: Sequence[Boss],
    threshold: float = 65.0,
) -> tuple[Boss | None, float]:
    """
    Ищет наиболее подходящего босса по RU/EN названию и алиасам.
    Пробужденные боссы («Пробужденная Фелис», «Пробужденный Гарет», «Пробужденный Брека»
    и любые другие) сводятся к соответствующему базовому боссу.
    """
    if not query or not query.strip() or not bosses:
        return None, 0.0

    best_boss: Boss | None = None
    best_score = 0.0

    for boss in bosses:
        score = score_boss(query, boss, for_autocomplete=False)
        if score > best_score:
            best_score = score
            best_boss = boss

    if best_boss is not None and best_score >= threshold:
        return best_boss, best_score
    return None, best_score


def search_bosses(
    query: str,
    bosses: Sequence[Boss],
    limit: int = 25,
    min_score: float = 45.0,
) -> list[Boss]:
    """
    Поиск списка боссов для Discord Autocomplete (до 25 вариантов).
    """
    if not query or not query.strip():
        return list(bosses)[:limit]

    query_norm = normalize_text(query)
    scored: list[tuple[float, Boss]] = []

    for boss in bosses:
        score = score_boss(query_norm, boss, for_autocomplete=True)
        if score >= min_score:
            scored.append((score, boss))

    scored.sort(key=lambda item: (-item[0], item[1].name_ru.lower()))
    return [boss for _, boss in scored[:limit]]