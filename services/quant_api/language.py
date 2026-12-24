"""English answers for whoever asks for them (`Accept-Language: en`).

The services write Chinese. `english.json` maps each of their texts, with {0} for a value, to its English version,
and a JSON answer is translated on its way out: nothing else in the API knows about languages. Names of companies,
raw log lines and texts without an entry stay as they are. `tests/quant_ui/test_language.py` fails when an entry is
missing."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

ENGLISH = Path(__file__).with_name("english.json")
#: What each formula measures. The registry explains it in English; the pages need both languages.
FACTOR_NOTES = Path(__file__).with_name("factor_notes.json")
CHINESE = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")
_HOLE = re.compile(r"\{(\d+)(?::([^|{}]*)\|([^{}]*))?\}")
_JSON_STRING = re.compile(rb'"(?:[^"\\]|\\.)*"(\s*:)?')
#: Where a text made of several texts is taken apart, the strongest break first.
_BREAKS = (("\n", "\n"), ("。", ". "), ("；", "; "), ("：", ": "), (": ", ": "), ("，", ", "), ("、", ", "), (" · ", " · "))


@lru_cache(maxsize=1)
def factor_notes() -> dict[str, str]:
    return json.loads(FACTOR_NOTES.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _book() -> tuple[dict[str, str], list[tuple[str, re.Pattern[str], str, list[int]]]]:
    words: dict[str, str] = json.loads(ENGLISH.read_text(encoding="utf-8"))
    words |= {chinese: english for english, chinese in factor_notes().items()}
    patterns = []
    for text, english in words.items():
        holes = [int(hole.group(1)) for hole in _HOLE.finditer(text)]
        if holes:
            fixed = _HOLE.split(text)[::4]
            pattern = re.compile("(.*?)".join(map(re.escape, fixed)), re.DOTALL)
            patterns.append((max(fixed, key=len), pattern, english, holes, len("".join(fixed))))
    patterns.sort(key=lambda row: -row[4])  # the most specific text first
    return words, [row[:4] for row in patterns]


def _fill(english: str, values: dict[int, str]) -> str:
    def value(hole: re.Match[str]) -> str:
        found = values.get(int(hole.group(1)), "")
        return found if hole.group(2) is None else hole.group(2) if found == "1" else hole.group(3)

    return _HOLE.sub(value, english)


@lru_cache(maxsize=1)
def _names() -> frozenset[str]:
    """Words the book writes with a capital in the middle of a sentence, and those it only starts with."""
    return frozenset({"Shenwan", "Sina", "Tencent"}.union(*(re.findall(r"(?<=[a-z,)] )[A-Z][a-z]+", english) for english in _book()[0].values())))


def _inside(part: str) -> str:
    """A text that goes on after a comma does not start with a capital letter."""
    first = re.match(r"[A-Z][a-z]+", part)
    return part if first is None or first[0] in _names() else part[0].lower() + part[1:]


@lru_cache(maxsize=20_000)
def translate(text: str) -> str:
    """The English version, or the text itself where the book holds none."""
    if not CHINESE.search(text):
        return text
    words, patterns = _book()
    if text in words:
        return words[text]
    for fixed, pattern, english, holes in patterns:
        if fixed in text and (match := pattern.fullmatch(text)):
            return _fill(english, dict(zip(holes, map(translate, match.groups()))))
    if inner := re.fullmatch(r"(.+?)\s*（([^（）]+)）", text, re.DOTALL):
        return f"{translate(inner[1])} ({translate(inner[2])})"
    for chinese, english in _BREAKS:
        if chinese in text.rstrip(chinese):
            parts = [translate(part) for part in text.split(chinese) if part.strip()]
            if english == ", ":
                parts[1:] = map(_inside, parts[1:])
            return english.join(parts) + (english.rstrip() if text.endswith(chinese) else "")
        if text.endswith(chinese):
            return translate(text.rstrip(chinese)) + english.rstrip()
    words_apart = " ".join(map(translate, text.split(" "))) if " " in text else text
    return text if CHINESE.search(words_apart) else words_apart  # "跑赢的年份 3"; half a sentence is no help


def translate_json(body: bytes) -> bytes:
    """Translates the values of a JSON document; keys are names of fields and stay."""
    if body.isascii() and rb"\u" not in body:
        return body

    def value(found: re.Match[bytes]) -> bytes:
        raw = found.group(0)
        if found.group(1) is not None or (raw.isascii() and rb"\u" not in raw):
            return raw
        return json.dumps(translate(json.loads(raw)), ensure_ascii=False).encode()

    return _JSON_STRING.sub(value, body)


class EnglishAnswers:
    """Translates JSON answers for requests whose first language is English."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        asked = dict(scope.get("headers") or []).get(b"accept-language", b"")
        if scope["type"] != "http" or not asked.strip().lower().startswith(b"en"):
            await self.app(scope, receive, send)
            return
        start: dict | None = None
        parts: list[bytes] = []

        async def answer(message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                kind = dict(message.get("headers") or []).get(b"content-type", b"")
                if not kind.startswith(b"application/json"):
                    await send(message)
                    return
                start = message
            elif start is None or message["type"] != "http.response.body":
                await send(message)
            else:
                parts.append(message.get("body", b""))
                if message.get("more_body"):
                    return
                body = translate_json(b"".join(parts))
                headers = [(name, value) for name, value in start["headers"] if name.lower() != b"content-length"]
                headers += [(b"content-length", str(len(body)).encode()), (b"content-language", b"en"), (b"vary", b"Accept-Language")]
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, answer)
