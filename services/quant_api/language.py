"""English answers for whoever asks for them (`Accept-Language: en`).

The services write Chinese. `english.json` maps each of their texts, with {0} for a value, to its English version,
and a JSON answer is translated on its way out: nothing else in the API knows about languages. Names, raw log lines
and texts without an entry stay as they are. The list is read again whenever its file changes, like the register of
decisions beside it. `tests/quant_ui/test_language.py` fails when an entry is missing."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ENGLISH = Path(__file__).with_name("english.json")
#: What each factor measures, in both languages. ``formula`` is what the code computes, and its value ``rises`` and
#: ``falls`` with the quantities named there; `tests/quant_ui/test_factor_notes.py` holds all three against the code.
FACTOR_NOTES = Path(__file__).with_name("factor_notes.json")
CHINESE = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")
_CHARACTERS = re.compile(r"[\u3400-\u9fff]")
_HOLE = re.compile(r"\{(\d+)(?::([^|{}]*)\|([^{}]*))?\}")
#: What stands before a value that begins a sentence, a line or a quotation.
_BEGINS = re.compile(r"(?:^|[.!?\n]|\")\s*$")
#: What names a thing, and what somebody typed into a form: a page sends it back as it got it, so it is never translated.
#: What a page shows in the reader's language is called label or title.
AS_THEY_ARE = frozenset({"id", "name", "path", "strategyName", "draft", "parameters", "override", "overrides", "logTail",
                         "zh", "en",  # a sentence that comes in both languages: the page picks
                         "ownerTitle", "ownerWord", "ownerOutputs", "ownerCaptions", "ownerComments"})  # in the owner's chart formulas
#: The same by the end of a field name: runId, outputDir, sourcePath.
_THINGS = ("Id", "Ids", "Path", "Paths", "Dir", "File", "Files", "Root")
#: Answers whose data is the content of a file or a log, or what somebody wrote down.
_VERBATIM = re.compile(r"/api/(?:jobs/[^/]+/logs|system/runtime-index/[^/]+/preview|feedback|factors/[^/]+/reviews|council/overrides)")
#: Where a text made of several texts is taken apart, the strongest break first.
_BREAKS = (("\n", "\n"), ("。", ". "), ("；", "; "), ("：", ": "), (": ", ": "), ("，", ", "), ("、", ", "), (" · ", " · "))


def as_it_is(field: str) -> bool:
    """Whether a field holds a name, a place, or somebody's own words."""
    return field in AS_THEY_ARE or field.endswith(_THINGS)


#: What `FACTOR_NOTES` holds, from the first time it could be read.
_notes: dict[str, dict[str, Any]] = {}


def factor_notes() -> dict[str, dict[str, Any]]:
    """Empty while the file is only half there; the next answer looks again."""
    if not _notes:
        try:
            _notes.update(json.loads(FACTOR_NOTES.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return _notes
        _forget()  # what was made without them
    return _notes


def _forget() -> None:
    for known in (_book, _names, translate):
        known.cache_clear()


#: What the word list has said since this program started, and which state of the file was read last.
#: An entry that left the file stays here: the running code may still say it.
_learned: dict[str, str] = {}
_read_at: tuple[int, int] | None = None


def _keep_up() -> None:
    """Reads the word list again after its file changed. The register is read for every answer; a program that knew only
    the words of its start showed whatever was written into the register later in Chinese."""
    global _read_at
    factor_notes()
    try:
        found = ENGLISH.stat()
        if _read_at == (now := (found.st_mtime_ns, found.st_size)):
            return
        _learned.update(json.loads(ENGLISH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return  # it is being written; the next answer looks again
    _read_at = now
    _forget()


@lru_cache(maxsize=1)
def _book() -> tuple[dict[str, str], list[tuple[str, re.Pattern[str], str, list[int]]]]:
    if not _learned:
        _keep_up()
    words = dict(_learned)
    for note in factor_notes().values():
        words |= {note["zh"]: note["en"], **dict([*note["rises"].values(), *note["falls"].values()])}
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
    """The English text with its values, which are still in Chinese here."""
    def value(hole: re.Match[str]) -> str:
        found = values.get(int(hole.group(1)), "")
        if hole.group(2) is not None:
            return hole.group(2) if found == "1" else hole.group(3)
        return translate(found) if _BEGINS.search(english[:hole.start()]) else _within(found)

    return _HOLE.sub(value, english)


@lru_cache(maxsize=1)
def _names() -> frozenset[str]:
    """Words the book writes with a capital in the middle of a sentence and nowhere without one, and those it only starts with."""
    book = "\n".join(_book()[0].values())
    small = set(re.findall(r"\b[a-z]+", book))
    return frozenset({"Bollinger", "Guotai", "Sharpe", "Shenwan", "Sina", "Tencent", "Wilder"} | {word for word in re.findall(r"(?<=[a-z,)] )[A-Z][a-z]+", book) if word.lower() not in small})


def _within(text: str) -> str:
    """The English version for the middle of a sentence, which does not start with a capital letter."""
    english = translate(text)
    first = re.match(r"[A-Z][a-z]+(?![A-Za-z])|A(?= )", english)
    return english if english == text or first is None or first[0] in _names() else english[0].lower() + english[1:]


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
            return _fill(english, dict(zip(holes, match.groups())))
    if coded := re.fullmatch(r"([a-z]+(?:_[a-z]+)+: )(.+)", text, re.DOTALL):  # the code of a refusal before its words
        return coded[1] + translate(coded[2])
    if inner := re.fullmatch(r"(.+?)\s*（([^（）]+)）", text, re.DOTALL):
        return f"{translate(inner[1])} ({_within(inner[2])})"
    for chinese, english in _BREAKS:
        if chinese not in text:
            continue
        first, *others = [part for part in text.split(chinese) if part.strip()] or [""]
        goes_on = _within if english in {", ", "; ", ": "} else translate
        joined = english.join([translate(first), *map(goes_on, others)]) + (english.rstrip() if text.endswith(chinese) else "")
        # A sentence of which the book knows no part stays as it was written; only a list of names gets English commas.
        untold = _CHARACTERS.findall(text)
        return text if untold and chinese != "、" and _CHARACTERS.findall(joined) == untold else joined
    words_apart = " ".join(map(translate, text.split(" "))) if " " in text else text
    return text if CHINESE.search(words_apart) else words_apart  # "跑赢的年份 3"; half a sentence is no help


def translate_json(body: bytes, keep: frozenset[str] = frozenset()) -> bytes:
    """Translates the texts of a JSON document, but no field name, nothing that stays as it is, and no field to keep."""
    if body.isascii() and rb"\u" not in body:
        return body
    _keep_up()
    return json.dumps(_translated(json.loads(body), keep), ensure_ascii=False, separators=(",", ":")).encode()


def _translated(value: Any, keep: frozenset[str]) -> Any:
    if isinstance(value, str):
        return translate(value)
    if isinstance(value, list):
        return [_translated(item, keep) for item in value]
    if isinstance(value, dict):
        return {name: item if name in keep or as_it_is(name) else _translated(item, keep) for name, item in value.items()}
    return value


class EnglishAnswers:
    """Translates JSON answers for requests whose first language is English."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        asked = dict(scope.get("headers") or []).get(b"accept-language", b"")
        if scope["type"] != "http" or not asked.strip().lower().startswith(b"en"):
            await self.app(scope, receive, send)
            return
        keep = frozenset({"data"} if _VERBATIM.fullmatch(scope["path"]) else ())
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
                body = translate_json(b"".join(parts), keep)
                headers = [(name, value) for name, value in start["headers"] if name.lower() != b"content-length"]
                headers += [(b"content-length", str(len(body)).encode()), (b"content-language", b"en"), (b"vary", b"Accept-Language")]
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, answer)
