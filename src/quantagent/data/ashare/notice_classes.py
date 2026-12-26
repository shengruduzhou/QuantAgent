"""Kind of document, stage and our own classes of a notice, from its title and the rule file.

``configs/notice_classes.json`` holds every word; this module only applies it. Row by
row, the same for every year.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


def fold(title: str) -> str:
    """NFKC with blanks removed: what the rules are matched against."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(title or "")))


class Rules:
    def __init__(self, path: Path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        build = lambda words: [re.compile(w) for w in words]
        self.kinds = [(k["kind"], build(k["any"]), build(k.get("none", []))) for k in doc["kinds"]]
        self.default = doc["default_kind"]["kind"]
        self.stages = [(s["stage"], re.compile(s["any"])) for s in doc["stages"]]
        self.subsidiary = re.compile(doc["about_subsidiary"])
        self.classes = [
            (name, frozenset(c.get("kinds", [self.default])),
             [(build(w.get("remove", [])), build(w.get("all", [])), build(w.get("any", [])), build(w.get("none", [])))
              for w in c["when"]])
            for name, c in doc["classes"].items()]
        self.names = [name for name, _, _ in self.classes]
        self.meanings = {name: (c["zh"], c["en"]) for name, c in doc["classes"].items()}
        self.read = lru_cache(maxsize=200_000)(self._read)

    def kind(self, folded: str) -> str:
        for kind, any_of, none_of in self.kinds:
            if any(w.search(folded) for w in any_of) and not any(w.search(folded) for w in none_of):
                return kind
        return self.default

    def _read(self, title: str) -> tuple[str, str, str, bool]:
        """(kind, classes joined by ``||``, stage, names a subsidiary)."""
        text = fold(title)
        kind = self.kind(text)
        found = []
        for name, kinds, conditions in self.classes:
            if kind not in kinds:
                continue
            for remove, all_of, any_of, none_of in conditions:
                left = text
                for word in remove:
                    left = word.sub("", left)
                if (all(w.search(left) for w in all_of) and (not any_of or any(w.search(left) for w in any_of))
                        and not any(w.search(left) for w in none_of)):
                    found.append(name)
                    break
        stage = next((s for s, word in self.stages if word.search(text)), "")
        return kind, "||".join(found), stage, bool(self.subsidiary.search(text))
