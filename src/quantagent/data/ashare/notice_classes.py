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


# Limits of the reading of the full build's title sample by two blind readers. The values
# are those set for the task before any reading.
READING_SEED = 20270102          # the full build's sample; the trial used 20261227
TITLES_PER_CLASS = 20            # drawn for each class, spread over the years
TITLES_WITHOUT_CLASS = 150
MIN_CLASS_TITLES = 15            # a class is judged from this many agreed titles on
MIN_CLASS_PRECISION = 0.95
MIN_CLASS_RECALL = 0.95
MIN_OVERALL_PRECISION = 0.97     # pooled over every (title, class)
MIN_OVERALL_RECALL = 0.97


def score(rules: dict, first: dict, second: dict) -> dict:
    """The rules against the titles on which both readers give the same set of classes.

    Each argument maps a title's item number to its set of classes. A class is judged when
    the rules or the readers give it to at least ``MIN_CLASS_TITLES`` agreed titles. The
    sample over-draws titles the rules class, so recall here is no estimate for all
    notices; ``unclassed_with_a_class`` counts the misses among the titles without one.
    """
    agreed = [i for i in rules if i in first and i in second and set(first[i]) == set(second[i])]
    share = lambda hit, of: hit / of if of else None
    names = sorted({c for i in agreed for c in set(rules[i]) | set(first[i])})
    classes, hits, by_rules, by_readers = {}, 0, 0, 0
    for name in names:
        ruled = {i for i in agreed if name in rules[i]}
        read = {i for i in agreed if name in first[i]}
        both = len(ruled & read)
        hits, by_rules, by_readers = hits + both, by_rules + len(ruled), by_readers + len(read)
        entry = {"titles": len(ruled | read), "precision": share(both, len(ruled)), "recall": share(both, len(read))}
        if entry["titles"] >= MIN_CLASS_TITLES:
            entry["passes"] = ((entry["precision"] or 0) >= MIN_CLASS_PRECISION
                               and (entry["recall"] or 0) >= MIN_CLASS_RECALL)
        classes[name] = entry
    precision, recall = share(hits, by_rules), share(hits, by_readers)
    failed = sorted(n for n, e in classes.items() if e.get("passes") is False)
    status = ("NOT_RUN" if precision is None or recall is None else
              "PASS" if not failed and precision >= MIN_OVERALL_PRECISION and recall >= MIN_OVERALL_RECALL
              else "FAIL")
    bare = [i for i in agreed if not rules[i]]
    return {"status": status, "titles": len(rules), "agreed": len(agreed), "precision": precision,
            "recall": recall, "classes_failed": failed,
            "classes_not_judged": sorted(n for n, e in classes.items() if "passes" not in e),
            "unclassed_agreed": len(bare), "unclassed_with_a_class": sum(bool(first[i]) for i in bare),
            "classes": classes}


#: appended by the official site to a title after it withdrew the document: known only later
SITE_MARK = re.compile(r"\s*[(（]已取消[)）]\s*$")


def unmarked(title) -> str:
    """The title as it was published, without the site's later mark."""
    return SITE_MARK.sub("", str(title or ""))


def fold(title: str) -> str:
    """As published, NFKC with blanks removed: what the rules are matched against."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", unmarked(title)))


class Rules:
    def __init__(self, path: Path):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        build = lambda words: [re.compile(w) for w in words]
        self.kinds = [(k["kind"], build(k["any"]), build(k.get("none", []))) for k in doc["kinds"]]
        self.default = doc["default_kind"]["kind"]
        self.reading_rule = doc["reading_rule"]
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
