"""The fixed words of an evening's list stand in the page as the rules have them (ALPHA_C37, section 12, fourth supplement, point 9)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "apps/quant-ui/src"
RULES = ROOT / "docs/research/preregistrations/ALPHA_C37_preregistration.md"
#: The English of the same, as it was read for the second time: verdicts reached, effective, cannot tell, closed; for all; age; parts.
ENGLISH = [
    "On historical data from 2019 to August 2025, this way of choosing stocks reached, after costs, the target set beforehand. Earlier studies had already used this period, and the result has not yet been confirmed independently on new days.",
    "On historical data from 2019 to August 2025, this way of choosing stocks beat the comparison after costs but did not reach the target set beforehand; the conditions it did not meet are listed below. Earlier studies had already used this period, so this is not independent confirmation.",
    "On historical data from 2019 to August 2025, after costs, we cannot say that this way of choosing stocks beat the comparison, and we cannot say that it did not.",
    "On historical data from 2019 to August 2025, there is no evidence that this way of choosing stocks beat the comparison after costs. The list only shows how the model ranks stocks.",
    "This is not advice to buy or sell, and it does not go into any ordering program. The \"comparison\" means buying, on the same days, every stock that could be bought, with the same amount of money in each, also after costs. Whether the stocks on the list later rose or fell is not calculated by anyone, and will not be.",
    "This model has learned only from data up to 4 December 2024. The day of this list is further from that date than the longest gap the study tested (about one year).",
    "A contribution only shows, as arithmetic, which inputs the score comes from. It is not a reason why a stock rises or falls. The four methods are calculated separately, and their contributions cannot be added together.",
]


#: The English of the fifth supplement's point (6), as it was read for the second time.
ROUNDING_IN_ENGLISH = "In the study, tiny calculation errors made by the computer affected three of the model's inputs for some of the stocks; they are removed here. Compared day by day from January to August 2025, 4 to 5 of the 250 highest-scoring stocks differ from the study on average, and at most 15."


def rounding() -> str:
    """The sentence on the rounding, as point (6) of the fifth supplement has it."""
    text = RULES.read_text(encoding="utf-8")
    return re.match(r"[^“]*“([^”]*)”", text[text.index("（6）**页面。** 用测试年 2025 的模型做的每份名单旁加一句"):])[1]


def written() -> list[str]:
    return re.findall(r't\("(.*?)"\)', (PAGE / "vnext/factors/ruleFour.ts").read_text(encoding="utf-8"))


def words() -> list[str]:
    """Those of point (9): every sentence of the file but the one on the rounding."""
    return [one for one in written() if one != rounding()]


def of_the_rules() -> list[str]:
    """Every quoted sentence of point (9), in its order."""
    text = RULES.read_text(encoding="utf-8")
    point = text[text.index("（9）**页面的固定文字**"):text.index("（10）**机器、来源与交易规则。**")]
    found = []
    for label in ("达到目标：", "有效：", "无法判定：", "关闭：", "四种顶上都加：", "每份名单旁：", "凡列出贡献的地方，同时可见："):
        after = point[point.index(label) + len(label):]
        assert after.startswith("“"), label
        # to the quotation mark that closes it: the sentence for all has quotation marks of its own, of the single kind
        found.append(after[1:after.index("”")])
    return found


def test_the_chinese_of_the_page_is_point_nine_word_for_word() -> None:
    assert words() == of_the_rules()


def test_the_sentence_on_the_rounding_is_word_for_word_in_both_languages() -> None:
    english = json.loads((PAGE / "i18n/en.json").read_text(encoding="utf-8"))
    assert written().count(rounding()) == 1 and english[rounding()] == ROUNDING_IN_ENGLISH


def test_the_english_of_the_page_is_the_one_that_was_read() -> None:
    english = json.loads((PAGE / "i18n/en.json").read_text(encoding="utf-8"))
    assert [english[one] for one in words()] == ENGLISH
