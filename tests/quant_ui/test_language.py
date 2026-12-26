"""The API speaks English on request, and no text of the services lacks an English version."""

import ast
import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.quant_api.app import create_app
from services.quant_api.language import CHINESE, ENGLISH, EnglishAnswers, as_it_is, factor_notes, translate, translate_json
from tests.quant_ui.test_api import request
from tests.quant_ui.test_council_api import _override_payload, _run_id
from tests.quant_ui.test_strategy_lifecycle import _finished_run, _save

SERVICES = ENGLISH.parent
ROOT = SERVICES.parents[1]
WORDS = json.loads(ENGLISH.read_text(encoding="utf-8"))
HAN = re.compile("[\u3400-\u9fff]")


def _holes(text: str) -> set[str]:
    return set(re.findall(r"\{(\d+)", text))


def _texts(tree: ast.AST) -> dict[str, int]:
    """Every Chinese constant and f-string below a node that is not a docstring, with its line."""
    skip, found = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef) and node.body and isinstance(node.body[0], ast.Expr):
            skip.add(id(node.body[0].value))
        if isinstance(node, ast.JoinedStr):
            skip.update(map(id, node.values))
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            holes = iter(range(len(node.values)))
            text = "".join(part.value if isinstance(part, ast.Constant) else "{%d}" % next(holes) for part in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        if HAN.search(text):
            found.setdefault(text, node.lineno)
    return found


def _strings(value) -> list[str]:
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return [value] if isinstance(value, str) and HAN.search(value) else []


def test_a_void_result_has_one_english_name():
    """作废 was "invalidated", "invalid", "void" and "lapsed", on pages that lead to each other."""
    pages = json.loads((ROOT / "apps/quant-ui/src/i18n/en.json").read_text(encoding="utf-8"))
    assert {zh: en for words in (WORDS, pages) for zh, en in words.items() if "作废" in zh and "void" not in en.lower()} == {}


def test_every_text_of_the_services_has_an_english_version():
    missing = {f"{path.name}:{line}": text for path in SERVICES.rglob("*.py") for text, line in _texts(ast.parse(path.read_text(encoding="utf-8"))).items() if text not in WORDS}
    assert missing == {}


def test_a_sentence_is_one_text_and_not_glued_together():
    """"健康检查未通过：" + "行情完整性" looked for the first part without its colon and stayed Chinese."""
    glued = [f"{path.name}:{node.lineno}" for path in SERVICES.rglob("*.py") for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
             and any(isinstance(side, ast.Constant | ast.JoinedStr | ast.IfExp) and _texts(side) for side in (node.left, node.right))]
    assert glued == []


def test_every_formula_explains_itself_in_both_languages(tmp_path):
    from services.quant_api.adapters.factors import FactorAdapter
    from services.quant_api.config import ApiSettings

    rows = FactorAdapter(ApiSettings(runtime_root=tmp_path)).list()
    shown = [text for row in rows for text in (row["description"], *row["rises"], *row["falls"]) if text]
    assert len(shown) > 200 and [text for text in shown if HAN.search(translate(text))] == []
    notes = [note[language] for note in factor_notes().values() for language in ("zh", "en")]
    assert len(set(notes)) == len(notes)  # two factors that read alike cannot be told apart
    book = [tuple(words) for note in factor_notes().values() for way in ("rises", "falls") for words in note[way].values()]
    assert len({chinese for chinese, _ in book}) == len(set(book))  # one quantity has one name in each language


def test_the_register_of_decisions_and_questions_has_an_english_version():
    register = json.loads((ROOT / "configs/register.json").read_text(encoding="utf-8"))
    assert [text for text in _strings(register) if HAN.search(translate(text))] == []


def test_the_verdicts_of_research_runs_have_an_english_version():
    calls = [call for path in (ROOT / "src/quantagent").rglob("*.py") if "ResearchRejection(" in (source := path.read_text(encoding="utf-8"))
             for call in ast.walk(ast.parse(source)) if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "ResearchRejection"]
    texts = [text for call in calls for text in _texts(call)]
    assert len(texts) >= 20
    assert [text for text in texts if text not in WORDS] == []


def test_the_english_versions_are_english_and_keep_every_value():
    assert [text for text, english in WORDS.items() if CHINESE.search(english) or _holes(text) != _holes(english)] == []


def test_a_word_reads_the_same_whoever_sends_it():
    """The form said "Stop conditions" while the check beside it asked for a "Stop condition". Only the first letter follows the place."""
    pages = json.loads((ROOT / "apps/quant-ui/src/i18n/en.json").read_text(encoding="utf-8"))
    assert {text: (pages[text], WORDS[text]) for text in pages.keys() & WORDS.keys() if pages[text].lower() != WORDS[text].lower()} == {}


@pytest.fixture
def book(monkeypatch, tmp_path):
    words = {"行情": "Prices", "已覆盖到 {0}": "Covered up to {0}", "{0} 个交易日": "{0} trading {0:day|days}", "未知": "Unknown", "深市": "Shenzhen", "来自深市": "From Shenzhen",
             "有 {0} 项没有通过：{1}": "{0} {0:check|checks} failed: {1}", "写着“{0}”": 'It says "{0}"', "做T": "T trading", "一次检查没有通过": "A check failed"}
    (tmp_path / "english.json").write_text(json.dumps(words), encoding="utf-8")
    import services.quant_api.language as language

    monkeypatch.setattr(language, "ENGLISH", tmp_path / "english.json")
    monkeypatch.setattr(language, "_learned", {})
    monkeypatch.setattr(language, "_read_at", None)
    language._book.cache_clear(), language._names.cache_clear(), translate.cache_clear()
    yield
    language._book.cache_clear(), language._names.cache_clear(), translate.cache_clear()


@pytest.mark.parametrize(("chinese", "english"), [
    ("行情", "Prices"), ("已覆盖到 2026-12-24", "Covered up to 2026-12-24"), ("1 个交易日", "1 trading day"), ("3 个交易日", "3 trading days"),
    ("行情：已覆盖到 2026-12-24；未知。", "Prices: covered up to 2026-12-24; unknown."), ("行情（未知）", "Prices (unknown)"),
    ("有 1 项没有通过：行情", "1 check failed: prices"), ("有 2 项没有通过：深市、行情", "2 checks failed: Shenzhen, prices"), ("写着“行情”", 'It says "Prices"'),
    ("行情：做T；一次检查没有通过", "Prices: T trading; a check failed"),
    ("行情 3", "Prices 3"), ("行情 贵州茅台", "行情 贵州茅台"), ("贵州茅台", "贵州茅台"), ("贵州茅台、行情", "贵州茅台, prices"), ("plain", "plain"),
    ("行情，未知、深市", "Prices, unknown, Shenzhen"),
    ("未知。修订规则，换样本。", "Unknown. 修订规则，换样本."),  # the part that is known is told
    # No part of it is in the book: it is not taken for a list of names. The owner saw such sentences with English stops.
    ("第一次没有达到标准。修订规则、换样本后全部通过，数据续到今天。", "第一次没有达到标准。修订规则、换样本后全部通过，数据续到今天。"),
    ("贵州茅台、五粮液", "贵州茅台, 五粮液"), ("600519.SH：3；000858.SZ：1", "600519.SH: 3; 000858.SZ: 1"),
])
def test_exact_texts_values_and_joined_texts(book, chinese, english):
    assert translate(chinese) == english


def test_only_values_of_a_json_document_change(book):
    document = {"行情": ["行情", 1.5, None], "note": '未知 "quoted"', "path": "a\\b", "escaped": "行情"}
    for ascii_only in (False, True):
        answer = json.loads(translate_json(json.dumps(document, ensure_ascii=ascii_only).encode()))
        assert answer == {"行情": ["Prices", 1.5, None], "note": 'Unknown "quoted"', "path": "a\\b", "escaped": "Prices"}


def test_a_running_server_learns_the_words_that_come_later(book, tmp_path):
    """The register is read for every answer. A result written into it at 17:27 stood in Chinese on the English page,
    because the server had read its word list at 17:20; on disk both were complete, so no test could see it."""
    says = lambda text: json.loads(translate_json(json.dumps([text]).encode()))[0]
    words = tmp_path / "english.json"
    assert (says("行情"), says("揭盲之前还要再续一次。")) == ("Prices", "揭盲之前还要再续一次。")
    words.write_text(json.dumps({"揭盲之前还要再续一次。": "Once more before unblinding."}), encoding="utf-8")
    assert says("揭盲之前还要再续一次。") == "Once more before unblinding."
    assert says("行情") == "Prices"  # it left the file, but the code that is running still says it


@pytest.mark.parametrize("price", ["Prices", "行情"])  # the program had read a whole list before, or has just started
def test_a_word_list_that_was_read_half_written_is_read_again(book, tmp_path, price):
    says = lambda text: json.loads(translate_json(json.dumps([text]).encode()))[0]
    words, whole = tmp_path / "english.json", json.dumps({"再续一次。": "Once more."})
    if price == "Prices":
        says("行情")
    words.write_text(whole[:-1] + " ", encoding="utf-8")
    seen = words.stat()
    assert (says("再续一次。"), says("行情")) == ("再续一次。", price)
    words.write_text(whole, encoding="utf-8")
    os.utime(words, ns=(seen.st_atime_ns, seen.st_mtime_ns))  # in the same tick of the clock, and as long as before
    assert says("再续一次。") == "Once more."


def test_a_name_that_comes_later_keeps_its_capital(book, tmp_path):
    """Which words are names is read from the whole list, so it is found out again with every version of it."""
    says = lambda text: json.loads(translate_json(json.dumps([text]).encode()))[0]
    assert says("行情：未知") == "Prices: unknown"
    (tmp_path / "english.json").write_text(json.dumps({"北证": "Beizheng", "取自北证": "Taken from Beizheng"}), encoding="utf-8")
    assert says("行情：北证") == "Prices: Beizheng"


def test_what_a_page_sends_back_is_never_translated(book):
    """The page asked for the industry "Automobiles", which the API does not know; and it saved a hypothesis with English commas."""
    document = {"id": "行情", "name": "行情", "path": "行情，未知", "sourcePath": "行情，未知", "upstreamPaths": ["行情，未知"], "label": "行情", "draft": {"hypothesis": "行情，未知", "name": "行情"}, "logTail": ["行情，未知"]}
    assert json.loads(translate_json(json.dumps(document).encode())) == document | {"label": "Prices"}


#: What the owner typed: a name, a statement, a reason, who signs it, and folders with Chinese names.
TYPED = "回撤太大，先不发布。动量、反转 3 天"


def _typed_words(settings) -> list[tuple[str, dict, dict]]:
    """Each route that sends back something the owner typed, answered in Chinese and in English."""
    app = create_app(settings)
    saved = _save(app, id="alpha-mine", name=TYPED, hypothesis=TYPED, invalidationCriteria=TYPED)
    _finished_run(app, "alpha-mine", TYPED)
    app.state.services.jobs._jobs[f"job_{TYPED}"].parameters["hypothesis"] = TYPED
    app.state.services.strategies.register_run(strategy_id="alpha-mine", version=saved["version"], job_id="job_x", output_dir=f"runtime/reports/{TYPED}/run_1", name=TYPED)
    fusion = _run_id(app)
    review = request(app, "GET", f"/api/council/review/fusion/{fusion}").json()["data"]
    override = _override_payload(review, review["findings"][0]["roleId"], reason=TYPED, author=TYPED)
    answers = [("POST /api/council/overrides", override, request(app, "POST", "/api/council/overrides", json=override, headers={"Accept-Language": "en"}).json()["data"])]
    routes = ["/api/strategies", "/api/strategies/alpha-mine", "/api/strategies/runs", "/api/strategies/runs/run_1", f"/api/strategies/runs/run_{TYPED}", "/api/jobs",
              "/api/council/overrides", f"/api/council/review/fusion/{fusion}"]
    return answers + [(route, *(request(app, "GET", route, headers={"Accept-Language": language}).json() for language in ("zh", "en"))) for route in routes]


def test_what_the_owner_typed_comes_back_as_typed(quant_ui_settings):
    """An English page showed a reason with English commas, and a link to ".../3 days" for a folder called ".../3 天"."""
    for route, chinese, english in _typed_words(quant_ui_settings):
        typed = [text for text in _strings(chinese) if TYPED in text]
        assert typed and [text for text in _strings(english) if TYPED in text] == typed, route


def test_no_text_of_ours_stands_in_a_field_that_is_never_translated():
    """The English paper account listed its limits as 单只股票 and 回撤熔断: the field was called name."""
    from services.quant_api.adapters.risk import venue_rules

    assert _strings(json.loads(translate_json(json.dumps(venue_rules()).encode()))) == []
    answers = [node for path in SERVICES.rglob("*.py") for part in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(part, ast.FunctionDef) for node in ast.walk(part) if isinstance(node, ast.Dict)]
    assert len(answers) > 100
    fields = [(key.value, value) for node in answers for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant) and isinstance(key.value, str)]
    assert [(name, *_texts(value)) for name, value in fields if as_it_is(name) and _texts(value)] == []


@pytest.mark.parametrize("path", ["/api/jobs/job_1/logs", "/api/system/runtime-index/abc/preview", "/api/feedback", "/api/factors/ret_5d/reviews"])
def test_what_a_file_or_a_person_says_is_shown_as_it_was_written(book, path):
    from fastapi import FastAPI

    app = FastAPI()
    app.add_middleware(EnglishAnswers)
    app.get(path)(lambda: {"data": {"text": "行情，未知"}, "issues": [{"message": "行情"}]})
    answer = TestClient(app).get(path, headers={"Accept-Language": "en"}).json()
    assert answer == {"data": {"text": "行情，未知"}, "issues": [{"message": "Prices"}]}


def test_the_notes_on_the_factors_are_read_as_soon_as_their_file_is_whole(book, monkeypatch, tmp_path):
    """A service whose first question came while the file was being written answered 500."""
    import services.quant_api.language as language

    whole, file = language.FACTOR_NOTES.read_text(encoding="utf-8"), tmp_path / "factor_notes.json"
    note = next(note for note in json.loads(whole).values() if "，" not in note["zh"])
    file.write_text(whole[:len(whole) // 2], encoding="utf-8")
    monkeypatch.setattr(language, "FACTOR_NOTES", file)
    monkeypatch.setattr(language, "_notes", {})
    said = lambda: json.loads(translate_json(json.dumps({"text": note["zh"]}).encode()))["text"]
    assert factor_notes() == {} and said() == note["zh"]
    file.write_text(whole, encoding="utf-8")
    assert said() == note["en"] and len(factor_notes()) == len(json.loads(whole))


def test_the_first_language_of_the_request_decides(book):
    from fastapi import FastAPI

    app = FastAPI()
    app.add_middleware(EnglishAnswers)
    app.get("/x")(lambda: {"title": "行情"})
    client = TestClient(app)
    for asked, title in {"en": "Prices", "en-US,en;q=0.9,zh;q=0.8": "Prices", "zh-CN,en;q=0.8": "行情", "": "行情"}.items():
        answer = client.get("/x", headers={"Accept-Language": asked})
        assert answer.json() == {"title": title}, asked
        assert int(answer.headers["content-length"]) == len(answer.content)
