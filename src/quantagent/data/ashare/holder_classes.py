"""What kind of holder a line of the list of the ten largest shareholders names.

Written rules on the printed name and the printed nature, tried in order; the first that applies decides. A name
says more than a nature (a mutual fund is printed as 其他, 未知 or even 境内非国有法人, depending on the company), so
the rules on names come first and the nature decides only what no name rule knows. ``basis`` says which of the
two it was, or ``default``: a company of which neither says more. ``classify`` looks at one line. ``settle_classes`` then
looks at the company's earlier reports that were public by then: a holder keeps the class that a rule or a printed nature
gave it, and the lines of Hong Kong's clearing house are told apart.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from quantagent.data.ashare.top_holders import name_key, plain, table_text

CLASSES = {
    "northbound": "Hong Kong Securities Clearing Company: shares bought through the stock connect",
    "h_share_nominee": "HKSCC Nominees: the H shares of all holders in Hong Kong together",
    "hkscc_unclear": "a line of the clearing house of which nothing public by then says whether it is one or the other, or that adds both",
    "account": "the account for shares whose holders have not been confirmed",
    "social_security": "national social security fund, basic pension fund, enterprise and occupational annuities",
    "employee_plan": "employee share plan of the company",
    "treasury": "the company's own account for shares it bought back",
    "state": "state organs, state-owned companies, Central Huijin, China Securities Finance and the plans it funds",
    "mutual_fund": "publicly offered securities investment funds, exchange-traded funds included",
    "insurer": "insurance companies and their products",
    "private_fund": "private securities funds, and equity or venture funds that call themselves a fund",
    "trust_or_plan": "trusts and asset-management plans",
    "broker": "securities companies, their margin accounts included",
    "foreign_institution": "QFII and other institutions from abroad, foreign parent companies included",
    "natural_person": "natural persons",
    "other_company": "other companies and partnerships",
    "unknown": "none of the rules applies",
}

#: traditional characters of names, so that one rule serves both spellings
_SIMPLE = str.maketrans("結構證券劵國際銀業團資產經紀參與戶專購憑託興華豐發創東廣灣實現責員長電視網聯達遠運輸車歐亞馬龍鳳機關開閉過進貿財務會計劃産",
                        "结构证券券国际银业团资产经纪参与户专购凭托兴华丰发创东广湾实现责员长电视网联达远运输车欧亚马龙凤机关开闭过进贸财务会计划产")
_SIMPLE |= {ord(old): new for old, new in zip(*[iter("億亿環环樂乐雲云強强鍾钟維维麗丽潤润寶宝萬万術术號号勝胜鴻鸿門门鑛矿滙汇匯汇逹达暉晖築筑暢畅聖圣凱凯氣气藥药飛飞驥骥學学纖纤動动漢汉鑑鉴廠厂膠胶訊讯偉伟義义榮荣賽赛誠诚濰潍備备裝装"
                                                    "鉅钜紅红啓启啟启確确鈀钯峽峡莊庄順顺誌志類类穀谷熱热點点韻韵燿耀銷销營营輝辉絡络奧奥賀贺衞卫衛卫獅狮銘铭増增欽钦競竞壘垒晉晋釐厘螢萤聲声穩稳顒颙穎颖優优註注佔占逺远駸骎琺珐曽曾傑杰"
                                                    "揚扬岡冈協协単单單单顔颜顏颜灃沣塵尘張张鵬鹏嶺岭恵惠時时査查歩步貝贝諾诺爾尔詠咏醫医樑梁昇升陞升湧涌凖准準准療疗駿骏靭韧栢柏徳德濱滨兌兑圓圆島岛華华葉叶陳陈劉刘黃黄趙赵吳吴楊杨鄭郑"
                                                    "許许羅罗謝谢馮冯蔣蒋蘇苏盧卢陸陆錢钱嚴严韓韩孫孙於于與与為为個个處处復复寧宁濟济陽阳陰阴際际鋼钢鐵铁錦锦電电農农業业")] * 2)}

_STATE_NATURE = {"国有法人", "境内国有法人", "国家", "国家股", "国有股", "国有股东"}
_PERSON_NATURE = {"境内自然人", "境外自然人", "自然人", "国内自然人"}
_FOREIGN_NATURE = {"境外法人", "境外非国有法人", "境外机构", "境外企业", "外资", "外资股东"}
_COMPANY_NATURE = {"境内非国有法人", "境内非国有", "境内一般法人", "一般法人", "非国有法人", "境内法人", "社会法人", "法人", "其他法人", "境内合伙企业",
                   "有限合伙", "境内机构", "社团法人"}

_ABROAD = (r"高盛(?!高华)|摩根大通(?!证券\(中国)|摩根士丹利(?!华鑫|基金|证券\(中国)|摩根斯坦利(?!华鑫)|瑞士银行|瑞士信贷|瑞银(?!证券有限|信托)|花旗|美林(?!控股)|巴克莱|"
           r"法国巴黎|德意志银行|渣打银行|香港上海汇丰|汇丰银行有限|野村|大和证券|法国兴业|荷兰|澳门金融管理局|香港金融管理局|科威特|阿布[扎达]比|挪威|淡马锡|"
           r"新加坡政府|新加坡金融|魁北克|比尔及|富达基金\(香港\)|富达国际|(?<!交银)施罗德(?!\S*证券投资)|安本标准|安本亚洲|贝莱德(?!基金)|马来西亚|韩国|耶鲁|普林斯顿|"
           r"加拿大|安大略|资本国际|GIC|QFII|ＱＦＩＩ")
_LATIN_ORGANISATION = (r"\b(?:LTD|LIMITED|BANK|FUNDS?|PLC|INC|CORP|CORPORATION|AG|S\.?A\.?|CO|TRUST|L\.?P|LLC|LLP|UNIVERSITY|AUTHORITY|INVESTMENTS?|"
                       r"HOLDINGS?|ASSOCIATION|AKTIENGESELLSCHAFT|BANKAKTIENGESELLSCHAFT|PARIBAS|CORPORA|PENSION|CAPITAL|PARTNERS|COMPANY|GROUP|GMBH|N\.?V|B\.?V|PTE|SECURITIES|ASSET|MANAGEMENT|INTERNATIONAL|A/C|ETF|INDEX|UBS|CITIGROUP|"
                       r"JPMORGAN|MORGAN|GOLDMAN|BARCLAYS|MERRILL|NOMURA|HSBC)\b")

#: a manager that may offer funds to the public, or a bank that keeps them; other managers' 证券投资基金 are private funds
_PUBLIC_MANAGER = r"银行|商行|银股份|基金|证券|信托|保险|人寿|泰康资产|人保资产|太平资产|国寿|国际金融"
_FORMS_FOR_THE_PUBLIC = r"开放式|(?:混合|股票|债券|指数)型|\(LOF\)|\(QDII\)|ETF"
#: (class, pattern on the plain name in capitals without blanks between Chinese characters)
_NAME_RULES = tuple((kind, re.compile(pattern)) for kind, pattern in (
    ("h_share_nominee", r"香港\(?中央结算.{0,8}代理|中央结算\(?代理|(?:HKSCC?|HONGKONGSECURITIESCLEARINGCOMPANY)\(?NOMI|香港中央结算.{0,6}代理人|香港.{0,4}结算代理人"),
    ("northbound", r"香港\(?中央结算|HONGKONGSECURITIESCLEARING|HKSCC"),
    ("account", r"未确认持有人|未明确持有人|未确权"),
    ("treasury", r"回购专用(?!.*约定购回)|回购专户|库存股"),
    ("employee_plan", r"员工持股|职工持股|员工激励|股权激励|员工.{0,6}持股计划|事业合伙人持股"),
    ("social_security", r"社保基金|社会保障基金|基本养老保险|企业年金|职业年金|养老金(?:产品|计划)|年金计划"),
    ("state", r"中证金融资产管理计划|中国证券金融股份|中央汇金|国有资产监督管理|国资委|财政部|人民政府|财政局|财政厅|国有资产管理(?:局|委员会|办公室|中心)|外汇管理局|梧桐树投资"),
    ("private_fund", rf"私募|^(?!.*(?:{_FORMS_FOR_THE_PUBLIC}))(?:(?:(?!{_PUBLIC_MANAGER})[^-])*(?:公司|合伙\)|企业|中心|\))-+.*证券投资基金$|"
                     r"(?!.*(?:银行|信托)).*-.*[\d一二三四五六七八九十][号期]证券投资基金$)"),
    ("foreign_institution", r"南方东英|\(香港\).*-.*(?:基金|ETF)"),
    ("mutual_fund", r"证券投资基金|\(LOF\)|\(QDII\)|\(FOF\)|^[#*]*基金-?[\u4e00-\u9fff]{2}$|^[#*]*[\u4e00-\u9fff]{2}基金$|"
                    r"^(?!.*(?:公司|企业|中心|计划|组合|[-(])).{3,}(?:混合|股票|债券|指数增强|ETF)(?:[ACE]|基金)?$"),
    ("foreign_institution", _ABROAD),
    ("exchangeable", r"担保及信托|可交换(?:公司)?债|质押专户|EB担保|可交债"),
    ("mutual_fund", r"开放式指数|ETF|(?:混合|股票|债券|指数)型(?:发起式)?(?:开放式)?(?:证券)?(?:投资)?基金|开放式基金|交易型开放|"
                    r"^(?!.*(?:公司|企业|中心|信托)[-(]).*(?:银行|基金).*(?:混合|股票|债券|指数)型(?!组合)"),
    ("insurer", r"养老保险|人寿|保险|财险|-(?:传统|分红|万能|投连|个险分红|团体分红)|泰康资产|太平资产|平安养老|国寿资产"),
    ("trust_or_plan", r"信托|资产管理计划|资管计划|集合计划|理财计划|理财产品|专项计划|定向资产|特定客户|特定(?:多个?|单一)客户|资产管理合同|集合资产|专户理财|"
                      r"单一资产|集合资金|[-－].*资产管理.*(?:计划|产品|组合)"),
    ("broker", r"证券(?:股份)?(?:有限)?(?:责任)?公司|证券公司|中国国际金融|信用交易担保|约定购回|转融通|证券.*营业部"),
    ("private_fund", r"(?:股权|创业|产业|并购|投资|发展|引导|成长)(?:投资)?基金|基金(?:中心)?(?:合伙|\(有限合伙)|(?:公司|企业|中心|\))-.*(?:基金|\d+[号期]|[一二三四五六七八九十]+[号期])"),
))
_STATE_NAME = re.compile(r"国有资产(?:经营|投资|管理|控股|运营)|国有资本|国有独资|国有控股|国有企业")
_COMPANY_NAME = re.compile(r"公司|企业|合伙|集团|厂|中心|协会|银行|商行|大学|学院|研究[院所]|合作社|工会|基金会|委员会|联社|总社|酒店|医院|管理局|事务所|商店|农场|村|处$|所$|站$|队$|院$")


#: a company registered in the mainland by its own name, whatever nature is printed once ("金安国际科技集团有限公司" has two)
_MAINLAND = re.compile(r"^(?!.*(?:香港|澳门|台湾|BVI|开曼)).*(?:"
                       r"\((?:中国|上海|北京|深圳|广州|天津|苏州|厦门|青岛|宁波|杭州|江苏|浙江|广东|福建|山东)\)|"
                       r"^(?:北京|上海(?!商业银行)|天津|重庆|深圳|广州|宁波|杭州|苏州|厦门|青岛|大连|南京|无锡|常州|珠海|东莞|佛山|成都|武汉|西安|长沙|合肥|福州|济南|烟台|拉萨|"
                       r"江苏|浙江|广东|福建|山东|河北|河南|湖北|湖南|江西|安徽|四川|贵州|云南|海南|陕西|山西|辽宁|吉林|黑龙江|甘肃|青海|新疆|西藏|内蒙古|广西|宁夏)"
                       r"(?!.*(?:LIMITED|LTD))).*(?:公司|合伙\)|合伙企业|集团)")
#: frequent family names that begin no short name of a company
_FAMILY = "李王张刘陈杨赵黄周吴徐孙胡朱林何郭罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾魏薛叶阎余潘杜戴钟汪田任姜范姚谭廖邹熊陆郝孔崔邱秦顾侯邵孟龙段雷钱汤尹黎简"


def _clean(name: str) -> str:
    return re.sub(r"\s+", "", plain(name)).upper().translate(_SIMPLE)


def _is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) > 0.7 * len(letters)


#: brokers and managers in Hong Kong and abroad that hold for their clients
_FOR_CLIENTS_ABROAD = re.compile(r"(?:证券|證券|证劵|经纪|資產管理|资产管理|金融控股|国际金融).*(?:香港|客户资金|自有资金|人民币资金汇入).*|(?:香港|里昂).*(?:证券|證券|证劵|客户资金|自有资金)|"
                                 r"(?:国际|國際).*(?:客户资金|自有资金)|不列颠|东方汇理银行")


def classify(name: str | None, nature: str | None = None) -> tuple[str, str | None]:
    """(class, basis): the class of a holder and whether its ``name`` or its ``nature`` decided it."""
    if not name:
        return "unknown", None
    text = _clean(name)
    kind = next((kind for kind, rule in _NAME_RULES if rule.search(text)), None)
    if nature in _PERSON_NATURE and not _COMPANY_NAME.search(text) and kind in (None, "foreign_institution"):
        return "natural_person", "nature"           # else a misprint: "全国社保基金一一四组合, 境内自然人"
    if kind in (None, "foreign_institution", "broker") and _FOR_CLIENTS_ABROAD.search(text):
        return "foreign_institution", "name"        # whatever nature is printed: the reports do not agree on it
    if nature in _STATE_NATURE and kind is None and re.fullmatch(rf"[*#☆]*[{_FAMILY}][\u4e00-\u9fff]{{1,2}}", text) and not _COMPANY_NAME.search(text):
        return "natural_person", "name"             # "李峰, 国有法人" in one report among many
    if kind == "foreign_institution" and nature in _STATE_NATURE:
        kind = None                                 # a state company registered abroad
    if kind and kind != "exchangeable":
        return kind, "name"
    if nature in _STATE_NATURE:
        return "state", "nature"
    if _STATE_NAME.search(text):
        return "state", "name"
    if re.fullmatch(r"[*#☆]*[\u4e00-\u9fff]{2,3}", text) and not _COMPANY_NAME.search(text):
        return "natural_person", "name"             # a person with the nature of a company: "黄文, 境内非国有法人"
    if nature in _FOREIGN_NATURE and _MAINLAND.search(text):
        return "other_company", "name"
    if nature in _FOREIGN_NATURE:
        return "foreign_institution", "nature"
    if _is_latin(text):
        if re.search(_LATIN_ORGANISATION, plain(name).upper()):
            return "foreign_institution", "name"
    elif re.search(r"\(?(?:香港|BVI|澳门|台湾)\)?.*(?:公司|企业)$|有限公司\((?:香港|BVI)\)|國|灣", text) and nature not in _COMPANY_NATURE:
        return "foreign_institution", "name"
    if kind == "exchangeable":
        return "other_company", "name"
    if nature in _COMPANY_NATURE:
        return "other_company", "nature"
    if _COMPANY_NAME.search(text):
        return "other_company", "default"           # not known to be anything else: a later report may say 国有法人
    if re.fullmatch(r"[*#☆]*[\u4e00-\u9fff]{2,3}(?:[·.]?[\u4e00-\u9fff]{1,8})?", text) and len(text.strip("*#☆")) <= (12 if "·" in text else 4):
        return "natural_person", "name"
    return "unknown", None


def fold_name(name: str | None) -> str:
    """One spelling of a holder from report to report: width, case, blanks, marks in front and traditional characters."""
    return name_key(name or "").translate(_SIMPLE)


# ------------------------------------------------------------------ over the reports of a company

HONG_KONG = ("northbound", "h_share_nominee", "hkscc_unclear")
#: all holders abroad together may have 30 % of a company's A shares, so a larger line cannot be bought through the connect
LIMIT_ABROAD = 0.30
#: of the H shares outstanding: the nominees have nearly all of them, and hardly ever less than the first number
FEW, NEARLY_ALL, NOT_MORE = 0.30, (0.95, 1.05), 1.30
#: a line inside FEW..NOT_MORE is the nominees' where it is at least so much of the H shares and of the A shares
MOST, MANY_A = 0.70, 0.12
NEAR = 0.15             # as near (in logarithms) to the line of an earlier report as the same holder usually is


def by_size(of_h: float, of_a: float) -> str | None:
    """northbound, h_share_nominee or None (not settled) for a line with these shares of the H and of the A shares."""
    if of_a > LIMIT_ABROAD:
        return "h_share_nominee"
    if of_h < FEW:
        return "northbound"
    if NEARLY_ALL[0] <= of_h <= NEARLY_ALL[1] or MOST <= of_h <= NOT_MORE and of_a > MANY_A:
        return "h_share_nominee"
    return None


def capital_by_then(reports: pd.DataFrame, capital: pd.DataFrame) -> pd.DataFrame:
    """``h`` and ``a`` shares at the end of each report's period, from what had been published by the report's own date."""
    capital = capital.dropna(subset=["notice_date", "effective_date", "total_shares"])
    of = {symbol: group.sort_values(["effective_date", "notice_date"]) for symbol, group in
          capital[capital["symbol"].isin(capital.loc[capital["h_shares"].gt(0), "symbol"])].groupby("symbol")}
    out = np.zeros((len(reports), 2))
    for n, (symbol, period, day) in enumerate(zip(reports["symbol"], reports["report_period"], reports["ann_date"])):
        known = of.get(symbol)
        if known is None:
            continue
        known = known[known["notice_date"] <= day]
        by_period = known[known["effective_date"] <= period]
        if len(known):                              # a report between the end of a period and the first day of trading
            last = by_period.iloc[-1] if len(by_period) else known.iloc[0]
            h, b = (0.0 if pd.isna(last[c]) else float(last[c]) for c in ("h_shares", "b_shares"))
            out[n] = h, float(last["total_shares"]) - h - b
    return pd.DataFrame(out, columns=["h", "a"], index=reports["announcement_id"])


def _printed_class(text: str) -> str | None:
    """northbound for A shares, h_share_nominee for H shares, hkscc_unclear where one line adds both."""
    text = re.sub(r"\s", "", plain(text or ""))
    h, a = bool(re.search(r"境外上市|H股", text)), bool(re.search(r"人民币普通|A股", text))
    return "hkscc_unclear" if h and a else "h_share_nominee" if h else "northbound" if a else None


def clearing_house(lines: list[dict], h: float, a: float, before: dict) -> list[tuple[str, str]]:
    """(class, basis) of the lines of the clearing house in one report.

    ``lines`` have ``word`` (the name says nominees), ``shares``, ``printed`` (the class of shares) and ``list``; ``before``
    is what the company's earlier reports settled and is brought up to date.
    """
    out: list[tuple[str, str] | None] = [("h_share_nominee", "name") if line["word"] else None for line in lines]
    named = {line["list"] for line in lines if line["word"]}
    classes = {line["shares"]: line["printed"] for line in lines if line["printed"] and line["shares"]}
    for n, line in enumerate(lines):
        if out[n] is not None:
            continue
        of_h, of_a = (line["shares"] or 0) / h if h else 0.0, (line["shares"] or 0) / a if a > 0 else 0.0
        printed = classes.get(line["shares"])
        if not h:
            out[n] = ("northbound", "no_h_shares")
        elif line["list"] in named:
            out[n] = ("northbound", "other_line")
        elif printed:
            out[n] = ("hkscc_unclear", "share_class") if printed == "northbound" and of_a > LIMIT_ABROAD else (printed, "share_class")
        elif not line["shares"]:
            out[n] = ("hkscc_unclear", None)
        elif before.get("both") and sum(other["list"] == line["list"] for other in lines) == 1:
            out[n] = ("hkscc_unclear", "earlier_report")
        elif found := by_size(of_h, of_a):
            out[n] = (found, "size")
        else:
            near = {kind: abs(np.log(now / before[kind])) for kind, now in (("h_share_nominee", of_h), ("northbound", of_a)) if before.get(kind)}
            kind = min(near, key=near.get, default=None)
            other = [d for k, d in near.items() if k != kind]
            out[n] = (kind, "earlier_report") if kind and near[kind] <= NEAR and all(d > 3 * near[kind] for d in other) else ("hkscc_unclear", None)
    for kind in {line["list"] for line in lines}:       # two lines without the word: they are not both the same
        mine = [n for n, line in enumerate(lines) if line["list"] == kind and line["shares"]]
        settled = [n for n in mine if out[n][0] != "hkscc_unclear"]
        if len(mine) == 2 and len(settled) == 1 and h:
            other = next(n for n in mine if n not in settled)
            out[other] = ("northbound" if out[settled[0]][0] == "h_share_nominee" else "h_share_nominee", "other_line")
    if h:
        for line, (kind, basis) in zip(lines, out):
            if line["shares"] and kind != "hkscc_unclear" and (a > 0 or kind == "h_share_nominee"):
                before[kind] = line["shares"] / (h if kind == "h_share_nominee" else a)
                before["both"] = False
            elif basis == "share_class":
                before["both"] = True
    return out


@lru_cache(maxsize=None)
def _classified(name: str | None, nature: str | None) -> tuple[str, str | None, str]:
    return (*classify(name, nature), fold_name(name))


def _last_public(history: list[tuple], day) -> object | None:
    """The newest entry of ``history`` ((available, value), by period) that was public by ``day``."""
    return next((value for available, value in reversed(history) if available <= day), None)


def settle_classes(rows: pd.DataFrame, reports: pd.DataFrame, capital: pd.DataFrame) -> pd.DataFrame:
    """``holder_class`` and ``class_basis`` of ``rows``.

    A holder has the class it had most recently in a list of the company for an earlier period that was public by then,
    and only if there is none the class of what is printed now. No report published later than a row's own has a part in it.
    Only a class from a rule on names or from a printed nature is handed on, never ``unknown`` or a ``default``.
    """
    text = lambda column: [None if v is None or v is pd.NA or v != v else v for v in column]  # noqa: E731
    order = reports.sort_values(["symbol", "report_period", "available_at"])
    place = pd.Series(np.arange(len(order)), index=order["announcement_id"])
    first = np.lexsort((rows["rank"].to_numpy(), rows["list"].ne("all").to_numpy(), rows["announcement_id"].map(place).to_numpy()))
    aids, lists = rows["announcement_id"].to_numpy(), rows["list"].to_numpy()
    names, natures, sure = text(rows["name"]), text(rows["nature"]), rows["name_sure"].fillna(False).to_numpy(dtype=bool)
    shares, printed = text(rows["shares"]), text(rows["share_classes"])
    known = capital_by_then(order, capital)
    known = dict(zip(known.index, known.to_numpy().tolist()))
    of_report = dict(zip(order["announcement_id"], zip(order["symbol"], order["available_at"])))
    kinds, bases = [None] * len(rows), [None] * len(rows)
    symbol, classes, custody = None, {}, []
    start = 0
    while start < len(first):
        end, aid = start, aids[first[start]]
        while end < len(first) and aids[first[end]] == aid:
            end += 1
        if of_report[aid][0] != symbol:
            symbol, classes, custody = of_report[aid][0], {}, []
        day = of_report[aid][1]
        printed_natures, now, waiting = {}, {}, []
        for i in first[start:end]:
            key = name_key(names[i] or "")
            nature = natures[i] or printed_natures.get(key)
            if natures[i]:
                printed_natures.setdefault(key, natures[i])
            kind, basis, fold = _classified(names[i], nature)
            if kind in HONG_KONG:
                waiting.append((i, kind, nature))
                continue
            if not fold or not sure[i] and table_text(names[i]):
                kinds[i] = "unknown"
                continue
            if fold not in now:
                old = _last_public(classes.get(fold, []), day)
                now[fold] = (old, "earlier_report") if old and old != kind else (kind, basis)
            kinds[i], bases[i] = now[fold]
        for fold, (kind, basis) in now.items():
            if basis in ("name", "nature", "earlier_report"):
                classes.setdefault(fold, []).append((day, kind))
        if waiting:
            before = dict(_last_public(custody, day) or {})
            lines = [{"word": kind == "h_share_nominee", "shares": shares[i], "list": lists[i],
                      "printed": _printed_class(printed[i]) or (_printed_class(nature) if re.search(r"上市|股", nature or "") else None)}
                     for i, kind, nature in waiting]
            for (i, *_), (kind, basis) in zip(waiting, clearing_house(lines, *known[aid], before)):
                kinds[i], bases[i] = kind, basis
            custody.append((day, before))
        start = end
    return pd.DataFrame({"holder_class": kinds, "class_basis": bases}, index=rows.index)


__all__ = ["CLASSES", "HONG_KONG", "by_size", "capital_by_then", "classify", "clearing_house", "fold_name", "settle_classes"]
