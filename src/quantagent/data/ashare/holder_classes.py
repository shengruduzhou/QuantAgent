"""What kind of holder a line of the list of the ten largest shareholders names.

Written rules on the printed name and the printed nature, tried in order; the first that applies decides. A name
says more than a nature (a mutual fund is printed as 其他, 未知 or even 境内非国有法人, depending on the company), so
the rules on names come first and the nature decides only what no name rule knows. ``basis`` says which of the
two it was. Nothing is looked up: the class of a line depends on that line only.
"""
from __future__ import annotations

import re

from quantagent.data.ashare.top_holders import plain

CLASSES = {
    "northbound": "Hong Kong Securities Clearing Company: shares bought through the stock connect",
    "h_share_nominee": "HKSCC Nominees: the H shares of all holders in Hong Kong together",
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

#: (class, pattern on the plain name in capitals without blanks between Chinese characters)
_NAME_RULES = tuple((kind, re.compile(pattern)) for kind, pattern in (
    ("h_share_nominee", r"香港\(?中央结算.{0,8}代理|中央结算\(?代理|(?:HKSCC|HONGKONGSECURITIESCLEARINGCOMPANY)\(?NOMI|香港中央结算.{0,6}代理人|香港.{0,4}结算代理人"),
    ("northbound", r"香港\(?中央结算|HONGKONGSECURITIESCLEARING|HKSCC"),
    ("treasury", r"回购专用(?!.*约定购回)|回购专户|库存股"),
    ("employee_plan", r"员工持股|职工持股|员工激励|股权激励|员工.{0,6}持股计划|事业合伙人持股"),
    ("social_security", r"社保基金|社会保障基金|基本养老保险|企业年金|职业年金|养老金(?:产品|计划)|年金计划"),
    ("state", r"中证金融资产管理计划|中国证券金融股份|中央汇金|国有资产监督管理|国资委|财政部|人民政府|财政局|财政厅|国有资产管理(?:局|委员会|办公室|中心)|外汇管理局|梧桐树投资"),
    ("private_fund", r"私募"),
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
    if nature in _FOREIGN_NATURE:
        return "foreign_institution", "nature"
    if _is_latin(text):
        if re.search(_LATIN_ORGANISATION, plain(name).upper()):
            return "foreign_institution", "name"
    elif re.search(r"\(?(?:香港|BVI|澳门|台湾)\)?.*(?:公司|企业)$|有限公司\((?:香港|BVI)\)|國|灣", text) and nature not in _COMPANY_NATURE:
        return "foreign_institution", "name"
    if kind == "exchangeable" or _COMPANY_NAME.search(text):
        return "other_company", "name"
    if nature in _COMPANY_NATURE:
        return "other_company", "nature"
    if re.fullmatch(r"[*#☆]*[\u4e00-\u9fff]{2,3}(?:[·.]?[\u4e00-\u9fff]{1,8})?", text) and len(text.strip("*#☆")) <= (12 if "·" in text else 4):
        return "natural_person", "name"
    return "unknown", None


__all__ = ["CLASSES", "classify"]
