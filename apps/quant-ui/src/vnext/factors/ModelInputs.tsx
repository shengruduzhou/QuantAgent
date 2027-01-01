import { useState } from "react";
import { Link } from "react-router-dom";
import { useRegister } from "../../api/register";
import type { InputItem, InputList, InputNow, InputTable, ModelInputs, TableState } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatNumber, formatPercent } from "../../utils/format";
import type { Tone } from "../operations/labels";
import { StateIcon } from "../operations/StateIcon";
import { ModelResultSection } from "./ModelResult";
import { MODEL, MODEL_QUESTION, programLine, tablesLine, testedLine, untilVerified, useModelResult } from "./modelState";
import { DataTable } from "../workbench/DataTable";
import { SegmentedTabs, TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field } from "../workbench/fields";
import { Command, Path } from "../workbench/parts";
import { language, t, tx } from "../../i18n";

const DESIGN = "docs/research/preregistrations/ALPHA_C37_preregistration.md";

type Group = "A" | "B" | "C" | "D" | "E" | "F";
const GROUPS: Record<Group, { name: string; from: string; learners: string; note?: string }> = {
  A: { name: t("公司财报"), from: t("公司定期报告公告的原文，只用当时第一次公布的数。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另有几列记下哪些数缺了，和一列“最新报告有多旧”，不在逐项表里。") },
  B: { name: t("公开研究里的价量与风险指标"), from: t("整理好的日行情、股本、行业分类和分红记录。"), learners: t("岭回归、LightGBM、前馈网络") },
  C: { name: t("日内成交"), from: t("一分钟行情算出的每日统计量，取近 5 日和近 20 日的平均。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("三种方法读它，合计占四分之三的分数；这三种还读别的组。") },
  D: { name: t("资金、持有人、公告"), from: t("融资融券、大宗交易、龙虎榜、大股东增减持、股东户数和公告。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另有几列记下哪些数缺了。") },
  E: { name: t("自己的因子"), from: t("第一轮的量价库：一些基础指标，加上两套公开公式 Alpha101 和国泰君安 191，用现在的日行情重算。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另加第一轮自动搜索接受的公式，每个测试年至多 20 个；本页不列出。") },
  F: { name: t("市场状态"), from: t("全市场的涨跌、分化、涨跌停占比和成交额。每个量取近 20 日平均，只看它在过去 750 个交易日里处于低、中、高哪一档。由日行情现算。"), learners: t("LightGBM、前馈网络（线性模型用不上）") },
};
const LETTERS = Object.keys(GROUPS) as Group[];

const LEARNERS = [
  { id: "ridge", name: t("岭回归"), how: t("给每一列一个系数，加起来打分；惩罚项不让系数太大。"), reads: t("A 到 E 组"), states: false },
  { id: "lightgbm", name: "LightGBM", how: t("许多棵小决策树一棵接一棵地修正，能用上指标之间的配合。"), reads: t("A 到 F 组"), states: true },
  { id: "network", name: t("前馈网络"), how: t("三层（32、16、8）的小神经网络；计划训练 10 个，取平均。"), reads: t("A 到 F 组"), states: true },
  { id: "gru", name: "GRU", how: t("按先后顺序读日线的神经网络；计划训练 5 个，取平均。"), reads: t("不读这六组：只读最近 60 个交易日的开、高、低、收、均价和成交量"), states: false },
];

const TABLES: Record<string, string> = {
  company: t("公司财报数字表"), published: t("价量与风险指标表"), intraday: t("分钟线每日统计量"), flows: t("资金流与事件表"),
  holders: t("股东户数表"), notices: t("公告索引"), library: t("量价库因子表"), panel: t("日行情总表"),
};
const STATES: Record<TableState, { label: string; tone: Tone }> = {
  checked: { label: t("已建成，检查通过"), tone: "success" },
  built: { label: t("已建成，没有单独的检查结论"), tone: "neutral" },
  cutChecked: { label: t("已建成，抽查过没有偷看未来"), tone: "success" },
  verifying: { label: t("正在核对文件指纹"), tone: "neutral" },
  unchecked: { label: t("已建成，还有检查没做"), tone: "warning" },
  failed: { label: t("检查没有通过"), tone: "danger" },
  otherVersion: { label: t("文件、说明和核对结果不是同一版，不算数"), tone: "warning" },
  cannotRead: { label: t("文件读不出来"), tone: "warning" },
  unreadable: { label: t("核对结果文件读不懂，不算数"), tone: "warning" },
  noticesFail: { label: t("核对没有通过"), tone: "danger" },
  awaitingGates: { label: t("已建成，最后的核对还没做完"), tone: "warning" },
  building: { label: t("正在建"), tone: "warning" },
  absent: { label: t("尚未建成"), tone: "neutral" },
};

const LISTS: Record<InputList, { label: string; source: string; links: Array<[string, string]> }> = {
  HQZ: { label: t("第一份目录"), source: t("Hou、Xue、Zhang 目录；中国数据上的定义取自 Hou、Qiao、Zhang 2024 附录 B"), links: [["Hou, Qiao, Zhang 2024", "https://eng.pbcsf.tsinghua.edu.cn/dfiles/wp6.pdf"]] },
  LWZ: { label: t("第二份目录"), source: t("Green、Hand、Zhang 目录；中国数据上的定义取自 Leippold、Wang、Zhou 2022 附录 C"), links: [["Leippold, Wang, Zhou 2022", "https://ideas.repec.org/a/eee/jfinec/v145y2022i2p64-82.html"]] },
  GHZ: { label: t("第二份目录"), source: t("Green、Hand、Zhang 目录里上面那篇没有收的项；公式取自公开程序"), links: [[t("名称表（arXiv 2509.04812）"), "https://arxiv.org/pdf/2509.04812"], [t("公开程序"), "https://feng-cityuhk.github.io/EquityCharacteristicsSAS"]] },
  own: { label: t("我们自己的"), source: t("本项目定义"), links: [] },
};
/** The letters that the audited formulas are written in. A line is shown where its sign occurs. */
const SIGNS: Array<[RegExp, string, string]> = [
  [/\bNI(_|\b)/, "NI", t("归母净利润")],
  [/\bREV(_|\b)/, "REV", t("营业收入")],
  [/\bCFO(_|\b)/, "CFO", t("经营现金流")],
  [/\bTA(_|\b)/, "TA", t("总资产")],
  [/\bEQ(_|\b)/, "EQ", t("归母股东权益")],
  [/\bTL(_|\b)/, "TL", t("总负债")],
  [/\bME(_|\b)/, "ME", t("市值：当天不复权收盘价乘总股本")],
  [/\bC(_|\()/, "C", t("复权收盘价")],
  [/_TTM\b/, "TTM", t("最近四个季度合计")],
  [/\b(NI|REV|CFO|TA|EQ|TL|X)_[0-9k]/, "_0, _1 …", t("往前第几个季度，0 是最新公布的那一期")],
  [/\bret1/, "ret1", t("当天涨跌幅")],
  [/\bturnover_d\b/, "turnover_d", t("当天换手率：成交股数除以流通 A 股")],
  [/\bamount_d\b/, "amount_d", t("当天成交额（元）")],
  [/\bvolume_d\b/, "volume_d", t("当天成交股数")],
  [/\b(high|low)_d\b/, "high_d, low_d", t("当天最高价和最低价")],
  [/_k\b/, "_k", t("窗口有几个交易日")],
  [/\bsum_j\b|\bC_j\b/, "j", t("行业里的每一只股票")],
  [/\bShenwan\b/, "Shenwan", t("申万一级行业")],
  [/\bN_t\b/, "N_t", t("t 日的总股本")],
  [/\bmarket_cap_t\b/, "market_cap_t", t("t 日的市值")],
  [/\bm_d\b/, "m_d", t("研究股票池按前一天市值加权的当天涨跌幅")],
  [/usable/, "usable", t("有数可用的交易日")],
];
const VERDICTS = { in: { label: t("进模型"), tone: "success" }, same: { label: t("并入另一项"), tone: "neutral" }, out: { label: t("不进模型"), tone: "neutral" } } as const;

/** An item that goes in by design but not today says which of these holds it back. */
const NOW: Record<InputNow, { label: string; tone: Tone }> = {
  in: VERDICTS.in, coverage: { label: t("覆盖不足，不进"), tone: "neutral" }, unchecked: { label: t("覆盖还没核对"), tone: "warning" }, waiting: { label: t("在等它的数据核对"), tone: "warning" },
  verifying: { label: t("正在核对文件指纹"), tone: "neutral" }, out: { label: t("本轮不用"), tone: "neutral" }, unknown: { label: t("还不能说它参加"), tone: "warning" },
};
/** After the verdict nothing is "not counted yet": what the run used stands in its settings, and where those cannot be read, that is said. */
const verdictOf = ({ verdict, now }: InputItem, published = false): { label: string; tone: Tone } => (
  published && verdict === "in" && now === "unchecked" ? { label: t("读不到本轮用没用"), tone: "warning" } : verdict === "in" && now ? NOW[now] : VERDICTS[verdict]);
const usePublished = (): boolean => useModelResult().data?.data?.state === "published";
/** Taken by the model today, as far as the files say. */
const goesIn = ({ verdict, now }: InputItem): boolean => verdict === "in" && now === "in";
const held = ({ verdict, now }: InputItem): boolean => verdict === "in" && now !== "in";

type ListFilter = "first" | "second" | "own";
const listOf = ({ list }: InputItem): ListFilter => (list === "HQZ" ? "first" : list === "own" ? "own" : "second");

const title = (item: InputItem): string => (language === "en" ? item.titleEn : item.titleZh);
const text = (item: InputItem): string => (language === "en" ? item.textEn : item.textZh);
const counted = (value: number | null): string => (value === null ? t("未知") : formatNumber(value, 0));
const columnsOf = (items: InputItem[]): number => new Set(items.filter(goesIn).flatMap(({ columns, gone }) => columns.filter((column) => !gone.includes(column)))).size;
const haystack = (item: InputItem): string => [item.code, item.titleZh, item.titleEn, item.textZh, item.textEn, item.words, item.fileName, item.number, ...item.columns, ...item.factors].join(" ").toLowerCase();
/** A short Latin word is a word of its own: "PE" is not to be found inside "open". */
const matches = (sought: string): ((words: string) => boolean) => {
  if (!/^[a-z&/]{1,3}$/.test(sought)) return (words) => words.includes(sought);
  const alone = new RegExp(`(^|[^a-z])${sought}($|[^a-z])`);
  return (words) => alone.test(words);
};

/** The one-minute answer: what the design takes in and what of it takes part today. Left out while a file that names columns is missing. */
function Total({ data }: { data: ModelInputs }): JSX.Element | null {
  const { count, items } = data;
  const published = usePublished();
  if (!count) return null;
  const listed = new Set(items.filter(({ list, verdict }) => verdict === "in" && list !== "own").flatMap(({ columns }) => columns)).size;
  const apart = [
    count.coverage ? t("{0} 列因为有数的股票×交易日太少退出", count.coverage) : "",
    !count.unchecked ? "" : published ? t("{0} 列（日内成交和资金两组）本轮用没用，定参结果读不到，这里说不了", count.unchecked) : t("{0} 列（日内成交和资金两组）的覆盖要到定参时才核对，现在不算进", count.unchecked),
    count.waiting ? t("{0} 列在等数据核对", count.waiting) : "",
    count.out ? t("{0} 列本轮不用", count.out) : "",
    count.unknown ? t("{0} 列还不能说参加（没有检查能确认它的数据文件，或读不到记录）", count.unknown) : "",
  ].filter(Boolean);
  return (
    <>
      <p><strong>{t("设计里最多 {0} 列：{1} 列来自两份公开目录，{2} 列是我们自己的。", count.designed, listed, count.designed - listed)}</strong></p>
      {/* while files are still being checked a count would be too low: none is given */}
      {count.verifying ? <p><strong>{t("有多少列参加：核对中。有数据文件还在核对指纹，核对完再给数。")}</strong></p>
        : <p><strong>{!published ? t("按现在的文件，{0} 列参加。", count.in) : count.unchecked ? t("本轮用了多少列：定参结果读不全，这里说不了。") : t("本轮用了 {0} 列。", count.in)}</strong>{apart.length ? <>{" "}{t("另外：")}{apart.join(t("；"))}{t("。")}</> : null}</p>}
      <p>{t("另计的有：缺失标志、“最新报告有多旧”那一列，和每个测试年至多 20 个公式。")}</p>
    </>
  );
}

function Head({ data }: { data: ModelInputs | undefined }): JSX.Element {
  const register = useRegister();
  const status = register.data?.data.questions?.find(({ id }) => id === MODEL)?.status;
  const published = usePublished();
  return (
    <section className="atlas-surface" aria-labelledby="model-title">
      <header className="atlas-surface-header">
        <h2 id="model-title">{t("混合多因子模型的输入")}</h2>
      </header>
      <div className="atlas-surface-body">
        {data ? (
          <p className="model-progress">
            <strong>{t("进度：")}</strong>{[tablesLine(data.progress), programLine(data.progress, status), register.isPending ? t("读研究登记中") : testedLine(status, published)].join(t("；"))}{t("。")}{" "}
            <Link className="ops-link" to={MODEL_QUESTION}>{t("在研究问题里看这一项")}</Link>
          </p>
        ) : null}
        <p>{t("这个模型把六组信息合起来给股票打分，四种学习方法各占四分之一，每 5 个交易日选一次股。指标进不进来只看我们的数据算不算得出，不看它过去灵不灵。")}</p>
        {data ? <Total data={data} /> : null}
        {data?.items.length ? <p><button type="button" className="atlas-action" onClick={() => document.querySelector<HTMLInputElement>('#model-items input[type="search"]')?.focus()}>{t("跳到逐项清单")}</button></p> : null}
        <details><summary>{t("设计全文在哪个文件")}</summary><small><Path>{DESIGN}</Path></small></details>
      </div>
    </section>
  );
}

/** Several columns of one item are one name, with how many they are. */
const listed = (names: string[]): string => [...new Set(names)]
  .map((name) => { const times = names.filter((one) => one === name).length; return times > 1 ? t("{0}（{1} 列）", name, times) : name; }).join(t("、"));

/** The three conditions of the daily panel: the one that does not hold. */
const UNMET: Record<string, string> = {
  certificate: t("没过的条件：质量证书没有签发，或还没有证书。"), build: t("没过的条件：证书和文件清单不是同一次构建。"), manifest: t("没过的条件：日行情总表的文件清单不在，或读不全。"),
  hash: t("没过的条件：日行情总表的指纹和清单写的不一样，或读不出文件。"), file: t("没过的条件：日行情总表的文件不在。"),
};

/** A table that is kept and that no item of this round reads. */
const UNUSED: { label: string; tone: Tone } = { label: t("本轮研究不用"), tone: "neutral" };

function Tables({ tables, named, noticeOut }: { tables: InputTable[]; named: (column: string) => string; noticeOut: number }): JSX.Element {
  return (
    <>
      {tables.map(({ id, path, state, through, dropped, leftOutYears, columns, least, newer, passedItems, proofDays, proofFactors, sameBuild, aside, unmet }) => {
        // The notice items are out for this round: the table is kept, and two sentences say why.
        const dropped_ = id === "notices" && state === "noticesFail" && noticeOut > 0;   // only a table whose checks really failed
        const chip = dropped_ ? UNUSED : STATES[state];
        return (
        <div key={id} className="model-table">
          <span className="atlas-chip" data-tone={chip.tone}><StateIcon tone={chip.tone} />{chip.label}</span>{" "}
          {TABLES[id]}
          {through ? <small>{t("数据到 {0}", through)}</small> : null}
          {id === "company" && state === "awaitingGates" ? <small>{t("2009 到 2013 年的公告还在补充中。")}</small> : null}
          {columns !== null && state !== "verifying" ? <small>{t("表里 {0} 个指标，{1} 个参加", columns, columns - dropped.length)}</small> : null}
          {dropped.length ? <small>{least === null ? t("覆盖太少、不进模型的列：{0}", listed(dropped.map(named)))
            : t("有数的股票×交易日不到 {0}（一只股票一个交易日算一个）、退出的列：{1}", formatPercent(least, 0), listed(dropped.map(named)))}</small> : null}
          {aside ? <small>{t("参加的指标里有 1 个是“最新报告有多旧”，在逐项表之外另计，不在左边的列数里。")}</small> : null}
          {sameBuild ? <small>{t("证书按同一次构建签发，文件指纹与清单相同。")}</small> : null}
          {dropped_ ? <><small>{t("{0} 项公告指标本轮不用；这张表留着，研究不用它。", noticeOut)}</small><small>{t("和第二个来源对照时没找到的公告，表里其实都有，只是写法不同；对照里真正缺的是几家北交所公司在交易所开市以前的公告。另外，网站当时列明的公告，表里还缺 187 条（涉及 122 个“公司×日”，都在 4 月底）。但事先答应的两项证明（和第二个来源对照、两个互不相通的模型只看标题归类）没有通过，事先定下的规则不事后放宽。")}</small></> : null}
          {unmet ? <small>{UNMET[unmet]}</small> : null}
          {newer === "failed" ? <small>{t("更新的一版没有通过核对，这里显示的是旧的一版。")}</small> : null}
          {newer === "building" ? <small>{t("更新的一版正在建，还没有核对结果。")}</small> : null}
          {proofDays !== null && proofFactors !== null ? <small>{t("抽查了 {0} 天：{1} 个因子重算后和存档逐位相同。只说明没有偷看未来，不说明行情历史没被改过。", proofDays, proofFactors)}</small> : null}
          {passedItems !== null ? <small>{t("三个股东户数指标里，{0} 个通过了它们自己的核对。", passedItems)}</small> : null}
          {leftOutYears.length ? <small>{t("没通过核对、不用的财报年份：{0}", leftOutYears.join(t("、")))}</small> : null}
          <details><summary aria-label={t("{0}：{1}", TABLES[id] ?? id, t("文件位置"))}>{t("文件位置")}</summary><small><Path>{path}</Path></small></details>
        </div>
        );
      })}
    </>
  );
}

function Groups({ data, chosen, onSelect }: { data: ModelInputs; chosen: Group | undefined; onSelect: (group: Group) => void }): JSX.Element {
  const { groups, items, blindFrom } = data;
  const published = usePublished();
  const named = (column: string): string => {
    const item = items.find((one) => one.columns.includes(column));
    return item ? title(item) : column;
  };
  const news = items.find(({ id }) => id === "own:industry_attention")?.now;
  const library = items.filter((item) => item.group === "E" && item.factors.length);
  const plain = items.filter((item) => item.group === "E" && !item.factors.length).length;
  /** The library adds up where the reader can see it: the plain measures and the two published sets. */
  const sum = library.length ? t("{0} 列 = {1} 个基础指标 + {2}", counted(groups.E?.columns ?? null), plain, library.map((item) => t("{0} 里用了的 {1} 个", title(item), item.factors.length)).join(" + ")) : "";
  return (
    <section className="atlas-surface" aria-labelledby="groups-title">
      <header className="atlas-surface-header"><h2 id="groups-title">{t("六组信息")}</h2><small>{t("点一组，下面只列这一组")}</small></header>
      <DataTable
        label={t("六组信息")} rows={LETTERS} rowKey={(group) => group} selected={chosen} onSelect={(group) => onSelect(group as Group)} opens="model-items"
        columns={[
          { header: t("组"), cell: (group) => `${group} ${GROUPS[group].name}` },
          { header: t("列数"), numeric: true, fact: true, cell: (group) => {
            const { columns = null, taking = null, unchecked = 0, verifying = 0 } = groups[group] ?? {};
            if (verifying) return <>{counted(columns)}<small>{t("核对中")}</small></>;
            return <>{counted(columns)}{taking !== null && taking !== columns && (taking > 0 || !unchecked) ? <small>{published ? t("本轮用了 {0}", taking) : t("现在 {0}", taking)}</small> : null}{unchecked ? <small>{published ? t("{0} 列本轮用没用读不到", unchecked) : t("{0} 列覆盖还没核对", unchecked)}</small> : null}</>;
          } },
          { header: t("从哪里来"), cell: (group) => <>{GROUPS[group].from}{group === "D" && news === "out" ? <small>{t("新闻联播文字稿原来也在这一组，现在不再使用。")}</small> : null}{GROUPS[group].note ? <small>{GROUPS[group].note}</small> : null}{group === "E" && sum ? <small>{sum}</small> : null}</> },
          { header: t("谁读"), minor: true, cell: (group) => GROUPS[group].learners },
          { header: t("数据表"), cell: (group) => <Tables tables={groups[group]?.tables ?? []} named={named} noticeOut={data.progress.noticeOut} /> },
        ]}
      />
      <div className="atlas-surface-body"><p className="atlas-note">{t("这里说的是每一组要读的数据表到了哪一步，状态读自它们旁边的说明和核对结果文件。模型的输入还要按定义表从这些表算出来。")}</p>
        {blindFrom ? <p className="atlas-note">{t("{0} 起的日子留给盲测，模型不读；所以多数表只建到这之前。", blindFrom)}</p> : null}
      </div>
    </section>
  );
}

function Learners({ noStates }: { noStates: boolean }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="learners-title">
      <header className="atlas-surface-header"><h2 id="learners-title">{t("四种学习方法，各占四分之一")}</h2></header>
      <DataTable
        label={t("四种学习方法")} rows={LEARNERS} rowKey={({ id }) => id}
        columns={[
          { header: t("方法"), short: true, cell: ({ name }) => name },
          { header: t("份额"), short: true, cell: () => t("四分之一") },
          { header: t("怎么工作"), cell: ({ how }) => how },
          { header: t("读什么"), cell: ({ reads, states }) => <>{reads}{states && noStates ? <small>{t("F 组现在没有列参加。")}</small> : null}</> },
        ]}
      />
      <div className="atlas-surface-body">
        <p>{t("四个得分各自在当天排名，再简单平均。权重不拟合，也不会因为哪一个表现差就去掉它。四个学同一个目标：之后 5、20、60 个交易日收益的名次，取平均。")}</p>
      </div>
    </section>
  );
}

function Detail({ item, known }: { item: InputItem; known: Map<string, InputItem> }): JSX.Element | null {
  const [formula = "", ...rest] = item.formula.split("||").map((part) => part.trim());
  // Where our own Chinese sentence already says why, the English note is not repeated.
  const reason = item.verdict === "in" ? item.reason : "";
  const signs = SIGNS.filter(([sign]) => sign.test(item.formula));
  const related = [...new Set(item.related.map((id) => known.get(id)).filter((one): one is InputItem => !!one).map(title))].filter((name) => name !== title(item));
  const more = rest.length || item.change || reason || item.fileName;
  const links = LISTS[item.list].links;
  const fold = item.factors.length ? t("逐个看这 {0} 个", item.factors.length) : formula ? t("公式和出处") : t("出处和原话");
  return (
    <>
      {formula || item.change || reason || item.daily || item.factors.length || links.length || item.fileName ? (
        <details>
          <summary aria-label={t("{0}：{1}", title(item), fold)}>{fold}</summary>
          {item.factors.length ? <p className="model-links">{item.factors.map((name) => <Link key={name} className="ops-link" to={`/factors?factor=${name}`}>{name}</Link>)}</p> : null}
          {item.factors.length ? <small>{t("链接里的说明和读数是另一份数据上的旧读数，和模型重算的数值不一定相同。")}</small> : null}
          {item.daily ? <small lang="en">{t("当天的定义（程序里的原文）")} {item.daily}</small> : null}
          {formula ? <div lang="en"><small>{t("公式（定义表原文）")}</small><Command>{formula}</Command></div> : null}
          {signs.length ? <small>{t("记号：")}{signs.map(([, sign, meaning]) => <span key={sign} className="model-sign"><code lang="en">{sign}</code> {meaning}</span>)}</small> : null}
          {links.length ? <small>{LISTS[item.list].source}{" "}{links.map(([label, href]) => <a key={href} className="ops-link" href={href} target="_blank" rel="noreferrer">{label}</a>)}</small> : null}
          {more ? (
            <details data-print="leave">
              <summary aria-label={t("{0}：{1}", title(item), t("更多说明（审计过的英文原文）"))}>{t("更多说明（审计过的英文原文）")}</summary>
              {item.fileName ? <small>{t("目录里的原名：{0}", language === "en" ? item.fileNameEn : item.fileName)}</small> : null}
              {rest.map((part) => <small key={part} lang="en">{part}</small>)}
              {item.change ? <small lang="en">{t("和原文的差别（定义表原文）")} {item.change}</small> : null}
              {reason ? <small lang="en">{t("理由（定义表原文）")} {reason}</small> : null}
            </details>
          ) : null}
        </details>
      ) : null}
      {related.length ? <details data-print="leave"><summary aria-label={t("{0}：{1}", title(item), t("同类的 {0} 项", related.length))}>{t("同类的 {0} 项", related.length)}</summary><small>{related.join(t("、"))}</small></details> : null}
    </>
  );
}

function Meaning({ item, known }: { item: InputItem; known: Map<string, InputItem> }): JSX.Element {
  return <>{text(item) || (item.reason ? <span lang="en">{item.reason}</span> : t("还没有说明。"))}{item.now === "coverage" && item.instead.length ? <small>{language === "en" ? item.instead[1] : item.instead[0]}</small> : null}{item.now === "out" && item.whyZh ? <small>{(language === "en" && item.whyEn) || item.whyZh}</small> : null}<Detail item={item} known={known} /></>;
}

function Items({ items, absent, group, onGroup }: { items: InputItem[]; absent: ModelInputs["absent"]; group: Group | "all"; onGroup: (group: Group | "all") => void }): JSX.Element {
  const published = usePublished();
  const checking = items.some(({ now }) => now === "verifying");
  const [needle, setNeedle] = useState("");
  const [verdict, setVerdict] = useState<"all" | "in" | "not">("all");
  const [list, setList] = useState<ListFilter | "all">("all");
  const known = new Map(items.map((item) => [item.id, item] as const));
  const sought = needle.trim().toLowerCase();
  const hit = matches(sought);
  const elsewhere = sought ? absent.find(({ words }) => hit(words.toLowerCase())) : undefined;
  const found = items.filter((item) => (!sought || hit(haystack(item))) && (list === "all" || listOf(item) === list));
  const inGroup = (item: InputItem, of: Group | "all"): boolean => of === "all" || item.group === of;
  const stands = (item: InputItem, of: typeof verdict): boolean => of === "all" || goesIn(item) === (of === "in");
  const shown = found.filter((item) => inGroup(item, group) && stands(item, verdict));
  const count = (test: (item: InputItem) => boolean): number => shown.filter(test).length;
  return (
    <section id="model-items" className="atlas-surface" aria-labelledby="items-title">
      <header className="atlas-surface-header"><h2 id="items-title">{t("逐项清单")}</h2><small>{t("两份公开目录的每一项，和我们自己的列")}</small></header>
      <div className="atlas-surface-body">
        <p className="atlas-note">{t("同一项按几个时间窗口各算一列，所以列数比项数多。不用的项没有分组。第一份目录里只是持有期不同的版本算同一项。")}</p>
        <Field label={t("查找指标")}>{(control) => <input {...control} type="search" value={needle} placeholder={t("名字、列名、说明或编号")} onChange={(event) => setNeedle(event.target.value)} />}</Field>
        <SegmentedTabs label={t("按组筛选")} active={group} onChange={onGroup}
          items={(["all", ...LETTERS] as const).map((id) => ({ id, label: id === "all" ? t("全部组") : `${id} ${GROUPS[id].name}`, count: found.filter((item) => inGroup(item, id) && stands(item, verdict)).length }))} />
        <SegmentedTabs label={t("按进不进模型筛选")} active={verdict} onChange={setVerdict}
          items={([["all", t("进和不进")], ["in", t("进模型")], ["not", t("不在内")]] as const).map(([id, label]) => ({ id, label, count: checking && id !== "all" ? undefined : found.filter((item) => inGroup(item, group) && stands(item, id)).length }))} />
        <SegmentedTabs label={t("按目录筛选")} active={list} onChange={setList}
          items={([["all", t("全部目录")], ["first", LISTS.HQZ.label], ["second", LISTS.LWZ.label], ["own", LISTS.own.label]] as const).map(([id, label]) => ({ id, label }))} />
        <p role="status" aria-label={t("筛选结果")}>{checking ? t("显示 {0} 项。进不进模型的项数和列数：核对中。", shown.length) : <>{t("显示 {0} 项：进模型 {1} 项（{2} 列），并入另一项 {3} 项，不进模型 {4} 项。", shown.length, count(goesIn), columnsOf(shown), count((item) => item.verdict === "same"), count((item) => item.verdict === "out"))}
          {count(held) ? <>{" "}{t("另有 {0} 项设计里有、现在不在内。", count(held))}</> : null}</>}</p>
      </div>
      {elsewhere ? <div className="atlas-surface-body"><p>{language === "en" ? elsewhere.en : elsewhere.zh}</p></div> : null}
      {shown.length ? (
        <DataTable
          label={t("逐项清单")} rows={shown} rowKey={({ id }) => id} height="page"
          columns={[
            { header: t("指标"), cell: (item) => <>{title(item)}{item.factors.length ? <><small>{t("这一套里用了 {0} 个，各算一列", item.factors.length)}</small><small><Link className="ops-link" to="/factors">{t("在单因子读数里看")}</Link></small></> : item.columns.length ? <small><Path>{item.columns.join(" ")}</Path></small> : null}</> },
            { header: t("它量什么，或为什么不用"), cell: (item) => <Meaning item={item} known={known} /> },
            { header: t("出处"), cell: (item) => <>{LISTS[item.list].label}{item.number ? <small>{[...new Set([item.number, item.code].filter(Boolean))].join(" · ")}</small> : null}</> },
            { header: t("进不进"), short: true, cell: (item) => <><span className="atlas-chip" data-tone={verdictOf(item, published).tone}>{verdictOf(item, published).label}</span>{(item.now === "in" || item.now === "unchecked") && item.gone.length ? <small>{t("其中 {0} 列覆盖不足，不进", item.gone.length)}</small> : null}{item.group ? <small>{t("{0} 组", item.group)}</small> : null}</> },
          ]}
        />
      ) : <div className="atlas-surface-body"><p className="atlas-note">{t("没有匹配的项。")}</p></div>}
    </section>
  );
}

/** What goes into the hybrid model: the groups, the four learners, and every item with its definition. */
export function ModelInputsView(): JSX.Element {
  const inputs = useApi<ModelInputs>(["model-inputs"], "/factors/model-inputs", undefined, untilVerified);
  const [group, setGroup] = useState<Group | "all">("all");
  const data = inputs.data?.data;
  return (
    <>
      <ModelResultSection />
      <Head data={data} />
      {inputs.error ? <StateView state="error" title={t("读不到模型的输入")} detail={inputs.error.message} />
        : !data ? <StateView state="loading" detail={t("正在读取定义表和数据表的状态。")} />
          : (
            <>
              {inputs.data?.issues.filter(({ code }) => code === "left_out_unknown").map((issue) => (
                <TruthNotice key={issue.code} tone="warning">{t("定参结果里有本页不认识的列名，日内成交和资金两组的覆盖按没有核对算：{0}", (issue as { names?: string[] }).names?.join(t("、")) ?? "")}</TruthNotice>
              ))}
              {inputs.data?.issues.some(({ code }) => code !== "left_out_unknown") ? (
                <TruthNotice tone="warning">{t("有文件读不到，下面缺的部分写作未知，不是零：")}{inputs.data.issues.filter(({ code }) => code !== "left_out_unknown").map(({ path }) => <span key={path}>{" "}<Path>{path ?? ""}</Path></span>)}</TruthNotice>
              ) : null}
              <Groups data={data} chosen={group === "all" ? undefined : group} onSelect={setGroup} />
              <Learners noStates={data.groups.F?.taking === 0} />
              {data.items.length ? <Items items={data.items} absent={data.absent} group={group} onGroup={setGroup} /> : <StateView state="empty" title={t("没有逐项清单")} detail={t("定义表读不到。它在 configs 里，读到以后这里自动列出。")} />}
              <details><summary>{t("这一页读了哪些文件")}</summary><p className="atlas-note">{tx("来源：{0}、{1} 和 {2}。", <Path>{data.sources.catalogue}</Path>, <Path>{data.sources.own}</Path>, <Path>{data.sources.library}</Path>)}</p></details>
            </>
          )}
    </>
  );
}
