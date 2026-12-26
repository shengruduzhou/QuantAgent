import { useState } from "react";
import { Link } from "react-router-dom";
import { useRegister } from "../../api/register";
import type { InputItem, InputList, ModelInputs, TableState } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import type { Tone } from "../operations/labels";
import { StateIcon } from "../operations/StateIcon";
import { QUESTION } from "../runs/ResearchQuestions";
import { DataTable } from "../workbench/DataTable";
import { SegmentedTabs, TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field } from "../workbench/fields";
import { Path } from "../workbench/parts";
import { gap, language, t, tx } from "../../i18n";

const MODEL = "ALPHA_C37";
const DESIGN = "docs/research/preregistrations/ALPHA_C37_preregistration.md";
/** As long as the register says one of these, no return has been looked at. */
const BEFORE_A_RESULT = new Set(["preparing", "registered", "running"]);

type Group = "A" | "B" | "C" | "D" | "E" | "F";
const GROUPS: Record<Group, { name: string; from: string; learners: string; note?: string }> = {
  A: { name: t("公司财报"), from: t("公司定期报告公告的原文，只用当时第一次公布的数。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另有缺失标志，和一列“最新报告有多旧”，不在逐项表里。") },
  B: { name: t("公开研究里的价量与风险指标"), from: t("研究面板的日行情、股本、行业分类和分红记录。"), learners: t("岭回归、LightGBM、前馈网络") },
  C: { name: t("日内成交"), from: t("一分钟行情算出的每日统计量，取近 5 日和近 20 日的平均。"), learners: t("岭回归、LightGBM、前馈网络") },
  D: { name: t("资金、持有人、公告"), from: t("融资融券、大宗交易、龙虎榜、大股东增减持、股东户数、公告和新闻联播文字稿。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另有缺失标志。新闻联播那一列只在它的数据检查通过时用。") },
  E: { name: t("自己的因子"), from: t("第一轮的量价库（15 个基础指标、Alpha101、国泰君安 191），在现在的研究面板上重算。"), learners: t("岭回归、LightGBM、前馈网络"), note: t("另加第一轮自动搜索接受的公式，每个测试年至多 20 个；本页不列出。") },
  F: { name: t("市场状态"), from: t("全市场当天的涨跌、涨跌停和成交额；只分低、中、高三档。由研究面板现算。"), learners: t("LightGBM、前馈网络（线性模型用不上）") },
};
const LETTERS = Object.keys(GROUPS) as Group[];

const LEARNERS = [
  { id: "ridge", name: t("岭回归"), how: t("给每一列一个系数，加起来打分；惩罚项不让系数太大。"), reads: t("A 到 E 组") },
  { id: "lightgbm", name: "LightGBM", how: t("许多棵小决策树一棵接一棵地修正，能用上指标之间的配合。"), reads: t("A 到 F 组") },
  { id: "network", name: t("前馈网络"), how: t("三层（32、16、8）的小神经网络；计划训练 10 个，取平均。"), reads: t("A 到 F 组") },
  { id: "gru", name: "GRU", how: t("按先后顺序读日线的神经网络；计划训练 5 个，取平均。"), reads: t("不读这六组：只读最近 60 个交易日的开、高、低、收、均价和成交量") },
];

const TABLES: Record<string, string> = {
  company: t("公司财报数字表"), published: t("价量与风险指标表"), intraday: t("分钟线每日统计量"), flows: t("资金流与事件表"),
  holders: t("股东户数表"), notices: t("公告索引"), library: t("量价库因子表"), panel: t("研究面板"),
};
const STATES: Record<TableState, { label: string; tone: Tone }> = {
  checked: { label: t("已建成，检查通过"), tone: "success" },
  built: { label: t("已建成，没有单独的检查结论"), tone: "neutral" },
  unchecked: { label: t("已建成，还有检查没做"), tone: "warning" },
  failed: { label: t("检查没有通过"), tone: "danger" },
  otherVersion: { label: t("检查查的是另一版文件，不算数"), tone: "warning" },
  building: { label: t("正在建"), tone: "warning" },
  absent: { label: t("尚未建成"), tone: "neutral" },
};

const LISTS: Record<InputList, { label: string; source: string; links: Array<[string, string]> }> = {
  HQZ: { label: t("第一份目录"), source: t("Hou、Xue、Zhang 目录；中国数据上的定义取自 Hou、Qiao、Zhang 2024 附录 B"), links: [["Hou, Qiao, Zhang 2024", "https://eng.pbcsf.tsinghua.edu.cn/dfiles/wp6.pdf"]] },
  LWZ: { label: t("第二份目录"), source: t("Green、Hand、Zhang 目录；中国数据上的定义取自 Leippold、Wang、Zhou 2022 附录 C"), links: [["Leippold, Wang, Zhou 2022", "https://ideas.repec.org/a/eee/jfinec/v145y2022i2p64-82.html"]] },
  GHZ: { label: t("第二份目录"), source: t("Green、Hand、Zhang 目录里上面那篇没有收的项；公式取自公开程序"), links: [[t("名称表（arXiv 2509.04812）"), "https://arxiv.org/pdf/2509.04812"], [t("公开程序"), "https://feng-cityuhk.github.io/EquityCharacteristicsSAS"]] },
  own: { label: t("我们自己的"), source: t("本项目定义"), links: [] },
};
const SAME: Record<NonNullable<InputItem["sameKind"]>, (name: string) => string> = {
  equal: (name) => t("按我们的口径算出来和「{0}」完全一样，只留一列。", name),
  close: (name) => t("和「{0}」是同一个量（窗口相差不到一个月或做法略有不同），用那一项的定义。", name),
  monotone: (name) => t("只是「{0}」的另一种写法（排名次序相同），只留一列。", name),
};
const VERDICTS = { in: { label: t("进模型"), tone: "success" }, same: { label: t("并入另一项"), tone: "neutral" }, out: { label: t("不进模型"), tone: "neutral" } } as const;

type ListFilter = "first" | "second" | "own";
const listOf = ({ list }: InputItem): ListFilter => (list === "HQZ" ? "first" : list === "own" ? "own" : "second");

const title = (item: InputItem): string => (language === "en" ? item.titleEn : item.titleZh);
const text = (item: InputItem): string => (language === "en" ? item.textEn : item.textZh);
const counted = (value: number | null): string => (value === null ? t("未知") : formatNumber(value, 0));
const columnsOf = (items: InputItem[]): number => new Set(items.filter(({ verdict }) => verdict === "in").flatMap(({ columns }) => columns)).size;
const haystack = (item: InputItem): string => [item.titleZh, item.titleEn, item.textZh, item.textEn, item.number, ...item.columns, ...item.factors].join(" ").toLowerCase();

/** The one-minute answer: how many columns go in, and from where. Left out while a table that names columns is missing. */
function Total({ data }: { data: ModelInputs }): JSX.Element | null {
  if (LETTERS.some((group) => data.groups[group]?.columns == null)) return null;
  const listed = columnsOf(data.items.filter(({ list }) => list !== "own"));
  const all = columnsOf(data.items);
  return <p><strong>{t("进模型的一共 {0} 列：{1} 列来自两份公开目录，{2} 列是我们自己的。", all, listed, all - listed)}</strong></p>;
}

function Head({ data }: { data: ModelInputs | undefined }): JSX.Element {
  const register = useRegister();
  const question = register.data?.data.questions?.find(({ id }) => id === MODEL);
  return (
    <section className="atlas-surface" aria-labelledby="model-title">
      <header className="atlas-surface-header">
        <h2 id="model-title">{t("混合多因子模型的输入")}</h2>
        <small><code>{MODEL}</code></small>
      </header>
      <div className="atlas-surface-body">
        <p>{t("这个模型把六组信息合起来给股票打分，四种学习方法各占四分之一，每 5 个交易日选一次股。指标进不进来只看我们的数据算不算得出，不看它过去灵不灵。")}</p>
        {data ? <Total data={data} /> : null}
        <p>
          {t("研究登记里的状态：")}{" "}
          {question ? <span className="atlas-chip" data-tone={QUESTION[question.status].tone}>{QUESTION[question.status].label}</span>
            : <span className="atlas-chip" data-tone="neutral">{register.isPending ? t("正在读取。") : t("读不到研究登记。")}</span>}
          {" "}<Link className="ops-link" to="/runs#questions">{t("在研究问题里看")}</Link>
        </p>
        <p><strong>{question && !BEFORE_A_RESULT.has(question.status) ? t("结论见研究问题。本页只列输入，不放任何业绩数字。") : question ? t("还没有用任何收益检验过它。本页没有、也不会编出任何业绩数字。") : t("读不到状态，不能说它检验过没有。本页只列输入，不放任何业绩数字。")}</strong></p>
        <small>{tx("设计全文：{0}", <Path>{DESIGN}</Path>)}</small>
      </div>
    </section>
  );
}

function Tables({ tables }: { tables: ModelInputs["groups"][string]["tables"] }): JSX.Element {
  return (
    <>
      {tables.map(({ id, path, state }) => (
        <span key={id} className="model-table">
          <span className="atlas-chip" data-tone={STATES[state].tone}><StateIcon tone={STATES[state].tone} />{STATES[state].label}</span>{" "}
          {TABLES[id]}
          <small><Path>{path}</Path></small>
        </span>
      ))}
    </>
  );
}

function Groups({ groups, chosen, onSelect }: { groups: ModelInputs["groups"]; chosen: Group | undefined; onSelect: (group: Group) => void }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="groups-title">
      <header className="atlas-surface-header"><h2 id="groups-title">{t("六组信息")}</h2><small>{t("点一组，下面只列这一组")}</small></header>
      <DataTable
        label={t("六组信息")} rows={LETTERS} rowKey={(group) => group} selected={chosen} onSelect={(group) => onSelect(group as Group)} opens="model-items"
        columns={[
          { header: t("组"), cell: (group) => `${group} ${GROUPS[group].name}` },
          { header: t("列数"), numeric: true, fact: true, cell: (group) => counted(groups[group]?.columns ?? null) },
          { header: t("从哪里来"), cell: (group) => <>{GROUPS[group].from}{GROUPS[group].note ? <small>{GROUPS[group].note}</small> : null}</> },
          { header: t("谁读"), minor: true, cell: (group) => GROUPS[group].learners },
          { header: t("数据表"), cell: (group) => <Tables tables={groups[group]?.tables ?? []} /> },
        ]}
      />
      <div className="atlas-surface-body"><p className="atlas-note">{t("这里说的是每一组要读的数据表到了哪一步，状态读自它们旁边的清单和检查文件。模型的输入还要按定义表从这些表算出来。")}</p></div>
    </section>
  );
}

function Learners(): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="learners-title">
      <header className="atlas-surface-header"><h2 id="learners-title">{t("四种学习方法，各占四分之一")}</h2></header>
      <DataTable
        label={t("四种学习方法")} rows={LEARNERS} rowKey={({ id }) => id}
        columns={[
          { header: t("方法"), short: true, cell: ({ name }) => name },
          { header: t("份额"), short: true, cell: () => t("四分之一") },
          { header: t("怎么工作"), cell: ({ how }) => how },
          { header: t("读什么"), cell: ({ reads }) => reads },
        ]}
      />
      <div className="atlas-surface-body">
        <p>{t("四个得分各自在当天排名，再简单平均。权重不拟合，也不会因为哪一个表现差就去掉它。四个学同一个目标：之后 5、20、60 个交易日收益的名次，取平均。")}</p>
      </div>
    </section>
  );
}

function Detail({ item }: { item: InputItem }): JSX.Element | null {
  const english = item.verdict === "out" && !text(item) ? "" : item.reason;
  const links = LISTS[item.list].links;
  if (!item.formula && !item.change && !english && !item.factors.length) return null;
  return (
    <details>
      <summary>{item.factors.length ? t("逐个看这 {0} 个", item.factors.length) : item.formula ? t("公式和出处") : t("表里的原话")}</summary>
      {item.factors.length ? <p className="model-links">{item.factors.map((name) => <Link key={name} className="ops-link" to={`/factors?factor=${name}`}>{name}</Link>)}</p> : null}
      {item.factors.length ? <small>{t("链接里的说明和读数是另一份数据上的旧读数，和模型重算的数值不一定相同。")}</small> : null}
      {item.formula ? <small lang="en">{t("公式（定义表原文）")}{" "}<code>{item.formula}</code></small> : null}
      {item.change ? <small lang="en">{t("和原文的差别（定义表原文）")} {item.change}</small> : null}
      {english ? <small lang="en">{t("理由（定义表原文）")} {english}</small> : null}
      {links.length ? <small>{LISTS[item.list].source}{" "}{links.map(([label, href]) => <a key={href} className="ops-link" href={href} target="_blank" rel="noreferrer">{label}</a>)}</small> : null}
    </details>
  );
}

function Meaning({ item, taken }: { item: InputItem; taken: Map<string, InputItem> }): JSX.Element {
  const other = item.sameAs ? taken.get(item.sameAs) : undefined;
  const said = item.sameKind ? SAME[item.sameKind](other ? title(other) : item.sameAs ?? "") : text(item);
  return <>{said || (item.verdict === "out" ? <span lang="en">{item.reason}</span> : t("还没有说明。"))}<Detail item={item} /></>;
}

function Items({ items, group, onGroup }: { items: InputItem[]; group: Group | "all"; onGroup: (group: Group | "all") => void }): JSX.Element {
  const [needle, setNeedle] = useState("");
  const [verdict, setVerdict] = useState<"all" | "in" | "not">("all");
  const [list, setList] = useState<ListFilter | "all">("all");
  const taken = new Map(items.filter((item) => item.verdict === "in").flatMap((item) => item.columns.map((column) => [column, item] as const)));
  const sought = needle.trim().toLowerCase();
  const found = items.filter((item) => (!sought || haystack(item).includes(sought)) && (list === "all" || listOf(item) === list));
  const inGroup = (item: InputItem, of: Group | "all"): boolean => of === "all" || item.group === of;
  const stands = (item: InputItem, of: typeof verdict): boolean => of === "all" || (item.verdict === "in") === (of === "in");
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
          items={([["all", t("进和不进")], ["in", t("进模型")], ["not", t("不单独用")]] as const).map(([id, label]) => ({ id, label, count: found.filter((item) => inGroup(item, group) && stands(item, id)).length }))} />
        <SegmentedTabs label={t("按目录筛选")} active={list} onChange={setList}
          items={([["all", t("全部目录")], ["first", LISTS.HQZ.label], ["second", LISTS.LWZ.label], ["own", LISTS.own.label]] as const).map(([id, label]) => ({ id, label }))} />
        <p role="status" aria-label={t("筛选结果")}>{t("显示 {0} 项：进模型 {1} 项（{2} 列），并入另一项 {3} 项，不进模型 {4} 项。", shown.length, count((item) => item.verdict === "in"), columnsOf(shown), count((item) => item.verdict === "same"), count((item) => item.verdict === "out"))}</p>
      </div>
      {shown.length ? (
        <DataTable
          label={t("逐项清单")} rows={shown} rowKey={({ id }) => id} height="page"
          columns={[
            { header: t("指标"), cell: (item) => <>{title(item)}{item.columns.length && !item.factors.length ? <small><Path>{item.columns.join(" ")}</Path></small> : null}</> },
            { header: t("它量什么，或为什么不用"), cell: (item) => <Meaning item={item} taken={taken} /> },
            { header: t("出处"), cell: (item) => <>{LISTS[item.list].label}{item.number ? <small>{item.number}</small> : null}</> },
            { header: t("进不进"), short: true, cell: (item) => <><span className="atlas-chip" data-tone={VERDICTS[item.verdict].tone}>{VERDICTS[item.verdict].label}</span>{item.group ? <small>{t("{0} 组", item.group)}</small> : null}</> },
          ]}
        />
      ) : <div className="atlas-surface-body"><p className="atlas-note">{t("没有匹配的项。")}</p></div>}
    </section>
  );
}

/** What goes into the hybrid model: the groups, the four learners, and every item with its definition. */
export function ModelInputsView(): JSX.Element {
  const inputs = useApi<ModelInputs>(["model-inputs"], "/factors/model-inputs");
  const [group, setGroup] = useState<Group | "all">("all");
  const data = inputs.data?.data;
  return (
    <>
      <Head data={data} />
      {inputs.error ? <StateView state="error" title={t("读不到模型的输入")} detail={inputs.error.message} />
        : !data ? <StateView state="loading" detail={t("正在读取定义表和数据表的状态。")} />
          : (
            <>
              {inputs.data?.issues.length ? (
                <TruthNotice tone="warning">{t("有文件读不到，下面缺的部分写作未知，不是零：")}{inputs.data.issues.map(({ path }) => <span key={path}>{" "}<Path>{path ?? ""}</Path></span>)}</TruthNotice>
              ) : null}
              <Groups groups={data.groups} chosen={group === "all" ? undefined : group} onSelect={setGroup} />
              <Learners />
              {data.items.length ? <Items items={data.items} group={group} onGroup={setGroup} /> : <StateView state="empty" title={t("没有逐项清单")} detail={t("定义表读不到。它在 configs 里，读到以后这里自动列出。")} />}
              <p className="atlas-note">{tx("来源：{0}、{1} 和 {2}。", <Path>{data.sources.catalogue}</Path>, <Path>{data.sources.own}</Path>, <Path>{data.sources.library}</Path>)}</p>
            </>
          )}
    </>
  );
}
