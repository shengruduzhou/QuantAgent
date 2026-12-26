import { useDeferredValue, useState } from "react";
import { Link } from "react-router-dom";
import type { FileIndex, FilePreview, RuntimeFile } from "../../api/data";
import { StateView } from "../../components/StateView";
import { untilNewest, useApi } from "../../hooks/useApi";
import { beijingTime, chinaTime, formatBytes, formatNumber } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, SelectField } from "../workbench/fields";
import { Fact, Path } from "../workbench/parts";
import { Coverage, keyColumns } from "./Coverage";
import { t, tx } from "../../i18n";

const PAGE_SIZE = 100;

const KIND: Record<string, string> = {
  dataset: t("数据"), backtest: t("回测"), model: t("模型"), factor: t("因子"), prediction: t("预测"), target_weights: t("目标权重"),
  report: t("报告"), risk: t("风险"), do_t: t("做 T"), manifest: t("清单"), log: t("日志"), unknown: t("其他"),
};
const kindLabel = (kind: string): string => KIND[kind] ?? kind;
const folder = (path: string): string => path.slice(0, path.lastIndexOf("/"));

function FileTable({ files, selected, onSelect }: { files: RuntimeFile[]; selected: string; onSelect: (id: string) => void }): JSX.Element {
  return (
    <DataTable
      label={t("文件")} rows={files} rowKey={({ id }) => id} note={({ path }) => <Path>{folder(path)}</Path>} selected={selected} onSelect={onSelect} opens="file" height="page"
      columns={[
        { header: t("文件"), cell: ({ name }) => name },
        { header: t("类型"), minor: true, cell: ({ kind }) => kindLabel(kind) },
        { header: t("大小"), numeric: true, cell: ({ sizeBytes }) => formatBytes(sizeBytes) },
        { header: t("修改（北京时间）"), short: true, cell: ({ modifiedAt }) => chinaTime(modifiedAt) ?? t("未知") },
      ]}
    />
  );
}

function FileDetail({ file, preview }: { file: RuntimeFile; preview: FilePreview | null | undefined }): JSX.Element {
  const keys = preview && "rows" in preview ? keyColumns(preview.columns.map(({ name }) => name)) : null;
  return (
    <aside id="file" className="atlas-surface" aria-label={t("选中的文件")}>
      <header className="atlas-surface-header"><h2>{file.name}</h2><small>{kindLabel(file.kind)}</small></header>
      <div className="atlas-surface-body">
        {file.issues.map(({ code, message }) => <TruthNotice key={code} tone="warning">{message}</TruthNotice>)}
        <dl className="atlas-facts">
          <Fact label={t("位置")}><Path>{file.path}</Path></Fact>
          <Fact label={t("大小")}>{formatBytes(file.sizeBytes)}{file.fileCount > 1 ? <small>{t("{0} 个分片文件", formatNumber(file.fileCount, 0))}</small> : null}</Fact>
          <Fact label={t("修改于")}>{beijingTime(file.modifiedAt) ?? t("未知")}</Fact>
          {file.rows === null ? null : <Fact label={t("行数")}>{formatNumber(file.rows, 0)}<small>{t("清单里的数字")}</small></Fact>}
          {file.dateStart || file.dateEnd ? <Fact label={t("日期")}>{tx("{0} 至 {1}{2}", file.dateStart ?? t("未知"), file.dateEnd ?? t("未知"), <small>{t("清单里的数字")}</small>)}</Fact> : null}
          <Fact label={t("来源")}>{file.producer ?? (file.manifestPath ? t("清单没有写由哪个程序生成") : t("没有清单，不知道由哪个程序生成"))}{file.manifestPath ? <small><Path>{file.manifestPath}</Path></small> : null}</Fact>
          {file.upstreamPaths.length ? <Fact label={t("用到")}>{file.upstreamPaths.map((path) => <Link key={path} className="ops-link" to={`/runtime?query=${encodeURIComponent(path)}`}><Path>{path}</Path></Link>)}</Fact> : null}
          {file.validationStatus === "verified" ? <Fact label={t("核对")}>{t("内容和清单里的校验码一致")}</Fact> : null}
        </dl>
        {keys ? <Coverage key={file.id} path={file.path} {...keys} /> : null}
      </div>
    </aside>
  );
}

const cell = (value: unknown): string =>
  value === null || value === undefined ? t("空")
    : typeof value === "object" ? JSON.stringify(value)
      : String(value).replace(/T00:00:00$/, "");

function Content({ preview }: { preview: FilePreview }): JSX.Element {
  if ("text" in preview) return <div className="atlas-surface-body"><pre className="log-view file-text" tabIndex={0} aria-label={t("文件内容")}>{preview.text || t("文件是空的。")}</pre></div>;
  const shown = Object.keys(preview.rows[0] ?? {});
  if (!shown.length) return <div className="atlas-surface-body"><p className="atlas-note">{t("表里没有数据。列：{0}", preview.columns.map(({ name }) => name).join(t("、")) || t("没有"))}</p></div>;
  return (
    <DataTable
      label={t("文件内容")} rows={preview.rows} rowKey={(_, index) => String(index)} height="list" cards={false}
      columns={preview.columns.slice(0, shown.length).map(({ name, dtype }) => ({ header: <span title={dtype ?? undefined}>{name}</span>, cell: (row: Record<string, unknown>) => <span className="file-cell">{cell(row[name])}</span> }))}
    />
  );
}

function extent(preview: FilePreview | null | undefined): string {
  if (!preview) return "";
  if ("text" in preview) return preview.truncated ? t("只显示一部分") : "";
  const shown = Object.keys(preview.rows[0] ?? {}).length;
  return t("前 {0} 行，{1}", preview.rows.length, shown < preview.columns.length ? t("{0} 列中的前 {1} 列", preview.columns.length, shown) : t("{0} 列", shown));
}

function Subject({ file, list }: { file: RuntimeFile; list: JSX.Element }): JSX.Element {
  const preview = useApi<FilePreview | null>(["runtime-preview", file.id, file.modifiedAt], `/system/runtime-index/${file.id}/preview`);
  const content = preview.data?.data;
  const refusal = preview.error?.message ?? preview.data?.issues[0]?.message;
  return (
    <>
      <div className="atlas-split">{list}<FileDetail file={file} preview={content} /></div>
      <section className="atlas-surface" aria-label={t("内容")}>
        <header className="atlas-surface-header"><h2>{t("内容")}</h2><small>{extent(content)}</small></header>
        {content ? <Content preview={content} /> : <div className="atlas-surface-body"><p className="atlas-note">{refusal ?? t("正在读取内容。")}</p></div>}
      </section>
    </>
  );
}

/** Find a file the runtime holds, see where it came from and what is in it. */
export function FilesView({ query }: { query: string }): JSX.Element {
  const [text, setText] = useState(query);
  const [kind, setKind] = useState("");
  const [page, setPage] = useState(1);
  const [picked, setPicked] = useState("");
  const needle = useDeferredValue(text.trim());
  const index = useApi<FileIndex>(["runtime-files"], "/system/runtime-index", { query: needle, kind, page, pageSize: PAGE_SIZE }, {
    keepPrevious: true, refetchInterval: (last) => untilNewest(last?.data),
  });
  if (index.error) return <StateView state="error" title={t("读不到文件列表")} detail={index.error.message} />;
  if (!index.data) return <StateView state="loading" detail={t("正在读取文件列表。服务刚启动时要扫描一遍，约几秒。")} />;
  const { items, total, kinds, indexedAt, refreshing, refreshFailed, hasNext } = index.data.data;
  const read = beijingTime(indexedAt) ?? t("时间未知");
  const subject = items.find(({ id }) => id === picked) ?? items.find(({ path }) => path === needle) ?? items[0];
  const everything = Object.values(kinds).reduce((sum, value) => sum + value, 0);
  const search = (change: () => void): void => {
    change();
    setPage(1);
  };
  const list = (
    <section className="atlas-surface" aria-label={t("文件列表")}>
      <header className="atlas-surface-header"><h2>{t("{0} {1} 个", needle ? t("找到") : t("共"), formatNumber(total, 0))}</h2><small>{refreshing ? t("正在更新列表") : refreshFailed ? t("上一次更新失败，列表停在 {0}，可能缺最新的文件", read) : t("列表更新于 {0}", read)}</small></header>
      <div className="atlas-surface-body">
        <div className="atlas-form">
          <Field label={t("查找")}>{(control) => <input {...control} type="search" value={text} placeholder={t("文件名或目录")} onChange={(event) => search(() => setText(event.target.value))} />}</Field>
          <SelectField label={t("类型")} value={kind} options={[["", t("全部 {0}", formatNumber(everything, 0))], ...Object.entries(kinds).map(([id, count]) => [id, `${kindLabel(id)} ${formatNumber(count, 0)}`] as const)]} onChange={(next) => search(() => setKind(next))} />
        </div>
      </div>
      {items.length ? <FileTable files={items} selected={subject.id} onSelect={setPicked} /> : <div className="atlas-surface-body"><p className="atlas-note">{refreshing ? t("还没有匹配的文件，列表正在更新，约几秒。") : t("没有匹配的文件。归档、缓存、锁文件和盲测结果不在列表里。")}</p></div>}
      {total > PAGE_SIZE ? (
        <div className="atlas-surface-body">
          <div className="atlas-row">
            <button type="button" className="atlas-action" disabled={page === 1} onClick={() => setPage(page - 1)}>{t("上一页")}</button>
            <span className="atlas-note">{t("第 {0} 页，共 {1} 页", page, Math.ceil(total / PAGE_SIZE))}</span>
            <button type="button" className="atlas-action" disabled={!hasNext} onClick={() => setPage(page + 1)}>{t("下一页")}</button>
          </div>
        </div>
      ) : null}
    </section>
  );
  return subject ? <Subject file={subject} list={list} /> : list;
}
