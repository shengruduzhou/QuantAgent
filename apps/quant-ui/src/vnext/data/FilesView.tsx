import { useDeferredValue, useState } from "react";
import { Link } from "react-router-dom";
import type { FileIndex, FilePreview, RuntimeFile } from "../../api/data";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatBytes, formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { Coverage, keyColumns } from "./Coverage";

const PAGE_SIZE = 100;

const KIND: Record<string, string> = {
  dataset: "数据", backtest: "回测", model: "模型", factor: "因子", prediction: "预测", target_weights: "目标权重",
  report: "报告", risk: "风险", do_t: "做 T", manifest: "清单", log: "日志", unknown: "其他",
};
const kindLabel = (kind: string): string => KIND[kind] ?? kind;
const folder = (path: string): string => path.slice(0, path.lastIndexOf("/"));

function FileTable({ files, selected, onSelect }: { files: RuntimeFile[]; selected: string; onSelect: (id: string) => void }): JSX.Element {
  return (
    <div className="atlas-scroll-x factor-table">
      <table className="atlas-grid" aria-label="文件">
        <thead><tr><th scope="col">文件</th><th scope="col">类型</th><th scope="col" className="num">大小</th><th scope="col">修改于</th></tr></thead>
        <tbody>{files.map((file) => (
          <tr key={file.id} aria-selected={file.id === selected} onClick={() => onSelect(file.id)}>
            <th scope="row"><button type="button" aria-pressed={file.id === selected} onClick={() => onSelect(file.id)}>{file.name}</button><code>{folder(file.path)}</code></th>
            <td>{kindLabel(file.kind)}</td>
            <td className="num">{formatBytes(file.sizeBytes)}</td>
            <td className="when">{chinaTime(file.modifiedAt) ?? "未知"}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function FileDetail({ file, preview }: { file: RuntimeFile; preview: FilePreview | null | undefined }): JSX.Element {
  const keys = preview && "rows" in preview ? keyColumns(preview.columns.map(({ name }) => name)) : null;
  return (
    <aside className="atlas-surface" aria-label="选中的文件">
      <header className="atlas-surface-header"><h2>{file.name}</h2><small>{kindLabel(file.kind)}</small></header>
      <div className="atlas-surface-body">
        {file.issues.map(({ code, message }) => <TruthNotice key={code} tone="warning">{message}</TruthNotice>)}
        <dl className="atlas-facts">
          <Fact label="位置"><code>{file.path}</code></Fact>
          <Fact label="大小">{formatBytes(file.sizeBytes)}{file.fileCount > 1 ? <small>{formatNumber(file.fileCount, 0)} 个分片文件</small> : null}</Fact>
          <Fact label="修改于">{chinaTime(file.modifiedAt) ?? "未知"}</Fact>
          {file.rows === null ? null : <Fact label="行数">{formatNumber(file.rows, 0)}<small>清单里的数字</small></Fact>}
          {file.dateStart || file.dateEnd ? <Fact label="日期">{file.dateStart ?? "未知"} 至 {file.dateEnd ?? "未知"}<small>清单里的数字</small></Fact> : null}
          <Fact label="来源">{file.producer ?? (file.manifestPath ? "清单没有写由哪个程序生成" : "没有清单，不知道由哪个程序生成")}{file.manifestPath ? <small><code>{file.manifestPath}</code></small> : null}</Fact>
          {file.upstreamPaths.length ? <Fact label="用到">{file.upstreamPaths.map((path) => <Link key={path} className="ops-link" to={`/runtime?query=${encodeURIComponent(path)}`}><code>{path}</code></Link>)}</Fact> : null}
          {file.validationStatus === "verified" ? <Fact label="核对">内容和清单里的校验码一致</Fact> : null}
        </dl>
        {keys ? <Coverage key={file.id} path={file.path} {...keys} /> : null}
      </div>
    </aside>
  );
}

const cell = (value: unknown): string =>
  value === null || value === undefined ? "空"
    : typeof value === "object" ? JSON.stringify(value)
      : String(value).replace(/T00:00:00$/, "");

function Content({ preview }: { preview: FilePreview }): JSX.Element {
  if ("text" in preview) return <div className="atlas-surface-body"><pre className="log-view file-text" tabIndex={0} aria-label="文件内容">{preview.text || "文件是空的。"}</pre></div>;
  const shown = Object.keys(preview.rows[0] ?? {});
  if (!shown.length) return <div className="atlas-surface-body"><p className="atlas-note">表里没有数据。列：{preview.columns.map(({ name }) => name).join("、") || "没有"}</p></div>;
  return (
    <div className="atlas-scroll-x orders-table" tabIndex={0} role="group" aria-label="文件内容">
      <table className="atlas-grid file-rows">
        <thead><tr>{preview.columns.slice(0, shown.length).map(({ name, dtype }) => <th scope="col" key={name} title={dtype ?? undefined}>{name}</th>)}</tr></thead>
        <tbody>{preview.rows.map((row, index) => <tr key={index}>{shown.map((name) => <td key={name}>{cell(row[name])}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

function extent(preview: FilePreview | null | undefined): string {
  if (!preview) return "";
  if ("text" in preview) return preview.truncated ? "只显示一部分" : "";
  const shown = Object.keys(preview.rows[0] ?? {}).length;
  return `前 ${preview.rows.length} 行，${shown < preview.columns.length ? `${preview.columns.length} 列中的前 ${shown} 列` : `${shown} 列`}`;
}

function Subject({ file, list }: { file: RuntimeFile; list: JSX.Element }): JSX.Element {
  const preview = useApi<FilePreview | null>(["runtime-preview", file.id, file.modifiedAt], `/system/runtime-index/${file.id}/preview`);
  const content = preview.data?.data;
  const refusal = preview.error?.message ?? preview.data?.issues[0]?.message;
  return (
    <>
      <div className="atlas-split">{list}<FileDetail file={file} preview={content} /></div>
      <section className="atlas-surface" aria-label="内容">
        <header className="atlas-surface-header"><h2>内容</h2><small>{extent(content)}</small></header>
        {content ? <Content preview={content} /> : <div className="atlas-surface-body"><p className="atlas-note">{refusal ?? "正在读取内容。"}</p></div>}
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
    keepPrevious: true, refetchInterval: (last) => (last?.data.refreshing ? 1_000 : false),
  });
  if (index.error) return <StateView state="error" title="读不到文件列表" detail={index.error.message} />;
  if (!index.data) return <StateView state="loading" detail="正在读取文件列表。服务刚启动时要扫描一遍，约几秒。" />;
  const { items, total, kinds, indexedAt, refreshing, hasNext } = index.data.data;
  const subject = items.find(({ id }) => id === picked) ?? items.find(({ path }) => path === needle) ?? items[0];
  const everything = Object.values(kinds).reduce((sum, value) => sum + value, 0);
  const search = (change: () => void): void => {
    change();
    setPage(1);
  };
  const list = (
    <section className="atlas-surface" aria-label="文件列表">
      <header className="atlas-surface-header"><h2>{needle ? "找到" : "共"} {formatNumber(total, 0)} 个</h2><small>{refreshing ? "正在更新列表" : `列表更新于 ${chinaTime(indexedAt) ?? "未知"}`}</small></header>
      <div className="atlas-surface-body">
        <div className="atlas-form">
          <Field label="查找">{(control) => <input {...control} type="search" value={text} placeholder="文件名或目录" onChange={(event) => search(() => setText(event.target.value))} />}</Field>
          <SelectField label="类型" value={kind} options={[["", `全部 ${formatNumber(everything, 0)}`], ...Object.entries(kinds).map(([id, count]) => [id, `${kindLabel(id)} ${formatNumber(count, 0)}`] as const)]} onChange={(next) => search(() => setKind(next))} />
        </div>
      </div>
      {items.length ? <FileTable files={items} selected={subject.id} onSelect={setPicked} /> : <div className="atlas-surface-body"><p className="atlas-note">{refreshing ? "还没有匹配的文件，列表正在更新，约几秒。" : "没有匹配的文件。归档、缓存、锁文件和盲测结果不在列表里。"}</p></div>}
      {total > PAGE_SIZE ? (
        <div className="atlas-surface-body">
          <div className="atlas-row">
            <button type="button" className="atlas-action" disabled={page === 1} onClick={() => setPage(page - 1)}>上一页</button>
            <span className="atlas-note">第 {page} 页，共 {Math.ceil(total / PAGE_SIZE)} 页</span>
            <button type="button" className="atlas-action" disabled={!hasNext} onClick={() => setPage(page + 1)}>下一页</button>
          </div>
        </div>
      ) : null}
    </section>
  );
  return subject ? <Subject file={subject} list={list} /> : list;
}
