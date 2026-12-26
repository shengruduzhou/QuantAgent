import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { apiPost } from "../../api/client";
import type { QuarantineFile } from "../../api/data";
import type { ConnectionStatus, JobSummary } from "../../api/types";
import { commandName, refreshJobs } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import { useJobs } from "../../hooks/useJobs";
import { chinaTime, formatBytes } from "../../utils/format";
import { JobChip, LastJob } from "../operations/JobReport";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, NumberField, SelectField, TextField, allRight } from "../workbench/fields";
import { DataTable } from "../workbench/DataTable";
import { Fact, Path } from "../workbench/parts";
import { OPERATIONS, dataRequest, defaultDraft, obstacle, operationOf, outputOf, readSymbols, resultPath, type Draft } from "./operations";
import { t, tx } from "../../i18n";

function DateField({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }): JSX.Element {
  return <Field label={label}>{(control) => <input {...control} type="date" value={value} onChange={(event) => onChange(event.target.value)} />}</Field>;
}

function Settings({ draft, change }: { draft: Draft; change: (next: Partial<Draft>) => void }): JSX.Element {
  const { operation } = draft;
  const quarantine = useApi<QuarantineFile[]>(["import-quarantine"], operation === "import" ? "/data/quarantine" : null);
  const files = quarantine.data?.data ?? [];
  const optional = operation === "export";
  return (
    <div className="atlas-form">
      <SelectField label={t("做什么")} value={operation} options={OPERATIONS.map(({ id, label }) => [id, label] as const)} onChange={(next) => change({ operation: next, source: "", network: false })} />
      {operation === "import" ? (
        <SelectField
          label={t("文件")} value={draft.source} onChange={(source) => change({ source })}
          hint={quarantine.error ? t("读不到：{0}", quarantine.error.message) : files.length ? t("CSV 或 Parquet") : t("没有文件。先把 CSV 或 Parquet 放进服务器的 runtime/import_quarantine。")}
          options={[["", t("选一个文件")], ...files.map(({ path, sizeBytes }) => [path, t("{0}（{1}）", path.replace("runtime/import_quarantine/", ""), formatBytes(sizeBytes))] as const)]}
        />
      ) : null}
      {optional ? <TextField label={t("文件")} hint={t("runtime 里的 CSV 或 Parquet，可以从“文件”页复制位置")} wide code value={draft.source} placeholder="runtime/data/v7/silver/market_panel/market_panel.parquet" onCommit={(source) => change({ source })} /> : null}
      {operation === "import" || optional ? (
        <>
          <TextField label={t("日期列")} code value={draft.dateColumn} parse={(text) => text || null} refusal={t("不能留空。现在用的仍是 {0}。", draft.dateColumn)} onCommit={(dateColumn) => change({ dateColumn })} />
          <TextField label={t("代码列")} code value={draft.symbolColumn} parse={(text) => text || null} refusal={t("不能留空。现在用的仍是 {0}。", draft.symbolColumn)} onCommit={(symbolColumn) => change({ symbolColumn })} />
        </>
      ) : null}
      {operation === "import" ? null : <Field label={optional ? t("股票（可不填）") : t("股票")} hint={optional ? t("不填就是全部") : t("已认出 {0} 只。用空格、逗号或换行隔开", readSymbols(draft.symbols).codes.length)} wide>{(control) => <textarea {...control} className="mono" rows={3} spellCheck={false} placeholder="600519.SH 000001.SZ" value={draft.symbols} onChange={(event) => change({ symbols: event.target.value })} />}</Field>}
      {operation === "record" ? (
        <>
          <NumberField label={t("间隔（秒）")} value={draft.seconds} whole min={10} max={3_600} onCommit={(seconds) => change({ seconds })} />
          <NumberField label={t("次数")} value={draft.snapshots} whole min={1} max={2_000} onCommit={(snapshots) => change({ snapshots })} />
        </>
      ) : operation === "import" ? null : (
        <>
          <DateField label={optional ? t("从（可不填）") : t("从")} value={draft.start} onChange={(start) => change({ start })} />
          <DateField label={optional ? t("到（可不填）") : t("到")} value={draft.end} onChange={(end) => change({ end })} />
        </>
      )}
      {optional ? <SelectField label={t("格式")} value={draft.format} options={[["parquet", "Parquet"], ["csv", "CSV"]] as const} onChange={(format) => change({ format })} /> : null}
    </div>
  );
}

function History({ jobs }: { jobs: JobSummary[] }): JSX.Element | null {
  if (!jobs.length) return null;
  return (
    <section className="atlas-surface" aria-label={t("取数记录")}>
      <header className="atlas-surface-header"><h2>{t("取数记录")}</h2></header>
      <DataTable
        label={t("取数记录")} rows={jobs} rowKey={({ id }) => id}
        columns={[
          { header: t("操作"), cell: ({ commandId }) => commandName(commandId) },
          { header: t("状态"), short: true, cell: (job) => <JobChip job={job} /> },
          { header: t("北京时间"), short: true, cell: ({ createdAt }) => chinaTime(createdAt) ?? t("未知") },
          { header: t("结果"), cell: (job) => { const path = resultPath(job); return path ? <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(path)}`}><Path>{path}</Path></Link> : t("没有"); } },
        ]}
      />
    </section>
  );
}

/** Bring data in, record quotes, or take a slice out. Everything runs as a job on the server. */
export function FetchView(): JSX.Element {
  const queryClient = useQueryClient();
  const jobs = useJobs();
  const connections = useApi<ConnectionStatus[]>(["connections"], "/connections");
  const [draft, setDraft] = useState(defaultDraft);
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/data", dataRequest(draft)),
    onSuccess: () => refreshJobs(queryClient),
  });
  const change = (next: Partial<Draft>): void => {
    launch.reset();
    setDraft((current) => ({ ...current, ...next }));
  };
  const operation = operationOf(draft.operation);
  const blocked = obstacle(draft, connections.data?.data.some(({ id, connected }) => id === "tickflow" && connected) ?? false);
  const mine = (jobs.data?.data ?? []).filter(({ type }) => type === "data");
  return (
    <>
      <LastJob key={mine[0]?.id} job={mine[0]} />
      <div className="atlas-split">
        <section className="atlas-surface" aria-label={t("设置")}>
          <header className="atlas-surface-header"><h2>{t("取数")}</h2></header>
          <div className="atlas-surface-body"><Settings draft={draft} change={change} /></div>
        </section>
        <aside className="atlas-surface" aria-label={t("启动")}>
          <header className="atlas-surface-header"><h2>{t("启动")}</h2></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              <Fact label={t("得到什么")}>{operation.about}</Fact>
              <Fact label={t("写到")}><Path>{outputOf(draft, t("<启动时间>"))}</Path></Fact>
            </dl>
            {operation.network ? <label className="atlas-check">{tx("{0}允许联网，向数据源发送上面的股票代码", <input type="checkbox" checked={draft.network} onChange={(event) => change({ network: event.target.checked })} />)}</label> : null}
            <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(blocked) || launch.isPending} onClick={(event) => { if (allRight(event.currentTarget)) launch.mutate(); }}>{launch.isPending ? t("正在启动") : operation.label.replace(/\s*[（(].*/, "")}</button></div>
            {blocked ? <p className="job-note">{blocked}</p> : null}
            {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
          </div>
        </aside>
      </div>
      <History jobs={mine} />
    </>
  );
}
