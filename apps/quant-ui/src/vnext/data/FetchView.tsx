import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { apiPost } from "../../api/client";
import type { QuarantineFile } from "../../api/data";
import type { ConnectionStatus, JobSummary } from "../../api/types";
import { commandName } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatBytes } from "../../utils/format";
import { JobChip, LastJob } from "../operations/JobReport";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, NumberField, SelectField, TextField } from "../workbench/fields";
import { Fact, ScrollTable } from "../workbench/parts";
import { OPERATIONS, dataRequest, defaultDraft, obstacle, operationOf, outputOf, readSymbols, resultPath, type Draft } from "./operations";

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
      <SelectField label="做什么" value={operation} options={OPERATIONS.map(({ id, label }) => [id, label] as const)} onChange={(next) => change({ operation: next, source: "", network: false })} />
      {operation === "import" ? (
        <SelectField
          label="文件" value={draft.source} onChange={(source) => change({ source })}
          hint={quarantine.error ? `读不到：${quarantine.error.message}` : files.length ? "CSV 或 Parquet" : "没有文件。先把 CSV 或 Parquet 放进服务器的 runtime/import_quarantine。"}
          options={[["", "选一个文件"], ...files.map(({ path, sizeBytes }) => [path, `${path.replace("runtime/import_quarantine/", "")}（${formatBytes(sizeBytes)}）`] as const)]}
        />
      ) : null}
      {optional ? <TextField label="文件" hint="runtime 里的 CSV 或 Parquet，可以从“文件”页复制位置" wide code value={draft.source} placeholder="runtime/data/v7/silver/market_panel/market_panel.parquet" onCommit={(source) => change({ source })} /> : null}
      {operation === "import" || optional ? (
        <>
          <TextField label="日期列" code value={draft.dateColumn} parse={(text) => text || null} onCommit={(dateColumn) => change({ dateColumn })} />
          <TextField label="代码列" code value={draft.symbolColumn} parse={(text) => text || null} onCommit={(symbolColumn) => change({ symbolColumn })} />
        </>
      ) : null}
      {operation === "import" ? null : <Field label={optional ? "股票（可不填）" : "股票"} hint={optional ? "不填就是全部" : `已认出 ${readSymbols(draft.symbols).codes.length} 只。用空格、逗号或换行隔开`} wide>{(control) => <textarea {...control} className="mono" rows={3} spellCheck={false} placeholder="600519.SH 000001.SZ" value={draft.symbols} onChange={(event) => change({ symbols: event.target.value })} />}</Field>}
      {operation === "record" ? (
        <>
          <NumberField label="间隔（秒）" value={draft.seconds} min={10} max={3_600} onCommit={(seconds) => change({ seconds })} />
          <NumberField label="次数" value={draft.snapshots} min={1} max={2_000} onCommit={(snapshots) => change({ snapshots })} />
        </>
      ) : operation === "import" ? null : (
        <>
          <DateField label={optional ? "从（可不填）" : "从"} value={draft.start} onChange={(start) => change({ start })} />
          <DateField label={optional ? "到（可不填）" : "到"} value={draft.end} onChange={(end) => change({ end })} />
        </>
      )}
      {optional ? <SelectField label="格式" value={draft.format} options={[["parquet", "Parquet"], ["csv", "CSV"]] as const} onChange={(format) => change({ format })} /> : null}
    </div>
  );
}

function History({ jobs }: { jobs: JobSummary[] }): JSX.Element | null {
  if (!jobs.length) return null;
  return (
    <section className="atlas-surface" aria-label="取数记录">
      <header className="atlas-surface-header"><h3>取数记录</h3></header>
      <ScrollTable label="取数记录">
        <thead><tr><th scope="col">操作</th><th scope="col">状态</th><th scope="col">时间</th><th scope="col">结果</th></tr></thead>
        <tbody>{jobs.map((job) => {
          const path = resultPath(job);
          return (
            <tr key={job.id}>
              <th scope="row">{commandName(job.commandId)}</th>
              <td><JobChip job={job} /></td>
              <td className="when">{chinaTime(job.createdAt) ?? "未知"}</td>
              <td>{path ? <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(path)}`}><code>{path}</code></Link> : "没有"}</td>
            </tr>
          );
        })}</tbody>
      </ScrollTable>
    </section>
  );
}

/** Bring data in, record quotes, or take a slice out. Everything runs as a job on the server. */
export function FetchView(): JSX.Element {
  const queryClient = useQueryClient();
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const connections = useApi<ConnectionStatus[]>(["connections"], "/connections");
  const [draft, setDraft] = useState(defaultDraft);
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/data", dataRequest(draft)),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] }),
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
        <section className="atlas-surface" aria-label="设置">
          <header className="atlas-surface-header"><h3>取数</h3></header>
          <div className="atlas-surface-body"><Settings draft={draft} change={change} /></div>
        </section>
        <aside className="atlas-surface" aria-label="启动">
          <header className="atlas-surface-header"><h3>启动</h3></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              <Fact label="得到什么">{operation.about}</Fact>
              <Fact label="写到"><code>{outputOf(draft, "<启动时间>")}</code></Fact>
            </dl>
            {operation.network ? <label className="atlas-check"><input type="checkbox" checked={draft.network} onChange={(event) => change({ network: event.target.checked })} />允许联网，向数据源发送上面的股票代码</label> : null}
            <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(blocked) || launch.isPending} onClick={() => launch.mutate()}>{launch.isPending ? "正在启动" : operation.label.replace(/（.*/, "")}</button></div>
            {blocked ? <p className="job-note">{blocked}</p> : null}
            {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
          </div>
        </aside>
      </div>
      <History jobs={mine} />
    </>
  );
}
