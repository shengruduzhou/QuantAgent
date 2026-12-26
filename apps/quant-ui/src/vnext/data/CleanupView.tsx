import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { CleanupAnalysis, CleanupResult } from "../../api/data";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatBytes, formatNumber, formatPercent } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field } from "../workbench/fields";
import { Fact, Path } from "../workbench/parts";
import { t } from "../../i18n";

const CONFIRMATION = "DELETE";

function Usage({ analysis }: { analysis: CleanupAnalysis }): JSX.Element {
  const { diskFreeBytes: free, diskTotalBytes: total, runtimeSizeBytes: runtime, usage } = analysis;
  const used = 1 - free / total;
  return (
    <aside className="atlas-surface" aria-label={t("磁盘")}>
      <header className="atlas-surface-header"><h2>{t("磁盘")}</h2><small>{t("已用 {0}", formatPercent(used, 0))}</small></header>
      <div className="atlas-surface-body">
        <span className="atlas-meter" aria-hidden="true"><i style={{ width: formatPercent(used) }} /></span>
        <dl className="atlas-facts">
          <Fact label={t("剩余")}>{formatBytes(free)}<small>{t("共 {0}", formatBytes(total))}</small></Fact>
          <Fact label="runtime">{formatBytes(runtime)}</Fact>
        </dl>
      </div>
      <DataTable
        label={t("最大的目录")} rows={usage} rowKey={({ path }) => path} cards={false}
        columns={[{ header: t("最大的目录"), cell: ({ path }) => <Path>{path}</Path> }, { header: t("大小"), numeric: true, cell: ({ sizeBytes }) => formatBytes(sizeBytes) }]}
      />
    </aside>
  );
}

/** What fills the disk, and the few files the server knows are safe to delete. */
export function CleanupView(): JSX.Element {
  const queryClient = useQueryClient();
  const analysis = useApi<CleanupAnalysis>(["runtime-cleanup"], "/system/runtime-cleanup", undefined, { staleTime: 0 });
  const [chosen, setChosen] = useState<string[]>([]);
  const [typed, setTyped] = useState("");
  const remove = useMutation({
    mutationFn: () => apiPost<CleanupResult>("/system/runtime-cleanup", { candidateIds: chosen, confirmation: typed }),
    onSettled: () => {
      setChosen([]);
      setTyped("");
      return Promise.all(["runtime-cleanup", "runtime-files"].map((key) => queryClient.invalidateQueries({ queryKey: [key] })));
    },
  });
  if (analysis.error) return <StateView state="error" title={t("读不到磁盘占用")} detail={analysis.error.message} />;
  if (!analysis.data) return <StateView state="loading" detail={t("正在统计每个目录的大小。")} />;
  const { candidates } = analysis.data.data;
  const selected = candidates.filter(({ id }) => chosen.includes(id));
  const files = selected.reduce((sum, { fileCount }) => sum + fileCount, 0);
  const result = remove.data?.data;
  return (
    <div className="atlas-split">
      <Usage analysis={analysis.data.data} />
      <section className="atlas-surface" aria-label={t("可以删除的文件")}>
        <header className="atlas-surface-header"><h2>{t("可以删除的文件")}</h2><small>{t("只列程序点名确认没用的，不按新旧猜")}</small></header>
        <div className="atlas-surface-body">
          {result ? <TruthNotice tone={result.errors.length ? "warning" : "success"}>{t("已删除 {0} 个文件，腾出 {1}。{2}记录在 {3}", formatNumber(result.deletedFiles, 0), formatBytes(result.freedBytes), result.errors.length ? t("{0} 个没有删掉：{1}，{2}。", result.errors.length, result.errors[0].path, result.errors[0].message) : "", result.auditPath)}</TruthNotice> : null}
          {remove.error ? <TruthNotice tone="warning">{remove.error.message}</TruthNotice> : null}
          {candidates.length ? (
            <>
              <ul className="issue-list">{candidates.map((item) => (
                <li key={item.id}>
                  <label className="atlas-check">
                    <input type="checkbox" checked={chosen.includes(item.id)} onChange={(event) => setChosen(event.target.checked ? [...chosen, item.id] : chosen.filter((id) => id !== item.id))} />
                    <span><strong>{item.label}</strong> {t("{0} 个文件，{1}", formatNumber(item.fileCount, 0), formatBytes(item.sizeBytes))}</span>
                  </label>
                  <p>{item.reason}</p>
                  <p><Path>{item.directory}</Path></p>
                </li>
              ))}</ul>
              {selected.length ? (
                <>
                  <Field label={t("输入 {0} 确认", CONFIRMATION)} hint={t("删除后不能恢复。")}>{(control) => <input {...control} className="mono" autoComplete="off" value={typed} onChange={(event) => setTyped(event.target.value)} />}</Field>
                  <div className="atlas-row"><button type="button" className="atlas-action" data-variant="danger" disabled={typed !== CONFIRMATION || remove.isPending} onClick={() => remove.mutate()}>{remove.isPending ? t("正在删除") : t("删除 {0} 个文件", formatNumber(files, 0))}</button></div>
                </>
              ) : null}
            </>
          ) : <p className="atlas-note">{t("现在没有。其他文件要由负责的人判断。")}</p>}
        </div>
      </section>
    </div>
  );
}
