import { useState, type FormEvent } from "react";
import { apiDelete, apiPost } from "../api/client";
import type { ConnectionStatus } from "../api/types";
import { StateView } from "../components/StateView";
import { useApi } from "../hooks/useApi";
import { useOperationsHealth } from "../hooks/useOperationsHealth";
import { DatasetFreshness } from "../vnext/dashboard/DataTimeliness";
import { WorkbenchHeader } from "../vnext/workbench/InstitutionalWorkbench";
import { t } from "../i18n";

const SOURCE = { environment: t("已连接，来自服务器环境变量"), session: t("已连接，来自本次会话"), none: t("未连接") } as const;

function Connection({ item, onChanged }: { item: ConnectionStatus; onChanged: () => Promise<unknown> }): JSX.Element {
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const change = async (request: Promise<unknown>): Promise<void> => {
    setBusy(true);
    setError("");
    try {
      await request;
      setValues({});
      await onChanged();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("请求失败"));
    } finally {
      setBusy(false);
    }
  };
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    void change(apiPost(`/connections/${item.id}`, { credentials: values }));
  };
  return (
    <section className="atlas-surface" aria-labelledby={`connection-${item.id}`}>
      <header className="atlas-surface-header">
        <h2 id={`connection-${item.id}`}>{item.label}</h2>
        <span className="atlas-chip" data-tone={item.connected ? "success" : undefined}>{SOURCE[item.source]}</span>
      </header>
      <form className="atlas-surface-body atlas-stack" onSubmit={submit}>
        <p>{item.note}</p>
        {item.variables.map((name) => (
          <label className="atlas-field" key={name}>
            <span>{name}</span>
            <input type="password" autoComplete="off" required minLength={8} value={values[name] ?? ""} placeholder={item.fingerprints[name] ? t("当前密钥指纹 {0}", item.fingerprints[name]) : t("粘贴密钥")} onChange={(event) => setValues((current) => ({ ...current, [name]: event.target.value }))} />
          </label>
        ))}
        <div className="atlas-row">
          <button type="submit" className="atlas-action" data-variant="primary" disabled={busy}>{item.connected ? t("替换密钥") : t("连接")}</button>
          {item.source === "session" ? <button type="button" className="atlas-action" disabled={busy} onClick={() => void change(apiDelete(`/connections/${item.id}`))}>{t("移除密钥")}</button> : null}
        </div>
        {error ? <p role="alert">{error}</p> : null}
      </form>
    </section>
  );
}

/** Provider keys for this API process; they never reach a URL, a log or a file. */
export function SettingsPage(): JSX.Element {
  const connections = useApi<ConnectionStatus[]>(["connections"], "/connections");
  const items = connections.data?.data;
  const { health, error } = useOperationsHealth();
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader title={t("数据源密钥")} description={t("只影响网页上的行情页和从网页提交的任务。密钥留在 API 进程的内存里，重启后需要重填。定时流水线用自己的环境变量，不看这里。")} />
      {connections.isPending ? <StateView state="loading" detail={t("正在读取连接状态。")} />
        : connections.isError || !items ? <StateView state="unavailable" title={t("连接状态未知")} detail={t("{0}。恢复 Quant API 后重新打开这一页。", connections.error?.message ?? t("接口没有返回内容"))} />
          : <div className="connection-grid">{items.map((item) => <Connection key={item.id} item={item} onChanged={connections.refetch} />)}</div>}
      {health ? <DatasetFreshness datasets={health.datasets} findings={health.pipeline.healthcheck.findings} title={t("本机已有的数据")} note={t("不用在这里填密钥")} /> : error ? <StateView state="error" title={t("读不到数据集状态")} detail={error} /> : null}
    </div>
  );
}
