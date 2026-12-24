import { ArrowCounterClockwise, WarningOctagon } from "@phosphor-icons/react";
import { Component, type ErrorInfo, type ReactNode } from "react";
import { t } from "../i18n";

/**
 * React 19 unmounts the whole root on an uncaught render error, so one
 * malformed file could blank the workstation, safety states included.
 *
 *  - `scope="workspace"` wraps one pane's page: the bar, the module rail and the
 *    dock stay. It resets when the route changes.
 *  - `scope="root"` wraps the shell itself as the last line.
 *
 * The panel says what failed and what did not. It never claims the data is fine.
 */

interface ErrorBoundaryProps {
  scope: "workspace" | "root";
  /** Changing this value (e.g. the route path) clears a caught error. */
  resetKey?: string;
  /** The page that failed, e.g. "/models". */
  location?: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
  componentStack: string | null;
}

const THEME_KEY = "quantagent.workstation.vnext.v2";

function storedTheme(): string {
  try {
    const raw = window.localStorage.getItem(THEME_KEY);
    const theme = raw ? (JSON.parse(raw) as { theme?: unknown }).theme : null;
    return theme === "dawn" || theme === "day" ? theme : "night";
  } catch {
    return "night";
  }
}

function firstFrames(stack: string | null | undefined, count = 6): string {
  if (!stack) return t("没有记录组件位置。");
  return stack.split("\n").map((line) => line.trim()).filter(Boolean).slice(0, count).join("\n");
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null, componentStack: null };

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    this.setState({ componentStack: info.componentStack ?? null });
    // Keep the original error visible to developers; the panel is for operators.
    console.error(`[QuantAgent ${this.props.scope} boundary]`, error, info.componentStack);
  }

  componentDidUpdate(previous: ErrorBoundaryProps): void {
    if (this.state.error && previous.resetKey !== this.props.resetKey) {
      this.setState({ error: null, componentStack: null });
    }
  }

  private retry = (): void => {
    this.setState({ error: null, componentStack: null });
  };

  render(): ReactNode {
    const { error, componentStack } = this.state;
    if (!error) return this.props.children;
    const workspace = this.props.scope === "workspace";
    const title = workspace ? t("这个页面打不开") : t("工作站打不开");
    const panel = (
      <section className="atlas-surface error-boundary-panel" data-rail="danger" role="alert" aria-label={title}>
        <header>
          <WarningOctagon size={26} weight="duotone" aria-hidden="true" />
          <div>
            <h1>{title}</h1>
            <p>
              {t("{0}这是界面错误，不代表数据为空或正常。修好之前不要依据这一页做判断。", workspace
                ? t("只有这一页出错，其他页面、顶部状态和任务仍然可用。")
                : t("出错的是浏览器里的界面。纸面账户、风控和任务在服务端运行，不受影响。"))}</p>
          </div>
        </header>
        <dl className="atlas-facts">
          <div><dt>{t("错误")}</dt><dd><code>{error.name}: {error.message || t("没有说明")}</code></dd></div>
          {this.props.location ? <div><dt>{t("页面")}</dt><dd><code>{this.props.location}</code></dd></div> : null}
          <div><dt>{t("先查什么")}</dt><dd>{t("这一页调用的 /api 接口，返回的字段是不是缺失或换了类型。")}</dd></div>
        </dl>
        <details className="atlas-disclosure"><summary>{t("出错的组件")}</summary><pre className="log-view">{firstFrames(componentStack)}</pre></details>
        <div className="atlas-row">
          <button type="button" className="atlas-action" data-variant="primary" onClick={workspace ? this.retry : () => window.location.reload()}>
            <ArrowCounterClockwise size={13} aria-hidden="true" />{workspace ? t("重试") : t("重新加载")}
          </button>
          {workspace ? <span className="atlas-note">{t("也可以从左侧打开别的页面。")}</span> : null}
        </div>
      </section>
    );
    if (workspace) return <div className="error-boundary-workspace">{panel}</div>;
    const theme = storedTheme();
    return <div className={`vnext-shell theme-${theme} error-boundary-root`} data-theme={theme}>{panel}</div>;
  }
}
