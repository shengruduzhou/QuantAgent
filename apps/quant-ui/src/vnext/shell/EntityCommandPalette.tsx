import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, MagnifyingGlass, X } from "@phosphor-icons/react";
import type { GlobalSearchResult, ResultStanding } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { StandingChip } from "../research/standing";
import { vnextModules } from "../workspace/modules";

interface CommandResult {
  id: string;
  label: string;
  detail: string;
  path: string;
  standing?: ResultStanding;
}

interface EntityCommandPaletteProps {
  open: boolean;
  onClose: () => void;
  openPath: (path: string, newInstance?: boolean) => void;
}

/** Exchange by code range; a code outside these is looked up, not guessed. */
const EXCHANGE: Array<[RegExp, string]> = [[/^6/, "SH"], [/^[03]/, "SZ"], [/^(92|8|4)/, "BJ"]];

function directStockPath(value: string): string | null {
  const [, code, stated] = value.trim().toUpperCase().match(/^(\d{6})(?:\.(SZ|SH|BJ))?$/) ?? [];
  const exchange = stated ?? (code && EXCHANGE.find(([range]) => range.test(code))?.[1]);
  return exchange ? `/stock-replay?symbol=${code}.${exchange}` : null;
}

export function EntityCommandPalette({ open, onClose, openPath }: EntityCommandPaletteProps): JSX.Element | null {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const deferredQuery = useDeferredValue(query.trim());
  const inputRef = useRef<HTMLInputElement>(null);
  const remote = useApi<GlobalSearchResult>(
    ["vnext-global-search", deferredQuery],
    open && deferredQuery.length >= 2 ? "/search" : null,
    { q: deferredQuery, limit: 8 },
    { staleTime: 10_000 },
  );

  useEffect(() => {
    if (!open) return undefined;
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    const close = (event: KeyboardEvent): void => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", close);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", close);
    };
  }, [onClose, open]);

  const groups = useMemo(() => {
    const needle = deferredQuery.toLowerCase();
    const stockPath = directStockPath(deferredQuery);
    const found: Array<{ label: string; items: CommandResult[] }> = [
      { label: "打开个股", items: stockPath ? [{ id: "stock-direct", label: stockPath.split("=")[1], detail: "个股图表", path: stockPath }] : [] },
      {
        label: "页面",
        items: vnextModules
          .filter((module) => !needle || `${module.label} ${module.caption} ${module.keywords}`.toLowerCase().includes(needle))
          .map((module) => ({ id: `module-${module.id}`, label: module.label, detail: module.caption, path: module.path })),
      },
      ...(remote.data?.data.groups ?? []).map((group) => ({
        label: group.label,
        items: group.items.filter((item) => item.path !== stockPath).map((item) => ({ ...item, id: `${group.type}-${item.id}` })),
      })),
    ];
    return found.filter((group) => group.items.length);
  }, [deferredQuery, remote.data?.data.groups]);

  const flatResults = useMemo(() => groups.flatMap((group) => group.items), [groups]);

  useEffect(() => setSelectedIndex(0), [deferredQuery, open]);

  if (!open) return null;

  const select = (result: CommandResult): void => {
    openPath(result.path);
    onClose();
  };

  return (
    <div className="vnext-command-overlay" role="presentation" onMouseDown={onClose}>
      <section className="vnext-command-palette" role="dialog" aria-modal="true" aria-label="全局实体与命令搜索" onMouseDown={(event) => event.stopPropagation()}>
        <header>
          <MagnifyingGlass size={20} />
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="股票、因子、模型、回测、产物或页面"
            aria-label="搜索 QuantAgent 实体和命令"
            onKeyDown={(event) => {
              if (event.key === "ArrowDown") {
                event.preventDefault();
                setSelectedIndex((current) => flatResults.length ? Math.min(current + 1, flatResults.length - 1) : 0);
              } else if (event.key === "ArrowUp") {
                event.preventDefault();
                setSelectedIndex((current) => Math.max(current - 1, 0));
              } else if (event.key === "Enter") {
                const stockPath = directStockPath(query);
                const target = stockPath ? { id: stockPath, label: query, detail: "", path: stockPath } : flatResults[selectedIndex];
                if (!target) return;
                event.preventDefault();
                select(target);
              }
            }}
          />
          <kbd>⌘K</kbd>
          <button type="button" onClick={onClose} aria-label="关闭全局搜索"><X size={17} /></button>
        </header>
        <div className="vnext-command-results">
          {groups.map((group) => (
            <section key={group.label}>
              <h3>{group.label}</h3>
              {group.items.map((item) => {
                const index = flatResults.indexOf(item);
                return (
                  <button
                    type="button"
                    key={item.id}
                    className={index === selectedIndex ? "active" : ""}
                    onMouseEnter={() => setSelectedIndex(index)}
                    onClick={() => select(item)}
                  >
                    <span><strong>{item.label}</strong><small>{item.detail}</small></span>
                    {item.standing ? <StandingChip result={{ standing: item.standing }} /> : null}
                    <ArrowRight size={15} />
                  </button>
                );
              })}
            </section>
          ))}
          {remote.isError ? <div className="vnext-command-empty" role="alert">搜索失败：{remote.error.message}</div>
            : flatResults.length ? null : <div className="vnext-command-empty">{remote.isLoading ? "正在搜索。" : "没有匹配的结果。"}</div>}
        </div>
        <footer><span>↑↓ 选择</span><span>Enter 打开</span><span>Esc 关闭</span></footer>
      </section>
    </div>
  );
}
