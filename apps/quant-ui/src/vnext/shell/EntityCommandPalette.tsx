import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, MagnifyingGlass, X } from "@phosphor-icons/react";
import type { GlobalSearchResult, ResultStanding } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { StandingChip } from "../research/standing";
import { reveal } from "../workbench/reveal";
import { vnextModules, vnextViews } from "../workspace/modules";
import { t } from "../../i18n";
import { useDialog } from "./useDialog";

export const SEARCH_PROMPT = t("搜索股票、因子、模型、回测或页面");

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
  const close = (): void => {
    setQuery(""); // the next search starts empty
    onClose();
  };
  const box = useDialog<HTMLElement>(open, close);
  const remote = useApi<GlobalSearchResult>(
    ["vnext-global-search", deferredQuery],
    open && deferredQuery.length >= 2 ? "/search" : null,
    { q: deferredQuery, limit: 8 },
    { staleTime: 10_000 },
  );

  useEffect(() => {
    if (!open) return undefined;
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
  }, [open]);

  const groups = useMemo(() => {
    const needle = deferredQuery.toLowerCase();
    const stockPath = directStockPath(deferredQuery);
    const named = remote.data?.data.groups.flatMap(({ items }) => items).find(({ path }) => path === stockPath);
    const found: Array<{ label: string; items: CommandResult[] }> = [
      { label: t("打开个股"), items: stockPath ? [{ id: "stock-direct", label: named?.label ?? stockPath.split("=")[1], detail: named?.detail ?? t("个股图表"), path: stockPath }] : [] },
      {
        label: t("页面"),
        items: [...vnextModules, ...(needle ? vnextViews : [])]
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
  useEffect(() => reveal(document.getElementById("command-results"), document.getElementById(`command-${selectedIndex}`)), [selectedIndex]);

  if (!open) return null;

  const select = (result: CommandResult): void => {
    openPath(result.path);
    close();
  };

  return (
    <div className="vnext-command-overlay" role="presentation" onMouseDown={close}>
      <section ref={box} className="vnext-command-palette" role="dialog" aria-modal="true" aria-label={t("搜索")} onMouseDown={(event) => event.stopPropagation()}>
        <div className="vnext-command-input">
          <MagnifyingGlass size={20} aria-hidden="true" />
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={SEARCH_PROMPT}
            aria-label={SEARCH_PROMPT}
            role="combobox"
            aria-expanded={flatResults.length > 0}
            aria-controls="command-results"
            aria-activedescendant={flatResults.length ? `command-${selectedIndex}` : undefined}
            autoComplete="off"
            onKeyDown={(event) => {
              if (event.key === "ArrowDown") {
                event.preventDefault();
                setSelectedIndex((current) => flatResults.length ? Math.min(current + 1, flatResults.length - 1) : 0);
              } else if (event.key === "ArrowUp") {
                event.preventDefault();
                setSelectedIndex((current) => Math.max(current - 1, 0));
              } else if (event.key === "Enter") {
                // The list lags behind fast typing, so a full code opens without waiting for it.
                const stockPath = selectedIndex === 0 ? directStockPath(query) : null;
                const target = stockPath ? { id: stockPath, label: query, detail: "", path: stockPath } : flatResults[selectedIndex];
                if (!target) return;
                event.preventDefault();
                select(target);
              }
            }}
          />
          <button type="button" onClick={close} aria-label={t("关闭搜索")}><X size={17} /></button>
        </div>
        <div className="vnext-command-results" id="command-results" role="listbox" aria-label={t("搜索结果")}>
          {groups.map((group) => (
            <div key={group.label} role="group" aria-label={group.label}>
              <h3 role="presentation">{group.label}</h3>
              {group.items.map((item) => {
                const index = flatResults.indexOf(item);
                return (
                  <button
                    type="button"
                    key={item.id}
                    id={`command-${index}`}
                    role="option"
                    aria-selected={index === selectedIndex}
                    tabIndex={-1}
                    onMouseEnter={() => setSelectedIndex(index)}
                    onClick={() => select(item)}
                  >
                    <span><strong>{item.label}</strong><small>{item.detail}</small></span>
                    {item.standing ? <StandingChip result={{ standing: item.standing }} /> : null}
                    <ArrowRight size={15} aria-hidden="true" />
                  </button>
                );
              })}
            </div>
          ))}
        </div>
        {remote.isError ? <p className="vnext-command-empty" role="alert">{t("搜索失败：{0}", remote.error.message)}</p>
          : flatResults.length ? null : <p className="vnext-command-empty" role="status">{remote.isLoading ? t("正在搜索。") : deferredQuery.length < 2 ? t("再输入一个字。") : t("没有匹配的结果。股票用代码或中文名称搜索。")}</p>}
        <div className="vnext-command-keys"><span>{t("↑↓ 选择")}</span><span>{t("Enter 打开")}</span><span>{t("Esc 关闭")}</span></div>
      </section>
    </div>
  );
}
