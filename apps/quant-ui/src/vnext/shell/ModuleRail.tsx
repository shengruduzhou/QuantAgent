import { useMemo, useState } from "react";
import { CaretLeft, CaretRight, Star } from "@phosphor-icons/react";
import { vnextModuleGroups, vnextModules, type VNextModule } from "../workspace/modules";
import { t, tx } from "../../i18n";

const FAVORITES_KEY = "quantagent.workstation.vnext.favorites";

function loadFavorites(): string[] {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(FAVORITES_KEY) ?? "[]") as unknown;
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === "string") : [];
  } catch {
    return [];
  }
}

interface ModuleRailProps {
  expanded: boolean;
  activeModuleId: string;
  onToggle: () => void;
  openPath: (path: string) => void;
}

export function ModuleRail({ expanded, activeModuleId, onToggle, openPath }: ModuleRailProps): JSX.Element {
  const [favorites, setFavorites] = useState(loadFavorites);
  const favoriteModules = useMemo(() => favorites.map((id) => vnextModules.find((module) => module.id === id)).filter((module): module is VNextModule => Boolean(module)), [favorites]);

  const toggleFavorite = (moduleId: string): void => {
    const next = favorites.includes(moduleId) ? favorites.filter((id) => id !== moduleId) : [...favorites, moduleId];
    setFavorites(next);
    try {
      window.localStorage.setItem(FAVORITES_KEY, JSON.stringify(next));
    } catch {
      // Favorites remain available for this session.
    }
  };

  const renderModule = (module: VNextModule, favoriteContext = false): JSX.Element => {
    const Icon = module.icon;
    return (
      <div className={`vnext-module-row ${activeModuleId === module.id ? "active" : ""}`} key={`${favoriteContext ? "favorite" : "module"}-${module.id}`}>
        <button type="button" className="vnext-module-link" onClick={() => openPath(module.path)} title={`${module.label} · ${module.caption}`}>
          <span className="vnext-module-icon"><Icon size={19} weight="duotone" /></span>
          {expanded ? <span><strong>{module.label}</strong><small>{module.caption}</small></span> : null}
        </button>
        {expanded && !favoriteContext ? (
          <button type="button" className={favorites.includes(module.id) ? "vnext-favorite active" : "vnext-favorite"} onClick={() => toggleFavorite(module.id)} aria-label={`${favorites.includes(module.id) ? t("取消收藏") : t("收藏")} ${module.label}`}>
            <Star size={13} weight={favorites.includes(module.id) ? "fill" : "regular"} />
          </button>
        ) : null}
      </div>
    );
  };

  return (
    <aside className="vnext-module-rail" aria-label={t("QuantAgent 模块栏")}>
      <div className="vnext-rail-brand"><span>QA</span>{expanded ? <strong>{tx("QuantAgent{0}研究工作站", <br />)}</strong> : null}</div>
      <nav>
        {favoriteModules.length ? <section aria-label={t("收藏")}>{expanded ? <h2>{t("收藏")}</h2> : null}{favoriteModules.map((module) => renderModule(module, true))}</section> : null}
        {vnextModuleGroups.map((group) => (
          <section key={group.id} aria-label={group.label}>
            {expanded ? <h2>{group.label}</h2> : null}
            {vnextModules.filter((module) => module.group === group.id).map((module) => renderModule(module))}
          </section>
        ))}
      </nav>
      <footer>
        <button type="button" onClick={onToggle} aria-label={expanded ? t("收起模块栏") : t("展开模块栏")}>
          {expanded ? <CaretLeft size={16} /> : <CaretRight size={16} />}
          {expanded ? <span>{t("收起")}</span> : null}
        </button>
        {expanded ? <small>{t("仅研究与纸面交易")}</small> : null}
      </footer>
    </aside>
  );
}
