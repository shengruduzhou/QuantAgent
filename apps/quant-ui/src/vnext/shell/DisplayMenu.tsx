import { Check, CloudSun, MoonStars, Rows, RowsPlusBottom, SunHorizon, type Icon } from "@phosphor-icons/react";
import { useState } from "react";
import type { WorkspaceDensity, WorkspaceTheme } from "../workspace/types";
import { useMenu } from "./useMenu";
import { t } from "../../i18n";

interface Choice<Id> { id: Id; label: string; detail: string; icon: Icon }

const THEMES: Choice<WorkspaceTheme>[] = [
  { id: "night", label: t("深空"), detail: t("深色，适合暗处"), icon: MoonStars },
  { id: "dawn", label: t("曙光"), detail: t("暖色纸面，适合长时间阅读"), icon: CloudSun },
  { id: "day", label: t("日间"), detail: t("白色，适合明亮环境和投影"), icon: SunHorizon },
];
const DENSITIES: Choice<WorkspaceDensity>[] = [
  { id: "comfortable", label: t("舒适"), detail: t("字大，留白多"), icon: Rows },
  { id: "compact", label: t("紧凑"), detail: t("字小一号，一屏内容更多"), icon: RowsPlusBottom },
];

/** Theme and density. The menu stays open, so that the choices can be compared. */
export function DisplayMenu({ theme, density, setTheme, setDensity }: {
  theme: WorkspaceTheme;
  density: WorkspaceDensity;
  setTheme: (theme: WorkspaceTheme) => void;
  setDensity: (density: WorkspaceDensity) => void;
}): JSX.Element {
  const [open, setOpen] = useState(false);
  const menu = useMenu(open, () => setOpen(false));
  const active = THEMES.find(({ id }) => id === theme) ?? THEMES[0];

  const group = <Id extends string>(label: string, choices: Choice<Id>[], chosen: Id, choose: (id: Id) => void): JSX.Element => (
    <div role="group" aria-label={label}>
      <h3 aria-hidden="true">{label}</h3>
      {choices.map(({ id, label: name, detail, icon: Mark }) => (
        <button type="button" key={id} role="menuitemradio" aria-checked={id === chosen} onClick={() => choose(id)}>
          <Mark size={19} weight="duotone" aria-hidden="true" />
          <span><strong>{name}</strong><small>{detail}</small></span>
          {id === chosen ? <Check size={15} weight="bold" aria-hidden="true" /> : null}
        </button>
      ))}
    </div>
  );

  return (
    <div className="vnext-display">
      <button type="button" className="vnext-icon-button" aria-label={t("显示设置")} title={t("显示：主题和密度")} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        <active.icon size={18} weight="duotone" />
      </button>
      {open ? (
        <div ref={menu} className="vnext-display-menu" role="menu" aria-label={t("显示设置")}>
          {group(t("主题"), THEMES, theme, setTheme)}
          {group(t("密度"), DENSITIES, density, setDensity)}
        </div>
      ) : null}
    </div>
  );
}
