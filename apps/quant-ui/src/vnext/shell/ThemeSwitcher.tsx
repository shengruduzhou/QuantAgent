import { Check, CloudSun, MoonStars, SunHorizon } from "@phosphor-icons/react";
import { useState } from "react";
import type { WorkspaceTheme } from "../workspace/types";
import { useMenu } from "./useMenu";
import { t } from "../../i18n";

const themeOptions: Array<{
  id: WorkspaceTheme;
  label: string;
  detail: string;
  icon: typeof MoonStars;
}> = [
  { id: "night", label: t("深空"), detail: t("暗光环境"), icon: MoonStars },
  { id: "dawn", label: t("曙光"), detail: t("长时间阅读"), icon: CloudSun },
  { id: "day", label: t("日间"), detail: t("明亮环境和投影"), icon: SunHorizon },
];

export function ThemeSwitcher({ theme, onChange }: { theme: WorkspaceTheme; onChange: (theme: WorkspaceTheme) => void }): JSX.Element {
  const [open, setOpen] = useState(false);
  const menu = useMenu(open, () => setOpen(false));
  const active = themeOptions.find((option) => option.id === theme) ?? themeOptions[0];
  const ActiveIcon = active.icon;

  return (
    <div className="vnext-theme-switcher">
      <button
        type="button"
        className="vnext-icon-button"
        aria-label={t("切换界面主题")}
        aria-haspopup="menu"
        aria-expanded={open}
        title={t("主题：{0}", active.label)}
        onClick={() => setOpen((value) => !value)}
      >
        <ActiveIcon size={18} weight="duotone" />
      </button>
      {open ? (
        <div ref={menu} className="vnext-theme-menu" role="menu" aria-label={t("界面主题")}>
          {themeOptions.map((option) => {
            const Icon = option.icon;
            return (
              <button
                type="button"
                key={option.id}
                role="menuitemradio"
                aria-checked={theme === option.id}
                className={theme === option.id ? "active" : ""}
                onClick={() => {
                  onChange(option.id);
                  setOpen(false);
                }}
              >
                <Icon size={19} weight="duotone" />
                <span><strong>{option.label}</strong><small>{option.detail}</small></span>
                {theme === option.id ? <Check size={15} weight="bold" /> : null}
              </button>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
