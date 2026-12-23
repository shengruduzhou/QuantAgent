import { CloudSlash, Database, SpinnerGap, WarningCircle } from "@phosphor-icons/react";

const STATE = {
  loading: { icon: SpinnerGap, title: "正在读取" },
  empty: { icon: Database, title: "没有数据" },
  error: { icon: WarningCircle, title: "读取失败" },
  unavailable: { icon: CloudSlash, title: "暂时不可用" },
};

export function StateView({ state, title = STATE[state].title, detail }: { state: keyof typeof STATE; title?: string; detail?: string }): JSX.Element {
  const { icon: StateIcon } = STATE[state];
  return (
    <div className={`state-view state-${state}`}>
      <StateIcon size={24} weight="duotone" className={state === "loading" ? "spin" : undefined} aria-hidden="true" />
      <strong>{title}</strong>
      {detail ? <span>{detail}</span> : null}
    </div>
  );
}
