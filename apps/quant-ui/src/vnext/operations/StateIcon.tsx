import { CheckCircle, Question, WarningCircle, XCircle } from "@phosphor-icons/react";
import type { Tone } from "./labels";

const ICON = { success: CheckCircle, warning: WarningCircle, danger: XCircle, neutral: Question };

/** The same four signs everywhere, always beside a word. */
export function StateIcon({ tone }: { tone: Tone }): JSX.Element {
  const Icon = ICON[tone];
  return <Icon size={16} weight="fill" aria-hidden="true" />;
}
