import { t } from "../../i18n";
/** Plain names for codes the runtime records. An unknown code is shown as is. */

const TRUST: Record<string, string> = {
  production_ready: t("可用于生产"),
  paper_only: t("仅限纸面"),
  research_only: t("仅限研究"),
  research_certified_panel_st_incomplete: t("认证面板，ST 证据不全"),
  walk_forward_oos: t("逐年检验：每年只用之前的数据"),
  searched_validation: t("逐年检验，但这些年份前面的研究已经用过"),
  contaminated: t("已污染"),
  unclassified: t("未分级"),
};

const VALIDATION: Record<string, string> = {
  verified: t("已核验"),
  unverified: t("未核验"),
  invalid: t("无效"),
};

export const trustLabel = (code: string): string => TRUST[code] ?? code;
export const validationLabel = (code: string): string => VALIDATION[code] ?? code;
