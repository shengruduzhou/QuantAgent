/** Plain names for codes the runtime records. An unknown code is shown as is. */

const TRUST: Record<string, string> = {
  production_ready: "可用于生产",
  paper_only: "仅限纸面",
  research_only: "仅限研究",
  research_certified_panel_st_incomplete: "认证面板，部分日期缺少 ST 证据",
  contaminated: "已污染",
  unclassified: "未分级",
};

const VALIDATION: Record<string, string> = {
  verified: "已核验",
  declared: "只有声明",
  unverified: "未核验",
  invalid: "无效",
};

export const trustLabel = (code: string): string => TRUST[code] ?? code;
export const validationLabel = (code: string): string => VALIDATION[code] ?? code;
