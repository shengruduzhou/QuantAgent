import { createContext, useContext } from "react";
import type { WorkspaceTheme } from "./workspace/types";

export const VNextThemeContext = createContext<WorkspaceTheme>("night");

export interface VNextChartPalette {
  text: string;
  muted: string;
  grid: string;
  axis: string;
  tooltip: string;
  tooltipBorder: string;
  tooltipText: string;
  slider: string;
  sliderData: string;
  sliderSelected: string;
  /** Market direction: A-share convention, red is up and green is down. */
  positive: string;
  negative: string;
  /** Interaction and system accents, mirroring the CSS token families. */
  primary: string;
  agent: string;
  realtime: string;
  warning: string;
  danger: string;
  success: string;
  /** Categorical series ramp, mirroring `--viz-1` … `--viz-8` in tokens.css. */
  series: string[];
}

export const chartPalettes: Record<WorkspaceTheme, VNextChartPalette> = {
  night: {
    text: "#9bb0bd",
    muted: "#6f8899",
    grid: "rgba(148, 178, 208, .10)",
    axis: "#35485c",
    tooltip: "#0c1219",
    tooltipBorder: "#35485c",
    tooltipText: "#e6eef5",
    slider: "#0c1219",
    sliderData: "#172230",
    sliderSelected: "#16304e",
    positive: "#f2646f",
    negative: "#22b889",
    primary: "#5b9dff",
    agent: "#a98bff",
    realtime: "#3ec9e0",
    warning: "#e0a838",
    danger: "#ec5f6a",
    success: "#2fb98d",
    series: ["#569aff", "#38b58c", "#c99218", "#a386f7", "#34aec3", "#e37c64", "#7e93a8", "#d08fc4"],
  },
  dawn: {
    text: "#a9bbc5",
    muted: "#8197a3",
    grid: "rgba(163, 195, 215, .12)",
    axis: "#486370",
    tooltip: "#16232d",
    tooltipBorder: "#486370",
    tooltipText: "#ecf4f7",
    slider: "#16232d",
    sliderData: "#253844",
    sliderSelected: "#1e4463",
    positive: "#ff7a84",
    negative: "#22b889",
    primary: "#63b0ff",
    agent: "#b49aff",
    realtime: "#4bcfc7",
    warning: "#e6b24a",
    danger: "#f37580",
    success: "#35c295",
    series: ["#58a1ec", "#44b48d", "#c7931c", "#a488f0", "#3cb1aa", "#df7f66", "#8ea3b6", "#d79ecd"],
  },
  day: {
    text: "#304853",
    muted: "#526876",
    grid: "rgba(45, 78, 100, .12)",
    axis: "#9db2bf",
    tooltip: "#ffffff",
    tooltipBorder: "#9db2bf",
    tooltipText: "#16262f",
    slider: "#eaeff3",
    sliderData: "#cbdbe2",
    sliderSelected: "#d9e8f8",
    positive: "#bb2d39",
    negative: "#0d7056",
    primary: "#1667c4",
    agent: "#6d45c4",
    realtime: "#06737c",
    warning: "#855a0c",
    danger: "#b3303e",
    success: "#0e6f56",
    series: ["#1566c4", "#0a7e62", "#8c6114", "#6e43c7", "#0f97a2", "#c25c39", "#566b78", "#9c4a8c"],
  },
};

export function useVNextTheme(): WorkspaceTheme {
  return useContext(VNextThemeContext);
}

export function useVNextChartPalette(): VNextChartPalette {
  return chartPalettes[useVNextTheme()];
}
