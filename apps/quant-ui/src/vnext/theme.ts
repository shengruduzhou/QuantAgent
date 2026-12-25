import { createContext, useContext } from "react";
import type { WorkspaceTheme } from "./workspace/types";

export const VNextThemeContext = createContext<WorkspaceTheme>("night");

/** The colours a canvas needs. It cannot read styles/tokens.css, so they are repeated here; theme.test.ts keeps them equal. */
export interface VNextChartPalette {
  surface: string;
  /** Text on the surface, in three strengths. */
  ink: string;
  text: string;
  muted: string;
  grid: string;
  axis: string;
  selected: string;
  /** Market direction: A-share convention, red is up and green is down. */
  positive: string;
  negative: string;
  primary: string;
  danger: string;
  /** The series of a chart, in this order. */
  series: [string, string, string];
}

export const chartPalettes: Record<WorkspaceTheme, VNextChartPalette> = {
  night: {
    surface: "#0c1219", ink: "#e6eef5", text: "#b3c3d1", muted: "#7f919f", grid: "#172230", axis: "#35485c", selected: "#16283d",
    positive: "#f2646f", negative: "#22b889", primary: "#5b9dff", danger: "#ec5f6a", series: ["#569aff", "#d98324", "#25b3a0"],
  },
  dawn: {
    surface: "#fdfaf3", ink: "#2b2520", text: "#4a4037", muted: "#665a4c", grid: "#e8dfcf", axis: "#b3a38b", selected: "#e6e2d8",
    positive: "#ad2b36", negative: "#12684e", primary: "#1c5c9e", danger: "#a4303a", series: ["#1a5fae", "#b35a0c", "#078a7a"],
  },
  day: {
    surface: "#ffffff", ink: "#16262f", text: "#324854", muted: "#526876", grid: "#dbe5eb", axis: "#9db2bf", selected: "#dbe9f8",
    positive: "#bb2d39", negative: "#0d7056", primary: "#1667c4", danger: "#b3303e", series: ["#1566c4", "#b8600b", "#0b8a7a"],
  },
};

export function useVNextTheme(): WorkspaceTheme {
  return useContext(VNextThemeContext);
}

export function useVNextChartPalette(): VNextChartPalette {
  return chartPalettes[useVNextTheme()];
}
