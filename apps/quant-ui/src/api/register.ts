import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "../hooks/useApi";
import type { ApiResponse } from "./types";

/** One answer the owner can give, in the words to give it with. */
export interface Choice { answer: string; effect: string; advised?: boolean }

export interface Decision {
  id: string;
  asked: string;
  /** The day from which waiting costs something that cannot be made up. */
  neededBy?: string;
  question: string;
  why: string;
  /** On every open question: what each answer does, and what happens as long as there is none. */
  choices?: Choice[];
  silence?: string;
  /** What the question is about, by name. */
  files?: string[];
  /** The finding of the daily healthcheck that an answer would settle. */
  settles?: string;
  answered: string | null;
  answer: string | null;
  source: string;
}

export type QuestionStatus = "preparing" | "registered" | "running" | "passed" | "effective" | "failed" | "inconclusive" | "blocked";

export interface ResearchQuestion {
  id: string;
  /** edge = does it earn more than the benchmark; engineering = does a method or data source hold. */
  kind: "edge" | "engineering";
  question: string;
  /** A short name of the study, where a figure of it is shown. */
  title?: string | null;
  status: QuestionStatus;
  /** The day a verdict is expected, on a question that runs by the calendar or right now. */
  expected?: string;
  result: string | null;
  /** What holds the result back, the weightiest first. */
  limits?: string[];
  /** Percentage points per year over the benchmark, with the 95% interval, where a run measured it. */
  excess?: { point: number; low: number; high: number };
  /** What the excess was measured against; there whenever `excess` is. */
  comparison?: string;
  /** An auditor's estimate, no test, of what is to be had from here on, in the same points a year; the first limit says so in words. */
  later?: { low: number; high: number };
  registration: string | null;
  /** Where it is written down as long as it is not registered. */
  source?: string;
  /** The newest backtest on this machine that a verdict of this question judged. */
  backtestId: string | null;
}

export interface Deviation {
  id: string;
  title: string;
  note: string;
  /** The condition of the first read that cannot hold until this is settled. */
  blocks?: string;
  /** The decision of the owner it waits for. */
  decision?: string;
}

/** A part the server could not read is null; that is not "none". */
export interface Register {
  goal: { since: string; excessPoints: number; aspirationPoints: number; text: string; /** What the goal is measured against. */ comparison: string } | null;
  decisions: { open: Decision[]; answered: Decision[] } | null;
  questions: ResearchQuestion[] | null;
  deviations: Deviation[] | null;
  sourcePath: string;
  deviationsPath: string;
}

/** The newest registered test of returns that measured something: the register lists them in the order of their registration. */
export const latestMeasured = (register: Register | undefined): ResearchQuestion | undefined => register?.questions?.filter(({ kind, excess }) => kind === "edge" && excess).at(-1);

/** The goal, for a result measured against the same comparison as the goal; beside any other result it would mislead. */
export const goalFor = (register: Register | undefined, question: ResearchQuestion | undefined): number | null =>
  register?.goal && question?.comparison === register.goal.comparison ? register.goal.excessPoints : null;

export const useRegister = (): UseQueryResult<ApiResponse<Register>, Error> => useApi<Register>(["register"], "/register");
