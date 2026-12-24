import { useCallback, useMemo, useState, type KeyboardEvent } from "react";
import type { TimeControl } from "../components/EChart";

/** Keyboard steps, in points: human-scale, not one point per press. */
const PAN_STEP = 5;
const PAGE_STEP = 20;
const MIN_WINDOW = 20;

interface TimeView {
  time: TimeControl;
  /** True once the reader moved away from the latest points. */
  moved: boolean;
  latest: number;
  showLatest: (points: number) => void;
}

/**
 * The part of a time series a chart shows: one window for wheel, drag, slider
 * and keyboard (docs/UI.md section 1). It survives a theme switch and a refetch;
 * a series that starts on another day, or carries another `series` name, drops it.
 */
export function useTimeWindow(dates: string[], { series = "", latest: initial = Number.POSITIVE_INFINITY }: { series?: string; latest?: number } = {}): TimeView {
  const [latest, setLatest] = useState(initial);
  const [manual, setManual] = useState<{ identity: string; start: number; end: number } | null>(null);
  const identity = `${series}|${dates[0] ?? ""}`;
  const last = Math.max(0, dates.length - 1);
  const kept = manual?.identity === identity ? manual : null;
  const end = kept ? Math.min(last, kept.end) : last;
  const start = kept ? Math.min(end, kept.start) : Math.max(0, dates.length - latest);

  const move = useCallback((next: { start: number; end: number }): void => setManual({ identity, ...next }), [identity]);
  const showLatest = useCallback((points: number): void => {
    setLatest(points);
    setManual(null);
  }, []);

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLElement>): void => {
    // Ctrl and "+" zooms the browser, Alt and an arrow goes back a page.
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const width = end - start;
    const pan = (points: number): void => {
      const from = Math.min(last - width, Math.max(0, start + points));
      move({ start: from, end: from + width });
    };
    const zoom = (factor: number): void => {
      const size = Math.min(last + 1, Math.max(Math.min(MIN_WINDOW, last + 1), Math.round((width + 1) * factor)));
      const from = Math.min(last + 1 - size, Math.max(0, Math.round((start + end - size) / 2)));
      move({ start: from, end: from + size - 1 });
    };
    const actions: Record<string, () => void> = {
      ArrowLeft: () => pan(-PAN_STEP),
      ArrowRight: () => pan(PAN_STEP),
      PageUp: () => pan(-PAGE_STEP),
      PageDown: () => pan(PAGE_STEP),
      "+": () => zoom(0.78),
      "=": () => zoom(0.78),
      ArrowUp: () => zoom(0.78),
      "-": () => zoom(1.28),
      _: () => zoom(1.28),
      ArrowDown: () => zoom(1.28),
      // The latest points at the current width; Home shows everything.
      End: () => pan(last),
      Home: () => showLatest(Number.POSITIVE_INFINITY),
    };
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  }, [end, last, move, showLatest, start]);

  const time = useMemo(() => ({ start, end, onMove: move, onKeyDown }), [end, move, onKeyDown, start]);
  return { time, moved: kept !== null, latest, showLatest };
}
