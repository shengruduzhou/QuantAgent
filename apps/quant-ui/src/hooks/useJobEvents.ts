import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiWebSocketUrl } from "../api/client";
import type { EventEnvelope } from "../api/types";
import { JOBS_QUERY } from "../domain/jobs";

export type RealtimeStatus = "idle" | "connecting" | "live" | "reconnecting" | "stale" | "unavailable";

export interface JobEventStreamState {
  status: RealtimeStatus;
  lastEventAt?: string;
}

const HEARTBEAT_TIMEOUT_MS = 45_000;
const MAX_RECONNECT_MS = 15_000;
/** After any of these the job list is read again. The events carry no job: the list has them in the reader's language, with what a run is worth. */
const NEWS = new Set(["system.snapshot", "job.status", "stream.gap"]);

function isEnvelope(value: unknown): value is EventEnvelope {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<EventEnvelope>;
  return candidate.schemaVersion === "quantagent.event.v1"
    && typeof candidate.eventType === "string"
    && typeof candidate.sequence === "number"
    && Boolean(candidate.payload && typeof candidate.payload === "object");
}

export function useJobEvents(enabled: boolean): JobEventStreamState {
  const queryClient = useQueryClient();
  const [state, setState] = useState<JobEventStreamState>({ status: "idle" });

  useEffect(() => {
    if (!enabled) {
      setState({ status: "idle" });
      return undefined;
    }
    if (typeof window.WebSocket !== "function") {
      setState({ status: "unavailable" });
      return undefined;
    }

    let stopped = false;
    let socket: WebSocket | undefined;
    let reconnectTimer: ReturnType<typeof window.setTimeout> | undefined;
    let heartbeatTimer: ReturnType<typeof window.setTimeout> | undefined;
    let attempts = 0;

    const clearHeartbeat = (): void => {
      if (heartbeatTimer !== undefined) window.clearTimeout(heartbeatTimer);
      heartbeatTimer = undefined;
    };

    const armHeartbeat = (): void => {
      clearHeartbeat();
      heartbeatTimer = window.setTimeout(() => {
        if (stopped) return;
        setState((current) => ({ ...current, status: "stale" }));
        socket?.close(4000, "heartbeat timeout");
      }, HEARTBEAT_TIMEOUT_MS);
    };

    const connect = (): void => {
      if (stopped) return;
      setState((current) => ({ ...current, status: attempts ? "reconnecting" : "connecting" }));
      const currentSocket = new window.WebSocket(apiWebSocketUrl("/events/ws", { topics: "jobs" }));
      socket = currentSocket;
      currentSocket.onopen = () => {
        attempts = 0;
        setState((current) => ({ ...current, status: "live" }));
        armHeartbeat();
      };
      currentSocket.onmessage = (message) => {
        try {
          const event: unknown = JSON.parse(String(message.data));
          if (!isEnvelope(event)) return;
          if (NEWS.has(event.eventType)) void queryClient.invalidateQueries({ queryKey: JOBS_QUERY });
          setState({ status: "live", lastEventAt: event.occurredAt });
          armHeartbeat();
        } catch {
          // A frame nobody can read is no news.
        }
      };
      currentSocket.onerror = () => currentSocket.close();
      currentSocket.onclose = () => {
        clearHeartbeat();
        if (stopped) return;
        attempts += 1;
        setState((current) => ({ ...current, status: "reconnecting" }));
        const delay = Math.min(1_000 * (2 ** (attempts - 1)), MAX_RECONNECT_MS);
        reconnectTimer = window.setTimeout(connect, delay);
      };
    };

    connect();
    return () => {
      stopped = true;
      clearHeartbeat();
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer);
      socket?.close(1000, "component unmounted");
    };
  }, [enabled, queryClient]);

  return state;
}
