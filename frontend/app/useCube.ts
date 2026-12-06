"use client";
import { useEffect, useRef, useState } from "react";

export type Feedback = { msg: string; ok: boolean; missing?: boolean };
export type Pred = { label: string; conf: number };

export interface CubeState {
  connected: boolean;
  target: string[];
  progress: number;
  active: boolean;
  feedback: Feedback | null;
  probs: Record<string, number>;
  gyro: number;
  phase: string;
  lastEvent: Pred | null;
  lastReject: Pred | null;
  falsePrompts: number; // events fired with no active round
  rejects: number;      // motions the gates/model filtered out
  mismatches: number;   // wrong action during a round
}

const init: CubeState = {
  connected: false, target: [], progress: 0, active: false, feedback: null,
  probs: {}, gyro: 0, phase: "idle", lastEvent: null, lastReject: null,
  falsePrompts: 0, rejects: 0, mismatches: 0,
};

export function useCube(url = "ws://localhost:8000/ws") {
  const ws = useRef<WebSocket | null>(null);
  const [s, set] = useState<CubeState>(init);

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;

    const connect = () => {
      const sock = (ws.current = new WebSocket(url));
      sock.onopen = () => set((c) => ({ ...c, connected: true }));
      sock.onclose = () => {
        set((c) => ({ ...c, connected: false }));
        if (!stop) timer = setTimeout(connect, 1000);
      };
      sock.onmessage = (e) => {
        const m = JSON.parse(e.data);
        set((c) => {
          switch (m.type) {
            case "round":
              return { ...c, target: m.target, progress: 0, active: true, feedback: null };
            case "gyro":
              return { ...c, gyro: m.g, phase: m.state };
            case "probs":
              return { ...c, probs: m.p };
            case "event":
              return {
                ...c,
                lastEvent: { label: m.label, conf: m.conf },
                falsePrompts: c.active ? c.falsePrompts : c.falsePrompts + 1,
              };
            case "reject":
              return { ...c, lastReject: { label: m.label, conf: m.conf }, rejects: c.rejects + 1 };
            case "feedback":
              return {
                ...c,
                progress: m.progress ?? c.progress,
                feedback: { msg: m.msg, ok: m.ok, missing: m.missing },
                active: !(m.done || m.missing),
                mismatches: !m.ok && !m.missing ? c.mismatches + 1 : c.mismatches,
              };
            default:
              return c;
          }
        });
      };
    };

    connect();
    return () => { stop = true; clearTimeout(timer); ws.current?.close(); };
  }, [url]);

  const send = (cmd: string) => ws.current?.send(JSON.stringify({ cmd }));
  return { ...s, newRound: () => send("new"), finished: () => send("finished") };
}