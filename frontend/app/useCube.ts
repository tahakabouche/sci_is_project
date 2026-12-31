"use client";
import { useEffect, useRef, useState } from "react";

// What the feedback bubble shows after a gesture or the Finished button.
export type Feedback = { msg: string; ok: boolean; missing?: boolean };
// A gesture name with its confidence, shown in the debug panel.
export type Pred = { label: string; conf: number };

// Everything the page needs to show the game and the debug panel.
export interface CubeState {
  connected: boolean;        // connected to the backend
  target: string[];          // actions of the current round, e.g. ["LEFT", "SHAKE"]
  progress: number;          // how many actions of the sequence are done
  active: boolean;           // a round is running and waiting for gestures
  feedback: Feedback | null; // last message from the game
  probs: Record<string, number>; // CNN probabilities for the last gesture
  gyro: number;              // current turning speed of the cube (deg/s)
  phase: string;             // what the detector is doing: idle, capture or settle
  lastEvent: Pred | null;    // last gesture accepted by the backend
  lastReject: Pred | null;   // last motion that was not used as a game gesture
  falsePrompts: number; // events fired with no active round
  rejects: number;      // motions the gates/model filtered out
  mismatches: number;   // wrong action during a round
}

const init: CubeState = {
  connected: false, target: [], progress: 0, active: false, feedback: null,
  probs: {}, gyro: 0, phase: "idle", lastEvent: null, lastReject: null,
  falsePrompts: 0, rejects: 0, mismatches: 0,
};

// Connects the page to the backend over WebSocket. The backend sends game
// events and the page sends "new round" / "finished" commands.
export function useCube(url = "ws://localhost:8000/ws") {
  const ws = useRef<WebSocket | null>(null);
  const [s, set] = useState<CubeState>(init);

  useEffect(() => {
    // stop = true means the page is closing, so do not reconnect.
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;

    const connect = () => {
      const sock = (ws.current = new WebSocket(url));
      sock.onopen = () => set((c) => ({ ...c, connected: true }));
      sock.onclose = () => {
        set((c) => ({ ...c, connected: false }));
        if (!stop) timer = setTimeout(connect, 1000);   // try again after 1 second
      };
      sock.onmessage = (e) => {
        const m = JSON.parse(e.data);
        // Each message updates the part of the state it is about.
        set((c) => {
          switch (m.type) {
            case "round":
              // A new target sequence was created: reset progress and feedback.
              return { ...c, target: m.target, progress: 0, active: true, feedback: null };
            case "gyro":
              return { ...c, gyro: m.g, phase: m.state };
            case "probs":
              return { ...c, probs: m.p };
            case "event":
              // A gesture was accepted. With no round running, this is a false prompt.
              return {
                ...c,
                lastEvent: { label: m.label, conf: m.conf },
                falsePrompts: c.active ? c.falsePrompts : c.falsePrompts + 1,
              };
            case "reject":
              // A movement was seen but not accepted as a game gesture.
              return { ...c, lastReject: { label: m.label, conf: m.conf }, rejects: c.rejects + 1 };
            case "feedback":
              // done = round finished, missing = Finished pressed early. Both end the round.
              return {
                ...c,
                progress: m.progress ?? c.progress,
                feedback: { msg: m.msg, ok: m.ok, missing: m.missing },
                active: !(m.done || m.missing),
                // Wrong gesture during a round. "Missing action" warnings are not mistakes.
                mismatches: !m.ok && !m.missing ? c.mismatches + 1 : c.mismatches,
              };
            default:
              return c;
          }
        });
      };
    };

    connect();
    // Close the connection when the page is left.
    return () => { stop = true; clearTimeout(timer); ws.current?.close(); };
  }, [url]);

  // Send a command to the backend.
  const send = (cmd: string) => ws.current?.send(JSON.stringify({ cmd }));
  return { ...s, newRound: () => send("new"), finished: () => send("finished") };
}
