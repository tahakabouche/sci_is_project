"use client";
import { useState } from "react";
import { useCube } from "./useCube";

const ICON: Record<string, string> = { LEFT: "⬅️", RIGHT: "➡️", SHAKE: "📳" };

export default function Page() {
  const c = useCube();
  const [debug, setDebug] = useState(true);
  const done = c.target.length > 0 && c.progress === c.target.length;
  const n = c.target.length;

  return (
    <main className="mx-auto flex min-h-screen max-w-2xl flex-col gap-6 p-6 text-center">
      <h1 className="text-3xl font-bold text-sky-800">Learn a sequence with the cube</h1>

      {/* Target sequence */}
      <div className="flex min-h-[9rem] justify-center gap-3">
        {n === 0 && <p className="self-center text-slate-500">Press “New round” to start</p>}
        {c.target.map((t, i) => {
          const state = i < c.progress ? "done" : i === c.progress && c.active ? "current" : "todo";
          return (
            <div key={i} className={`flex w-28 flex-col items-center justify-center rounded-2xl border-4 p-3 transition
              ${state === "done" ? "border-green-500 bg-green-100"
                : state === "current" ? "border-sky-500 bg-sky-50 scale-105"
                : "border-slate-200 bg-white"}`}>
              <span className="text-5xl">{ICON[t]}</span>
              <span className="mt-1 text-sm font-semibold">{t}</span>
              {state === "done" && <span className="text-green-600">✓</span>}
            </div>
          );
        })}
      </div>

      {/* Rabbit → carrot track */}
      {n > 0 && (
        <div className="flex items-center justify-center gap-2 text-2xl">
          {Array.from({ length: n + 1 }).map((_, i) => (
            <span key={i} className="flex items-center gap-2">
              <span className={i <= c.progress ? "opacity-100" : "opacity-30"}>
                {i === c.progress ? "🐰" : i === n ? "🥕" : "●"}
              </span>
              {i < n && <span className="h-1 w-8 rounded bg-slate-300" />}
            </span>
          ))}
        </div>
      )}

      {/* Feedback bubble */}
      <div className={`mx-auto min-h-[3.5rem] rounded-2xl px-6 py-3 text-lg font-semibold
        ${!c.feedback ? "" : done || c.feedback.ok ? "bg-green-100 text-green-800" : "bg-pink-100 text-pink-800"}`}>
        {c.feedback?.msg ?? (c.active ? "Do the highlighted action…" : "")}
      </div>

      <div className="flex justify-center gap-4">
        <button onClick={c.newRound} className="rounded-xl bg-sky-600 px-6 py-3 font-semibold text-white hover:bg-sky-700">
          New round
        </button>
        <button onClick={c.finished} disabled={!c.active}
          className="rounded-xl bg-orange-500 px-6 py-3 font-semibold text-white hover:bg-orange-600 disabled:opacity-40">
          Finished
        </button>
      </div>

      {/* Debug */}
      <div className="mt-auto rounded-xl border bg-slate-50 p-4 text-left text-sm">
        <div className="mb-2 flex items-center justify-between">
          <span className={c.connected ? "text-green-600" : "text-red-600"}>
            ● {c.connected ? "backend connected" : "disconnected"}
          </span>
          <button className="text-slate-500 underline" onClick={() => setDebug(!debug)}>
            {debug ? "hide" : "show"} debug
          </button>
        </div>
        {debug && (
          <>
            <div className="mb-2 font-mono">
              phase: <b>{c.phase}</b> · gyro: {c.gyro.toFixed(0)} dps
            </div>
            {Object.entries(c.probs).map(([k, p]) => (
              <div key={k} className="flex items-center gap-2 font-mono">
                <span className="w-14">{k}</span>
                <div className="h-3 flex-1 rounded bg-slate-200">
                  <div className="h-3 rounded bg-sky-500" style={{ width: `${p * 100}%` }} />
                </div>
                <span className="w-12 text-right">{(p * 100).toFixed(0)}%</span>
              </div>
            ))}
            <div className="mt-2 grid grid-cols-2 gap-1 font-mono">
              <span>last event: {c.lastEvent ? `${c.lastEvent.label} (${(c.lastEvent.conf * 100).toFixed(0)}%)` : "–"}</span>
              <span>last reject: {c.lastReject ? `${c.lastReject.label} (${(c.lastReject.conf * 100).toFixed(0)}%)` : "–"}</span>
              <span>mismatches: {c.mismatches}</span>
              <span>rejects: {c.rejects}</span>
              <span>false prompts: {c.falsePrompts}</span>
            </div>
          </>
        )}
      </div>
    </main>
  );
}