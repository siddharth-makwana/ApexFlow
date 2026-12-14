// SYNTHETIC check, not a browser measurement: drives the real FramePacer with a fake 60 fps clock
// and a bursty arrival pattern (what a buffering proxy or a cloud API produces).
import assert from "node:assert/strict";
import { test } from "node:test";
import { FramePacer, gapStdDev } from "../src/lib/framePacer.ts";

function simulate(enabled: boolean, burst: boolean): number[] {
  let t = 0;
  let cb: (() => void) | null = null;
  const commits: number[] = [];
  const pacer = new FramePacer({
    enabled,
    onText: () => commits.push(t),
    now: () => t,
    raf: (fn) => { cb = () => fn(t); return 1; },
    cancelRaf: () => { cb = null; },
  });
  const tokens = 100; // 5 chars each, 60 tokens/s on average
  const arrivals: number[] = [];
  for (let i = 0; i < tokens; i++) arrivals.push(burst ? Math.floor(i / 10) * 167 : i * 16.7);
  let next = 0;
  for (; t < 4000; t += 16.7) {
    while (next < tokens && arrivals[next] <= t) { pacer.push("xxxxx"); next++; }
    const f = cb; cb = null; f?.();
  }
  return commits;
}

test("synthetic bursty arrivals: pacing evens out render gaps", () => {
  const unpaced = gapStdDev(simulate(false, true));
  const paced = gapStdDev(simulate(true, true));
  const steadyUnpaced = gapStdDev(simulate(false, false));
  const steadyPaced = gapStdDev(simulate(true, false));
  console.log(JSON.stringify({ burstyUnpacedStdMs: +unpaced.toFixed(1), burstyPacedStdMs: +paced.toFixed(1),
    steadyUnpacedStdMs: +steadyUnpaced.toFixed(1), steadyPacedStdMs: +steadyPaced.toFixed(1) }));
  assert.ok(paced < unpaced / 2);
});
