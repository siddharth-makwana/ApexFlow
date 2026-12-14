import assert from "node:assert/strict";
import { test } from "node:test";
import { FramePacer, gapStdDev } from "../src/lib/framePacer.ts";
import { SseParser } from "../src/lib/sse.ts";

test("parser reassembles events split across arbitrary chunk boundaries", () => {
  const p = new SseParser();
  const wire = 'event: token\ndata: {"text": "Hel"}\n\nevent: token\ndata: {"text": "lo"}\n\nevent: done\ndata: {"final_text": "Hello"}\n\n';
  const events: Array<{ event: string; data: string }> = [];
  for (let i = 0; i < wire.length; i += 7) events.push(...p.feed(wire.slice(i, i + 7)));
  assert.deepEqual(events.map((e) => e.event), ["token", "token", "done"]);
  assert.equal(JSON.parse(events[1].data).text, "lo");
});

test("parser handles CRLF, comments and multi-line data", () => {
  const p = new SseParser();
  const out = p.feed(": keep-alive\r\n\r\nevent: x\r\ndata: a\r\ndata: b\r\n\r\n");
  assert.deepEqual(out, [{ event: "x", data: "a\nb" }]);
});

// Fake clock + raf so the pacer can be driven deterministically.
function harness(enabled: boolean) {
  let t = 0;
  let cb: ((t: number) => void) | null = null;
  const shown: string[] = [];
  const pacer = new FramePacer({
    enabled,
    onText: (s) => shown.push(s),
    now: () => t,
    raf: (fn) => { cb = fn; return 1; },
    cancelRaf: () => { cb = null; },
  });
  const tick = (ms = 16.7) => { t += ms; const f = cb; cb = null; f?.(t); };
  return { pacer, shown, tick, hasFrame: () => cb !== null };
}

test("unpaced mode shows text immediately", () => {
  const h = harness(false);
  h.pacer.push("hello");
  assert.deepEqual(h.shown, ["hello"]);
});

test("paced mode reveals gradually and finishes with the full text", () => {
  const h = harness(true);
  h.pacer.push("x".repeat(60));
  let frames = 0;
  while (h.hasFrame() && frames < 500) { h.tick(); frames++; }
  assert.equal(h.pacer.text.length, 60);
  assert.ok(h.shown.length > 5, "revealed over many frames, not in one jump");
});

test("backlog speeds the pacer up", () => {
  const small = harness(true), big = harness(true);
  small.pacer.push("x".repeat(20)); big.pacer.push("x".repeat(2000));
  small.tick(); big.tick();
  assert.ok(big.pacer.text.length > small.pacer.text.length * 5);
});

test("finish drains the buffer and calls back; cancel discards it", () => {
  const h = harness(true);
  let done = false;
  h.pacer.push("y".repeat(300));
  h.pacer.finish(() => { done = true; });
  for (let i = 0; i < 100 && !done; i++) h.tick();
  assert.ok(done && h.pacer.text.length === 300);

  const c = harness(true);
  let called = false;
  c.pacer.push("z".repeat(300)); c.pacer.finish(() => { called = true; }); c.pacer.cancel();
  assert.equal(called, false); assert.equal(c.hasFrame(), false);
});

test("gapStdDev: even gaps are 0, jumpy gaps are large", () => {
  assert.equal(gapStdDev([0, 16, 32, 48, 64]), 0);
  assert.ok(gapStdDev([0, 5, 6, 200, 201, 400]) > 50);
});
