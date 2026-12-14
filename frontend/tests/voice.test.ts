import assert from "node:assert/strict";
import { test } from "node:test";
import { BargeInDetector, Downsampler, TurnGate, parseAudioFrame, rms } from "../src/lib/voicePcm.ts";

function sine(rate: number, seconds: number, hz = 440, amp = 0.5): Float32Array {
  const out = new Float32Array(Math.round(rate * seconds));
  for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * hz * i) / rate);
  return out;
}

test("48 kHz input becomes 16 kHz 16-bit output of one third the length, in any chunking", () => {
  const input = sine(48000, 1);
  const d = new Downsampler(48000);
  let total = 0;
  const parts: Int16Array[] = [];
  for (let i = 0; i < input.length; i += 960) {
    const p = d.push(input.slice(i, i + 960));
    total += p.length;
    parts.push(p);
  }
  assert.ok(Math.abs(total - 16000) <= 2, `got ${total}`);
  const peak = Math.max(...parts.flatMap((p) => Array.from(p)));
  assert.ok(peak > 14000 && peak < 16500, `peak ${peak} should be ~0.5 of full scale`);
});

test("44.1 kHz input also lands on 16 kHz", () => {
  const d = new Downsampler(44100);
  const out = d.push(sine(44100, 1));
  assert.ok(Math.abs(out.length - 16000) <= 2);
});

test("an audio frame is parsed with its turn id, sentence index and samples", () => {
  const buf = new ArrayBuffer(8 + 6);
  const v = new DataView(buf);
  v.setUint32(0, 7, false);
  v.setUint32(4, 2, false);
  v.setInt16(8, 16384, true);
  v.setInt16(10, -16384, true);
  v.setInt16(12, 0, true);
  const f = parseAudioFrame(buf)!;
  assert.equal(f.turn, 7);
  assert.equal(f.index, 2);
  assert.deepEqual(Array.from(f.samples), [0.5, -0.5, 0]);
  assert.equal(parseAudioFrame(new ArrayBuffer(8)), null);
});

test("barge-in needs sustained loud input while audio is playing", () => {
  const b = new BargeInDetector(0.06, 120);
  assert.equal(b.feed(0.5, 20, false), false); // nothing playing: not a barge-in
  let fired = 0;
  for (let i = 0; i < 5; i++) fired += b.feed(0.2, 20, true) ? 1 : 0;
  assert.equal(fired, 0);
  assert.equal(b.feed(0.2, 20, true), true); // sixth 20 ms block reaches 120 ms
  assert.equal(b.feed(0.01, 20, true), false);
  for (let i = 0; i < 4; i++) b.feed(0.2, 20, true);
  b.feed(0.0, 20, true); // a quiet block resets the run
  assert.equal(b.feed(0.2, 20, true), false);
});

test("after a barge-in the cancelled turn's late frames are dropped but the next turn plays", () => {
  const g = new TurnGate();
  assert.equal(g.allows(3), true);
  g.cancel(3);
  assert.equal(g.allows(3), false);
  assert.equal(g.allows(2), false);
  assert.equal(g.allows(4), true);
});

test("rms of silence is zero and of a half-scale sine is about 0.35", () => {
  assert.equal(rms(new Float32Array(100)), 0);
  assert.ok(Math.abs(rms(sine(16000, 1)) - 0.354) < 0.01);
});
