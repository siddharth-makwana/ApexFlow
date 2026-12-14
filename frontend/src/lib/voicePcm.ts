// Pure helpers for the voice client (no DOM), so they run under the node test runner.

/** Resample mono float audio to 16 kHz with a box filter on the way down (enough for speech) and linear interpolation. */
export class Downsampler {
  private carry: number[] = [];
  private pos = 0; // fractional read position into carry
  private readonly inRate: number;
  private readonly outRate: number;
  constructor(inRate: number, outRate = 16000) {
    this.inRate = inRate;
    this.outRate = outRate;
  }

  push(input: Float32Array): Int16Array {
    for (let i = 0; i < input.length; i++) this.carry.push(input[i]);
    const ratio = this.inRate / this.outRate;
    const out: number[] = [];
    while (this.pos + ratio <= this.carry.length) {
      const start = Math.floor(this.pos);
      const end = Math.floor(this.pos + ratio);
      let sum = 0;
      let n = 0;
      for (let i = start; i < Math.max(end, start + 1); i++) {
        sum += this.carry[i];
        n++;
      }
      out.push(sum / n);
      this.pos += ratio;
    }
    const drop = Math.floor(this.pos);
    if (drop > 0) {
      this.carry.splice(0, drop);
      this.pos -= drop;
    }
    const pcm = new Int16Array(out.length);
    for (let i = 0; i < out.length; i++) {
      const v = Math.max(-1, Math.min(1, out[i]));
      pcm[i] = v < 0 ? v * 32768 : v * 32767;
    }
    return pcm;
  }
}

export interface AudioFrame {
  turn: number;
  index: number;
  samples: Float32Array;
}

/** Server audio frame: 8-byte header (turn uint32, sentence index uint32, big endian) + 16-bit little-endian mono PCM. */
export function parseAudioFrame(buf: ArrayBuffer): AudioFrame | null {
  if (buf.byteLength <= 8) return null;
  const view = new DataView(buf);
  const turn = view.getUint32(0, false);
  const index = view.getUint32(4, false);
  const count = Math.floor((buf.byteLength - 8) / 2);
  const samples = new Float32Array(count);
  for (let i = 0; i < count; i++) samples[i] = view.getInt16(8 + i * 2, true) / 32768;
  return { turn, index, samples };
}

export function rms(block: Float32Array): number {
  let s = 0;
  for (let i = 0; i < block.length; i++) s += block[i] * block[i];
  return Math.sqrt(s / Math.max(1, block.length));
}

/** Decides when the user is talking over the answer: loud for `needMs` in a row while audio is playing. */
export class BargeInDetector {
  private loudMs = 0;
  private readonly threshold: number;
  private readonly needMs: number;
  constructor(threshold = 0.06, needMs = 120) {
    this.threshold = threshold;
    this.needMs = needMs;
  }
  feed(level: number, blockMs: number, playing: boolean): boolean {
    if (!playing || level < this.threshold) {
      this.loudMs = 0;
      return false;
    }
    this.loudMs += blockMs;
    if (this.loudMs >= this.needMs) {
      this.loudMs = 0;
      return true;
    }
    return false;
  }
}

/** Tracks which turn's audio may be played. After a barge-in everything up to and including that turn is dropped. */
export class TurnGate {
  private cancelledUpTo = 0;
  cancel(turn: number): void {
    this.cancelledUpTo = Math.max(this.cancelledUpTo, turn);
  }
  allows(turn: number): boolean {
    return turn > this.cancelledUpTo;
  }
}
