// Frame pacer: tokens arrive in bursts (network + model jitter). Buffer them and reveal text on
// requestAnimationFrame at a steady rate that speeds up as the backlog grows, so the screen
// updates evenly instead of in jumps. Toggleable, so smoothness can be measured paced vs unpaced.

export interface PacerOptions {
  enabled: boolean;
  onText: (shown: string) => void;
  /** characters per second when there is no backlog */
  baseRate?: number;
  /** extra chars/sec per buffered char: drains a backlog of N chars in about 1/backlogGain s */
  backlogGain?: number;
  raf?: (cb: (t: number) => void) => number;
  cancelRaf?: (id: number) => void;
  now?: () => number;
}

export class FramePacer {
  private target = "";
  private shown = 0;
  private carry = 0;
  private last = 0;
  private rafId: number | null = null;
  private draining = false;
  private onDrained: (() => void) | null = null;
  private readonly opts: Required<PacerOptions>;

  constructor(opts: PacerOptions) {
    this.opts = {
      baseRate: 90,
      backlogGain: 4,
      raf: (cb) => requestAnimationFrame(cb),
      cancelRaf: (id) => cancelAnimationFrame(id),
      now: () => performance.now(),
      ...opts,
    };
  }

  get text(): string {
    return this.target.slice(0, this.shown);
  }

  push(chunk: string): void {
    this.target += chunk;
    if (!this.opts.enabled) {
      this.shown = this.target.length;
      this.opts.onText(this.target);
      return;
    }
    this.schedule();
  }

  /** Reveal everything that is buffered, quickly, then call `cb`. */
  finish(cb: () => void): void {
    this.draining = true;
    if (!this.opts.enabled || this.shown >= this.target.length) {
      this.stop();
      cb();
      return;
    }
    this.onDrained = cb;
    this.schedule();
  }

  /** Stop button: discard what is still buffered. */
  cancel(): void {
    this.stop();
    this.onDrained = null;
  }

  private stop(): void {
    if (this.rafId !== null) this.opts.cancelRaf(this.rafId);
    this.rafId = null;
  }

  private schedule(): void {
    if (this.rafId !== null) return;
    this.last = this.opts.now();
    this.rafId = this.opts.raf((t) => this.frame(t));
  }

  private frame(_t: number): void {
    this.rafId = null;
    const now = this.opts.now();
    const dt = Math.max(0, (now - this.last) / 1000);
    this.last = now;
    const backlog = this.target.length - this.shown;
    // Once the stream is over, finish within ~250 ms regardless of backlog.
    const gain = this.draining ? Math.max(this.opts.backlogGain, 12) : this.opts.backlogGain;
    const rate = this.opts.baseRate + backlog * gain;
    this.carry += rate * dt;
    const n = Math.min(backlog, Math.floor(this.carry));
    if (n > 0) {
      this.carry -= n;
      this.shown += n;
      this.opts.onText(this.target.slice(0, this.shown));
    }
    if (this.shown < this.target.length) {
      this.schedule();
    } else if (this.onDrained) {
      const cb = this.onDrained;
      this.onDrained = null;
      cb();
    }
  }
}

/** Standard deviation of the gaps between consecutive timestamps (ms). */
export function gapStdDev(times: number[]): number {
  if (times.length < 3) return 0;
  const gaps = times.slice(1).map((t, i) => t - times[i]);
  const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length;
  const variance = gaps.reduce((a, b) => a + (b - mean) ** 2, 0) / gaps.length;
  return Math.sqrt(variance);
}
