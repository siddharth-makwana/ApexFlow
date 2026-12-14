// One voice call: microphone -> 16 kHz PCM over a WebSocket -> spoken answer played back in order, with barge-in.
import { authFetch } from "./auth";
import { BargeInDetector, Downsampler, TurnGate, parseAudioFrame, rms } from "./voicePcm";

const API_BASE: string = import.meta.env?.VITE_API_BASE_URL ?? "";

export type VoiceState = "idle" | "connecting" | "listening" | "thinking" | "speaking" | "error";

export interface TurnMetrics {
  turn: number;
  cancelled: boolean;
  error: string | null;
  endpoint_wait_ms: number | null;
  stt_ms: number | null;
  to_first_token_ms: number | null;
  tts_first_chunk_ms: number | null;
  eos_to_first_audio_ms: number | null;
  barge_in_stop_ms: number | null;
}

export interface VoiceHandlers {
  onState(state: VoiceState): void;
  onTranscript(turn: number, text: string): void;
  onSentence(turn: number, text: string): void;
  onTurnEnd(m: TurnMetrics): void;
  onError(code: string, message?: string): void;
}

export interface VoiceOptions {
  stt?: string;
  privateMode?: boolean;
  strategy?: string;
}

function wsUrl(ticket: string): string {
  const base = API_BASE ? new URL(API_BASE, window.location.href) : new URL(window.location.href);
  const proto = base.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${base.host}/ws/voice?ticket=${encodeURIComponent(ticket)}`;
}

export class VoiceClient {
  private ws: WebSocket | null = null;
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private sources = new Set<AudioBufferSourceNode>();
  private nextTime = 0;
  private ttsRate = 22050;
  private gate = new TurnGate();
  private barge = new BargeInDetector();
  private latestTurn = 0;
  private state: VoiceState = "idle";

  private readonly h: VoiceHandlers;
  constructor(h: VoiceHandlers) {
    this.h = h;
  }

  private set(state: VoiceState) {
    if (state !== this.state) {
      this.state = state;
      this.h.onState(state);
    }
  }

  async start(opts: VoiceOptions = {}): Promise<void> {
    this.set("connecting");
    try {
      const r = await authFetch(`${API_BASE}/api/voice/ticket`, { method: "POST" });
      if (!r.ok) throw new Error(r.status === 429 ? "Too many calls, wait a minute" : `ticket refused (${r.status})`);
      const { ticket } = (await r.json()) as { ticket: string };
      // Echo cancellation matters: without it the speaker's own voice comes back through the mic and cancels the answer.
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      this.ctx = new AudioContext();
      await this.ctx.audioWorklet.addModule("/voice-worklet.js");
      const src = this.ctx.createMediaStreamSource(this.stream);
      this.node = new AudioWorkletNode(this.ctx, "capture-processor");
      src.connect(this.node);
      const down = new Downsampler(this.ctx.sampleRate);
      const blockMs = 20;
      this.node.port.onmessage = (e: MessageEvent<Float32Array<ArrayBuffer>>) => {
        const ws = this.ws;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const pcm = down.push(e.data);
        if (pcm.length) ws.send(pcm);
        if (this.barge.feed(rms(e.data), blockMs, this.sources.size > 0)) this.bargeIn("local");
      };
      await new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(wsUrl(ticket));
        ws.binaryType = "arraybuffer";
        ws.onerror = () => reject(new Error("could not open the voice connection"));
        ws.onmessage = (ev) => {
          if (typeof ev.data === "string") {
            const msg = JSON.parse(ev.data);
            if (msg.type === "ready") {
              this.ttsRate = msg.tts_rate ?? 22050;
              if (opts.stt || opts.privateMode || opts.strategy) ws.send(JSON.stringify({ type: "config", stt: opts.stt, private: !!opts.privateMode, strategy: opts.strategy }));
              this.set("listening");
              resolve();
            } else if (this.handle(msg)) {
              reject(new Error(msg.code));
            }
          } else {
            this.play(ev.data as ArrayBuffer);
          }
        };
        ws.onclose = () => this.stop();
        this.ws = ws;
      });
    } catch (e) {
      this.h.onError("start_failed", e instanceof Error ? e.message : String(e));
      this.stop("error");
    }
  }

  /** Returns true when the message was a fatal error. */
  private handle(msg: any): boolean {
    switch (msg.type) {
      case "speech_start":
        break;
      case "thinking":
        this.latestTurn = msg.turn;
        this.set("thinking");
        break;
      case "transcript":
        this.h.onTranscript(msg.turn, msg.text);
        break;
      case "sentence":
        this.h.onSentence(msg.turn, msg.text);
        this.set("speaking");
        break;
      case "barge_in_ack":
        this.stopPlayback(msg.turn);
        break;
      case "turn_end":
        this.h.onTurnEnd(msg.metrics as TurnMetrics);
        if (this.sources.size === 0) this.set("listening");
        break;
      case "error":
        this.h.onError(msg.code, msg.message);
        return ["bad_ticket", "busy", "already_in_call", "origin_not_allowed", "call_too_long", "frame_too_large"].includes(msg.code);
    }
    return false;
  }

  private play(buf: ArrayBuffer): void {
    const frame = parseAudioFrame(buf);
    const ctx = this.ctx;
    if (!frame || !ctx || !this.gate.allows(frame.turn)) return;
    const ab = ctx.createBuffer(1, frame.samples.length, this.ttsRate);
    ab.getChannelData(0).set(frame.samples);
    const node = ctx.createBufferSource();
    node.buffer = ab;
    node.connect(ctx.destination);
    const at = Math.max(ctx.currentTime + 0.02, this.nextTime); // back to back: sentences play in the order they arrive
    node.start(at);
    this.nextTime = at + ab.duration;
    this.sources.add(node);
    node.onended = () => {
      this.sources.delete(node);
      if (this.sources.size === 0 && this.state === "speaking") this.set("listening");
    };
  }

  private stopPlayback(turn: number): void {
    this.gate.cancel(turn);
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* already ended */
      }
    }
    this.sources.clear();
    this.nextTime = 0;
    this.set("listening");
  }

  /** The user is talking over the answer: silence the speaker NOW, then tell the server to stop generating. */
  bargeIn(_source: "local" | "button"): void {
    this.stopPlayback(this.latestTurn);
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "barge_in" }));
  }

  stop(next: VoiceState = "idle"): void {
    this.node?.port.close();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "end" }));
      } catch {
        /* closing */
      }
      this.ws.close();
    }
    void this.ctx?.close();
    this.ws = this.ctx = this.node = this.stream = null;
    this.sources.clear();
    this.set(next);
  }
}
