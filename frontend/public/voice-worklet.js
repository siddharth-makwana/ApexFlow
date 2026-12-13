// Microphone capture off the main thread. Posts ~20 ms Float32 blocks; resampling to 16 kHz and 16-bit conversion happen in
// src/lib/voicePcm.ts (so they are unit-tested). Loaded with audioContext.audioWorklet.addModule("/voice-worklet.js").
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(0);
    this.block = Math.round(sampleRate * 0.02);
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      const merged = new Float32Array(this.buf.length + ch.length);
      merged.set(this.buf);
      merged.set(ch, this.buf.length);
      this.buf = merged;
      while (this.buf.length >= this.block) {
        const out = this.buf.slice(0, this.block);
        this.buf = this.buf.slice(this.block);
        this.port.postMessage(out, [out.buffer]);
      }
    }
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
