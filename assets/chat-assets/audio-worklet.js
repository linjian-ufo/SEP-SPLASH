// Send mono signed PCM every 100 ms. Browser-native resampling normally
// supplies 16 kHz. The fractional box integrator handles other device rates
// without dropping samples at block boundaries (including 44.1 kHz).
class DirectPcm extends AudioWorkletProcessor {
  constructor() {
    super();
    this.enabled = false;
    this.buffer = new Int16Array(1600);
    this.used = this.area = this.filled = 0;
    this.ratio = sampleRate / 16000;
    this.port.onmessage = ({data}) => {
      if (data === 'start') this.enabled = true;
      if (data === 'finish') {
        this.enabled = false;
        if (this.filled > 1e-6) this.write(this.area / this.filled);
        if (this.used) this.send();
        this.port.postMessage('finished');
      }
    };
  }
  send() {
    const chunk = this.used === this.buffer.length ? this.buffer : this.buffer.slice(0, this.used);
    this.port.postMessage(chunk.buffer, [chunk.buffer]);
    this.buffer = new Int16Array(1600);
    this.used = 0;
  }
  write(value) {
    this.buffer[this.used++] = Math.max(-32768, Math.min(32767, Math.round(value * 32768)));
    if (this.used === this.buffer.length) this.send();
  }
  process(inputs) {
    // Outputs remain silent. Microphone or desktop sound never loops back.
    const channels = inputs[0];
    if (!this.enabled || !channels.length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      let x = 0;
      for (const channel of channels) x += channel[i];
      x /= channels.length;
      if (this.ratio === 1) { this.write(x); continue; }
      let left = 1;
      while (left > 1e-8) {
        const part = Math.min(this.ratio - this.filled, left);
        this.area += x * part;
        this.filled += part;
        left -= part;
        if (this.filled + 1e-8 >= this.ratio) {
          this.write(this.area / this.ratio);
          this.filled = this.area = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('splash-direct-pcm', DirectPcm);
