// Gapless playback of streamed reply audio, with ducking, instant stop, and an exact
// count of how much of each reply the listener has heard.

type Report = (id: number, state: "playing" | "ended" | "stopped", playedMs: number) => void;
type Scheduled = { node: AudioBufferSourceNode; start: number; duration: number };

const DUCKED = 0.2;
const LEAD = 0.03; // seconds of slack when audio arrives after the previous piece ran out

export class Player {
  readonly ctx: AudioContext;
  private gain: GainNode;
  private id = 0;
  private queue: Scheduled[] = [];
  private nextTime = 0;
  private finished = false;
  private cancelled = new Set<number>();
  private timer: number | undefined;
  /** performance.now() at which the current reply's first sample reaches the speakers. */
  firstSoundAt: number | null = null;

  constructor(
    private rate: number,
    private report: Report,
    private onFirstSound: (id: number, at: number) => void,
  ) {
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    this.gain = this.ctx.createGain();
    this.gain.connect(this.ctx.destination);
  }

  get playing(): boolean {
    return this.queue.length > 0 && this.ctx.currentTime < this.nextTime;
  }

  push(id: number, pcm: Int16Array): void {
    if (this.cancelled.has(id) || id < this.id) return;
    if (id !== this.id) this.begin(id);
    const buffer = this.ctx.createBuffer(1, pcm.length, this.rate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;
    const node = this.ctx.createBufferSource();
    node.buffer = buffer;
    node.connect(this.gain);
    const start = Math.max(this.nextTime, this.ctx.currentTime + LEAD);
    node.start(start);
    if (this.queue.length === 0) {
      const at = performance.now() + (start - this.ctx.currentTime + (this.ctx.outputLatency || 0)) * 1000;
      this.firstSoundAt = at;
      this.onFirstSound(id, at);
      this.report(id, "playing", 0);
      this.timer = window.setInterval(() => this.tick(), 250);
    }
    this.queue.push({ node, start, duration: buffer.duration });
    this.nextTime = start + buffer.duration;
  }

  /** The server has sent everything for this reply; report "ended" once it has played. */
  finish(id: number): void {
    if (id === this.id) this.finished = true;
    this.tick();
  }

  stop(id = this.id): void {
    this.cancelled.add(id);
    if (id !== this.id) return;
    const played = this.playedMs();
    for (const s of this.queue) s.node.stop();
    if (this.queue.length) this.report(id, "stopped", played);
    this.reset();
  }

  duck(on: boolean): void {
    const t = this.ctx.currentTime;
    this.gain.gain.cancelScheduledValues(t);
    this.gain.gain.setTargetAtTime(on ? DUCKED : 1, t, on ? 0.02 : 0.08);
  }

  private begin(id: number): void {
    if (this.queue.length) this.stop(this.id);
    this.reset();
    this.id = id;
    this.duck(false);
  }

  private reset(): void {
    window.clearInterval(this.timer);
    this.queue = [];
    this.finished = false;
    this.nextTime = 0;
    this.firstSoundAt = null;
  }

  private playedMs(): number {
    const now = this.ctx.currentTime;
    let ms = 0;
    for (const s of this.queue) ms += Math.min(Math.max(now - s.start, 0), s.duration) * 1000;
    return ms;
  }

  private tick(): void {
    if (!this.queue.length) return;
    const played = this.playedMs();
    if (this.finished && this.ctx.currentTime >= this.nextTime) {
      this.report(this.id, "ended", played);
      this.reset();
    } else {
      this.report(this.id, "playing", played);
    }
  }
}
