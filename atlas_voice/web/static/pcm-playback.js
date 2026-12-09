// Schedule mono, little-endian PCM16 on one audio clock. Each block starts
// exactly where the previous block ends while the server keeps up.
export class PcmPlayback {
  constructor(context, destination, onDrained) {
    this.context = context;
    this.destination = destination;
    this.onDrained = onDrained;
    this.sources = new Set();
    this.nextTime = 0;
    this.sequence = -1;
  }

  enqueue(encoded, sampleRate, sequence) {
    if (!Number.isInteger(sequence) || sequence < 0) throw new Error('Invalid audio sequence');
    if (sequence <= this.sequence) return null;
    if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 96000) {
      throw new Error('Invalid audio sample rate');
    }
    const bytes = atob(encoded);
    if (!bytes.length || bytes.length % 2) throw new Error('Incomplete PCM sample');
    const buffer = this.context.createBuffer(1, bytes.length / 2, sampleRate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) {
      const value = bytes.charCodeAt(2 * i) | (bytes.charCodeAt(2 * i + 1) << 8);
      samples[i] = (value < 32768 ? value : value - 65536) / 32768;
    }

    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.destination);
    // A short lead absorbs arrival jitter in the first few blocks.
    const now = this.context.currentTime;
    const start = this.nextTime > now ? this.nextTime : now + 0.025;
    source.start(start);
    this.nextTime = start + buffer.duration;
    this.sequence = sequence;
    this.sources.add(source);
    source.onended = () => {
      source.disconnect();
      this.sources.delete(source);
      if (!this.sources.size) this.onDrained();
    };
    return start;
  }

  stop() {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    this.sources.clear();
    this.nextTime = 0;
    this.sequence = -1;
  }
}
