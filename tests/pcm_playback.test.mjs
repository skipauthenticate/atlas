import assert from 'node:assert/strict';
import test from 'node:test';
import { PcmPlayback } from '../atlas_voice/web/static/pcm-playback.js';

function audioClock() {
  const sources = [];
  return {
    currentTime: 4,
    sources,
    createBuffer: (_, length, rate) => {
      const samples = new Float32Array(length);
      return { duration: length / rate, getChannelData: () => samples };
    },
    createBufferSource() {
      const source = {
        connect() {},
        disconnect() {},
        start(when) { this.startTime = when; },
        stop() { this.stopped = true; },
      };
      sources.push(source);
      return source;
    },
  };
}

test('PCM blocks decode at the announced rate and share one playback clock', () => {
  const context = audioClock();
  let drained = 0;
  const output = new PcmPlayback(context, {}, () => { drained++; });
  const encoded = Buffer.from([0, 128, 255, 127, 0, 0]).toString('base64');
  const first = output.enqueue(encoded, 24000, 0);
  assert.ok(first > context.currentTime);
  assert.equal(output.enqueue(encoded, 24000, 1), first + 3 / 24000);
  assert.equal(output.enqueue(encoded, 24000, 1), null);
  assert.deepEqual([...context.sources[0].buffer.getChannelData()], [-1, 32767 / 32768, 0]);
  context.sources[0].onended();
  assert.equal(drained, 0);
  context.sources[1].onended();
  assert.equal(drained, 1);
});

test('stopping a turn removes scheduled audio and accepts the next sequence', () => {
  const context = audioClock();
  const output = new PcmPlayback(context, {}, () => assert.fail('cancelled audio ended'));
  for (let i = 0; i < 3; i++) output.enqueue('AAA=', 16000, i);
  output.stop();
  assert.equal(output.sources.size, 0);
  assert.ok(context.sources.every(source => source.stopped && source.onended === null));
  context.currentTime += 1;
  assert.ok(output.enqueue('AAA=', 24000, 0) > context.currentTime);
  assert.throws(() => output.enqueue('AA==', 24000, 1), /Incomplete/);
  assert.throws(() => output.enqueue('AAA=', 0, 1), /sample rate/);
});
