// Give the page a prerecorded microphone. No call can reach a hardware input.
(() => {
  let capture, destination, silence;
  let microphoneRequests = 0;
  const events = [];
  const scheduled = new Map();
  const inputSources = new WeakSet();
  let stoppedSources = 0;
  const now = () => Math.round(performance.now());
  const remaining = () => Math.round(1000 * Math.max(0, ...Array.from(
    scheduled, ([source, end]) => end - source.context.currentTime)));
  const net = (direction, message) => {
    const event = JSON.parse(message);
    if (['input_audio_buffer.append', 'input_audio_buffer.appended', 'response.text.delta', 'response.audio.delta'].includes(event.type)) return;
    events.push({
      direction, type: event.type, at: now(), queued_ms: remaining(),
      id: event.response_id || event.response?.id || event.overlap_response_id,
      text: event.text, reason: event.reason, timeout_ms: event.timeout_ms,
      turn_mode: event.session?.turn_mode, error: event.error?.message,
    });
  };
  const Socket = window.WebSocket;
  window.WebSocket = class extends Socket {
    constructor(...params) {
      super(...params);
      this.addEventListener('message', event => net('received', event.data));
    }
    send(data) {
      net('sent', data);
      return super.send(data);
    }
  };
  Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {value: async () => {
    microphoneRequests++;
    capture = new AudioContext();
    destination = capture.createMediaStreamDestination();
    silence = capture.createConstantSource();
    silence.offset.value = 0;
    silence.connect(destination);
    silence.start();
    await capture.resume();
    return destination.stream;
  }});
  const target = AudioParam.prototype.setTargetAtTime;
  AudioParam.prototype.setTargetAtTime = function (value, ...args) {
    events.push({direction: 'browser', type: 'gain.target', value, at: now()});
    return target.call(this, value, ...args);
  };
  const start = AudioBufferSourceNode.prototype.start;
  const stop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.start = function (when = 0, ...args) {
    if (this.buffer && !inputSources.has(this)) {
      scheduled.set(this, Math.max(when, this.context.currentTime) + this.buffer.duration);
      this.addEventListener('ended', () => scheduled.delete(this), {once: true});
    }
    return start.call(this, when, ...args);
  };
  AudioBufferSourceNode.prototype.stop = function (...args) {
    if (scheduled.delete(this)) stoppedSources++;
    return stop.apply(this, args);
  };
  window.callProbe = {
    events,
    status: () => ({queued_ms: remaining(), stopped_sources: stoppedSources,
                    microphone_requests: microphoneRequests,
                    state: document.querySelector('[data-voice-stage]')?.dataset.voiceState}),
    speak: async encoded => {
      if (!capture) throw new Error('The page has not opened its microphone.');
      const buffer = await capture.decodeAudioData(Uint8Array.from(atob(encoded),
        char => char.charCodeAt(0)).buffer);
      const source = capture.createBufferSource();
      inputSources.add(source);
      source.buffer = buffer;
      source.connect(destination);
      const onset = {at: now(), queued_ms: remaining(), event_index: events.length};
      const done = new Promise(resolve => source.onended = resolve);
      source.start();
      await done;
      source.disconnect();
      return {...onset, end_at: now()};
    },
  };
})();
