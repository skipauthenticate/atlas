// Microphone capture with speech detection in the browser (Silero VAD on WebAssembly).
// Every 32 ms frame goes to the server; speech start and end are sent as events.

import type { MicVAD } from "@ricky0123/vad-web";

export type MicHandlers = {
  frame: (pcm: ArrayBuffer) => void;
  speechStart: () => void;
  /** Silence began mid-speech; the detector hasn't decided it is the end yet. */
  speechPause: () => void;
  speechResume: () => void;
  speechEnd: () => void;
  level: (rms: number) => void;
};

export type Mic = { stop: () => Promise<void>; setMuted: (muted: boolean) => void; pushToTalk: (down: boolean) => void };

export async function startMic(on: MicHandlers): Promise<Mic> {
  const { MicVAD } = await import("@ricky0123/vad-web"); // loaded on the first call, not with the page
  let muted = false;
  let manual = false; // push-to-talk holds the turn open regardless of the detector
  let inSpeech = false;
  let paused = false;
  let quiet = 0; // silent frames in a row
  let voiced = 0; // speech frames in this stretch

  const start = () => {
    if (!inSpeech) {
      inSpeech = true;
      paused = false;
      quiet = voiced = 0;
      on.speechStart();
    }
  };
  const end = () => {
    if (inSpeech) {
      inSpeech = false;
      on.speechEnd();
    }
  };
  // Three silent frames (~96 ms) after real speech: likely the end, so the server starts a
  // reply now and has it ready when the detector confirms the pause 250 ms in.
  const track = (p: number) => {
    if (!inSpeech || manual) return;
    if (p >= 0.6) {
      voiced++;
      quiet = 0;
      if (paused) {
        paused = false;
        on.speechResume();
      }
    } else if (p < 0.45 && ++quiet === 3 && voiced >= 6 && !paused) {
      paused = true;
      on.speechPause();
    }
  };

  const vad: MicVAD = await MicVAD.new({
    model: "v5",
    baseAssetPath: "/vad/",
    onnxWASMBasePath: "/vad/",
    positiveSpeechThreshold: 0.6,
    negativeSpeechThreshold: 0.45,
    redemptionMs: 250, // the pause that ends a stretch of speech; the server decides if the turn is over
    minSpeechMs: 160,
    preSpeechPadMs: 0, // the server keeps its own 300 ms of audio from before speech start
    getStream: () =>
      navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      }),
    onFrameProcessed: (probs, frame) => {
      track(probs.isSpeech);
      let sum = 0;
      const pcm = new Int16Array(frame.length);
      for (let i = 0; i < frame.length; i++) {
        const x = Math.max(-1, Math.min(1, frame[i]));
        sum += x * x;
        pcm[i] = x * 32767;
      }
      on.level(muted && !manual ? 0 : Math.sqrt(sum / frame.length));
      if (!muted || manual) on.frame(pcm.buffer);
    },
    onSpeechStart: () => {
      if (!muted && !manual) start();
    },
    onVADMisfire: () => {
      if (!manual) end();
    },
    onSpeechEnd: () => {
      if (!manual) end();
    },
  });
  await vad.start();

  return {
    stop: async () => {
      end();
      await vad.destroy();
    },
    setMuted: (m) => {
      muted = m;
      if (m && !manual) end();
    },
    pushToTalk: (down) => {
      manual = down;
      if (down) start();
      else end();
    },
  };
}
