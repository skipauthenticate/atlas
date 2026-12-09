# Local voice response time on a Mac

Atlas returned the first playable speech samples **199 ms after a manual turn ended** in the median trial.
With automatic turn detection, the median was **700 ms**. The automatic detector waited for 420 ms of silence.
Each measurement includes speech recognition, a real chat model reply and speech synthesis.

## Results

The client used a fresh Atlas WebSocket for each trial. Each row contains three runs of each of three short English
questions. The table gives medians in milliseconds. The last column gives the fastest and slowest trials.

| Turn ending | Recognition | Reply audio | Transcript | First text | First audio | First audio range |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Manual | Moonshine Base | PCM stream | 41 | 91 | **199** | 188–216 |
| Manual | Moonshine Base | WAV file | 43 | 92 | **256** | 239–285 |
| Automatic | Moonshine Base | PCM stream | 494 | 560 | **700** | 632–937 |
| Automatic | Moonshine Base | WAV file | 491 | 551 | **723** | 690–762 |
| Automatic | Moonshine Medium Streaming | PCM stream | 524 | 583 | **695** | 636–899 |

PCM is raw sample data. The speech service returned mono 16-bit samples at 24 kHz. WAV is a file that contains the
samples and their format. In the WAV trials, the first audio event held a complete spoken phrase.

All 45 measured transcripts matched the words in the three questions. The replies correctly named Tokyo, 60 minutes,
and liquid water. Atlas completed each of the 45 turns without a premature turn ending. These were clean, synthetic
recordings of three distinct questions. The sample is too small to estimate speech accuracy in general.

Three extra sound checks used the automatic detector. It ignored one second of silence. It also ignored a 100 ms tone.
A 220 ms tone at 300 Hz started a turn and caused Atlas to commit it. A sustained sound above the energy threshold
can trigger the detector without speech. Both test tones had a root mean square amplitude of about 1,000 on a signed
16-bit scale. Each tone ended with one second of silence.

## Measurement method

- **Computer.** Apple M3 Pro, 12 CPU cores, 36 GB unified memory, macOS 26.6.2. The three inference stages ran locally.
- **Chat.** Qwen3.5-2B Q4_K_M ran with Metal in llama.cpp build 11429 (`d81235049`). It used a 4,096-token
  context, one request slot and reasoning off. The source file was 1,280,835,840 bytes.
  [Model card](https://huggingface.co/Qwen/Qwen3.5-2B) · [Exact model revision](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf)
- **Speech.** Moonshine Base processed the recording at the end of the turn. Torch's HTTP audio relay connected
  Atlas to the local speech service. In the Medium trials, Atlas sent microphone frames directly to Moonshine
  Medium Streaming while the input played. All ten Medium sessions, including the warm-up, recorded
  `streaming_stt` as the recognition provider. Phonon 31M generated the replies in all trials.
  [Speech model files and checksums](../voice/download.py)
- **Manual turn ending.** The client sent a complete recording and then committed the input. The clock started
  immediately before the commit. The client recorded the arrival time of the first audio event with playable samples.
- **Automatic turn ending.** The client sent 20 ms microphone frames at their original rate. It sent silence after
  the last frame above the server's sound-energy threshold. The clock started when it sent that last voiced frame.
  Atlas used a threshold of 500, a minimum of 160 ms of speech and 420 ms of silence. A preliminary run with a
  600 ms silence setting and a 200 ms speech minimum gave a median of 825 ms with Base and streamed PCM.
- **Scope.** Each run kept the three models loaded. A separate warm-up question preceded each group. The test
  stops its first-audio clock at client receipt. Speaker playback, microphone hardware and commercial voice
  services require separate measurements.
  [All individual trials](local-voice-mac.json)

## Torch on the Jetson

In a separate hands-free test, Atlas received its first speech samples **1,483 ms after the last voiced input
frame**. The Mac ran Moonshine Base and Phonon 31M. An NVIDIA Jetson AGX Orin Developer Kit running Jetson Linux
R39.2.1 served the chat model `Qwen4-35B-A3B-UD-Q6_K_XL` through the existing Torch service.

| Event | Time from the end of speech |
| --- | ---: |
| Atlas committed the turn | 422 ms |
| Client received the transcript | 516 ms |
| Client received the first text | 1,319 ms |
| Client received the first playable PCM samples | **1,483 ms** |
| Client received the completed reply event | 2,524 ms |

Moonshine transcribed “What is the capital of Japan?” correctly. Torch began its answer with “The capital of Japan
is Tokyo.” The client used the same synthetic recording and 420 ms silence setting as the Mac tests. This single
trial included the private network connection between the two devices. The test sent no warm-up request.

## Repeat the test

1. Start Atlas with a local chat endpoint and the speech models you want to test. The benchmark creates normal
   conversation records. Use a separate `ATLAS_VOICE_DATA_DIR` to keep the test conversations together.
2. Prepare one mono 16-bit WAV recording for each question. On this Mac, the following commands created the
   synthetic inputs at 24 kHz.

   ```sh
   say -v Samantha -r 175 -o capital.wav --file-format=WAVE --data-format=LEI16@24000 'What is the capital of Japan?'
   say -v Daniel -r 170 -o clock.wav --file-format=WAVE --data-format=LEI16@24000 'How many minutes are in an hour?'
   say -v Samantha -r 180 -o ice.wav --file-format=WAVE --data-format=LEI16@24000 'What does ice become when it melts?'
   say -v Daniel -r 170 -o warmup.wav --file-format=WAVE --data-format=LEI16@24000 'Say hello.'
   ```

3. Run the client from the Atlas repository. Set `--url` to the address of your Atlas server.

   ```sh
   python benchmarks/measure_voice_turns.py --url http://127.0.0.1:8787 \
     --mode hands-free --format pcm16 --warmup warmup.wav --repeats 3 capital.wav clock.wav ice.wav
   ```

4. Select `--mode manual` to measure from an explicit commit. Select `--format wav` to measure a complete
   spoken phrase. The client prints the transcript, the reply and the timings for each trial as JSON.
