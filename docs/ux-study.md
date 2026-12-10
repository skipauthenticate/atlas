# UX study: talking to a machine

This is the reasoning behind how Atlas looks and behaves. It covers what makes a voice conversation feel right, where voice assistants usually fail, and the decision Atlas made for each. Every section ends with what to check when changing that part.

## 1. What people expect from a conversation

People take turns with very little silence: in everyday talk, the gap between one speaker stopping and the next starting is usually a few hundred milliseconds. Longer gaps read as hesitation, confusion or a dropped line. Five habits carry most of how a conversation feels:

| Habit | What a person does | What a voice assistant must do |
| --- | --- | --- |
| Quick replies | Starts answering within a beat | Start audio fast, before the full answer is written |
| Pausing to think | Stops mid-sentence and goes on | Not jump in at every pause |
| Backchannels | Says "mm-hmm" or "right" while listening | Keep talking through them |
| Cutting in | Talks over the other person to correct or redirect | Stop at once, and remember what was actually heard |
| Short turns | Says one thing, then hands the floor back | Speak briefly; never read out lists or markup |

Most voice assistants get one of the first two wrong. With a long silence timeout they feel slow; with a short one they interrupt people who are thinking. Atlas uses three signals instead of one timeout (section 3).

**Check:** say a sentence with a pause in the middle ("set a timer for… ten minutes"). Atlas should wait, and the status should read "Go on…".

## 2. The moment-to-moment states

A person on a call needs to know, at a glance and from across the room, whether Atlas is listening, working or talking. Atlas has seven states. Each has its own word, color and motion, so no state depends on color alone:

| State | Word | Color | Orb motion | Meaning |
| --- | --- | --- | --- | --- |
| off | Ready. | gray | still | No microphone |
| starting | Starting… | teal | dashed rings turning | Waiting for microphone permission |
| listening | Listening. | teal | rings breathing slowly | Speak any time |
| hearing | Hearing you. | teal | terrain rises with your voice | Your words are arriving |
| waiting | Go on… | teal | three beats | You paused mid-thought; Atlas is holding off |
| thinking | Thinking. | teal | dashed rings turning | A reply is being prepared |
| speaking | Speaking. | vermilion | rings travel outward | Atlas is talking; talk to cut in |

Teal always means "your turn" and vermilion always means "Atlas's turn". The status text sits in an ARIA live region, so screen readers announce each change. Under reduced motion the orb stops moving and the words carry the state.

**Check:** with the call on, every state change above shows a new word in the status line.

## 3. Deciding when the user is done

Atlas combines three signals that arrive at different speeds:

1. **Speech detection in the browser** (Silero, about 1 ms per 32 ms frame). It notices silence almost at once and ends a stretch of speech after 250 ms of it.
2. **The words.** "Set a timer for" or "I was wondering" ends on an unfinished phrase. A stretch ending in "and", "the" or "because" is not a finished thought.
3. **Smart Turn**, an audio model that scores whether the speech *sounded* finished (falling pitch, the drawn-out last syllable).

The rule (`src/atlas/turns.py`): the transcript's cues win, then a confident model score below 0.35 means "mid-thought". Otherwise the turn is done. When Atlas waits, it waits longer the surer the model is that you aren't done: 600 ms to 2 s.

Waiting costs nothing in latency, because Atlas has already started the reply in the background (section 4). If you stay quiet, the prepared reply goes out the moment the wait ends. If you go on, it is thrown away.

**Check:** `tests/test_turns.py` holds the table of cases. Add a row for any phrase that misbehaves.

## 4. Latency: where the time goes and what Atlas does about it

From the last word to the first sound, a reply passes through these stages:

| Stage | Typical | What Atlas does |
| --- | --- | --- |
| Silence before speech counts as ended | 250 ms | Starts the reply 96 ms into the silence, on the words heard so far |
| Recognition after the last audio | 25-80 ms | Streams audio to the recognizer while you speak; only the last words remain |
| Model's first word | 200-400 ms | Keeps the system prompt identical across turns so the server reuses its cache; reads it once when the page opens |
| First phrase to speak | 20-250 ms | Speaks the first short phrase (12+ characters) as soon as it is complete; later phrases are sentence-sized |
| Synthesis of the first audio | 5-20 ms | Streams audio as it is made |
| Tool calls | 0.3-1.5 s | Plays a short filler ("Let me check.") from a cache while the tool runs |

**Speculation on the pause.** When the browser sees about 96 ms of silence after real speech, it tells Atlas. Atlas asks the recognizer for the text so far and starts the reply right away, holding its words and audio back. When the 250 ms pause confirms the end and the final text matches, the held reply is released with its audio already made. If you speak again, the reply is dropped. On the measured set this took the median from 581 ms to 411 ms (README).

The Latency panel shows each turn's stages, so a regression is visible during normal use, not only in a benchmark.

**Check:** `python scripts/call_check.py` before and after any change on this path.

## 5. Interruptions

When a person talks over a speaker, the speaker lowers their voice and listens. Atlas does the same:

1. **Duck at once.** The browser lowers Atlas's volume to 20% the moment it detects speech. That takes no network round trip.
2. **Decide by the words.** The live transcript decides. A stop word ("stop", "wait", "hold on") or three or more words that are not a backchannel stop the reply, without waiting for you to finish. "Mm-hmm", "yeah" or "right" restore the volume and Atlas goes on.
3. **Remember only what was heard.** The browser reports how much audio has played. Atlas trims its reply in the conversation to the words you heard, and marks the cut with "—". The model then knows you didn't hear the rest. The transcript shows the unheard words struck through, under the label "Cut off · kept what you heard".
4. **Ignore its own voice.** If the microphone picks up Atlas's own words past the browser's echo cancellation, the words match what Atlas just said and are ignored.
5. **Take back a reply nobody heard.** If you start talking again before a reply has made a sound, Atlas withdraws it and treats both parts as one turn.

**Check:** `tests/test_session.py` covers each case with fake providers.

## 6. Speaking style

The system prompt (`src/atlas/prompt.py`) asks for one to three spoken sentences, the answer first, no markdown, and numbers the way people say them. The chunker strips any markdown that slips through, so asterisks and link syntax are never read aloud. Tool results are summarized in a sentence, not read out.

## 7. The screen

The screen is a working surface for a call, not a chat log. Its layout follows from that:

- **The transcript is a script.** Speaker names sit in a narrow margin; Atlas's words are set in a reading serif at the largest size on the page, because they are the content. Your words are set smaller in the interface sans. While you speak, your words appear in italics with a teal cursor, so you can see you're being heard correctly before you finish.
- **The call dock stays put** at the bottom: orb, state, and at most three controls (mute, stop speaking, end). The composer sits below it, so typing is always one keystroke away (`/`).
- **The side panel holds state that outlives a sentence:** running timers with a live countdown, lists, and the Latency readout. It folds away on narrow screens.
- **History is in the sidebar** with the first thing you said as the title. A conversation reopens exactly as the model last saw it.
- **Errors say what to do.** "Atlas can't reach the speech service at http://127.0.0.1:8091. Start atlas-speech, or set ATLAS_SPEECH_URL. Typing still works." A blocked microphone gets instructions, not a stack trace.

## 8. Keyboard and access

| Key | Action |
| --- | --- |
| `C` | Start or end the call |
| `M` | Mute or unmute |
| Hold `Space` while muted | Talk (push to talk) |
| `Esc` | Stop Atlas speaking |
| `/` | Type a message |
| `Enter` | Send |

Every control is a real button with a label. Focus rings are drawn with the accent color on every interactive element. Text meets WCAG AA contrast in both themes. Motion follows `prefers-reduced-motion`. The transcript is a polite live region.

## 9. Known gaps

- English only: the turn cues and backchannel list are English, and so are the default speech models.
- One active call per Atlas process is the expected use. Several tabs work, but they share the speech service's single recognizer.
- Echo cancellation comes from the browser. A speaker and microphone without it (some USB conference devices) will be heard as interruptions more often.
- Tool calls are not streamed by the model server, so the filler starts only once the model has finished writing the call.
