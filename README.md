# Tanin — طنين

*Tanin (طنين): the ringing, sustained resonance of a struck string.*

A real-time music rig for Windows: one app for every instrument you plug in.
Each instrument gets its own input, its own processing chain and its own mixer
strip, and they all play live at the same time, loop, record and stream to
Discord together.

| Instrument | What you get | Status |
|---|---|---|
| **Guitar** | amp, cabinet and pedalboard, plus three effect slot racks | ready |
| **Vocals** | mic chain with real-time auto-tune (any key, any scale, any octave) | ready |
| **Talkbox** | your mic shapes the guitar, no tube needed (a guitar slot effect) | ready, live test pending |
| **Piano** | MIDI keyboard or 1/4-inch line in, own chain | planned |

Shared by every instrument: mixer with sends (engine done, screen to come), looper, recorder, Stream Out for
Discord, tuner and metronome. Coming next: Loop Station (several loop tracks,
one clock), Discord mic setup, a home screen to pick instruments, and alternate
guitar tunings.

```bash
Tanin.cmd
```

Or `.venv\Scripts\python.exe run.py`. `run.py --devices` lists audio devices.

---

## First run: get the latency right

This is the only setup that matters. Everything else has a sensible default.

Open **Audio Setup** in the top-right and look at the latency readout in the
header. It is colour-coded:

| Reading | Feel |
|---|---|
| under 14 ms | green — feels like a real amp |
| 14–26 ms | amber — playable, slightly soft |
| over 26 ms | red — you will hear yourself late |

**Your AudioBox has an ASIO driver, and Tanin picks it automatically.** But
the ASIO buffer size belongs to the driver, not to this app — right now it is
set to **2048 samples (≈77 ms)**, which is far too slow to play through.

Fix it once:

1. Click **ASIO Control Panel…** in Audio Setup (opens PreSonus Universal Control).
2. Set the buffer size to **128** or **256** samples.
3. Back in Tanin, press **Start Audio**.

That should land you around 8–12 ms. If your machine starts clicking (the
header shows a dropout counter), go up one step.

Non-ASIO devices work too — pick one from the Input list and Tanin sets the
buffer itself — but expect roughly 45 ms on this interface, which is noticeably
laggy. ASIO is the path worth taking.

---

## Guitar

The guitar board is the main screen.

Signal flows left to right, top row then bottom row, exactly as drawn.

**Gate → Compressor → Pedals → Drive → Amplifier → Cabinet → IR → Loop → Modulation → Delay → Reverb → Rack**

Click a module's LED to switch it in or out. Bypassed modules are provably
transparent — the test suite asserts bit-exactness, so switching one off cannot
colour your tone.

- **Amplifier** — Clean, Crunch, Lead, Metal. Cascaded gain stages with 4×
  oversampling, so the distortion stays harmonic instead of turning to
  aliased grit. *Sag* models power-supply droop: turn it up and loud notes
  compress and bloom the way a cranked valve amp does.
- **Cabinet** — five speaker voicings, three mic types, continuous mic
  position and distance. Load a real `.wav` impulse response in **IR Loader**
  if you'd rather.
- **Modulation** — Chorus, Flanger, Phaser, Tremolo, Vibrato.
- **Delay** — Digital, Analog, Tape (with wow), Ping-Pong.
- **Reverb** — Room, Hall, Plate, Cathedral.
- **Pedals / Loop / Rack** — three slot racks (stomp boxes before the amp, an
  effects loop after the cab, a studio rack at the end). Four slots each, any
  effect in any slot: Wah, Auto Filter, Lo-Fi, Bit Crusher, Talkbox, Sub
  Octave, Octave Fuzz, Pitch Shifter, Chorus, Flanger, Phaser, Photo Vibe,
  Tremolo, Rotary, Echo, Reverb, Drive, Boost, Compressor, Gate, Graphic EQ,
  Parametric EQ, Acoustic Sim. Empty racks pass audio untouched.

Knobs: drag up/down, hold **Shift** for fine, **Ctrl** for coarse,
**double-click** to reset, scroll wheel to nudge.

## Vocals

The **Vocals** tab (bottom dock) switches the mic on and picks its input.
Vocals are off by default.

**Gate → De-esser → Auto-Tune → EQ → Compressor → Saturation → Doubler → Delay → Reverb**

- **Auto-Tune** — key, scale (12 scales, including a Custom one with 12 note
  switches), note range, octave, retune speed (0 ms is the hard robot sound),
  humanize (keeps vibrato on held notes), formant on/off, mix. Fixed 12.5 ms
  latency.
- **Level / Discord** — vocal volume, and whether your voice goes to Stream Out.
- **Presets** — Natural Polish, Hard Tune, Radio Voice, Big Choir, Chat Voice.
  Loading one keeps your key and range.

## Talkbox

Put **Talkbox** in any guitar slot rack (or load the *Talk Box* preset) and
talk into the mic: your mouth shape is put on the guitar. It reads the mic from
the Vocals input.

- **Vowel** — tracks your vowels (ah, ee, oo) and moves three filters on the
  guitar. A talking wah.
- **Vocoder** — 16 bands, more robotic.

It is safe on speakers: only the mic's shape is used, never its level, so the
mic hearing the guitar cannot build up into feedback. While it runs, your dry
voice fades to the *Voice* knob so the room hears the guitar talking, not you
twice.

## Mixer

Every instrument has a strip (volume, pan, mute, solo) and its own send to
three buses:

- **phones** — what you hear
- **record** — what the recorder writes
- **stream** — what Stream Out sends to Discord

So vocals can go to Discord while the guitar only goes to your ears, or the
other way round. Defaults send everything everywhere. The engine side is done;
on screen so far the Vocals tab has *Level* and a *Discord* switch (voice in
Stream Out or not). A full mixer screen comes with the home screen.

## Looper

One loop, unlimited overdubs, one undo — the hardware-pedal workflow.

**Space** cycles: `REC → END REC → OVERDUB → PLAY → OVERDUB → …`

The loop records the phones mix *after* the effects, so it captures every instrument as you heard it. Undo
removes the last overdub. *Decay* below 100% makes older layers fade as you
build. **½×** plays it back an octave down; **Rev** plays it backwards.

## Recorder

**RECORD** writes a stereo WAV of the record bus (every instrument sent to
it). With *also save DI* ticked it writes a second mono file of the raw guitar — same take, no
processing — so you can re-amp it later through a different rig.
Files land in `recordings/`.

## Streaming to Discord

**ASIO bypasses Windows audio completely.** It talks to the interface
directly, so Discord hears nothing from Tanin — not because anything is
misconfigured, but because the sound never enters the Windows audio graph.

**STREAM OUT**, at the right of the transport bar, gives Discord something to
capture. It is on by default.

### The setup that works

1. Leave **STREAM OUT** on. Its device defaults to a silent virtual sink
   (`Speakers (Steam Streaming Microphone)`) — you will not hear it.
2. Press **Test**. A 2-second tone plays into that device only. **You should
   not hear it.** If you do, pick a different device from the list.
3. In Discord, share the **Tanin window** and enable sound for it.
4. Leave Discord's Input and Output on the AudioBox as normal.

Your friends hear Tanin (guitar, and vocals if you send them to the stream bus) through the screen share, and your voice through
Discord's normal mic path, at the same time. Your AudioBox mic stays fully
available to Discord while Tanin is running — the driver is multi-client, so
ASIO and Windows can use the interface simultaneously.

### Choosing the device

Whatever you pick genuinely plays out of that device, so pick one you do not
listen to. The list is ordered with silent virtual sinks first and excludes
your monitoring interface outright — sending a second copy there would give
you the same guitar twice, about 120 ms apart.

### Sharing your whole screen

Discord's whole-screen audio capture may or may not include Tanin depending
on your Discord version. Sharing the Tanin window specifically is the
reliable route. If you need whole-screen sharing to carry the guitar, set
Stream Out to the device Discord is capturing — and accept that you will hear
the delayed second copy.

Stream Out runs on its own clock, so it uses a generous buffer. Listeners hear
it slightly later than you do, which costs you nothing. If the header shows
"stream out N gaps", that device cannot keep up; pick another.

## Tuner

Toggle with **T**. Green within ±3 cents. It reads the input directly, so it
works regardless of what the amp is doing.

## Keyboard

| Key | |
|---|---|
| `Space` | looper rec / play / overdub |
| `S` `U` `C` | loop stop / undo / clear |
| `R` | start or stop recording |
| `T` | tuner |
| `M` | metronome |
| `B` | global bypass |

---

## If something goes wrong

**Dropouts counter climbing** — raise the buffer size one step. The DSP itself
uses only 8–20% of the deadline, so dropouts almost always mean the buffer is
too small for the rest of the machine, not that the effects are too heavy.

**"Could not start"** — something else owns the interface. ASIO is exclusive by
nature, so close any DAW or game using it first. Tanin will fall back
automatically from exclusive to shared mode, and from a refused sample rate to
the device's own, and tells you when it does.

**Squealing / runaway feedback** — press **PANIC** to kill every delay and
reverb tail. There is also a brick-wall limiter on the output that cannot be
turned off; it exists so a feedback loop can't hurt your ears.

---

## Development

```bash
.venv\Scripts\python.exe tools\harness.py
```

Offline checks covering bypass transparency, block-size invariance,
sample-accurate delay time, feedback stability, mid-stream parameter changes,
looper record/overdub/undo, tuner accuracy against synthesised tones,
distortion aliasing, the CPU budget, stream-out clock drift, every slot effect,
the instrument and mixer engine, auto-tune pitch accuracy, and the talkbox. Run it before changing any DSP —
audio bugs do not raise exceptions, they just quietly sound wrong.

Layout:

```
amprack/
  dsp/core.py     biquads, delay lines, oversampling, smoothing
  dsp/blocks.py   the effects
  dsp/chain.py    guitar signal routing
  dsp/fx/         slot effects (wah, octave, talkbox, ...) and slot racks
  dsp/autotune.py pitch detection + real-time PSOLA shifter
  dsp/vocal_blocks.py  de-esser, vocal EQ, saturation, doubler
  instrument.py   the Instrument interface every instrument implements
  instruments/    guitar.py, vocals.py (piano next)
  mixer.py        per-instrument strips and sends to phones / record / stream
  engine.py       stream, callback, device handling
  looper.py       recording/overdub state machine
  recorder.py     ring buffer + background WAV writer
  tuner.py        NSDF pitch detection
  ui/             knobs, meters, pedal cards, slot racks, vocals tab, main window
```

The audio callback allocates nothing that scales beyond one block, takes no
locks, and never raises — a failure degrades to silence plus a counter in the
status bar rather than a dead stream. Knob moves are plain attribute writes;
anything that would resize a buffer goes through a command queue drained at the
top of a block.
