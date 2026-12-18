"""Song-tone checks: loudness matching, in-tune and not-muddy guards.

Hooked into tools/harness.py like fx_tests.py. These pin down the Dec 2026
rework of how game tones become Tanin presets (amprack/gearmap.py,
amprack/levelmatch.py) with numbers from tools/tone_lab.py, so "muddy" and
"out of tune" stay measurable.
"""

from __future__ import annotations

import numpy as np

import tone_lab as lab
from amprack import gearmap, levelmatch
from amprack.dsp.chain import Chain
from amprack.presets import FACTORY

SR = 48000


def _preset(amp="", cab="", **slots):
    p, _ = gearmap.tone_to_preset(gearmap.default_tone(amp, cab, **slots))
    return p


def test_level_match(check):
    print("\n[TONE1] loudness matching")
    tones = {
        "clean": _preset("Amp_AT120", "Cab_AT0112C_57_Cone"),
        "crunch": _preset("Amp_MarshallJCM800", "Cab_Marshall1960a_57_Cone"),
        "high gain": _preset("Amp_HG100", "Cab_GB412CMKIII_57_Cone"),
        "tweed + delay": _preset("Amp_TW26", "Cab_TW112C_57_Cone",
                                 PostPedal1="Pedal_AnalogueDelay"),
        "fuzz": _preset("Amp_BT45", "Cab_BT410C_57_Cone", PrePedal1="Pedal_CaptFuzzle"),
        "DI + chorus + hall": _preset("DI_Amp_MixerPre", "", PrePedal1="Pedal_Chorus",
                                      Rack1="Rack_StudioVerb"),
    }
    before = {k: levelmatch.measure(p)[0] for k, p in tones.items()}
    spread0 = max(before.values()) - min(before.values())
    after, peaks = {}, {}
    for k, p in tones.items():
        levelmatch.level_match(p)
        after[k], peaks[k] = levelmatch.measure(p)
    t = levelmatch.TARGET_LUFS
    # Tones are matched half way between full and soft playing, so at full
    # level a driven tone sits on the target and a clean one up to 4 dB over
    # it. A tone held back by the peak ceiling may sit lower.
    off = {k: v - t for k, v in after.items()}
    ok = all(-0.8 <= d <= 4.2 or (d < 0 and peaks[k] > levelmatch.MAX_PEAK * 0.9)
             for k, d in off.items())
    check("six very different tones land within 4 dB at full level (or on their peak ceiling)",
          ok, ", ".join(f"{k} {d:+.1f}" for k, d in off.items()))
    soft = {k: levelmatch.measure(p, level_db=-10.0)[0] for k, p in tones.items()}
    gap = soft["high gain"] - soft["clean"]
    check("played 10 dB softer, the clean tone stays within 7 dB of the high-gain one "
          "(it was 12 dB under)", gap < 7.0, f"clean is {gap:.1f} dB under")
    check("at full level the clean tone is at least as loud as the high-gain one",
          after["clean"] >= after["high gain"] - 0.5,
          f"clean {after['clean']:.1f}, high gain {after['high gain']:.1f} LUFS")
    spread1 = max(after.values()) - min(after.values())
    check("the loudness spread between tones shrinks from over 15 dB to under 8",
          spread0 > 15.0 and spread1 < 8.0, f"{spread0:.1f} dB -> {spread1:.1f} dB")
    check("no levelled tone peaks into the limiter",
          max(peaks.values()) <= levelmatch.MAX_PEAK * 1.02,
          f"max peak {max(peaks.values()):.2f}")
    p = tones["crunch"]
    v = p["output"]["volume_db"]
    check("matching is repeatable and cached", levelmatch.level_match(dict(p)) == v)
    junk = {"amp": "nope", "output": 3}
    levelmatch.level_match(junk)
    check("a malformed preset does not raise", True)


def test_every_gear(check):
    print("\n[TONE2] every game amp, pedal and rack unit at its defaults")
    bad, loud, muddy = [], [], []
    for key in gearmap.AMP_GEAR:
        p = _preset(key)
        levelmatch.level_match(p)
        lufs, peak = levelmatch.measure(p)
        if not np.isfinite(lufs) or peak > 1.0:
            bad.append(key)
        if not (levelmatch.TARGET_LUFS - 9.0 <= lufs <= levelmatch.TARGET_LUFS + 4.2):
            loud.append(f"{key} {lufs:.1f}")
    check(f"all {len(gearmap.AMP_GEAR)} amps map, play and level", not bad and not loud,
          ", ".join((bad + loud)[:5]))
    bad = []
    for key, g in gearmap.FX_GEAR.items():
        slot = "Rack1" if g.type in ("echo", "verb") else "PrePedal1"
        p = _preset("Amp_AT120", "Cab_AT0112C_57_Cone", **{slot: key})
        lufs, peak = levelmatch.measure(p)
        if not np.isfinite(lufs) or lufs < -80.0 or peak > 1.0:
            bad.append(f"{key} {lufs:.0f}")
    check(f"all {len(gearmap.FX_GEAR)} pedals and rack units map and make sound",
          not bad, ", ".join(bad[:5]))
    x = lab.chord(lab.G_MAJOR, dur=1.8)
    for key in ("Amp_MarshallJCM800", "Amp_HG100", "Amp_CA100", "Amp_GB100",
                "Amp_OrangeAD50", "Amp_TW40", "Amp_AT120", "Amp_EN30"):
        y = lab.render(_preset(key), x).mean(0)[int(0.15 * SR):int(1.5 * SR)]
        m = lab.mud_db(y)
        if m > 0.0:
            muddy.append(f"{key} {m:+.1f}")
    check("no guitar amp at its defaults is boomy (120-350 Hz below the mids)",
          not muddy, ", ".join(muddy))


def test_in_tune(check):
    print("\n[TONE3] in tune and not washed out")
    f0 = 196.0
    x = lab.note(f0)
    ref = lab._di_cents(f0)
    worst = 0.0
    for name, p in (
            ("crunch", _preset("Amp_MarshallJCM800", "Cab_Marshall1960a_57_Cone")),
            ("comp + drive", _preset("Amp_GB50", "", PrePedal1="Pedal_Compression",
                                     PrePedal2="Pedal_SuperDrive")),
            ("delay + reverb", _preset("Amp_AT120", "", PostPedal1="Pedal_ValveEcho",
                                       Rack1="Rack_StudioPlate"))):
        y = lab.render(p, x).mean(0)[int(0.2 * SR):int(2.0 * SR)]
        c, _w = lab.cents_and_wobble(y, f0)
        worst = max(worst, abs(c - ref))
    check("a held note stays within 3 cents through amp, drive, delay and reverb",
          worst < 3.0, f"{worst:.1f} cents")

    # +7 semitones on the pitch pedal is a fifth up, not 20 semitones down.
    tone = gearmap.default_tone("DI_Amp_MixerPre", "", PrePedal1="Pedal_MultiPitch")
    kv = tone["GearList"]["PrePedal1"]["KnobValues"]
    kv["Pedal_MultiPitch_Pitch1"] = 7
    kv["Pedal_MultiPitch_Mix"] = 100
    p, _ = gearmap.tone_to_preset(tone)
    y = lab.render(p, x).mean(0)[int(0.3 * SR):int(1.8 * SR)]
    f, s = lab._spec(y)
    peak = float(f[(f > 150) & (f < 600)][np.argmax(s[(f > 150) & (f < 600)])])
    cents = 1200 * np.log2(peak / (f0 * 2 ** (ref / 1200)) / 2 ** (7 / 12))
    check("a pitch pedal set to +7 plays a fifth up", abs(cents) < 25.0,
          f"strongest partial {peak:.1f} Hz, {cents:+.0f} cents from a fifth")

    # The loudest delay default (Feedback 92, Mix 55) must die away.
    p = _preset("Amp_AT120", "", PostPedal1="Pedal_AnalogueDelay")
    burst = np.concatenate((lab.chord(lab.E_POWER, dur=0.6), np.zeros(int(3.0 * SR))))
    y = lab.render(p, burst).mean(0)
    during = float(np.sqrt(np.mean(y[int(0.1 * SR):int(0.6 * SR)] ** 2)))
    first = float(np.sqrt(np.mean(y[int(0.75 * SR):int(1.25 * SR)] ** 2)))
    late = float(np.sqrt(np.mean(y[int(3.0 * SR):int(3.5 * SR)] ** 2)))
    d1 = 20 * np.log10(first / during + 1e-12)
    d2 = 20 * np.log10(late / during + 1e-12)
    check("delay repeats sit behind the notes and fade (not a runaway wash)",
          d1 < -8.0 and d2 < -24.0, f"first repeats {d1:.1f} dB, after 3 s {d2:.1f} dB")

    p = _preset("Amp_AT120", "", Rack1="Rack_StudioVerb")
    y = lab.render(p, burst).mean(0)
    during = float(np.sqrt(np.mean(y[int(0.1 * SR):int(0.6 * SR)] ** 2)))
    tail = float(np.sqrt(np.mean(y[int(0.7 * SR):int(1.0 * SR)] ** 2)))
    d = 20 * np.log10(tail / during + 1e-12)
    check("a default hall reverb is a tail behind the guitar, not a wash",
          -40.0 < d < -9.0, f"tail {d:.1f} dB under the notes")


def test_big_buffer(check):
    print("\n[TONE4] large driver buffers")
    x = levelmatch.reference(SR, 1.3)[:2048 * 28]
    outs = {}
    for block in (256, 2048):
        c = Chain()
        c.prepare(SR, block)
        p = FACTORY["Clean Chime"]
        c.preload(p)
        c.apply(p)
        c.reset()
        out = np.zeros((2, len(x)))
        for a in range(0, len(x), block):
            out[:, a:a + block] = c.process(x[a:a + block].copy())
        outs[block] = out
    err = float(np.max(np.abs(outs[256] - outs[2048])))
    check("a chorus preset sounds the same at a 2048 buffer as at 256",
          err < 1e-9, f"max difference {err:.2e}")


def test_devices_and_latency(check):
    print("\n[TONE5] device menu and latency requests")
    from amprack import engine as eng

    apis = [{"name": n} for n in ("MME", "Windows DirectSound", "ASIO", "Windows WASAPI",
                                  "Windows WDM-KS")]
    devs = []
    for api, name in ((0, "Line (AudioBox)"), (1, "Line (AudioBox)"), (1, "Mic (Webcam)"),
                      (2, "AudioBox ASIO Driver"), (3, "Line (AudioBox)"),
                      (4, "Line (AudioBox)")):
        devs.append({"name": name, "hostapi": api, "max_input_channels": 2,
                     "max_output_channels": 2, "default_samplerate": 48000.0,
                     "default_low_input_latency": 0.09, "default_low_output_latency": 0.09})

    class FakeSD:
        @staticmethod
        def query_hostapis(i=None):
            return apis if i is None else apis[i]

        @staticmethod
        def query_devices(i=None):
            return devs if i is None else devs[i]

    real = eng.sd
    eng.sd = FakeSD
    try:
        menu = eng.menu_devices("input")
        gap = menu.index(None)
        top = menu[:gap]
        rest_usual = [d["index"] for d in eng.list_devices("input")
                      if d["api"] not in ("Windows DirectSound", "ASIO")]
        ok = (gap == 3 and top[0]["api"] == "ASIO" and top[0].get("best")
              and "lowest delay" in eng.menu_label(top[0])
              and all(d["api"] == "Windows DirectSound" for d in top[1:])
              and len(menu) == len(devs) + 1
              and [d["index"] for d in menu[gap + 1:]] == rest_usual)
        check("device menu: lowest-delay choice and DirectSound on top, a gap, then the rest",
              ok, str([d and d["api"] for d in menu]))
        noasio = [d for d in eng.list_devices("input") if d["api"] != "ASIO"]
        b1 = eng.best_devices(noasio)
        check("device menu: without ASIO the best choice is one WASAPI device",
              len(b1) == 1 and b1[0]["api"] == "Windows WASAPI", str(b1))
        # ASIO that loses buffers steps its block size up; a quiet one does not
        import time as _t
        e2 = eng.Engine.__new__(eng.Engine)
        e2.running, e2.using_asio, e2.latency_mode = True, True, "tight"
        e2.xruns, e2.late_blocks, e2.blocksize, e2.active_blocksize = 0, 3, 256, 256
        e2.buffer_stepped, e2.latency_relaxed = 0, False
        e2._started_at = _t.perf_counter() - 30
        e2._drop_mark = (_t.perf_counter() - 5, 0)
        starts = []
        e2.start = lambda: starts.append(e2.blocksize) or ""
        quiet = e2.relax_if_dropping()
        e2.late_blocks = 40
        e2._drop_mark = (_t.perf_counter() - 5, 3)
        loud = e2.relax_if_dropping()
        check("ASIO: lost buffers are counted but the driver's buffer is never changed",
              quiet is False and loud is False and starts == [] and e2.blocksize == 256
              and e2.dropouts == 40, f"quiet={quiet} loud={loud} starts={starts}")
        e = eng.Engine.__new__(eng.Engine)
        e.latency_mode, e.samplerate, e.active_blocksize = "tight", 48000, 256
        got = {}
        for i, d in enumerate(devs):
            e.input_device = e.output_device = i
            got[apis[d["hostapi"]]["name"]] = e._latency_request()
        b = 256 / 48000
        ok = (got["Windows DirectSound"] == (0.020, 0.020)
              and got["MME"] == (0.030, 0.030)
              and got["Windows WDM-KS"] == (b, b) and got["ASIO"] == (b, b)
              and got["Windows WASAPI"] == "low")
        check("tight latency: DirectSound 20 ms, MME 30 ms, WDM-KS and ASIO one buffer "
              "(PortAudio's own defaults are 90 ms and up)", ok, str(got))
        e.latency_mode = "safe"
        check("safe mode asks for PortAudio's default", e._latency_request() == "low")
    finally:
        eng.sd = real


def _bright_fizz(preset, x):
    """(2-5 kHz against 350 Hz-2 kHz, 6-12 kHz against 350 Hz-5 kHz) in dB."""
    import math
    y = lab.render(preset, x)
    b = ((y[0] + y[1]) * 0.5)[int(0.15 * SR):int(1.6 * SR)]
    f, s = lab._spec(b)
    fizz = 10 * math.log10(lab._band(f, s, 6000, 12000) / lab._band(f, s, 350, 5000))
    return lab.bright_db(b), fizz


def test_not_muffled(check):
    print("\n[TONE6] drive tones not muffled, not fizzy")
    from amprack.dsp.core import Biquad
    # A one-pot tone control is first order: at 4x its corner it is ~12 dB
    # down, not ~24 (the 12 dB/oct sections it replaced).
    lp = Biquad("lowpass1", 1000.0)
    lp.prepare(SR, 1)
    n = 1 << 14
    imp = np.zeros(n)
    imp[0] = 1.0
    h = np.abs(np.fft.rfft(lp.process(imp)))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    at = lambda hz: 20 * np.log10(h[np.argmin(np.abs(f - hz))])  # noqa: E731
    check("first-order lowpass: -3 dB at its corner, about -12 dB two octaves up",
          abs(at(1000) + 3.0) < 0.3 and -13.5 < at(4000) < -11.0,
          f"{at(1000):+.1f} / {at(4000):+.1f} dB")

    from amprack.dsp.blocks import CAB_MODELS, Cabinet
    bad = []
    for cab in ("4x12 Classic", "4x12 Greenback", "2x12 Vintage", "4x10 Tweed"):
        c = Cabinet()
        c.prepare(SR, n)
        c.model, c.mic, c.position, c.distance = cab, "Dynamic", 0.5, 0.3
        h = np.abs(np.fft.rfft(c._process(imp.copy(), n)))
        r = lambda hz: 20 * np.log10(h[np.argmin(np.abs(f - hz))] /  # noqa: E731
                                     h[np.argmin(np.abs(f - 1000))])
        if not (r(3000) > -2.0 and r(4000) > -2.0 and r(8000) < -11.0):
            bad.append(f"{cab} 3k {r(3000):+.1f} 4k {r(4000):+.1f} 8k {r(8000):+.1f}")
    check("guitar cabs keep 3-4 kHz near 1 kHz and fall off above 6 kHz (G12M/V30: "
          "usable to 5 kHz)", not bad, "; ".join(bad))

    g = lab.chord(lab.G_MAJOR)
    br, _ = _bright_fizz(FACTORY["Classic Crunch"], g)
    check("Classic Crunch is no longer muffled (2-5 kHz above -16 dB; it was -19.9)",
          br > -16.0, f"{br:+.1f} dB")
    tone = _preset("Amp_MarshallPlexi", "Cab_Marshall1960a_57_Cone",
                   PrePedal1="Pedal_CustomDrive")
    levelmatch.level_match(tone)
    br, fz = _bright_fizz(tone, g)
    check("a TS-style drive into a Plexi keeps its presence (was -9.0) without fizz",
          br > -6.0 and fz < -24.0, f"bright {br:+.1f}, fizz {fz:+.1f} dB")

    bass = lab.chord((41.2, 61.74, 82.41))
    bad, levels = [], {}
    ref = levelmatch.measure(FACTORY["Modern Lead"])[0]
    for name in [k for k in FACTORY if k.startswith(("Rhythm ", "Lead ", "Bass "))]:
        p = FACTORY[name]
        br, fz = _bright_fizz(p, bass if name.startswith("Bass ") else g)
        levels[name] = levelmatch.measure(p)[0] - ref
        if not (br > -12.0 and fz < -18.0) or abs(levels[name]) > 1.5:
            bad.append(f"{name}: bright {br:+.1f} fizz {fz:+.1f} level {levels[name]:+.1f}")
    check(f"{len(levels)} rhythm/lead/bass presets: present, not fizzy, level with "
          "Modern Lead", len(levels) >= 9 and not bad, "; ".join(bad) or
          ", ".join(f"{k} {v:+.1f}" for k, v in levels.items()))


def run_all(check):
    for t in (test_level_match, test_every_gear, test_in_tune, test_big_buffer,
              test_devices_and_latency, test_not_muffled):
        try:
            t(check)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(t.__name__, False, f"raised {type(e).__name__}: {e}")
