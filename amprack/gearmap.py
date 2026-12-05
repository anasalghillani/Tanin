"""Song-tone gear mapping: turn a game tone's gear list into a Tanin preset.

A song tone names its gear by key (``Amp_...``, ``Cab_...``, ``Pedal_...``,
``Rack_...``) in slots Amp, Cabinet, PrePedal1-4, PostPedal1-4 and Rack1-4,
each with a dict of knob values (``Knobs`` or ``KnobValues``) whose names end
in the control's name, e.g. ``Pedal_Chorus_Rate``.

Version 2 (Dec 2026). The first version guessed knob names and read every
value as 0-100. The real controls are not all 0-100: a chorus Rate is in Hz
(0.1-10), a delay Time in ms, a pitch pedal's Pitch in semitones (-24..+24),
a gate Threshold in dB, and many switches are numbered choices. Read as
0-100, a +7 semitone harmony became -20 semitones, a 90 ms slapback became
0.8 s, and a delay's Feedback of 92 ran away. That, plus reverb and delay
mixes taken at face value, is what made song tones muddy and out of tune.

This table is written per gear key from the public editor definitions of
each control (name, unit, range): every knob says which Tanin parameter it
drives and how its value converts. A knob the tone leaves out takes the
game's default. ``tools/gear_audit.py`` reports any key or knob a real tone
file uses that this table does not know.

Nothing here touches audio. ``tone_to_preset`` returns a plain preset dict
for ``Engine.apply_preset`` plus the list of anything it could not place;
``amprack.levelmatch`` then sets the preset's output volume so every tone
of a song plays at the same loudness.
"""

from __future__ import annotations

import math
import re

from .dsp.blocks import AMP_MODELS, CAB_MODELS, MIC_TILT
from .dsp.fx import FX_TYPES

# --------------------------------------------------------------------------
# Knob value converters: game value -> Tanin parameter value
# --------------------------------------------------------------------------


def _u(v, lo=1.0, hi=100.0):
    return min(max((float(v) - lo) / (hi - lo), 0.0), 1.0)


def pct(lo=0.0, hi=1.0, curve=1.0, src=(1.0, 100.0)):
    """A 1-100 (or ``src``) knob onto lo..hi, optionally curved."""
    def f(v):
        return lo + (hi - lo) * _u(v, *src) ** curve
    return f


def geo(lo, hi, src=(1.0, 100.0)):
    """A 1-100 knob onto lo..hi geometrically (rates, times)."""
    def f(v):
        return lo * (hi / lo) ** _u(v, *src)
    return f


def raw(scale=1.0):
    """The value is already in the parameter's unit (Hz, ms, dB, semitones)."""
    def f(v):
        return float(v) * scale
    return f


def enum(*values):
    """A numbered switch."""
    def f(v):
        i = int(round(float(v)))
        return values[min(max(i, 0), len(values) - 1)]
    return f


def db_to_unit(span=12.0):
    """A +/-span dB knob onto a 0-1 tone control centred at 0.5."""
    def f(v):
        return min(max(0.5 + float(v) / (2.0 * span), 0.0), 1.0)
    return f


# How much of a time effect a Mix knob really adds. Tanin's echo adds the
# repeats at ``mix`` and its reverb at 1.6 x ``mix``, so a game Mix of 50
# taken as 0.5 buries the guitar. These put 50 at a normal "you can hear it
# behind the notes" level and keep 100 short of a wash.
ECHO_MIX = pct(0.0, 0.55, 1.2)
ECHO_FB = pct(0.0, 0.78, 1.0, src=(0.0, 100.0))
VERB_MIX = pct(0.0, 0.42, 1.3)
VERB_TIME = pct(0.12, 0.85)
MOD_MIX = pct(0.0, 1.0, 1.0, src=(0.0, 100.0))     # chorus: 1.0 is an even blend
DEPTH = pct(0.0, 0.85)
RATE100 = geo(0.08, 7.0)        # a 1-100 "Rate" on a chorus/flanger/phaser
SPEED100 = geo(0.6, 13.0)       # a 1-100 "Speed" on a tremolo/vibrato
DIRT_GAIN = pct(0.12, 0.88)
TONE = pct(0.0, 1.0)
IGNORE = ("_", None)


class Gear:
    """One game pedal or rack unit as a Tanin slot effect."""

    __slots__ = ("type", "model", "knobs", "fixed", "approx")

    def __init__(self, type_, model, fixed=None, approx="", **knobs):
        self.type = type_
        self.model = model
        self.fixed = dict(fixed or {})
        self.approx = approx          # non-empty: said in the tone's notes
        # knob suffix (lower-case) -> (param name, converter, game default)
        self.knobs = {}
        for name, spec in knobs.items():
            param, conv = spec[0], spec[1]
            default = spec[2] if len(spec) > 2 else None
            self.knobs[_norm(name)] = (param, conv, default)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", str(s).lower())


def _wah(model, sens, speed, pedal):
    return Gear("wah", model,
                Auto=("source", enum("Fixed", "Envelope"), 1),
                Sens=("sensitivity", pct(0.15, 1.0), sens),
                Speed=("attack_ms", geo(45.0, 2.0), speed),
                Pedal=("position", pct(), pedal))


def _autofilter(sens, attack, release, ftype, res, type_knob="FilterType",
                res_knob="Res"):
    kn = {
        "Sens": ("sensitivity", pct(0.15, 1.0), sens),
        "Attack": ("attack_ms", raw(), attack),
        "Release": ("release_ms", raw(), release),
        type_knob: ("model", enum("Lowpass", "Bandpass", "Highpass"), ftype),
    }
    if res_knob == "Res":
        kn["Res"] = ("q", pct(0.1, 0.95), res)
    else:
        kn["Mix"] = ("mix", pct(), res)
    return Gear("autofilter", "Lowpass", fixed={"source": "Envelope"}, **kn)


def _dirt(model, gain=80, tone=50, **extra):
    return Gear("dirt", model, Gain=("gain", DIRT_GAIN, gain),
                Tone=("tone", TONE, tone), **extra)


def _chorus(model, rate, depth, mix, **extra):
    return Gear("chorus", model, Rate=("rate", raw(), rate),
                Depth=("depth", DEPTH, depth), Mix=("mix", MOD_MIX, mix), **extra)


def _flanger(model, rate, depth, mix, rate_conv=RATE100, **extra):
    return Gear("flanger", model, Rate=("rate", rate_conv, rate),
                Depth=("depth", DEPTH, depth), Mix=("mix", MOD_MIX, mix), **extra)


def _echo(model, time, fb, mix, **extra):
    return Gear("echo", model, Time=("time_ms", raw(), time),
                Feedback=("feedback", ECHO_FB, fb), Mix=("mix", ECHO_MIX, mix),
                **extra)


def _verb(model, time, depth, mix, **extra):
    return Gear("verb", model, Time=("decay", VERB_TIME, time),
                Depth=("size", pct(0.25, 0.9), depth), Mix=("mix", VERB_MIX, mix),
                **extra)


_WAVE5 = enum("Sine", "Triangle", "Square", "Square", "Square")
_WAVE3 = enum("Sine", "Triangle", "Square")


def _trem(model, speed, mix, wave=None, wave_default=0):
    kn = {"Speed": ("rate", SPEED100, speed), "Mix": ("depth", pct(), mix),
          "Depth": ("depth", pct(), mix)}
    if wave:
        kn["Waveform"] = ("shape", wave, wave_default)
    return Gear("tremolo", model, **kn)


def _vibe(model, speed, mix, **extra):
    # The game files these under tremolo: a throb with a little pitch
    # movement, not a pitch vibrato. Tanin's "Vibrato" voicing at these
    # depths swings a held note by more than a semitone.
    return Gear("vibe", model, Speed=("rate", geo(0.6, 11.0), speed),
                Mix=("depth", pct(0.0, 0.75), mix), **extra)


_GEQ = {}   # graphic EQs take their bands by frequency, see _geq_band

# --------------------------------------------------------------------------
# Pedals and rack units
# --------------------------------------------------------------------------

FX_GEAR: dict[str, Gear] = {
    # -- drives, distortions, fuzzes ---------------------------------------
    "Pedal_CustomDrive": _dirt("Blues", Voice=("model", enum("Blues", "Green"), 1)),
    "Pedal_SuperDrive": _dirt("Asym"),
    "Pedal_Distortion": _dirt("Distortion", tone=60),
    "Pedal_VintageDistortion": _dirt("Rodent", tone=60),
    "Pedal_MetalDistortion": _dirt("Zone", tone=71),
    "Pedal_ShredZone": Gear("dirt", "Zone", Gain=("gain", DIRT_GAIN, 80),
                            Bass=("bass", db_to_unit(9.0), 0),
                            Mid=("mid", db_to_unit(9.0), 0),
                            Treble=("tone", db_to_unit(9.0), 0)),
    "Pedal_MarshallGuvnorPlus": Gear("dirt", "Distortion",
                                     Gain=("gain", DIRT_GAIN, 12),
                                     Deep=IGNORE, Bass=("bass", TONE, 75),
                                     Mid=("mid", TONE, 66), Treble=("tone", TONE, 50)),
    "Pedal_BuzzOne": _dirt("Gated Fuzz"),
    "Pedal_BuzzToo": _dirt("Si Fuzz"),
    "Pedal_CaptFuzzle": Gear("dirt", "Muff",
                             Gain=("gain", pct(0.12, 0.92, src=(1.0, 150.0)), 100),
                             Tone=("tone", TONE, 14)),
    "Pedal_FuzzWasHe": _dirt("Si Fuzz"),
    "Pedal_GermaniumDrive": _dirt("Ge Fuzz"),
    "Pedal_LineDrive": Gear("boost", "Clean", Gain=("gain", pct(0.1, 0.9), 80),
                            Tone=("tone", TONE, 50)),
    "Pedal_RangeBooster": Gear("boost", "Treble", Boost=("gain", pct(0.1, 0.9), 85)),
    "Bass_Pedal_BassDistortion": _dirt("Distortion", tone=28, Filter=IGNORE),
    "Bass_Pedal_BassFuzz": _dirt("Muff", gain=66, tone=10, Filter=IGNORE),
    "Bass_Pedal_BassOverdrive": _dirt("Blues", tone=40, Blend=("mix", pct(), 55),
                                      Filter=IGNORE),
    "Bass_Pedal_EdenWTDI": Gear("boost", "Bass", Gain=("gain", pct(0.1, 0.8), 65),
                                Bass=IGNORE, Mid=IGNORE, Treble=("tone", db_to_unit(), -5),
                                Enhance=IGNORE, LoShift=IGNORE, MidShift=IGNORE,
                                Compression=IGNORE),
    # -- wahs and filters ----------------------------------------------------
    "Pedal_ModernWah": _wah("Modern", 68, 97, 50),
    "Pedal_UKWah": _wah("Vintage", 72, 85, 15),
    "Pedal_USWah": _wah("Classic", 75, 90, 88),
    "Bass_Pedal_BassWah": _wah("Modern", 68, 89, 50),
    "Rack_StudioWahFilter": Gear("wah", "Classic",
                                 Auto=("source", enum("Fixed", "Envelope"), 1),
                                 Sens=("sensitivity", pct(0.15, 1.0), 65),
                                 Attack=("attack_ms", raw(), 75),
                                 Release=("release_ms", raw(), 170),
                                 Pedal=("position", pct(), 50)),
    "Pedal_AutoFilter": _autofilter(62, 16, 110, 0, 95),
    "Bass_Pedal_BassAutoFilter": _autofilter(88, 15, 120, 1, 38),
    "Rack_SynthFilter": _autofilter(75, 50, 160, 1, 36),
    "Pedal_BobFilter": _autofilter(86, 16, 400, 1, 95, type_knob="Filter",
                                   res_knob="Mix"),
    "Pedal_LoFiFilter": Gear("lofi", "Radio", FilterType=("tone", TONE, 30),
                             Mix=("mix", pct(), 88)),
    "Pedal_BitCruncher": Gear("crusher", "Standard", Mix=("mix", pct(), 81),
                              FilterType=("bits", raw(), 4),
                              Release=("rate_hz", lambda v: 48000.0 / (1.0 + max(float(v), 0.0)), 15),
                              Attack=IGNORE, Sens=IGNORE),
    "Pedal_AcousticEmulator": Gear("acoustic", "Dreadnought",
                                   Body=("body", TONE, 68), Tone=("top", TONE, 82),
                                   Mid=IGNORE, MidShift=IGNORE),
    "Pedal_BassEmulator": Gear("octdown", "Deep", fixed={"direct": 0.0, "oct1": 0.9},
                               approx="plays one octave down, like a bass",
                               Body=("oct1", pct(0.5, 1.0), 44), Tone=("tone", TONE, 50)),
    "Pedal_AmpEQ": Gear("peq", "Standard",
                        Bass=("low_db", pct(-12.0, 12.0), 44),
                        Mid=("mid1_db", pct(-12.0, 12.0), 50),
                        Treble=("high_db", pct(-12.0, 12.0), 50),
                        BassFreq=("low_freq", enum(80.0, 160.0), 1),
                        MidShift=("mid1_freq", enum(400.0, 800.0, 1600.0), 1),
                        TrebleFreq=("high_freq", enum(3000.0, 6000.0), 1)),
    "Pedal_EQ5": Gear("geq", "5-Band"),
    "Pedal_EQ8": Gear("geq", "8-Band"),
    "Bass_Pedal_BassEQ8": Gear("geq", "8-Band"),
    "Rack_StudioEQ": Gear("peq", "Standard",
                          Bass=("low_db", raw(), 0), BassFreq=("low_freq", raw(), 120),
                          LoMid=("mid1_db", raw(), 0), LoMidFreq=("mid1_freq", raw(), 1600),
                          LoMidQ=("mid1_q", enum(0.8, 2.5), 0),
                          HiMid=("mid2_db", raw(), 0),
                          HiMidFreq=("mid2_freq", raw(1000.0), 5),
                          HiMidQ=("mid2_q", enum(0.8, 2.5), 0),
                          Treble=("high_db", raw(), 0),
                          TrebleFreq=("high_freq", raw(1000.0), 5.6)),
    "Rack_StudioGraphicEQ": Gear("peq", "Standard",
                                 Bass=("low_db", raw(), 0), BassFreq=("low_freq", raw(), 125),
                                 LoMid=("mid1_db", raw(), 0),
                                 LoMidFreq=("mid1_freq", raw(), 800),
                                 Mid=IGNORE, MidFreq=IGNORE,
                                 HiMid=("mid2_db", raw(), 0),
                                 HiMidFreq=("mid2_freq", raw(1000.0), 1.8),
                                 Treble=("high_db", raw(), 0),
                                 TrebleFreq=("high_freq", raw(1000.0), 5.6)),
    # -- pitch ---------------------------------------------------------------
    "Pedal_MultiPitch": Gear("pitch", "Shift", Pitch1=("semitones", raw(), -12),
                             Mix=("mix", pct(), 50), Tone=IGNORE),
    "Rack_StudioPitch": Gear("pitch", "Shift", Pitch=("semitones", raw(), -5),
                             Mix=("mix", pct(src=(0.0, 100.0)), 70), Tone=IGNORE,
                             Pan=IGNORE),
    "Pedal_OctaveUp": Gear("octup", "Standard", Mix=("mix", pct(), 66),
                           Tone=("tone", TONE, 50)),
    "Pedal_Octavius": Gear("octdown", "Analog", Mix=("oct1", pct(0.0, 0.9), 66),
                           Tone=("tone", TONE, 50)),
    "Bass_Pedal_BassSubOctave": Gear("octdown", "Deep",
                                     Mix=("oct1", pct(0.0, 0.9, src=(0.0, 100.0)), 70),
                                     Tone=("tone", TONE, 88)),
    # -- modulation ----------------------------------------------------------
    "Pedal_Chorus": _chorus("Classic", 2, 30, 85),
    "Pedal_Chorus20": _chorus("Ensemble", 0.5, 30, 35),
    "Pedal_VintageChorus": _chorus("Classic", 0.5, 65, 40),
    "Pedal_DigitalChorus": _chorus("Tri", 0.5, 65, 42, LoFilter=IGNORE, HiFilter=IGNORE),
    "Bass_Pedal_BassChorus": _chorus("Classic", 1, 65, 80, LoFilter=IGNORE),
    "Rack_StudioChorus": _chorus("Tri", 0.5, 67, 65,
                                 Stereo=("spread", pct(), 44),
                                 Delay=("delay_ms", geo(3.0, 22.0), 20),
                                 LoFilter=IGNORE, HiFilter=IGNORE),
    "Pedal_OmniMod": Gear("chorus", "Tri", Rate=("rate", RATE100, 68),
                          Depth=("depth", DEPTH, 72), Mix=("mix", MOD_MIX, 71)),
    "Pedal_Enbiggenator": Gear("chorus", "Dimension", Rate=("rate", geo(0.1, 2.0), 25),
                               Depth=("depth", pct(0.0, 0.6), 50),
                               Mix=("mix", MOD_MIX, 50)),
    "Bass_Pedal_BassEnbig": Gear("chorus", "Dimension", Rate=("rate", raw(0.25), 4),
                                 Depth=("depth", pct(0.0, 0.6), 55),
                                 Mix=("mix", MOD_MIX, 45), Filter=IGNORE),
    "Pedal_SendInTheClones": Gear("chorus", "Ensemble", fixed={"rate": 0.6},
                                  Clones=("spread", pct(0.3, 1.0), 50),
                                  Depth=("depth", pct(0.0, 0.7), 50),
                                  Mix=("mix", MOD_MIX, 50)),
    "Pedal_80sFlanger": _flanger("Jet", 22, 54, 20),
    "Pedal_ClassicFlanger": _flanger("Classic", 25, 50, 50),
    "Pedal_VintageFlanger": _flanger("Vintage", 25, 50, 50),
    "Pedal_ModernFlanger": _flanger("Studio", 25, 65, 33,
                                    Regen=("feedback", pct(0.0, 0.85), 90)),
    "Pedal_PlanePhase": _flanger("Jet", 25, 50, 50),
    "Bass_Pedal_BassFlanger": _flanger("Classic", 20, 50, 65, Filter=IGNORE),
    "Rack_StudioFlanger": _flanger("Studio", 0.5, 30, 25, rate_conv=raw(),
                                   Regen=("feedback", pct(0.0, 0.85), 35), Tone=IGNORE),
    "Pedal_Phaser": Gear("phaser", "Four-Stage", Rate=("rate", RATE100, 25)),
    "Pedal_ShaverPhaser": Gear("phaser", "Stone", Rate=("rate", RATE100, 25),
                               Depth=("depth", pct(), 50)),
    "Bass_Pedal_BassPhase": Gear("phaser", "Four-Stage", Rate=("rate", RATE100, 78),
                                 Depth=("depth", pct(), 50),
                                 Mix=("mix", MOD_MIX, 65), Filter=IGNORE),
    "Rack_StereoPhaser": Gear("phaser", "Twelve-Stage", fixed={"spread": 0.8},
                              Rate=("rate", raw(), 0.5), Depth=("depth", pct(), 55),
                              Mix=("mix", MOD_MIX, 40)),
    "Pedal_BakedRotatoe": Gear("rotary", "Standard",
                               Rate=("speed", lambda v: "Fast" if float(v) >= 50 else "Slow", 100),
                               Depth=("spread", pct(), 75), Mix=("mix", pct(), 52),
                               Balance=("balance", pct(), 45)),
    "Rack_RotaVibe": Gear("rotary", "Vintage",
                          Rate=("speed", lambda v: "Fast" if float(v) >= 50 else "Slow", 100),
                          Depth=("spread", pct(), 48),
                          Mix=("mix", pct(src=(0.0, 100.0)), 70),
                          Balance=("balance", pct(), 40)),
    "Pedal_MarshallSupervibe": Gear("vibe", "Chorus", Rate=("rate", geo(0.6, 11.0), 12),
                                    Depth=("depth", pct(0.0, 0.9), 30), Wave=IGNORE,
                                    Mix=IGNORE),
    "Pedal_AmpTrem": Gear("tremolo", "Bias", Speed=("rate", SPEED100, 33),
                          Depth=("depth", pct(), 50)),
    "Pedal_Tremolo": _trem("Opto", 81, 39),
    "Pedal_MultiTrem": _trem("Opto", 62, 89, _WAVE5, 2),
    "Rack_StereoTubeTrem": Gear("tremolo", "Pan", Speed=("rate", SPEED100, 77),
                                Mix=("depth", pct(), 80), Waveform=("shape", _WAVE3, 2)),
    "Pedal_TremOle": Gear("tremolo", "Opto", fixed={"rate": 5.0},
                          approx="tremolo at a steady speed (the game's follows your picking)",
                          Sens=IGNORE, Mix=("depth", pct(), 50), Attack=IGNORE,
                          Release=IGNORE),
    "Pedal_AmpVibe": _vibe("Chorus", 57, 73),
    "Pedal_MultiVibe": _vibe("Chorus", 74, 93, Waveform=IGNORE),
    "Rack_StereoAnalogVibe": _vibe("Chorus", 66, 44, Waveform=IGNORE),
    "Pedal_AutoVibe": Gear("vibe", "Chorus", fixed={"rate": 5.0},
                           approx="vibe at a steady speed (the game's follows your picking)",
                           Sens=IGNORE, Mix=("depth", pct(0.0, 0.75), 47), Attack=IGNORE,
                           Release=IGNORE),
    "Pedal_RingMod": Gear("tremolo", "Square", fixed={"rate": 16.0, "shape": "Sine"},
                          approx="fast tremolo standing in for the ring modulator",
                          Depth=("depth", pct(), 50), Attack=IGNORE, Sensitivity=IGNORE,
                          Waveform=IGNORE),
    # -- delays --------------------------------------------------------------
    "Pedal_AnalogueDelay": _echo("Analog", 270, 92, 55),
    "Pedal_NPNDelay": _echo("Analog", 360, 69, 40),
    "Pedal_CosmicEcho": _echo("Multi-Head", 490, 82, 22),
    "Pedal_ModDelay": _echo("Memory", 360, 60, 70, Depth=("mod", pct(), 45),
                            Rate=("mod_rate", raw(), 2.5)),
    "Pedal_NoFiEcho": _echo("Lo-Fi", 360, 68, 76),
    "Pedal_OilCanEcho": _echo("Oil Can", 360, 70, 50),
    "Pedal_ValveEcho": _echo("Tape", 630, 70, 46),
    "Bass_Pedal_BassFilterDelay": _echo("Analog", 360, 45, 55,
                                        Filter=("tone", pct(0.2, 0.9), 20)),
    "Bass_Pedal_BassFilterEcho": _echo("Analog", 120, 69, 65,
                                       Filter=("tone", pct(0.2, 0.9), 20)),
    "Rack_StudioDelay": Gear("echo", "Ping-Pong", TimeL=("time_ms", raw(), 360),
                             TimeR=IGNORE, Feedback=("feedback", ECHO_FB, 38),
                             Mix=("mix", ECHO_MIX, 40), Filter=("tone", pct(0.9, 0.2), 30)),
    "Rack_TapeEcho": _echo("Tape", 550, 44, 62, Stereo=("spread", pct(), 68),
                           Filter=("tone", enum(0.6, 0.85, 0.3), 1)),
    # -- reverbs -------------------------------------------------------------
    "Pedal_DigitalVerb": _verb("Digital", 73, 50, 50, Tone=("tone", TONE, 50)),
    "Pedal_PlateVerb": _verb("Plate", 40, 50, 50, Voice=("tone", enum(0.4, 0.65), 1)),
    "Pedal_SpringReverb": _verb("Spring", 60, 50, 50),
    "Pedal_TubeSpring": Gear("verb", "Tank", Mix=("mix", VERB_MIX, 40),
                             Depth=("dwell", pct(0.2, 0.9), 50)),
    "Rack_StudioChamber": _verb("Chamber", 66, 80, 50, Tone=("tone", TONE, 60)),
    "Rack_StudioPlate": _verb("Plate", 66, 80, 50, Tone=("tone", TONE, 60)),
    "Rack_StudioVerb": _verb("Hall", 66, 80, 50, Tone=("tone", TONE, 60)),
    # -- dynamics ------------------------------------------------------------
    "Pedal_Compression": Gear("comp", "Studio", Comp=("sustain", pct(0.1, 0.9), 66),
                              Attack=("attack_ms", raw(), 30),
                              Release=("release_ms", raw(), 200)),
    "Pedal_Limiter": Gear("comp", "Limiter", Limit=("sustain", pct(0.1, 0.9), 25),
                          Rate=("release_ms", geo(600.0, 40.0), 60)),
    "Pedal_Swole": Gear("comp", "Squash", Smash=("sustain", pct(0.1, 0.95), 66),
                        Rate=("release_ms", geo(600.0, 40.0), 81)),
    "Bass_Pedal_MBComp": Gear("comp", "Opto", Compress=("sustain", pct(0.1, 0.9), 40),
                              Rate=("release_ms", geo(600.0, 40.0), 40), Filter=IGNORE),
    "Rack_StudioCompressor": Gear("comp", "Studio",
                                  Threshold=("sustain", lambda v: min(max((-float(v) - 6.0) / 44.0, 0.0), 1.0), -22.5),
                                  Ratio=("ratio", enum(1.5, 2.0, 4.0, 8.0, 20.0), 2),
                                  Attack=("attack_ms", lambda v: max(float(v), 0.1), 75),
                                  Release=("release_ms", raw(), 170)),
    "Pedal_NoiseGate": Gear("gate", "Standard", Thresh=("threshold_db", raw(), -55),
                            Rate=("release_ms", geo(500.0, 15.0), 81)),
}

# Keys not in the table (a later DLC pack): substrings, checked in order.
_ENV = {"source": "Envelope"}
_FX_HINTS = (
    ("wah", ("wah", "Classic", _ENV)), ("autofilter", ("autofilter", "Bandpass", _ENV)),
    ("filter", ("autofilter", "Lowpass", _ENV)), ("octave", ("octdown", "Analog", {})),
    ("pitch", ("pitch", "Shift", {})), ("chorus", ("chorus", "Classic", {})),
    ("flang", ("flanger", "Classic", {})), ("phase", ("phaser", "Four-Stage", {})),
    ("trem", ("tremolo", "Opto", {})), ("vibe", ("vibe", "Chorus", {})),
    ("rotary", ("rotary", "Standard", {})), ("leslie", ("rotary", "Standard", {})),
    ("tape", ("echo", "Tape", {})), ("echo", ("echo", "Analog", {})),
    ("delay", ("echo", "Digital", {})), ("spring", ("verb", "Spring", {})),
    ("plate", ("verb", "Plate", {})), ("hall", ("verb", "Hall", {})),
    ("room", ("verb", "Room", {})), ("verb", ("verb", "Hall", {})),
    ("fuzz", ("dirt", "Muff", {})), ("dist", ("dirt", "Distortion", {})),
    ("drive", ("dirt", "Green", {})), ("boost", ("boost", "Clean", {})),
    ("comp", ("comp", "Studio", {})), ("limit", ("comp", "Limiter", {})),
    ("gate", ("gate", "Standard", {})), ("eq", ("geq", "7-Band", {})),
    ("crush", ("crusher", "Standard", {})), ("lofi", ("lofi", "Radio", {})),
    ("acoustic", ("acoustic", "Dreadnought", {})),
)

# Generic converters for a knob on a key the table does not know, by the
# knob's own name. Anything else is matched by parameter name and read 0-100.
_GENERIC = {
    ("echo", "time"): ("time_ms", raw()), ("echo", "feedback"): ("feedback", ECHO_FB),
    ("echo", "mix"): ("mix", ECHO_MIX), ("verb", "mix"): ("mix", VERB_MIX),
    ("verb", "time"): ("decay", VERB_TIME), ("pitch", "pitch"): ("semitones", raw()),
    ("pitch", "pitch1"): ("semitones", raw()), ("gate", "thresh"): ("threshold_db", raw()),
    ("dirt", "gain"): ("gain", DIRT_GAIN),
}

FX_MAP = {k: (g.type, g.model, dict(g.fixed)) for k, g in FX_GEAR.items()}   # legacy view

# --------------------------------------------------------------------------
# Amps: game key -> (Tanin voicing, the game's default knobs)
# --------------------------------------------------------------------------

_D = dict
_MAR = _D(Gain=88, Bass=75, Mid=66, Treble=66, Pres=30)
_ORA = _D(Gain=88, Bass=75, Mid=66, Treble=66)
_OLD = _D(Gain=88, Bass=75, Treble=66)

AMP_GEAR: dict[str, tuple[str, dict]] = {
    "Amp_AT120": ("Blackface", _D(Gain=50, Bass=44, Mid=66, Treble=66)),
    "Amp_AT20": ("Blackface", _D(Gain=32, Bass=50, Treble=85)),
    "Amp_BT15": ("Brit 45", _D(Gain=88, Bass=65, Mid=66, Treble=80)),
    "Amp_BT30": ("Chime 30", _D(Gain=72, Bass=65, Pres=66, Treble=74)),
    "Amp_BT45": ("Brit 45", _D(Gain=40, Bass=65, Mid=66, Treble=56)),
    "Amp_CA100": ("Cali Rectified", _D(Gain=100, Bass=55, Mid=85, Treble=100, Pres=30)),
    "Amp_CA38": ("Cali Clean", _D(Gain=65, Bass=80, Mid=80, Treble=70)),
    "Amp_CA85": ("Cali Lead", _D(Gain=12, Bass=71, Mid=42, Treble=74)),
    "Amp_CS100": ("Jazz SS", _D(Gain=12, Bass=60, Mid=60, Treble=75)),
    "Amp_CS120": ("Jazz SS", _D(Gain=5, Bass=60, Mid=60, Treble=70)),
    "Amp_CS90": ("Jazz SS", _D(Gain=2, Bass=60, Mid=60, Treble=70)),
    "Amp_EN30": ("Chime 30", _D(Gain=60, Bass=32, Treble=88, Mid=68, Pres=30)),
    "Amp_EN50": ("Citrus", _D(Gain=85, Bass=80, Mid=24, Treble=76)),
    "Amp_EpiphoneElectarCentury": ("Tweed Lux", _D(Gain=88)),
    "Amp_EpiphoneElectarM": ("Tweed Lux", _D(Gain=88)),
    "Amp_EpiphoneElectricHawaiian": ("Tweed Lux", _D(Gain=88, Tone=75)),
    "Amp_EpiphoneZephyr": ("Tweed Lux", _OLD),
    "Amp_GB100": ("Teutonic", _D(Gain=100, Bass=100, Mid=100, Treble=100, Pres=52)),
    "Amp_GB38": ("Teutonic", _D(Gain=65, Bass=55, Mid=85, Treble=80, Pres=30)),
    "Amp_GB50": ("Teutonic", _D(Gain=55, Bass=65, Mid=62, Treble=80, Pres=76)),
    "Amp_GibsonGA79": ("Tweed Lux", _OLD),
    "Amp_GibsonGA8": ("Tweed Lux", _OLD),
    "Amp_GibsonGA88": ("Tweed Lux", _OLD),
    "Amp_HG100": ("Hot Rod", _D(Gain=100, Bass=80, Mid=69, Treble=85)),
    "Amp_HG180": ("Hot Rod", _D(Gain=100, Bass=88, Mid=80, Treble=68)),
    "Amp_HG500": ("Cali Rectified", _D(Gain=100, Bass=65, Mid=44, Treble=86)),
    "Amp_Marshall1962Bluesbreaker": ("Brit 45", _MAR),
    "Amp_MarshallDSL100H": ("Brit Modern", _MAR),
    "Amp_MarshallDSL15H": ("Brit Modern", _MAR),
    "Amp_MarshallJCM800": ("Brit 800", _MAR),
    "Amp_MarshallJTM45": ("Brit 45", _MAR),
    "Amp_MarshallJVM410H": ("Brit Modern", _MAR),
    "Amp_MarshallPlexi": ("Brit Plexi", _D(Loudness1=88, Loudness2=88, Bass=75, Mid=66,
                                           Treble=66, Pres=30)),
    "Amp_OrangeAD50": ("Citrus", _ORA),
    "Amp_OrangeJimmyBean": ("Citrus", _ORA),
    "Amp_OrangeOR100": ("Citrus", _ORA),
    "Amp_OrangeOR50H": ("Citrus", _ORA),
    "Amp_OrangeRockerverb": ("Citrus", _ORA),
    "Amp_OrangeTinyTerror": ("Citrus", _D(Gain=88, Tone=75)),
    "Amp_TW22": ("Tweed Lux", _D(Gain=25, Bass=40, Mid=56, Treble=65)),
    "Amp_TW26": ("Tweed Lux", _D(Gain=64, Bass=44, Mid=55, Treble=76, Pres=69)),
    "Amp_TW40": ("Tweed Bass", _D(Gain=80, Bass=80, Mid=80, Treble=80, Pres=69)),
    "Bass_Amp_BT600B": ("Bass Tube", _D(Gain=20, Bass=75, Mid=65, Treble=75)),
    "Bass_Amp_BT880B": ("Bass Tube", _D(Gain=12, Bass=4, Mid=4, Treble=6)),
    "Bass_Amp_BT975B": ("Bass Tube", _D(Gain=65, Bass=5, Mid=6, Treble=4)),
    "Bass_Amp_CH300B": ("Bass SS", _D(Gain=2, Bass=2, Mid=-5, Treble=4)),
    "Bass_Amp_CH350B": ("Bass SS", _D(Gain=31, Bass=6, Treble=88)),
    "Bass_Amp_CH600B": ("Bass SS", _D(Gain=5, Bass=4, Treble=5)),
    "Bass_Amp_CS240B": ("Bass SS", _D(Gain=22, Bass=66, Treble=68)),
    "Bass_Amp_CS300B": ("Bass SS", _D(Gain=10, Bass=88, Treble=68)),
    "Bass_Amp_CS75B": ("Bass SS", _D(Gain=45, Bass=2, Mid=4, Treble=3)),
    "Bass_Amp_EdenE300": ("Bass SS", _D(Gain=12, Bass=4, Mid=4, Treble=-5)),
    "Bass_Amp_EdenWT550": ("Bass SS", _D(Gain=12, Bass=4, Mid=4, Treble=6)),
    "Bass_Amp_EdenWT800": ("Bass SS", _D(Gain=12, Bass=4, Mid=4, Treble=6)),
    "Bass_Amp_HT100B": ("Bass Tube", _D(Gain=66, Bass=88, Mid=68, Treble=44, Pres=30)),
    "Bass_Amp_HT300B": ("Bass Tube", _D(Gain=68, Bass=88, Mid=24, Treble=88)),
    "Bass_Amp_HT400B": ("Bass Tube", _D(Gain=100, Bass=4, Mid=4, Treble=4)),
    "Bass_Amp_LT25B": ("Bass Tube", _D(Gain=15, Bass=88, Mid=88, Treble=88)),
    "Bass_Amp_LT85B": ("Bass Tube", _D(Gain=44, Bass=44, Mid=44, Treble=44)),
    "Bass_Amp_OrangeAD200B": ("Bass Tube", _D(Gain=88, Bass=75, Mid=66, Treble=50)),
    "DI_Amp_BassDriver": ("DI Drive", _D(Gain=50, Bass=66, Pres=45, Treble=65)),
    "DI_Amp_MixerPre": ("Studio DI", _D(Gain=10, Bass=50, Mid=50, Treble=50)),
    "DI_Amp_TubePre": ("Tube Pre", _D(Gain=10, Bass=50, Mid=50, Treble=50)),
}
AMP_MAP = {k: v[0] for k, v in AMP_GEAR.items()}   # legacy view

# Amps whose Bass / Mid / Treble are +/-12 dB cut-boost controls, not 1-100.
_DB_EQ_AMPS = {"Bass_Amp_BT880B", "Bass_Amp_BT975B", "Bass_Amp_CH300B",
               "Bass_Amp_CH600B", "Bass_Amp_CS75B", "Bass_Amp_EdenE300",
               "Bass_Amp_EdenWT550", "Bass_Amp_EdenWT800", "Bass_Amp_HT400B"}

# For keys not in the table: substrings, checked in order.
_AMP_HINTS = (
    ("bass", "Bass Tube"), ("di_", "Studio DI"), ("tweed", "Tweed Lux"),
    ("rect", "Cali Rectified"), ("mesa", "Cali Lead"), ("orange", "Citrus"),
    ("vox", "Chime 30"), ("ac30", "Chime 30"), ("plexi", "Brit Plexi"),
    ("marshall", "Brit 800"), ("fender", "Blackface"), ("jazz", "Jazz SS"),
    ("gibson", "Tweed Lux"), ("epiphone", "Tweed Lux"),
    ("5150", "Hot Rod"), ("engl", "Teutonic"), ("diezel", "Teutonic"),
)

AMP_KNOBS = {
    "gain": "gain", "drive": "gain", "preamp": "gain", "sensitivity": "gain",
    "loudness1": "gain", "loudness2": "gain",
    "bass": "bass", "low": "bass",
    "mid": "mid", "middle": "mid", "mids": "mid",
    "treble": "treble", "high": "treble", "tone": "treble",
    "presence": "presence", "pres": "presence",
    "volume": "master", "master": "master", "output": "master",
}
# Real controls that have no counterpart worth a note in the song screen.
_AMP_QUIET = {"bright", "res", "punch", "midfreq", "lofreq", "hifreq", "lo", "hi",
              "lomid", "himid", "loshift", "hishift", "midshift", "enhance",
              "compression", "blend"}

# Where the game's 1-100 Gain lands on each Tanin family's own Gain knob.
# Tanin's high-gain voicings reach several times the gain of the amps they
# stand for at the top of the knob; a song tone with Gain at 100 should be
# tight, not a wall of intermodulation, so the top of the range is held back.
_GAIN_TAPER = {            # family: (lo, hi, curve)
    "Clean": (0.05, 0.75, 1.0),
    "Vintage": (0.10, 0.85, 1.0),
    "High gain": (0.15, 0.78, 1.1),
    "Bass": (0.05, 0.70, 1.0),
    "": (0.10, 0.80, 1.0),
}

# --------------------------------------------------------------------------
# Cabinets: speaker model -> Tanin cab, suffix -> mic and position
# --------------------------------------------------------------------------

CAB_GEAR: dict[str, str] = {
    "AT0112C": "1x12 Open", "AT1121C": "1x12 Open",
    "BT1120C": "1x12 Closed", "BT1121C": "1x12 Combo", "BT410C": "4x10 Tweed",
    "CA112C": "1x12 Closed", "CA215C": "2x15 Jazz", "CA412C": "4x12 V30",
    "CS1120C": "1x12 Combo", "CS1515C": "2x15 Jazz", "CS212C": "2x12 Open",
    "EN212C": "2x12 Vintage", "EN4120C": "4x12 Greenback",
    "GB412CMKI": "4x12 Classic", "GB412CMKII": "4x12 V30", "GB412CMKIII": "4x12 Modern",
    "HG2120C": "2x12 Closed", "HG212C": "2x12 Closed", "HG215C": "2x15 Jazz",
    "Marshall1936": "2x12 Closed", "Marshall1960AX": "4x12 Greenback",
    "Marshall1960a": "4x12 Classic", "Marshall1960TV": "4x12 Greenback",
    "OrangeJimmyBean": "1x12 Open", "OrangePPC212OB": "2x12 Open",
    "OrangePPC412": "4x12 V30",
    "PA1152C": "PA Speaker", "PA600C": "PA Speaker", "PA999C": "PA Speaker",
    "TW110C": "1x10 Tweed", "TW112C": "1x12 Open", "TW410C": "4x10 Tweed",
    "Audiophile": "Hi-Fi", "VintageHiFi": "Hi-Fi", "BoomBox": "Boombox",
    "CabinetRadio": "Console Radio", "Gramophone": "Gramophone", "JukeBox": "Jukebox",
    # bass
    "AT1150BC": "1x15 Bass", "AT810BC": "8x10 Bass", "BT115BC": "1x15 Bass",
    "BT212BC": "4x10 Bass", "BT410BC": "4x10 Bass", "CA1510BC": "1x15 Bass",
    "CH210BC": "4x10 Bass", "CH310BC": "4x10 Bass", "CH410BC": "4x10 Bass",
    "CS112BC": "1x15 Bass", "CS15BC": "1x15 Bass", "CS410BC": "4x10 Bass",
    "EdenD115XLT": "1x15 Bass", "EdenD212XLT": "4x10 Bass", "EdenD410XST": "4x10 Bass",
    "EdenD610XST": "8x10 Bass", "GB415BC": "1x15 Bass", "OrangeOBC115": "1x15 Bass",
    "OrangeOBC810": "8x10 Bass", "TW215BC": "1x15 Bass",
}
_CAB_LOW = {k.lower(): v for k, v in CAB_GEAR.items()}

# Unknown cabinets (a later DLC pack): family by key prefix, layout by digits.
CAB_SIZES = {
    ("tweed", "112"): "1x12 Open", ("tweed", "110"): "1x10 Tweed",
    ("tweed", "410"): "4x10 Tweed", ("tweed", "212"): "2x12 Open",
    ("american", "112"): "1x12 Open", ("american", "212"): "2x12 Open",
    ("american", "410"): "4x10 Tweed", ("american", "115"): "2x15 Jazz",
    ("british", "412"): "4x12 Greenback", ("british", "212"): "2x12 Closed",
    ("british", "112"): "1x12 Closed",
    ("modern", "412"): "4x12 V30", ("modern", "212"): "2x12 Closed",
    ("modern", "112"): "1x12 Closed", ("modern", "215"): "2x15 Jazz",
    ("bass", "810"): "8x10 Bass", ("bass", "410"): "4x10 Bass",
    ("bass", "115"): "1x15 Bass", ("bass", "415"): "1x15 Bass",
    ("bass", "210"): "4x10 Bass", ("bass", "215"): "1x15 Bass",
    (None, "110"): "1x10 Tweed", (None, "112"): "1x12 Combo",
    (None, "212"): "2x12 Vintage", (None, "410"): "4x10 Tweed",
    (None, "412"): "4x12 Classic", (None, "115"): "2x15 Jazz",
    (None, "215"): "2x15 Jazz", (None, "810"): "8x10 Bass", (None, "18"): "1x8 Lo-Fi",
}

_CAB_FAMILY = (
    ("Bass_Cab", "bass"), ("Cab_TW", "tweed"), ("Cab_AT", "american"),
    ("Cab_CS", "american"), ("Cab_BT", "british"), ("Cab_Marshall", "british"),
    ("Cab_Vox", "british"), ("Cab_CA", "modern"), ("Cab_GB", "modern"),
    ("Cab_HG", "modern"), ("Cab_EN", "british"), ("Cab_Mesa", "modern"),
    ("Cab_Orange", "modern"), ("Cab_Fender", "american"), ("Cab_Ampeg", "bass"),
)

CAB_SPECIAL = {
    "boombox": "Boombox", "gramophone": "Gramophone", "radio": "Console Radio",
    "jukebox": "Jukebox", "pa": "PA Speaker", "hifi": "Hi-Fi", "lofi": "1x8 Lo-Fi",
}

MIC_SUFFIX = {"57": "Dynamic", "ribbon": "Ribbon", "condenser": "Condenser",
              "tube": "Tube", "dynamic": "Dynamic"}
MIC_POSITION = {"cone": 0.7, "edge": 0.42, "offaxis": 0.2}

# Legacy hook: per-knob overrides from an audit of real tone files,
# (gear key or "*", knob suffix) -> (param, "unit" | "raw").
KNOB_OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {}

_HIGH_GAIN = {name for name, m in AMP_MODELS.items()
              if getattr(m, "family", "") == "High gain"} | {"Lead", "Metal"}

SLOT_GROUPS = (("pre", "PrePedal"), ("loop", "PostPedal"), ("rack", "Rack"))


# --------------------------------------------------------------------------
# Lookup helpers
# --------------------------------------------------------------------------

def knob_suffix(name: str) -> str:
    """``Pedal_UKWah_Position`` -> ``position``; ``Pedal_EQ8_1600`` -> ``1600``."""
    return _norm(str(name).rsplit("_", 1)[-1])


def lookup_amp(key: str) -> tuple[str, bool]:
    """(Tanin amp model, exact match?)."""
    if key in AMP_GEAR:
        return AMP_GEAR[key][0], True
    low = str(key).lower()
    for k, v in AMP_GEAR.items():
        if k.lower() == low:
            return v[0], True
    for hint, model in _AMP_HINTS:
        if hint in low:
            return model, False
    return "Crunch", False


_MIC_RE = re.compile(r"_(57|condenser|tube|ribbon|dynamic)(_(cone|edge|offaxis))?$", re.I)


def lookup_cab(key: str) -> tuple[str, str, float, bool]:
    """(cab model, mic, mic position, exact?) from a cabinet key."""
    key = str(key or "")
    low = key.lower()
    mic, pos = "Dynamic", 0.5
    for part in low.split("_"):
        if part in MIC_SUFFIX:
            mic = MIC_SUFFIX[part]
        if part in MIC_POSITION:
            pos = MIC_POSITION[part]
    body = re.sub(r"^(bass_|ibex_)?cab_", "", _MIC_RE.sub("", key), flags=re.I)
    if body.lower() in _CAB_LOW:
        return _CAB_LOW[body.lower()], mic, pos, True
    for hint, cab in CAB_SPECIAL.items():
        if re.search(rf"(^|_){hint}", low):
            return cab, mic, pos, True
    fam = None
    for prefix, f in _CAB_FAMILY:
        if key.startswith(prefix) or prefix.lower() in low:
            fam = f
            break
    m = re.search(r"([1248])x?(08|10|12|15|18)", body.split("_")[0])
    layout = m.group(1) + m.group(2) if m else ""
    if (fam, layout) in CAB_SIZES:
        return CAB_SIZES[(fam, layout)], mic, pos, False
    if (None, layout) in CAB_SIZES:
        return CAB_SIZES[(None, layout)], mic, pos, False
    fallback = {"bass": "8x10 Bass", "tweed": "1x12 Open", "american": "2x12 Open",
                "british": "4x12 Greenback", "modern": "4x12 V30"}.get(fam, "4x12 Classic")
    return fallback, mic, pos, False


def lookup_gear(key: str) -> Gear | None:
    """The table entry for a pedal or rack key, or None."""
    if key in FX_GEAR:
        return FX_GEAR[key]
    low = str(key).lower()
    for k, g in FX_GEAR.items():
        if k.lower() == low:
            return g
    # Bass/Ibex variants of a known pedal: match on the part after "Pedal_".
    tail = _norm(re.sub(r"^(bass_|ibex_)?(pedal|rack)_", "", low))
    for k, g in FX_GEAR.items():
        if _norm(k.split("_", 1)[-1]) == tail:
            return g
    return None


def lookup_fx(key: str) -> tuple[str, str, dict, bool] | None:
    """(Tanin effect type, model, fixed params, exact?) or None."""
    g = lookup_gear(key)
    if g is not None:
        return g.type, g.model, dict(g.fixed), True
    low = str(key).lower()
    for hint, (t, m, fixed) in _FX_HINTS:
        if hint in low:
            return t, m, dict(fixed), False
    return None


def _param_index(cls) -> dict[str, object]:
    idx = {}
    for p in cls.PARAMS:
        for nm in (p.name, p.label, *p.aliases):
            idx.setdefault(_norm(nm), p)
    return idx


def knob_value(p, v, how: str | None = None):
    """Translate one knob value onto Tanin parameter ``p`` when nothing
    better is known about the knob: 0-100 unless it is clearly not."""
    if p.kind == "choice":
        if isinstance(v, str):
            for c in p.choices:
                if _norm(c) == _norm(v):
                    return c
            return p.default
        fv = float(v)
        if fv.is_integer() and 0 <= fv < len(p.choices) and how != "unit":
            return p.choices[int(fv)]
        return p.from_unit(fv / 100.0)
    if p.kind == "bool":
        return float(v) >= 50.0 if float(v) > 1.0 else bool(v)
    fv = float(v)
    if how is None:
        if (p.unit == "dB" and p.lo < 0.0) or fv < 0.0 or fv > 100.0:
            how = "raw"
        else:
            how = "unit"
    if how == "raw":
        return p.clamp(fv)
    return p.clamp(p.from_unit(fv / 100.0))


def _geq_band(cls, model, kname):
    """Graphic EQ knobs are named by frequency (``..._400``, ``..._1.6k``,
    ``..._3200Hz``): pick the nearest Tanin band."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k)?(?:hz)?$", str(kname).rsplit("_", 1)[-1].lower())
    if not m:
        return None
    f = float(m.group(1)) * (1000.0 if m.group(2) else 1.0)
    if f <= 0:
        return None
    bands = cls.bands(model)
    i = min(range(len(bands)), key=lambda j: abs(math.log(bands[j] / f)))
    return next(q for q in cls.PARAMS if q.name == f"b{i + 1}")


def _knobs(slot: dict) -> dict:
    k = slot.get("Knobs")
    if not isinstance(k, dict):
        k = slot.get("KnobValues")
    return k if isinstance(k, dict) else {}


def knob_target(key: str, knob: str) -> str:
    """Where a knob of a pedal/rack key goes: a parameter name, "ignored",
    or "unmatched". For tools/gear_audit.py."""
    hit = lookup_fx(key)
    if hit is None:
        return "unmatched"
    suf = knob_suffix(knob)
    g = lookup_gear(key)
    if g is not None and suf in g.knobs:
        return g.knobs[suf][0] if g.knobs[suf][0] != "_" else "ignored"
    cls = FX_TYPES[hit[0]]
    if cls.TYPE == "geq":
        p = _geq_band(cls, hit[1], knob)
        if p is not None:
            return p.name
    if (hit[0], suf) in _GENERIC:
        return _GENERIC[(hit[0], suf)][0]
    p = _param_index(cls).get(suf)
    return p.name if p is not None else "unmatched"


# --------------------------------------------------------------------------
# Tone -> preset
# --------------------------------------------------------------------------

def gear_list(tone: dict) -> dict:
    """Accept a tone, a {"GearList": ...} wrapper or a bare gear list."""
    if not isinstance(tone, dict):
        return {}
    for k in ("GearList", "gearList", "Gear"):
        if isinstance(tone.get(k), dict):
            return tone[k]
    return tone


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _amp_preset(key: str, knobs: dict, notes: list) -> dict:
    model, exact = lookup_amp(key)
    if not exact:
        notes.append(f"amp {key}: no exact match, using {model}")
    values = dict(AMP_GEAR.get(key, ("", {}))[1])
    for kname, v in knobs.items():
        fv = _num(v)
        if fv is not None:
            values[knob_suffix(kname)] = fv
    values = {knob_suffix(k): v for k, v in values.items()}
    fam = getattr(AMP_MODELS.get(model), "family", "")
    lo, hi, curve = _GAIN_TAPER.get(fam, _GAIN_TAPER[""])
    a = {"enabled": True, "model": model, "master": 0.5, "sag": 0.3}
    db_eq = key in _DB_EQ_AMPS
    gains = []
    for suf, fv in values.items():
        dst = AMP_KNOBS.get(suf)
        if dst == "gain":
            gains.append(fv)
        elif dst in ("bass", "mid", "treble") and db_eq:
            a[dst] = min(max(0.5 + fv / 24.0, 0.0), 1.0)
        elif dst == "master":
            continue          # loudness is matched afterwards, see levelmatch
        elif dst:
            a[dst] = _u(fv, 0.0, 100.0)
        elif suf not in _AMP_QUIET and not re.fullmatch(r"[\d.]+k?(hz)?", suf):
            notes.append(f"amp knob {suf}: not used")
    if gains:
        a["gain"] = lo + (hi - lo) * _u(max(gains), 0.0, 100.0) ** curve
    return a


def _slot_preset(key: str, knobs: dict, notes: list) -> dict | None:
    hit = lookup_fx(key)
    if hit is None:
        notes.append(f"{key}: no Tanin equivalent")
        return None
    t, model, params, exact = hit
    cls = FX_TYPES[t]
    names = {p.name: p for p in cls.PARAMS}
    idx = _param_index(cls)
    g = lookup_gear(key)
    if not exact:
        notes.append(f"{key}: guessed as {cls.LABEL} ({model})")
    elif g is not None and g.approx:
        notes.append(f"{key}: {g.approx}")
    params["model"] = model

    def put(param, value):
        if param == "model":
            if value in cls.MODELS:
                params["model"] = value
        elif param in names:
            params[param] = names[param].clamp(value)

    seen = set()
    # The game's own defaults first, so a knob the tone leaves out is where
    # the game would have it, not where Tanin's effect happens to start.
    if g is not None:
        for suf, (param, conv, default) in g.knobs.items():
            if param != "_" and default is not None:
                try:
                    put(param, conv(default))
                except (TypeError, ValueError):
                    pass
    for kname, v in knobs.items():
        suf = knob_suffix(kname)
        ov = KNOB_OVERRIDES.get((key, suf)) or KNOB_OVERRIDES.get(("*", suf))
        try:
            if ov and ov[0] in names:
                put(ov[0], knob_value(names[ov[0]], v, ov[1]))
                continue
            if g is not None and suf in g.knobs:
                param, conv, _ = g.knobs[suf]
                if param != "_":
                    fv = _num(v)
                    if fv is None:
                        raise ValueError
                    put(param, conv(fv))
                seen.add(suf)
                continue
            if t == "geq":
                p = _geq_band(cls, params["model"], kname)
                if p is not None:
                    params[p.name] = p.clamp(float(v))
                    continue
            if (t, suf) in _GENERIC:
                param, conv = _GENERIC[(t, suf)]
                put(param, conv(float(v)))
                continue
            p = idx.get(suf)
            if p is None:
                notes.append(f"{key} knob {kname}: no matching control")
                continue
            params[p.name] = knob_value(p, v)
        except (TypeError, ValueError):
            notes.append(f"{key} knob {kname}: unreadable value {v!r}")
    if t == "chorus":
        _tame_chorus(params)
    return {"type": t, "enabled": True, "params": params}


# A chorus detunes its second voice by depth x rate. Pedals keep that product
# in check (turn the rate up and the sweep gets shallower); two independent
# knobs do not, and a fast, deep setting is a seasick vibrato that reads as
# an out-of-tune guitar. Hold the detune to what a chorus pedal can do.
_CHORUS_MAX_CENTS = 28.0


def _tame_chorus(params: dict) -> None:
    from .dsp.fx.mod import CHORUS_VOICES
    dmax_ms = CHORUS_VOICES.get(params.get("model"), CHORUS_VOICES["Classic"])[2]
    rate = float(params.get("rate", 0.8))
    if params.get("model") == "Dimension":
        rate *= 0.5
    depth = float(params.get("depth", 0.5))
    ratio = 2.0 ** (_CHORUS_MAX_CENTS / 1200.0) - 1.0
    limit = ratio / (2.0 * math.pi * max(rate, 0.01) * dmax_ms * 1e-3)
    if depth > limit:
        params["depth"] = max(limit, 0.02)


def tone_to_preset(tone: dict) -> tuple[dict, list[str]]:
    """Build a Tanin preset from a song tone. Returns (preset, notes); notes
    list anything unmapped or approximated, for the song screen."""
    gear = gear_list(tone)
    notes: list[str] = []
    preset: dict = {
        "gate": {"enabled": False}, "comp": {"enabled": False},
        "drive": {"enabled": False}, "ir": {"enabled": False},
        "mod": {"enabled": False}, "delay": {"enabled": False},
        "reverb": {"enabled": False}, "output": {"volume_db": -6.0},
    }

    # Amp
    amp = gear.get("Amp") if isinstance(gear.get("Amp"), dict) else {}
    akey = amp.get("Key") or amp.get("PedalKey") or ""
    akey = akey if isinstance(akey, str) else ""
    if akey:
        a = _amp_preset(akey, _knobs(amp), notes)
        preset["amp"] = a
        if a["model"] in _HIGH_GAIN:
            preset["gate"] = {"enabled": True, "threshold_db": -58.0,
                              "attack_ms": 1.0, "release_ms": 90.0}
    else:
        preset["amp"] = {"enabled": False}

    # Cab
    cab = gear.get("Cabinet") if isinstance(gear.get("Cabinet"), dict) else {}
    ckey = cab.get("Key") or cab.get("PedalKey") or ""
    ckey = ckey if isinstance(ckey, str) else ""
    if ckey:
        cm, mic, pos, exact = lookup_cab(ckey)
        if not exact:
            notes.append(f"cab {ckey}: closest is {cm}")
        preset["cab"] = {"enabled": True, "model": cm, "mic": mic,
                         "position": pos, "distance": 0.3}
    else:
        preset["cab"] = {"enabled": bool(akey)}

    # Pedals and rack
    for rack, prefix in SLOT_GROUPS:
        slots = []
        for i in range(1, 5):
            s = gear.get(f"{prefix}{i}")
            if not isinstance(s, dict):
                continue
            key = s.get("Key") or s.get("PedalKey") or ""
            if not isinstance(key, str) or not key:
                continue
            slot = _slot_preset(key, _knobs(s), notes)
            if slot is not None:
                slots.append(slot)
        while len(slots) < 4:
            slots.append({"type": "", "enabled": True, "params": {}})
        preset[rack] = {"enabled": True, "slots": slots[:4]}
    return preset, notes


def default_tone(amp_key: str = "", cab_key: str = "", **slots) -> dict:
    """A game-shaped tone with every knob at the game's default. ``slots``
    are e.g. ``PrePedal1="Pedal_Chorus"``. For tests and tools/tone_lab.py."""
    gear: dict = {}
    if amp_key:
        gear["Amp"] = {"Key": amp_key, "KnobValues": {
            f"{amp_key}_{k}": v for k, v in AMP_GEAR.get(amp_key, ("", {}))[1].items()}}
        if not cab_key:
            cab_key = "Bass_Cab_AT810BC_57_Cone" if "Bass" in amp_key else "Cab_GB412CMKI_57_Cone"
    if cab_key:
        gear["Cabinet"] = {"Key": cab_key, "KnobValues": {}}
    for slot, key in slots.items():
        g = FX_GEAR.get(key)
        gear[slot] = {"Key": key, "KnobValues": {} if g is None else {
            f"{key}_{suf}": d for suf, (p, c, d) in g.knobs.items() if d is not None}}
    return {"GearList": gear}


def known_targets_ok() -> list[str]:
    """Every target named in the tables exists in Tanin. Returns problems."""
    bad = []
    for k, (m, _) in AMP_GEAR.items():
        if m not in AMP_MODELS:
            bad.append(f"{k} -> amp {m}")
    for _, m in _AMP_HINTS:
        if m not in AMP_MODELS:
            bad.append(f"hint -> amp {m}")
    for m in (*CAB_GEAR.values(), *CAB_SIZES.values(), *CAB_SPECIAL.values()):
        if m not in CAB_MODELS:
            bad.append(f"cab {m}")
    for m in MIC_SUFFIX.values():
        if m not in MIC_TILT:
            bad.append(f"mic {m}")
    for k, g in FX_GEAR.items():
        cls = FX_TYPES.get(g.type)
        if cls is None or g.model not in cls.MODELS:
            bad.append(f"{k} -> {g.type}/{g.model}")
            continue
        names = {p.name: p for p in cls.PARAMS}
        for pn, pv in g.fixed.items():
            if pn not in names or names[pn].clamp(pv) != pv:
                bad.append(f"{k} fixed {pn}={pv}")
        for suf, (param, conv, default) in g.knobs.items():
            if param == "_":
                continue
            if param != "model" and param not in names:
                bad.append(f"{k} knob {suf} -> unknown param {param}")
                continue
            # the converter must give a usable value across the knob's travel
            for v in ((default,) if default is not None else ()) + (0.0, 1.0, 50.0, 100.0):
                try:
                    out = conv(v)
                except Exception as exc:  # noqa: BLE001
                    bad.append(f"{k} knob {suf}: {exc!r}")
                    break
                if param == "model":
                    if out not in cls.MODELS:
                        bad.append(f"{k} knob {suf} -> model {out}")
                        break
                elif names[param].kind == "choice":
                    if out not in names[param].choices:
                        bad.append(f"{k} knob {suf} -> choice {out}")
                        break
                elif not isinstance(out, (int, float)) or not math.isfinite(out):
                    bad.append(f"{k} knob {suf} -> {out!r}")
                    break
    for k, (t, m, fixed) in _FX_HINTS:
        cls = FX_TYPES.get(t)
        if cls is None or m not in cls.MODELS:
            bad.append(f"hint {k} -> {t}/{m}")
    return bad
