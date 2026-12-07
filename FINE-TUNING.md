# Fine-Tuning a Voice Model: How This One Was Built, and How to Build Your Own

This guide teaches the complete build of the voice model published in
this repository: how a recorded session became a trained text-to-speech
model, stage by stage, and how you can walk the same path to build a
custom model of your own voice. It is a teaching document, not a command
list. Every stage explains what the stage does, why it exists, what goes
wrong without it, and how you can tell it worked.

Everything here traces to the two repositories that hold the build:

- This repository, `aries-voice-tts`: the corpus, the packaged voice,
  the trained model, and the record of how the model was made.
- `voice-asset-format`: the Voice Asset Format Specification (SPEC.md,
  version 1.0.0), the packaging tool (`tools/voicepack.py`), the
  recording script, and the capture kit.

Where the repositories do not document a detail, this guide says so in
plain words and leaves the gap open. Nothing is filled in with a guess.
A consolidated list of the gaps is at the end.

## First, the words this guide uses

These terms carry the whole build. Each is explained once here and used
with that meaning throughout.

- **Corpus.** The body of recorded speech a model is learned from. In
  this build the corpus is a fixed set of 61 short recordings called the
  standard corpus, defined by the specification so that any voice can be
  recorded the same way and corpora can be compared across voices.
- **Phoneme.** The smallest unit of sound that changes a word's meaning:
  the difference between "pat" and "bat" is one phoneme. English has
  roughly forty of them. The format names them with ARPAbet, a written
  inventory of phoneme symbols (SPEC section 6.1).
- **Viseme.** The mouth shape that goes with a phoneme, used for lip
  synchronization. A phoneme is what a sound is; a viseme is what it
  looks like.
- **Model.** The trained file itself: a large set of numbers (called
  weights) that together turn text into speech audio. This repository's
  model is a VITS model in Piper architecture, stored as an ONNX file.
  ONNX is an open file format for machine learning models, chosen by the
  specification (section 5) because runtimes for it exist on every
  target platform.
- **Fine-tuning.** Starting training from a model that already knows how
  to speak, and continuing its training on a small corpus of one voice
  until the voice becomes that voice. The alternative, training from
  nothing, needs enormous amounts of speech. Fine-tuning is why a few
  minutes of one person's recordings can be enough: the base model
  already knows English, pronunciation, and how speech sounds; the
  fine-tune teaches it whose voice to speak with.
- **Epoch.** One complete pass of the training program over the whole
  corpus. Training runs for many epochs because the model improves a
  little on each pass.
- **Checkpoint.** A saved copy of the weights at a point during
  training, named by its epoch. Checkpoint selection means measuring
  several checkpoints and publishing the one that provably sounds most
  like the actor, instead of assuming the last one is best.
- **Held-out line.** A line of text that is not in the corpus, used only
  for testing. If a model can speak a line it was never trained on, it
  has learned the voice rather than memorized the recordings.
- **Provenance.** The record of where something came from: who recorded
  the corpus, from what material, with what tool, and under what
  consent. In this format provenance is not a courtesy note. A package
  without a complete provenance record is invalid (SPEC section 2.2).

## The path on one page

The repository's own README states the pipeline in five steps. This
guide teaches each one:

1. Record the standard corpus and check it. (Stage 1 and Stage 2)
2. Segment the take into the labeled corpus items. (Stage 3)
3. Package the items as a voicepack under the Voice Asset Format.
   (Stage 3)
4. Fine-tune the model on the packaged corpus. (Stage 4)
5. Measure the checkpoints, select one, verify by ear, and publish.
   (Stage 5)
6. Load the finished model and speak with it. (Stage 6)

## Before you start: rights, licenses, and prerequisites

Read this section before recording anything, because it decides what
"your own custom model" can mean.

**Ownership.** The README's Ownership section states the terms this
build was published under: the voice, the corpus, and the trained model
are the property of Aries Hilton. Under the Kindling model, the artist
owns the model built on their voice. The pipeline code in this
repository is released under Apache-2.0; the voice model and corpus are
all rights reserved by the artist and are not covered by that license.
The package manifest carries the same terms in machine-readable form:
"All rights reserved - (C) 2026 Aries Hilton (LicenseRef-Proprietary)".

**What that means for you.** The method in this guide is fully public
and the tooling is open: the Voice Asset Format specification and
documentation are CC BY 4.0, and the format's tooling and engine code
are Apache-2.0 (see Licensing in the voice-asset-format README). The
base checkpoint this build started from is a Piper project checkpoint
under the MIT License. So you can follow this exact path with your own
voice and own the model you build, the same way this one is owned. What
the licenses do not grant is rights over Aries Hilton's voice itself:
his corpus and his trained weights are his property, and a model of his
voice is his to license or withhold. Build your own voice with this
method freely; treat his voice as his.

**Prerequisites, as the repositories state them.**

- Recording: a phone and the capture kit. The kit is an iPhone session
  and needs no computer in the chain.
- Packaging: Python 3 and nothing else. `tools/voicepack.py` uses only
  the Python standard library (stated in its own header), and the corpus
  self-check is standard library only as well.
- Training: the Piper trainer (`piper_train`). The one hardware fact
  the record states is that this model was trained on CPU. The
  repositories publish no hardware requirements, no training duration,
  and no operating system requirement for the training stage. Treat any
  requirements list from elsewhere as that source's claim, not this
  build's record.
- Loading a finished model: Python 3.9 or newer and one install,
  `pip install piper-tts` (offline kit README).

## Stage 1: Record the corpus

**What this stage does.** It captures the raw material the model will be
learned from: one actor, one quiet room, reading a fixed script. The
script is the standard corpus of SPEC section 6.5, and its reference
instance is `examples/recording-script.md` in the voice-asset-format
repository. The capture kit in that repository
(`examples/voice-corpus-capture-kit.md`) turns the script into a guided
phone recording session, item by item, in recording order.

**Why the script is fixed.** A model can only learn sounds it has heard.
If the corpus is whatever the actor felt like reading, some sounds of
English may never appear in it, and the model will guess at those sounds
forever after. The standard corpus is designed so that cannot happen
quietly: its six sets each exist to cover a different failure.

- **A, the phonetic coverage paragraph** (the Rainbow Passage): the full
  phoneme inventory inside connected prose, where sounds influence their
  neighbors the way they do in real speech.
- **B, the phoneme coverage word list** (about 130 words): every
  phoneme in initial, medial, and final position in a word, because a
  sound at the start of a word is physically not the same event as that
  sound at the end of one. Stage 2 teaches this in full.
- **C, ten connected-speech sentences:** whole sentences, so the model
  learns how words run together across their boundaries.
- **D, the delivery set:** six lines, each performed six ways (neutral,
  warm, firm, angry, whisper, excited), 36 items. These ground the
  package's delivery controls in observed variation: the format's
  emotion controls (SPEC section 6.2) are meant to be built from how
  the actor actually sounds when warm or angry, not extrapolated from
  one flat reading.
- **E, numbers and letters, spoken in full:** digits and the alphabet
  are their own small vocabulary and models fumble them unless they
  were recorded deliberately.
- **F, twelve game lines:** short command and reaction lines, the
  domain lines of the package's intended use (SPEC section 6.5).

**How the real session went.** The corpus in this repository was
recorded by the artist on November 21, 2026, in two takes, and the
package's provenance record describes them honestly: an original take
(M4A, 366.99 seconds) covering 50 items, and a top-up take the same day
supplying the 11 items missing from the first. Together they make the
61 planned items, 253.22 seconds of speech. The top-up take also
contained two bonus items beyond the script, published as
`E2-nato-letters.wav` and `E3-nato-numbers.wav`, for 63 corpus files in
total. Two imperfections are recorded rather than hidden: the A1 take
contains a false start that the actor immediately re-read, retained as
recorded; and the delivery labels on the D items were assigned by script
order during segmentation and are provisional, not acoustically
verified. That is what a provenance record is for: the next person does
not have to guess what the source material actually is.

**What goes wrong without care here.** Every later stage trusts this
one. A noisy room teaches the model the room. Inconsistent distance
from the microphone makes one corpus sound like several spaces. A
missing item is a sound or a delivery the model never learns. None of
these can be repaired by training; they can only be re-recorded.

**How you can tell it worked.** Run the corpus self-check from the
voice-asset-format repository against the folder of clips:

```
python3 voice-corpus-self-check.py <folder-of-clips>
```

The self-check is a reporting tool, not a fixer: it names missing items,
wrongly named files (with the exact name each should carry), wrong
formats, unreadable or empty clips, and audio files that are not part
of the standard corpus, and it changes nothing. Its verdict is
`RESULT: COMPLETE` only when all 61 clips are present, correctly named,
and readable WAV files. Naming is exact because release verification is
exact (SPEC section 4.1.2): `D3-Warm.wav` with a capital W is a
different file from `D3-warm.wav`, and the check will say so.

## Stage 2: Phoneme coverage, the idea under the script

This stage is a concept, not an action. It is the reason Stage 1's
script is shaped the way it is, and understanding it is what separates
following the recipe from knowing why the recipe works.

**What a phoneme inventory is.** A text-to-speech model does not read
letters; it reads sounds. Before synthesis, text is converted into a
sequence of phonemes, and the model pronounces the phonemes. The
inventory is the fixed list of phonemes the system works with. This
format declares ARPAbet (SPEC section 6.1). The trained model in this
repository works with an espeak phoneme scheme: its configuration
(`model/aries-hilton.onnx.json`) records `phoneme_type: espeak`,
`espeak.voice: en-us`, and a phoneme-to-id map of 166 symbols, which the
package's model record describes as a "166-symbol en-US espeak phoneme
map".

**Why position matters.** Sounds change shape depending on where they
sit. The /t/ at the start of "top", the /t/ in the middle of "water",
and the /t/ at the end of "cat" are three different physical events, a
phenomenon called coarticulation: the mouth is always traveling between
sounds, and each sound is colored by its neighbors. A corpus that only
ever shows a phoneme in one position teaches the model one third of
that phoneme. That is why set B of the standard corpus puts every
phoneme in initial, medial, and final position, and why set A and set C
exist: the paragraph and the sentences show the phonemes traveling
through connected speech, which is where they will be used.

**Why the package carries a phoneme file.** A voicepack includes
`phonemes.json`, which maps every phoneme of the declared inventory to
a viseme, one of the fifteen mouth shapes the specification requires
(`sil`, `PP`, `FF`, `TH`, `DD`, `kk`, `CH`, `SS`, `nn`, `RR`, `aa`,
`E`, `ih`, `oh`, `ou`). Lip synchronization converts the phoneme
sequence of a line into the viseme sequence and shows it on a
character's face. The mapping must be complete in both directions:
every phoneme mapped, and every one of the fifteen visemes reached by
at least one phoneme, so a character rig built to the set is fully
exercised by any conforming voice (SPEC section 6.1). The validator
enforces both directions; a package with an unmapped phoneme or an
unreached viseme is invalid. In this repository's package, for example,
the ARPAbet phoneme `AA` maps to viseme `aa`, `B` to `PP`, and `SH` to
`CH`.

**Names and invented words.** Automatic text analysis handles names
poorly, so a package also carries `pronunciations.json`: word-to-phoneme
overrides that a runtime must consult before its default analysis (SPEC
section 6.3). This package's table carries eight entries, including the
names that matter to it: `aries`, `hilton`, `frozen`, `flames`,
`kindling`, `voicepack`. If your voice will speak names the dictionary
does not know, this file is where you teach the package to say them.

**What goes wrong without coverage.** A phoneme the model never heard
in training gets pronounced as a guess, forever, in every line that
uses it. A phoneme missing from `phonemes.json` does not fail quietly
either: validation rejects the package. Coverage is the cheapest stage
to get right and the most expensive to discover late, because the fix
is always the same: go back to Stage 1 and record what was missed.

**How you can tell it worked.** Two checks. The self-check in Stage 1
proves the recorded sets are all present, which is coverage of the
script. The validator in Stage 3 proves the package's phoneme mapping
is complete, which is coverage of the inventory. Both must pass; each
checks a different half of the same promise.

## Stage 3: Segment the take, then package it

**What segmentation does.** A recording session produces long takes;
the corpus is a set of short labeled items. Segmentation cuts the takes
into the 61 items and matches each item to its script text. The README
describes the result as 61 labeled items "segmented from the original
take against the script, each with a manifest entry (item, start, end,
duration, matched text)", and the package's provenance record names the
method: "corpus segmentation by local faster-whisper alignment of the
two recorded takes", that is, a speech-recognition system listened to
the takes and aligned the recognized words against the known script to
find each item's boundaries. The corpus files are published at their
recorded 44100 Hz (the repository's verification suite checks them at
that rate).

*Not documented in the repositories:* the segmentation script itself is
not published in either repository, and the per-item segmentation
manifest the README describes is not included as a file. The method and
its result (the 63 published corpus files) are documented; the tool
that performed the cut is not part of the public record.

**What packaging does.** Packaging assembles a source directory into a
`.voicepack` file: a ZIP archive with a fixed internal layout (SPEC
section 3). The layout of the real package in this repository is the
worked example:

- `manifest.json`: identity, license, provenance, the model
  declaration, and a SHA-256 hash of every other file in the archive.
- `model/`: the model slot. After Stage 4 it holds
  `aries-hilton.onnx`, its configuration `aries-hilton.onnx.json`, and
  `model.json`, the training and selection record taught in Stage 5.
- `phonemes.json` and `pronunciations.json`: Stage 2's tables.
- `delivery.json`: the delivery controls. This package declares three
  parameters with ranges (`rate` 0.5 to 2.0, `pitch_shift` -12 to 12
  semitones, `intensity` 0 to 1) and six emotions defined as values of
  those parameters, for example `angry` as intensity 0.95, pitch shift
  -2.0, rate 1.08 (SPEC section 6.2).
- `samples/`: reference lines with their transcripts, so a developer
  can hear the voice before installing it and a runtime's output can be
  compared against ground truth (SPEC section 6.4). Where the samples
  are synthesized by the model rather than recorded, the sample text
  files say so, as this package's do.

The corpus itself is deliberately **not** inside the archive. It is
published beside the package in a directory named `corpus` (SPEC
section 4.1.2), and the manifest's provenance record carries the
SHA-256 hash of every corpus file. This is the format's core
provability mechanism (SPEC section 2.3): anyone can hash the published
corpus and compare it with the manifest, which makes three things
provable rather than asserted: that the model derives from the named
source and nothing else; that a model not derived from this corpus
cannot be attributed to the actor; and that the voice was consented at
the source, because corpus, consent statement, and model are bound
together by hashes in one record.

**The commands, taught.** The tool is `tools/voicepack.py` in the
voice-asset-format repository. It uses only the Python standard library.

```
python3 tools/voicepack.py create <source-directory> <output.voicepack>
```

`create` reads the source directory's `manifest.json`, computes the
SHA-256 hash of every file it packs, writes those hashes into the
manifest's `files` map, and writes the archive. You do not compute
hashes by hand; you write the manifest's identity, license, provenance,
and model fields, and the tool binds the contents to them.

```
python3 tools/voicepack.py validate <package.voicepack> --corpus <corpus-directory>
```

`validate` checks the package against the specification: required
files present, every manifest field in place, the model status legal,
every file's hash matching the manifest, no unlisted files, the
phoneme mapping complete in both directions, the delivery parameters
and emotions inside their declared ranges, and every pronunciation
using declared phonemes. With `--corpus` it additionally performs the
release verification of section 4.1.2: it hashes every file in the
corpus directory and requires the result to be identical to the
manifest's corpus record, every declared file present with a matching
hash and no undeclared audio file present. The format repository's own
corpus README gives the same command against its example package:

```
python3 tools/voicepack.py validate \
    examples/aries-hilton-reference.voicepack --corpus examples/corpus
```

```
python3 tools/voicepack.py inspect <package.voicepack>
```

`inspect` prints the package's identity, license, model status, and
corpus record in human-readable form, and runs validation as part of
the summary. For a package whose status is `reference`, it prints the
honesty note explicitly: output is placeholder synthesis, not the
actor's voice.

**The honesty rule, because packaging is where it bites.** The
manifest's model declaration carries a `status` field with exactly two
legal values (SPEC section 7): `trained`, meaning the model slot holds
a model trained on the credited actor's voice; and `reference`, meaning
the slot holds a placeholder implementation whose output is not the
actor's voice and must never be presented as it. A package with any
other status, or none, is invalid, and runtimes must surface the status
wherever the voice is offered. This repository's own history shows the
rule working: the November 21, 2026 package declared `reference`
because its model slot held an XTTS-v2 cloning profile over another
project's weights and no training on the actor's voice had occurred;
the current package declares `trained` because the slot now holds
weights learned from the actor's corpus. When you package your own
build, declare `reference` until your Stage 5 measurements prove
`trained`. The label is not a formality; it is the difference between a
voice and a stand-in, and the format treats a silent substitution as
the one unforgivable defect.

**What goes wrong without this stage.** An unpackaged model is a file
with a claim attached. Nothing binds it to its corpus, its actor, its
license, or its consent, and nothing lets a stranger verify any of
those. Packaging is what turns a model into an asset that can travel
between engines and still be trusted.

**How you can tell it worked.** `validate` prints `VALID` and, with the
corpus flag, confirms the corpus verified against the directory you
gave it. This repository's package passes exactly that check, corpus
verification included, as its README records.

## Stage 4: Fine-tune the model

**What fine-tuning does, in plain terms.** The base model already knows
how to turn phonemes into speech; it speaks with the voice it was
originally trained on. Fine-tuning continues its training on your
corpus. On every epoch the trainer synthesizes from the current
weights, compares the result against your recordings, and adjusts the
weights a small step toward your voice. Hundreds of small steps later,
the weights have moved: the model still speaks the same language with
the same phoneme system, but the voice it speaks with is yours. The
published model's record shows the movement in one number: across
checkpoints, the synthesized pitch median traveled from 220 Hz, the
base voice's range, down into the actor's range. Stage 5 teaches how
that measurement was used.

**The documented run.** The training record lives in the package at
`model/model.json`, and this is what it states:

- Trainer: the Piper trainer, `piper_train`, model class `VitsModel`
  (VITS architecture, Piper family).
- Starting point: the Piper base checkpoint `en_US-amy-medium`, taken
  from the `rhasspy/piper-checkpoints` dataset on Hugging Face, file
  `en/en_US/amy/medium/epoch=1999-step=164000.ckpt`. The base
  checkpoint is a Piper project checkpoint under the MIT License.
- Training data: the recorded corpus published beside the package, 63
  items, 253.22 seconds, fully transcribed.
- Run length: 600 epochs.
- Effective batch: 16. (The batch is how many examples the trainer
  considers together before each weight adjustment; "effective" is the
  record's own word.)
- Hardware: CPU.
- Output: the selected checkpoint exported to ONNX, at 22050 Hz, with
  the 166-symbol en-US espeak phoneme map. The exported configuration
  (`model/aries-hilton.onnx.json`) also records the inference settings
  the loader applies: `noise_scale` 0.667, `length_scale` 1,
  `noise_w` 0.8, one speaker.

Note what the size of the corpus teaches: 253.22 seconds is about four
minutes of speech. That was enough, and the reason is the starting
point. Fine-tuning does not teach a model speech; it re-voices a model
that already speaks. The corpus's job is not volume, it is coverage and
identity: every sound of the language, spoken by the one voice the
model must become. This is why Stages 1 and 2 are built the way they
are.

*Not documented in the repositories:* there is no training script and
no `piper_train` command line in either repository, and no training
configuration file. Beyond the facts listed above, the run's settings
(learning rate, the trainer's dataset files and their preparation, how
the 44100 Hz corpus recordings were resampled to the model's 22050 Hz,
the split between training and validation data inside the trainer) are
not part of the public record. The procedure, its starting point, its
scale, and its measured results are documented and checkable; the exact
command line that produced them is not published. Do not let anyone
sell you a reconstructed command line as the original.

**What goes wrong in this stage.** The failure this build's own history
demonstrates is declaring victory at the wrong layer: the first
published package carried a few-shot cloning profile, which can imitate
a voice from a short reference but is not training, and the format
required it to be labeled `reference` for exactly that reason (model
record, `model/model.json`). The other classic failure is stopping at
the final checkpoint without measuring it, which is Stage 5's subject.

**How you can tell it worked.** Not by the training finishing. Training
always finishes. You can tell by measurement, on lines the model never
trained on, against the actor's real recordings: that is Stage 5, and
it is also the README pipeline's step 4, "verify by ear: generated
speech is compared against the artist's real recordings before the
model is called done".

## Stage 5: Measure the checkpoints and select one

**What a checkpoint is, again, now that it matters.** Training saves
the weights at intervals. Each saved copy is a checkpoint, and they are
not interchangeable: early checkpoints still sound like the base voice,
late ones have absorbed the corpus, and more training is not
automatically better. Selecting a checkpoint is therefore a measurement
task, not a filing task.

**The two measurements this build used.** Both are recorded in
`model/model.json`, and both compare the model against the actor rather
than against itself.

1. **Pitch.** The actor's own recordings measure a pitch (fundamental
   frequency) range of 134.0 to 144.6 Hz; the package's model record
   separately reports the corpus's measured pitch median as 142.7 Hz by
   autocorrelation. Across checkpoints 49 to 599, the synthesized pitch
   median moved from 220 Hz (the base voice) into the actor's range,
   at 128.9 to 134.5 Hz. A checkpoint whose pitch sits in the base
   voice's range has not become the actor yet, whatever its epoch
   number says.
2. **Word error on held-out lines.** Two lines that are not in the
   corpus were synthesized and transcribed by speech recognition, and
   the transcription was compared word by word against the intended
   text. The selected checkpoint's error was 0.0 to 0.111, at or better
   than the XTTS-v2 cloning baseline of 0.111. Held-out lines are the
   honest test: a line from the corpus would only prove the model can
   repeat what it memorized.

**The selection.** The published weights are the epoch 499 checkpoint
(of 600 epochs, step 4000), chosen over the final epoch 599 checkpoint
on those measurements. Its identity is pinned down so anyone can verify
they have the same file: `model/manifest.json` records the checkpoint
("epoch 499 of 600"), the base checkpoint, the training corpus, and the
model file's SHA-256,
`5c15d20cfd8b0d4aa052040209aa04fc994cc0d7e95397b3e9130898e3452506`.

**Verify by ear, and verify by suite.** Measurement narrows the choice;
listening confirms it. The README's pipeline makes comparison against
the artist's real recordings a required step before the model is called
done, and the demo page's generated samples exist so the claim can be
checked by listening. The repository also ships a verification suite
that checks the published assets mechanically:

```
python3 -m unittest discover -s tests
```

Per the README's Status section, the suite verifies that the model and
voicepack hashes match their manifests, that the corpus and samples
check out, and that the published model synthesizes a held-out line;
the synthesis test needs `pip install piper-tts` and skips without it.

*Not documented in the repositories:* which speech-recognition system
produced the word error rates (faster-whisper is named in the record
only as the segmentation alignment tool); which two held-out lines were
used; and the per-checkpoint measurement file. The model record refers
to a `voice_measurements.json` "beside the package" for the full pitch
method and per-item values; that file is not inside the published
`.voicepack` archive and is not a file in this repository. One further
open note the repository records about itself: `model/manifest.json`
states 253.22 seconds of training audio, while the shipped corpus WAVs
total 271.22 seconds raw; the repository's own test-suite commit notes
that the basis of the training figure is not recorded. These gaps are
stated here so the record you rely on is the record that exists.

**What goes wrong without this stage.** Publishing the final checkpoint
unmeasured ships whatever the last epoch happened to be. Publishing a
checkpoint measured only on corpus lines ships a memorizer and calls it
a voice. And declaring the package `trained` without this stage's
evidence breaks the honesty rule of Stage 3: the status is a claim, and
this stage is where the claim earns its proof.

**How you can tell it worked.** You can state, with numbers, where your
selected checkpoint's pitch sits relative to the actor's measured
range, and what its word error is on lines it never trained on, and a
listener comparing its output against the corpus recordings hears the
same person. If any of those three is missing, the stage is not done.

## Stage 6: Load the custom model and speak

**What loading is.** A trained model is inert numbers until a runtime
loads it: the runtime reads the ONNX file and its configuration, turns
your text into phonemes, and runs the model to produce audio. The model
file and its configuration are a pair. The offline kit states it
plainly: keep `aries-hilton.onnx.json` next to `aries-hilton.onnx`; the
loader reads it automatically. Separate them and the model cannot be
interpreted.

**Route 1: the offline kit (the documented local route).** Setup is one
install, on Python 3.9 or newer:

```
pip install piper-tts
```

Speak with the kit's small command-line program (in this repository
under `offline/`, and packaged in the Offline Kit release):

```
python speak.py "The future is already built." -o future.wav
```

Or drive Piper directly:

```
echo "The future is already built." | piper --model aries-hilton.onnx --output_file future.wav
```

Output is a 22050 Hz WAV, matching the model's declared sample rate.
After the one install, everything runs locally: no internet, no
account, no server. To speak with your own custom model, point the same
commands at your model's `.onnx` file, with its `.onnx.json` beside it;
the loading path does not care whose voice the weights hold.

**Route 2: the browser.** This repository's demo page runs the same
published model entirely in the visitor's browser. Per the README's
Status section, the page uses piper-phonemize for phonemes and
sherpa-onnx in a worker for synthesis, self-hosted under `tts/` in this
repository. It is proof the ONNX artifact is genuinely portable: the
same file that the offline kit loads also runs under a WebAssembly
runtime in a web page.

**Route 3: a game engine, through the voicepack.** The package, not the
loose model, is what engines consume. The Voice Asset Format's engine
integration contract (SPEC section 8) requires an importer to validate
the package, refuse it if invalid, create a native asset carrying the
voice name, actor credit, license, model status, and phoneme-to-viseme
mapping, and expose a speech operation that resolves pronunciations,
delegates synthesis to a provider, and emits viseme events for lip
synchronization. Reference importers for Unity, Unreal Engine, and
Godot live in the voice-asset-format repository. The specification is
honest about their scope: they are skeletons that define the asset
types, importer behavior, and speech surface, with synthesis delegated
to a reference provider; they are starting points for production
implementations, not production runtimes.

**What goes wrong at this stage.** Losing the configuration file, as
above. Loading a model whose package status is `reference` and
presenting its output as the actor, which the honesty rule forbids and
which conforming runtimes must not do silently. And assuming a model
that loads is a model that is right: loading proves the file is valid,
not that the voice is. That judgment belongs to Stage 5 and to your
ears.

**How you can tell it worked.** The command writes a WAV at the model's
sample rate; the voice you hear is the voice the measurements in Stage
5 describe; and for a packaged release, `voicepack.py validate
--corpus` still passes on the package the model travels in.

## The whole path, as a checklist

1. Record the standard corpus (capture kit); self-check reports
   `RESULT: COMPLETE`.
2. Confirm coverage: every phoneme in the inventory, in initial,
   medial, and final position, plus connected speech (Stage 2).
3. Segment the takes into labeled items; publish the corpus files
   beside the package, named by item.
4. Write the manifest (identity, license, provenance, consent, model
   declaration), assemble with `voicepack.py create`, and pass
   `voicepack.py validate --corpus`.
5. Fine-tune from the documented base checkpoint with the Piper
   trainer; export candidate checkpoints to ONNX.
6. Measure candidates on held-out lines (pitch against the actor's
   measured range, word error against a baseline), select on the
   measurements, verify by ear, and only then declare status `trained`.
7. Load the selected model with its configuration beside it, through
   the offline kit, the browser runtime, or an engine importer, and
   listen once more against the corpus recordings.

## What these repositories do not document

Collected in one place, so nothing in this guide rests on a gap:

- No training script, `piper_train` command line, or training
  configuration file exists in either repository. The trainer's
  identity, base checkpoint, epoch count, effective batch, and CPU
  hardware are documented in `model/model.json`; its remaining settings
  are not.
- The trainer's dataset preparation is not documented, including how
  the corpus's recorded 44100 Hz audio was resampled to the model's
  22050 Hz.
- The segmentation script is not published, and the per-item
  segmentation manifest described in the README is not included as a
  file. The alignment method (local faster-whisper) and the resulting
  corpus are documented.
- The speech-recognition system behind the checkpoint-selection word
  error rates is not named, and the two held-out lines are not
  identified.
- The `voice_measurements.json` file that `model/model.json` refers to
  is not inside the published `.voicepack` and is not a file in this
  repository.
- The basis of the 253.22 second training-audio figure, against 271.22
  seconds of raw corpus audio, is not recorded (noted by the
  repository's own test-suite commit).
- Fine-tuning onward from the published ONNX file is not a documented
  route. The documented build starts from the Piper base checkpoint;
  the ONNX is the exported product of training, not a documented
  starting point for more of it.
- No hardware requirements or training duration for the training stage
  are published, beyond the record's statement that this run used CPU.

## Sources

- `README.md` in this repository: the five-step pipeline, the corpus
  description, the voicepack summary and checkpoint figures, the
  Ownership terms, and the Status section's verification suite and
  browser runtime description.
- `model/manifest.json` in this repository: checkpoint identity, base
  checkpoint, sample rate, training corpus, model SHA-256.
- `model/aries-hilton.onnx.json`: the exported model's configuration,
  phoneme scheme, and inference settings.
- `aries-hilton.voicepack`, `model/model.json` inside it: the training
  procedure, base checkpoint file, epoch and batch record, checkpoint
  selection measurements, and the speaker and corpus measurements.
- `aries-hilton.voicepack`, `manifest.json` inside it: provenance,
  source recordings, corpus record and hashes, license.
- `offline/README-OFFLINE.md` and `offline/speak.py` in this
  repository: the loading route and its prerequisites.
- `SPEC.md` in the voice-asset-format repository: sections 2.2, 2.3,
  3, 4.1.2, 4.2, 4.3, 5, 6.1, 6.2, 6.3, 6.4, 6.5, 7, and 8.
- `tools/voicepack.py` in the voice-asset-format repository: the
  create, validate, and inspect operations and what each one checks.
- `examples/recording-script.md`, `examples/corpus/README.md`, and
  `examples/voice-corpus-capture-kit.md` in the voice-asset-format
  repository: the standard corpus, its naming, and the recording
  session.
- `tools/voice-corpus-self-check.py` in the voice-asset-format
  repository: the corpus self-check and its verdicts.
