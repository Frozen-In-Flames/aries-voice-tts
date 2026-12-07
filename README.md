# Aries Voice TTS

A custom text-to-speech model built on the voice of Aries Hilton
(Frozen In Flames), with a live browser demo.

**Live demo: https://frozen-in-flames.github.io/aries-voice-tts/**

## Use it offline

The same model is available as a download for fully offline use.
The [Offline Kit release](https://github.com/Frozen-In-Flames/aries-voice-tts/releases/tag/offline-v1.0.0)
packages the model with a small command-line speaker (`speak.py`,
also in this repository under `offline/`). One
`pip install piper-tts` is the only setup; after that it runs with
no internet, no account, and no server. The individual model
files and the `.voicepack` are attached to the same release for
anyone who only needs the model itself.

## What this is

This repository holds the complete lifecycle of one artist-owned voice
model: the recording corpus, the segmentation and training pipeline, the
trained model, and a demo page where text can be typed and heard back in
the artist's voice. It exists so the claim \"a custom model of this voice\"
is verifiable by listening, not by assertion.

## Corpus

The corpus is a single recorded session of the Voice Asset Recording
Script (Aries Hilton), recorded by the artist on November 21, 2026:

- A. The Rainbow Passage (complete phonetic coverage paragraph)
- B. A phoneme coverage word list (about 130 words)
- C. Ten connected-speech sentences (Harvard sentences)
- D. Six lines, each in six deliveries: neutral, warm, firm, angry,
  whisper, excited (36 items)
- E. Numbers and letters
- F. Twelve game lines

61 labeled items in total, segmented from the original take against the
script, each with a manifest entry (item, start, end, duration, matched
text).

## Recording new corpus material

New corpus recordings are captured with the Voice Asset Format capture
kit: [voice-corpus-capture-kit.md](https://github.com/Frozen-In-Flames/voice-asset-format/blob/main/examples/voice-corpus-capture-kit.md)
in the voice-asset-format repository. The kit presents the standard
corpus as a guided iPhone recording session, and the corpus self-check
in the same repository (`tools/voice-corpus-self-check.py`) verifies a
finished session against the spec's naming and format rules before the
recordings are packaged.

## Fine-tuning: how this model was built

Recording is the first stage of the build, not the whole of it.
[FINE-TUNING.md](FINE-TUNING.md) teaches the complete path from a
recorded corpus to a trained custom model: why the standard corpus is
shaped for phoneme coverage, how the recordings are segmented and
packaged as a voicepack, how the model was fine-tuned from the Piper
base checkpoint, how the published checkpoint was selected by
measurement, and how the finished model is loaded. It also states
plainly which details the repositories do not document.

## Pipeline

1. Segment the take into the 61 labeled items (local ASR alignment).
2. Package the items as a voicepack under the Voice Asset Format.
3. Train the text-to-speech model on the packaged corpus.
4. Verify by ear: generated speech is compared against the artist's real
   recordings before the model is called done.
5. Publish the model and activate the live demo on this repository's
   Pages site.

## Voicepack

The packaged voice is public in this repository: `aries-hilton.voicepack`,
with the full corpus it references under `corpus/` (63 items: the 61
script items plus the two NATO bonus takes). The package passes the
Voice Asset Format validator, corpus verification included: every corpus
file's SHA-256 recorded in the package matches the files here, so the
claim is checkable by anyone.

Declared status: `trained`. The package now carries the trained model
itself: `model/aries-hilton.onnx`, a VITS model (Piper architecture)
fine-tuned on this corpus from the Piper en_US-amy-medium base
checkpoint (600 epochs; the published weights are the epoch 499
checkpoint, selected by measurement against the final checkpoint:
pitch in the artist's range at 128.9 to 134.5 Hz, held-out-line word
error 0.0 to 0.111). The weights were learned from the artist's own
recordings and are his. This package supersedes the November 21
package, whose model slot held an XTTS-v2 cloning profile over Coqui's
weights and which declared `reference` for exactly that reason; the
same ONNX model is also published loose under `model/` in this
repository for direct use.

## Ownership

The voice, the corpus, and the trained model are the property of
Aries Hilton. Under the Kindling model, the artist owns the model built
on their voice. The pipeline code in this repository is released under
Apache-2.0; the voice model and corpus are all rights reserved by the
artist and are not covered by that license.

## Status

Corpus complete (61 of 61 items plus 2 bonus takes, November 21, 2026)
and published in this repository with the validated voicepack. The
fine-tuned model was trained on November 22, 2026 and is published
here, in the voicepack and loose under `model/`; generated samples
from it are on the demo page. The demo page's Speak button runs the
published ONNX model in the browser (piper-phonemize for phonemes,
sherpa-onnx in a worker for synthesis), as shipped in `index.html`.
The published assets are verified by the suite in `tests/`
(`python3 -m unittest discover -s tests`): the model and voicepack
hashes match their manifests, the corpus and samples check out, and
the model synthesizes a held-out line; the synthesis test needs
`pip install piper-tts` and skips without it.
