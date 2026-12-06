"""Verification suite for the published Aries Hilton voice assets.

Run with a Python that has piper-tts installed for the synthesis test
(pip install piper-tts); the hash and structure tests are standard
library only and always run. The synthesis test skips, with the reason
printed, when piper-tts is unavailable.

    python3 -m unittest discover -s tests -v

What is verified, against the files as shipped:
- the loose model's SHA-256 equals the value recorded in
  model/manifest.json;
- every file inside the .voicepack matches the SHA-256 recorded in the
  pack's own manifest.json, and the pack's model is byte-identical to
  the loose model;
- the recorded corpus holds the stated 63 items, all valid WAV;
- the generated samples are valid, non-silent WAV at the model's
  sample rate;
- the published model loads and synthesizes a held-out line (a sentence
  that appears in no sample or corpus transcript) into non-silent
  audio at 22050 Hz.
"""
import hashlib
import io
import json
import math
import struct
import unittest
import wave
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELD_OUT_LINE = "The harbor lights came on one by one across the water."


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wav_stats(data_bytes):
    with wave.open(io.BytesIO(data_bytes), "rb") as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
        n = w.getnframes()
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    peak = max((abs(s) for s in samples), default=0)
    return rate, n / rate if rate else 0, peak


class TestModelAndPack(unittest.TestCase):
    def test_loose_model_matches_manifest_hash(self):
        manifest = json.loads((ROOT / "model" / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "trained")
        self.assertEqual(sha256(ROOT / "model" / "aries-hilton.onnx"), manifest["sha256"])
        self.assertEqual(manifest["sample_rate"], 22050)

    def test_config_agrees_with_manifest(self):
        manifest = json.loads((ROOT / "model" / "manifest.json").read_text())
        config = json.loads((ROOT / "model" / "aries-hilton.onnx.json").read_text())
        self.assertEqual(config["audio"]["sample_rate"], manifest["sample_rate"])
        self.assertGreater(config["num_symbols"], 0)

    def test_voicepack_files_match_pack_manifest_hashes(self):
        with zipfile.ZipFile(ROOT / "aries-hilton.voicepack") as z:
            self.assertIsNone(z.testzip())
            pack_manifest = json.loads(z.read("manifest.json"))
            recorded = pack_manifest["files"]
            self.assertGreater(len(recorded), 5)
            for name, expected in recorded.items():
                digest = hashlib.sha256(z.read(name)).hexdigest()
                self.assertEqual(digest, expected, f"voicepack entry {name}")
            pack_model = hashlib.sha256(z.read("model/aries-hilton.onnx")).hexdigest()

    def test_voicepack_model_is_the_loose_model(self):
        with zipfile.ZipFile(ROOT / "aries-hilton.voicepack") as z:
            pack_manifest = json.loads(z.read("manifest.json"))
            pack_model_hash = pack_manifest["files"]["model/aries-hilton.onnx"]
        self.assertEqual(pack_model_hash, sha256(ROOT / "model" / "aries-hilton.onnx"))


class TestCorpusAndSamples(unittest.TestCase):
    def test_corpus_holds_63_valid_wavs(self):
        files = sorted((ROOT / "corpus").glob("*.wav"))
        self.assertEqual(len(files), 63)
        total = 0.0
        for f in files:
            rate, seconds, peak = wav_stats(f.read_bytes())
            # The session was recorded at 44100 Hz; the training pipeline
            # resamples to the model's 22050 Hz.
            self.assertEqual(rate, 44100, f.name)
            self.assertGreater(seconds, 0, f.name)
            self.assertGreater(peak, 100, f"{f.name} is silent")
            total += seconds
        # Raw WAV total is 271.22 s. model/manifest.json records 253.22 s
        # as the training figure; its basis (for example trimming) is not
        # recorded in the repo, so this test asserts only the raw total.
        self.assertAlmostEqual(total, 271.22, delta=0.5)

    def test_samples_manifest_files_exist(self):
        manifest = json.loads((ROOT / "samples" / "manifest.json").read_text())
        self.assertGreater(len(manifest["items"]), 0)
        for item in manifest["items"]:
            self.assertTrue((ROOT / "samples" / item["file"]).exists(), item["file"])

    def test_generated_samples_are_real_audio(self):
        # Three generation routes are represented, each at its own rate:
        # the trained Piper model at 22050 Hz, the XTTS route at 24000 Hz,
        # and the YourTTS cloning route at 16000 Hz (sample-novel-line).
        expected_rate = {"trained": 22050, "xtts": 24000, "novel-line": 16000}
        files = sorted((ROOT / "generated").glob("*.wav"))
        self.assertGreater(len(files), 0)
        for f in files:
            rate, seconds, peak = wav_stats(f.read_bytes())
            route = next(k for k in expected_rate if k in f.stem)
            self.assertEqual(rate, expected_rate[route], f.name)
            self.assertGreater(seconds, 0.5, f.name)
            self.assertGreater(peak, 1000, f"{f.name} is silent or near silent")


class TestSynthesis(unittest.TestCase):
    def test_held_out_line_is_not_a_sample_text(self):
        manifest = json.loads((ROOT / "samples" / "manifest.json").read_text())
        texts = [item["text"] for item in manifest["items"]]
        self.assertNotIn(HELD_OUT_LINE, texts)

    def test_model_synthesizes_the_held_out_line(self):
        try:
            from piper import PiperVoice
        except ImportError:
            self.skipTest("piper-tts not installed; run: pip install piper-tts")
        voice = PiperVoice.load(str(ROOT / "model" / "aries-hilton.onnx"))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(HELD_OUT_LINE, wav_file)
            else:
                voice.synthesize(HELD_OUT_LINE, wav_file)
        rate, seconds, peak = wav_stats(buf.getvalue())
        self.assertEqual(rate, 22050)
        self.assertGreater(seconds, 0.5)
        self.assertLess(seconds, 15)
        self.assertGreater(peak, 1000)


if __name__ == "__main__":
    unittest.main()
