import contextlib
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import model
from prepare_new_data import prepare


class PronunciationTests(unittest.TestCase):
    def test_known_word_has_stressed_arpabet(self):
        choices = model.pronunciation_choices(" world ", [], False)
        self.assertEqual(choices["world"]["selected_arpabet"], ["W", "ER1", "L", "D"])
        self.assertIn("ˈ", model.cmu_pronunciation_to_ipa(choices["world"]["selected_arpabet"]))

    def test_alternate_reaches_synthesis_input(self):
        options = model.pronunciation_choices("read", [], False)["read"]["variants"]
        self.assertIn(["R", "IY1", "D"], options)
        self.assertIn(["R", "EH1", "D"], options)
        ipa_by_variant = []
        for index in range(1, len(options) + 1):
            choices = model.pronunciation_choices("read", [("read", index)], False)
            with patch.object(model, "greedy_decode", return_value=["fallback"]):
                ipa, usage = model.phonemize_text("read", None, None, {}, {}, choices=choices)
            self.assertEqual(ipa, model.cmu_pronunciation_to_ipa(options[index - 1]))
            self.assertEqual(usage["dictionary_corrections"], 1)
            ipa_by_variant.append(ipa)
        self.assertGreater(len(set(ipa_by_variant)), 1)

    def test_bad_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dictionary pronunciations"):
            model.pronunciation_choices("read", [("read", 999)], False)

    def test_full_demo_has_supported_tokens(self):
        choices = model.pronunciation_choices(model.DEMO_TEXT.read_text(encoding="utf-8"), [], False)
        self.assertTrue(all(choice["selected_arpabet"] for choice in choices.values()))

    def test_unsupported_cli_input_does_not_start_training(self):
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["model.py", "--text", "vulehoangxyz"]),
            patch.object(model, "train_g2p") as train,
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(model.main(), 1)
        train.assert_not_called()
        self.assertIn("Unsupported word(s): vulehoangxyz. No audio generated.", stderr.getvalue())

    def test_model_fallback_is_explicit(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            choices = model.pronunciation_choices("world vulehoangxyz", [], True)
        self.assertIn("unverified model pronunciations", stderr.getvalue())
        self.assertIsNone(choices["vulehoangxyz"]["selected_arpabet"])

    def test_update_validation(self):
        with tempfile.TemporaryDirectory(dir=model.ROOT) as folder:
            folder = Path(folder)
            source = folder / "update.csv"
            cleaned = folder / "clean.csv"
            report = folder / "quality.json"
            source.write_text("word,pronunciation\nWORLD,w er1 l d\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare(source, cleaned, report)["rows_accepted"], 1)
            self.assertIn("world,W ER1 L D", cleaned.read_text(encoding="utf-8"))
            source.write_text("word,pronunciation\nworld,ZZ9\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Rejected 1"):
                prepare(source, cleaned, report)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["rows_rejected"], 1)

    @unittest.skipUnless(os.getenv("RUN_AUDIO_SMOKE") == "1", "requires the Kokoro weights")
    def test_kokoro_writes_audible_pcm(self):
        text = "hello world"
        choices = model.pronunciation_choices(text, [], False)
        ipa = " ".join(model.cmu_pronunciation_to_ipa(item["selected_arpabet"]) for item in choices.values())
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "speech.wav"
            run = model.generate_audio(text, output, "af_heart", 0.96, ipa, {})
            with wave.open(str(output), "rb") as audio:
                self.assertEqual(audio.getframerate(), 24000)
                self.assertEqual(audio.getnchannels(), 1)
                self.assertGreater(audio.getnframes(), 2400)
            self.assertGreater(run["rms_amplitude"], 0.001)
            self.assertEqual(len(model.version_details()["cmudict_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
