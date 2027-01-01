"""Exercise Dictate's evidence handling without a recording or an ASR runtime."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("worker", Path(__file__).resolve().parents[1] / "src/avaznevis_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
SOUNDS = dict(ا="A", پ="p", ل="l", گ="g", ک="k", س="s", ی="iy", م="m", ت="t")


def phones(symbols, start=0, score=1):
    return [SimpleNamespace(symbol=s, time=start + i/len(symbols), confidence=score)
            for i, s in enumerate(symbols)]


class Vowels(unittest.TestCase):
    def test_unprompted_transcript_tracks_short_vowels_and_clusters(self):
        words = [dict(start=0, end=1, text="«اپل»"), dict(start=1, end=2, text="گلكسی")]
        self.assertEqual(worker.review_words(words, phones("Qapel")+phones("galaksiye", 1), .55, SOUNDS, ""), [])
        self.assertEqual([w["text"] for w in words], ["«اَپِل»", "گَلَكْسی"])

    def test_repetitions_comparison_and_long_vowel(self):
        words = [dict(start=i, end=i+1, text="متا") for i in range(3)]
        audio = phones("meta")+phones("matA", 1)+phones("mitA", 2)
        checks = worker.review_words(words, audio, .55, SOUNDS, "مِتا اَپِل")
        self.assertEqual([w["text"] for w in words], ["مِتا", "مَتا", "متا"])
        self.assertEqual([c["status"] for c in checks], ["match", "mismatch", "mismatch", "not_found"])
        self.assertEqual(checks[1]["differences"], [0])
        self.assertEqual(checks[2]["phones"], "mitA")

    def test_never_copy_a_prompt_into_uncertain_audio(self):
        for audio in [[], phones("apel", score=.1), phones("ape"), phones("pel")]:
            word = dict(start=0, end=1, text="اپل")
            check, = worker.review_words([word], audio, .55, SOUNDS, "اَپِل")
            self.assertEqual(check["status"], "uncertain")
            self.assertEqual(word["text"], "اپل")

    def test_conflicting_marks_are_not_confirmed(self):
        word = dict(start=0, end=1, text="مَتا")
        check, = worker.review_words([word], phones("metA"), .55, SOUNDS, "مِتا")
        self.assertEqual(check["status"], "uncertain")
        self.assertEqual(word["text"], "مَتا")

    def test_alternate_vowel_letters_need_independent_alignment(self):
        for text, ref, acoustic, status in [
            ("میتا", "مِتا", "mitA", "mismatch"),
            ("متآ", "مِتا", "metA", "match"),
            ("متعا", "مِتا", "metA", "match"),
            ("اوپل", "اَپِل", "opel", "mismatch"),
            ("آپل", "اَپِل", "Apl", "mismatch"),
            ("پل", "اَپِل", "pol", "not_found"),
            ("آب", "اَپِل", "apel", "not_found"),
        ]:
            word = dict(start=0, end=1, text=text)
            check, = worker.review_words([word], phones(acoustic), .55, SOUNDS, ref)
            self.assertEqual(check["status"], status, text)
            self.assertEqual(worker.spelling(word["text"])[0], text)
            if status != "not_found":
                self.assertEqual(check["alignment"], "phones")
