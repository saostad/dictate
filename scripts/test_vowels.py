"""Exercise Dictate's evidence handling without a recording or an ASR runtime."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("worker", Path(__file__).resolve().parents[1] / "src/avaznevis_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
SOUNDS = dict(ا="A", آ="A", پ="p", ل="l", گ="g", ک="k", س="s", ی="iy", م="m", ت="t")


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

    def test_untimed_transcript_uses_audio_order_and_preserves_formatting(self):
        data = ["«متا»،  اپل!\nمتا؟"]
        audio = phones("metA apel matA")
        response = worker.decorate(data, None, audio, .55, SOUNDS, "مِتا اَپِل", 0)
        self.assertEqual(response["parts"], ["«مِتا»،  اَپِل!\nمَتا؟"])
        self.assertEqual([c["status"] for c in response["checks"]], ["match", "match", "mismatch"])
        self.assertGreater(response["checks"][2]["start"], response["checks"][0]["end"])

    def test_no_reference_as_recognition_hint_or_marks_on_unaligned_words(self):
        data = ["متا   تست", "گلکسی"]
        audio = phones("metA galaksi")
        normal = worker.decorate(data, None, audio, .55, SOUNDS, "", 0)
        review = worker.decorate(data, None, audio, .55, SOUNDS, "مَتا تِست", 0)
        self.assertEqual(normal["parts"], ["مِتا   تست", "گَلَکْسی"])
        self.assertEqual(normal["parts"], review["parts"])
        self.assertEqual([c["status"] for c in review["checks"]], ["mismatch", "uncertain"])
        self.assertIsNone(review["checks"][1]["start"])

    def test_timed_context_is_not_reported_twice(self):
        result = worker.decorate(["متا", "اپل"], [[0, 1], [1, 2]],
                                 phones("metA")+phones("apel", 1), .55, SOUNDS,
                                 "مِتا اَپِل", 1.)
        self.assertEqual(result["parts"], ["متا", "اَپِل"])
        self.assertEqual(result["checks"][0]["start"], 0.)
        self.assertEqual(result["checks"][1]["status"], "not_found")

    def test_time_edges_do_not_cut_off_a_terminal_vowel(self):
        result = worker.decorate(["گلکسی"], [[0, .8]], phones("galaksi"), .55, SOUNDS, "گَلَکْسی", 0)
        self.assertEqual(result["parts"], ["گَلَکْسی"])
        self.assertEqual(result["checks"][0]["end"], .8)

    def test_missing_acoustic_evidence_cannot_confirm_existing_marks(self):
        result = worker.decorate(["مِتا"], None, [], .55, SOUNDS, "مِتا", 0)
        self.assertEqual(result["checks"][0]["status"], "uncertain")

    def test_vowel_carrier_alternatives_do_not_change_the_selected_transcript(self):
        for variant in ["متئا", "متعا", "متآ"]:
            result = worker.decorate([variant], None, phones("metA"), .55, SOUNDS, "مِتا", 0)
            self.assertEqual(result["parts"], ["مِ"+variant[1:]])
            self.assertEqual(result["checks"][0]["status"], "match")

    def test_complete_group_corrects_a_short_native_window(self):
        result = worker.decorate(["متا", "اپل"], [[0, 1], [1.94, 2]],
                                 phones("metA apel"), .55, SOUNDS, "اَپِل", 0)
        self.assertEqual(result["parts"], ["مِتا", "اَپِل"])
        self.assertEqual(result["checks"][0]["status"], "match")

    def test_disabled_pass_leaves_text_unchanged(self):
        result = worker.decorate(["متا، اَپِل"], None, [], None, SOUNDS, "مِتا اَپِل", 0)
        self.assertEqual(result["parts"], ["متا، اَپِل"])
        self.assertEqual([c["status"] for c in result["checks"]], ["uncertain", "uncertain"])

    def test_native_pass_reads_settings_per_request_and_never_decodes_speech(self):
        settings = {"asr_persian_vowels": True, "asr_vowel_confidence": .75,
                    "asr_chunk_seconds": 4, "device": "cpu"}
        calls = []

        def listen(audio, device, seconds):
            calls.append((audio, device, seconds))
            return phones("metA", score=.8)

        # No speech engine on this adapter. An accidental second decode fails.
        api = SimpleNamespace(Settings=lambda: settings, torch_device=lambda d: d,
                              persian_vowels=SimpleNamespace(
                                  listen=listen, MODEL="test", SOUNDS=SOUNDS))
        request = dict(parts=["متا"], times=None, reference="مَتا")
        reply = worker.native_vowels(api, "clip", request, 0.)
        self.assertEqual(reply["parts"], ["مِتا"])
        self.assertEqual(reply["review"]["checks"][0]["status"], "mismatch")
        settings["asr_vowel_confidence"] = .9
        reply = worker.native_vowels(api, "clip", request, 0.)
        self.assertEqual(reply["parts"], ["متا"])
        self.assertEqual(reply["review"]["checks"][0]["status"], "uncertain")
        settings["asr_persian_vowels"] = False
        request["reference"] = ""
        self.assertEqual(worker.native_vowels(api, "clip", request, 0.)["parts"], ["متا"])
        self.assertEqual(calls, [("clip", "cpu", 4)] * 2)
