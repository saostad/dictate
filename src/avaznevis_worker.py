"""Dictate's framed AvazNevis adapter. Reuse the configured acoustic pass."""
import json
import struct
import sys
from bisect import bisect_left
from dataclasses import asdict
from functools import lru_cache

SHORT = {"a": "َ", "e": "ِ", "o": "ُ"}
SUKUN = "ْ"
MARKS = frozenset(SHORT.values()) | {SUKUN}


def spelling(text):
    """Reference vowels never participate in alignment."""
    base = []
    marks = {}
    for char in text:
        if char.isalpha():
            base.append(char.translate(str.maketrans("يك", "یک")))
        elif char in MARKS and base:
            marks[len(base) - 1] = char
    return "".join(base), marks


def evidence(word, units, confidence, sounds):
    """Align a timed word to the independently decoded speech sounds.

    Accept only a complete alignment. A short vowel must meet the user's
    acoustic confidence setting. Silence is never a vowel.
    """
    base, _ = spelling(word)
    if not units or not base or any(c not in sounds for c in base):
        return {}
    heard = "".join(p.symbol for p in units)
    if len(heard) != len(units):
        return {}

    @lru_cache(None)
    def match(i, j):
        if i == len(base):
            if j == len(heard) or (base[-1] in "ایو" and heard[j:] == "ye"):
                return ()
            return None
        c = base[i]
        if i == 0 and c in "اعآ" and heard[j:j+1] == "Q":
            j += 1
        if j >= len(heard):
            return None
        allowed = sounds[c]
        if i == 0 and c in "اع":
            allowed += "aeo"
        if i == len(base)-1 and c == "ه":
            allowed += "e"
        if c == "ا":
            allowed += "a"
        if heard[j] not in allowed:
            return None
        tail = match(i+1, j+1)
        if tail is not None:
            if i == 0 and c in "اع" and heard[j] in "aeoA":
                return ((i, j, SHORT.get(heard[j], heard[j])),) + tail
            if (i+1 < len(base) and j+1 < len(heard) and
                    heard[j] not in "aeoiuA" and heard[j+1] not in "aeoiuA" and
                    units[j+1].confidence >= confidence):
                return ((i, j, SUKUN),) + tail
            return tail
        if heard[j] not in "aeoiuA" and j+1 < len(heard) and heard[j+1] in "aeoiuA":
            tail = match(i+1, j+2)
            if tail is not None:
                return ((i, j+1, SHORT.get(heard[j+1], heard[j+1])),) + tail
        return None

    return {i: mark for i, j, mark in match(0, 0) or () if units[j].confidence >= confidence}


def annotate(text, marks):
    _, present = spelling(text)
    i = -1
    out = []
    for c in text:
        out.append(c)
        if c.isalpha():
            i += 1
            if marks.get(i) in MARKS and i not in present:
                out.append(marks[i])
    return "".join(out)


def consonants(base):
    """Index alternate vowel carriers. Keep the onset, including initial alef."""
    return base[:1].replace("آ", "ا") + base[1:].translate(str.maketrans("", "", "اویآع"))


def review_words(words, phones, confidence, sounds, reference):
    times = [p.time for p in phones]
    targets = {}
    for ref in dict.fromkeys(reference.split()):
        base, expected = spelling(ref)
        if expected:
            targets.setdefault(consonants(base), []).append((ref, base, expected))
    checks = []
    matched = set()
    for word in words:
        start, end = word["start"], word["end"]
        base, present = spelling(word["text"])
        units = [p for p in phones[bisect_left(times, start):bisect_left(times, end)] if p.symbol != " "]
        heard = evidence(word["text"], units, confidence, sounds) if confidence is not None else {}
        word["text"] = annotate(word["text"], heard)
        for ref, spelling_key, expected in targets.get(consonants(base), []):
            if base == spelling_key:
                observed = {**heard, **present} if confidence is not None else {}
                for i in present.keys() & heard.keys():
                    if present[i] != heard[i]:
                        del observed[i]
            else:
                # An ASR spelling such as میتا or اوپل can itself be the error.
                # Require a full alignment to independent phones. Never apply
                # the alternative's marks or spelling to the actual transcript.
                if confidence is None or not units:
                    continue
                observed = evidence(spelling_key, units, confidence, sounds)
                if not (expected.keys() & observed.keys()):
                    continue
            matched.add(ref)
            differences = [i for i in expected if i in observed and observed[i] != expected[i]]
            unknown = [i for i in expected if i not in observed]
            status = "mismatch" if differences else "uncertain" if unknown else "match"
            checks.append(dict(expected=ref, heard=word["text"], status=status, start=start, end=end,
                               alignment="spelling" if base == spelling_key else "phones",
                               differences=differences, unknown=unknown,
                               phones="".join(p.symbol for p in units)))
    for pairs in targets.values():
        for ref, _, _ in pairs:
            if ref not in matched:
                checks.append(dict(expected=ref, status="not_found"))
    return checks


def recognize(api, audio, reference, context):
    settings = api.Settings()
    opts = api.options(settings, api.torch_device(settings["device"]))
    lyrics, model, stats = api.transcribe.transcribe(audio, opts)
    if model != api.persian_singing.MODEL_ID:
        raise ValueError("Unexpected Persian speech engine")
    timed = stats.timed
    if timed is None and lyrics.lines:
        if stats.emissions is None:
            raise ValueError("Missing word alignment")
        timed, _ = api.align.align(stats.emissions, lyrics, settings["align_min_score"],
                                   api.align.PASSAGE_PAD_S)
    words = [asdict(w) for line in (timed or lyrics).lines for w in line.words]
    if context:
        # Use the same midpoint rule as asr::keep_words_after for overlapping chunks.
        words = [w for w in words if (w["start"] + w["end"]) / 2 >= context]
    reply = dict(model=model, words=words, incomplete=bool(stats.empty_chunks or stats.implausible_chunks))
    checks = review_words(words, stats.vowels or [], opts.vowel_confidence,
                          api.persian_vowels.SOUNDS, reference)
    if context:
        for w in words + checks:
            if "start" in w:
                w["start"] = max(0, w["start"] - context)
                w["end"] -= context
    if reference:
        if opts.vowel_confidence is None:
            print("warn: fallback: true, attempted=vowel_review, reason=disabled, taken=unavailable",
                  file=sys.stderr)
        reply["review"] = dict(model=stats.vowel_model, checks=checks,
                               enabled=opts.vowel_confidence is not None,
                               confidence=opts.vowel_confidence,
                               phones="".join(p.symbol for p in stats.vowels or [] if p.time >= context))
    reply["text"] = " ".join(word["text"] for word in words)
    return reply


def main():
    from karaoke import persian_asr as api
    api.options(api.Settings(), "cpu")
    print(json.dumps({"protocol": 2, "model": api.persian_singing.MODEL_ID}), flush=True)
    stream = sys.stdin.buffer
    while header := stream.read(4):
        n = int.from_bytes(header, "little")
        context, = struct.unpack("<f", stream.read(4))
        ref = stream.read(n)
        if len(header) != 4 or len(ref) != n:
            raise ValueError("Incomplete Dictate reference")
        wave = next(api.pcm_frames(stream))
        print(json.dumps(recognize(api, wave, ref.decode(), context), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("error: Dictate Persian transcription failed (" + type(error).__name__
              + "). Check AvazNevis and the configured vowel model.", file=sys.stderr)
        sys.exit(1)
