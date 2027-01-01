"""Dictate's Persian worker. Keep recognition separate from the shared vowel pass."""
import json
import re
import struct
import sys
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict
from difflib import SequenceMatcher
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
    if not units or not base:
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
        # Some recognizers insert a hamza before a final long alef.
        # A silent carrier takes no phone and no mark of its own.
        if i and c in "ئع" and base[i+1:] == "ا" and heard[j] == "A":
            return match(i+1, j)
        if c not in sounds:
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
    return base[:1].replace("آ", "ا") + base[1:].translate(str.maketrans("", "", "اویآعئ"))


def review_words(words, phones, confidence, sounds, reference, *, projected=False):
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
        units = word.get("units")
        if units is None:
            units = [p for p in phones[bisect_left(times, start):bisect_left(times, end)]
                     if p.symbol != " "]
        heard = evidence(word["text"], units, confidence, sounds) if confidence is not None else {}
        word["text"] = annotate(word["text"], heard)
        for ref, spelling_key, expected in targets.get(consonants(base), []):
            if base == spelling_key:
                # Only AvazNevis already projected the same acoustic pass.
                # A mark from a native language model is not independent evidence.
                observed = {**present, **heard} if projected and confidence is not None else dict(heard)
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


def align_native(words, phones, sounds):
    """Locate native ASR words without asking another recognizer for a transcript.

    Align the consonants that have a single unambiguous sound in both streams.
    An inserted or omitted word can leave a gap. Never assign a neighbouring
    word's vowel just because it has the same ordinal position.
    """
    fixed = {c: code for c, code in sounds.items()
             if len(code) == 1 and c not in "اویآعهئء"}
    alphabet = set(fixed.values()) | {" "}
    anchors = [i for i, phone in enumerate(phones) if phone.symbol in alphabet]
    keys = ["".join(fixed.get(c, "") for c in spelling(w["text"])[0]) for w in words]
    observed = "".join(phones[i].symbol for i in anchors)
    # Anchor whole words before resolving joined or split acoustic groups.
    positions = {}
    i = j = 0
    groups = observed.split(" ")
    unique = Counter(keys)
    occurrences = Counter(groups)
    for op, a, b, c, d in SequenceMatcher(None, keys, groups, autojunk=False).get_opcodes():
        left, right = " ".join(keys[a:b]), " ".join(groups[c:d])
        if op == "equal":
            positions.update((i+k, j+k) for k in range(len(left)))
        elif op == "replace":
            for x, y, size in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
                positions.update((i+x+k, j+y+k) for k in range(size))
        i += len(left) + (b > a)
        j += len(right) + (d > c)

    offset = 0
    for word, key in zip(words, keys):
        first = positions.get(offset)
        offset += len(key) + 1
        if not key or first is None or positions.get(offset-2) != first+len(key)-1:
            continue
        last = first+len(key)-1
        left, right = anchors[first], anchors[last]+1
        before = anchors[first-1]+1 if first else 0
        after = anchors[last+1] if last+1 < len(anchors) else len(phones)
        if word["start"] is not None:
            # Native times help divide a joined sound group. A real acoustic
            # boundary can extend past the native end (especially a final ی).
            if before and phones[before-1].symbol != " ":
                while before < left and phones[before].time < word["start"]:
                    before += 1
            if after < len(phones) and phones[after].symbol != " ":
                while after > right and phones[after-1].time >= word["end"]:
                    after -= 1
        while left > before and phones[left-1].symbol != " ":
            left -= 1
        while right < after and phones[right].symbol != " ":
            right += 1
        if word["start"] is not None:
            # A native word can be shorter than its actual sound span.
            # Require a unique whole group before overriding a disjoint time hint.
            outside = (phones[anchors[last]].time < word["start"]
                       or phones[anchors[first]].time >= word["end"])
            if outside and not (unique[key] == occurrences[key] == 1
                                and (first == 0 or observed[first-1] == " ")
                                and (last+1 == len(observed) or observed[last+1] == " ")):
                continue
        else:
            word.update(start=phones[left].time, end=phones[right-1].time)
        word["units"] = [p for p in phones[left:right] if p.symbol != " "]


def decorate(parts, times, phones, confidence, sounds, reference, context):
    """Only insert acoustic marks. Keep literal whitespace and native time boundaries."""
    if times is not None and len(times) != len(parts):
        raise ValueError("Invalid native word timing")
    words = []
    indexed = {}
    for i, part in enumerate(parts):
        start, end = times[i] if times is not None else (None, None)
        if start is not None and (start + end) / 2 < context:
            continue
        for match in re.finditer(r"\S+", part):
            w = dict(text=match[0], start=start, end=end)
            if start is None:
                w["units"] = []
            words.append(w)
            indexed[i, match.start()] = w
    if phones:
        active = [p for p in phones if p.time >= context] if context else phones
        align_native(words, active, sounds)
    checks = review_words(words, phones, confidence, sounds, reference)
    for check in checks:
        if check.get("start") is not None:
            check["start"] = max(0, check["start"] - context)
            check["end"] -= context

    def marked(index, match):
        word = indexed.get((index, match.start()))
        return word["text"] if word else match[0]

    output = [re.sub(r"\S+", lambda m: marked(i, m), part) for i, part in enumerate(parts)]
    return dict(parts=output, checks=checks)


def native_vowels(api, audio, request, context):
    settings = api.Settings()
    confidence = settings["asr_vowel_confidence"] if settings["asr_persian_vowels"] else None
    phones = []
    if confidence is not None:
        phones = api.persian_vowels.listen(audio, api.torch_device(settings["device"]),
                                           settings["asr_chunk_seconds"])
    result = decorate(request["parts"], request["times"], phones, confidence,
                      api.persian_vowels.SOUNDS, request["reference"], context)
    checks = result.pop("checks")
    if request["reference"]:
        if confidence is None:
            print("warn: fallback: true, attempted=vowel_review, reason=disabled, taken=unavailable",
                  file=sys.stderr)
        result["review"] = dict(model=api.persian_vowels.MODEL if confidence is not None else None,
                                checks=checks, enabled=confidence is not None, confidence=confidence,
                                phones="".join(p.symbol for p in phones if p.time >= context))
    return result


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
                          api.persian_vowels.SOUNDS, reference, projected=True)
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
    vowels_only = sys.argv[1] == "vowels"
    if not vowels_only:
        api.options(api.Settings(), "cpu")
    model = api.persian_vowels.MODEL if vowels_only else api.persian_singing.MODEL_ID
    print(json.dumps({"protocol": 3, "mode": sys.argv[1], "model": model}), flush=True)
    stream = sys.stdin.buffer
    while header := stream.read(4):
        n = int.from_bytes(header, "little")
        context, = struct.unpack("<f", stream.read(4))
        ref = stream.read(n)
        if len(header) != 4 or len(ref) != n:
            raise ValueError("Incomplete Dictate reference")
        wave = next(api.pcm_frames(stream))
        if vowels_only:
            result = native_vowels(api, wave, json.loads(ref), context)
        else:
            result = recognize(api, wave, ref.decode(), context)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("error: Dictate Persian transcription failed (" + type(error).__name__
              + "). Check AvazNevis and the configured vowel model.", file=sys.stderr)
        sys.exit(1)
