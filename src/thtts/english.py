"""Local English pronunciations for the phoneme and Thai-script models."""

from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

_LOGGER = logging.getLogger(__name__)
_LOCK = threading.Lock()
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
# Home Assistant frequently sends these as uppercase states or commands.
# Keep identifiers such as TV, AC and USB available for letter spelling.
_STATE_WORDS = frozenset(
    "ON OFF OPEN CLOSED LOCKED UNLOCKED HOME AWAY UNKNOWN UNAVAILABLE IDLE PLAYING "
    "PAUSED STANDBY HEAT COOL DRY FAN AUTO HIGH LOW FULL EMPTY MAX MIN HOT COLD "
    "TURN LIGHT LIGHTS DOOR POWER SET START STOP IN OUT UP DOWN THE AN AND IS "
    "ARE WAS HAS NOT YES NO NOW TO AT FOR".split()
)
_LETTERS = (
    "เอ บี ซี ดี อี เอฟ จี เอช ไอ เจ เค แอล เอ็ม เอ็น โอ พี คิว อาร์ เอส ที ยู วี ดับเบิลยู เอ็กซ์ วาย แซด"
).split()


@lru_cache(maxsize=1)
def _espeak() -> EspeakBackend | None:
    try:
        return EspeakBackend("en-us", with_stress=False, language_switch="remove-flags")
    except (OSError, RuntimeError):
        _LOGGER.warning("eSpeak unavailable. Spelling English words letter by letter.")
        return None


def _phones(text: str, separator: Separator) -> str:
    # The backend wraps mutable native library state. Share it across voices,
    # but do not let concurrent VITS workers call it at the same time.
    with _LOCK:
        engine = _espeak()
        if engine is None:
            return ""
        result = engine.phonemize([text], separator=separator, strip=True)
    return result[0].strip() if result else ""


def spell_letters(text: str) -> str:
    return " ".join(_LETTERS[ord(c) - ord("a")] for c in text.lower() if "a" <= c <= "z")


def normalize_english_states(text: str) -> str:
    """Avoid spelling common uppercase English words as initialisms."""
    return _WORD.sub(lambda m: m[0].lower() if m[0] in _STATE_WORDS else m[0], text)


def english_ipa(text: str) -> str:
    """Map eSpeak variants missing from the F5 v2 vocabulary to close phones."""

    phones = _phones(text, Separator())
    return phones.replace("ɚɹ", "əɹ").translate(
        str.maketrans({"ɐ": "ə", "ɚ": "əɹ", "ɝ": "ɜɹ", "ɒ": "ɔ", "ɲ": "nj", "ᵻ": "ɪ"})
    )


# Thai MMS VITS has neither Latin letters nor IPA. Approximate a syllable with
# an onset, a vowel pattern around the onset, and an optional final consonant.
_ONSET = {
    "p": "พ",
    "b": "บ",
    "t": "ท",
    "d": "ด",
    "k": "ค",
    "ɡ": "ก",
    "g": "ก",
    "f": "ฟ",
    "v": "ว",
    "θ": "ธ",
    "ð": "ด",
    "s": "ซ",
    "z": "ซ",
    "ʃ": "ช",
    "ʒ": "ช",
    "tʃ": "ช",
    "dʒ": "จ",
    "h": "ฮ",
    "m": "ม",
    "n": "น",
    "ŋ": "ง",
    "l": "ล",
    "ɹ": "ร",
    "ɾ": "ร",
    "r": "ร",
    "j": "ย",
    "w": "ว",
}
_FINAL = {**_ONSET, "p": "ป", "t": "ต", "k": "ก", "s": "ส", "z": "ส", "v": "ฟ"}
_VOWELS = {
    "i": "{}ี",
    "iː": "{}ี",
    "ɪ": "{}ิ",
    "ᵻ": "{}ิ",
    "e": "เ{}",
    "eɪ": "เ{}",
    "ɛ": "เ{}็",
    "æ": "แ{}",
    "a": "{}า",
    "ɑ": "{}า",
    "ɑː": "{}า",
    "aɪ": "ไ{}",
    "aʊ": "เ{}า",
    "ɔ": "{}อ",
    "ɔː": "{}อ",
    "ɔɪ": "{}อย",
    "oʊ": "โ{}",
    "o": "โ{}",
    "oː": "{}อ",
    "ɒ": "{}อ",
    "u": "{}ู",
    "uː": "{}ู",
    "ʊ": "{}ุ",
    "ə": "{}ั",
    "ɐ": "{}ั",
    "ʌ": "{}ั",
    "ɜː": "เ{}อ",
    "ɚ": "เ{}อร์",
    "ɝ": "เ{}อร์",
    "ɪə": "เ{}ีย",
    "ɛə": "แ{}",
}
# Common loanwords whose established Thai spelling is more natural than a
# literal sound substitution.
_LOANWORDS = {
    "on": "ออน",
    "off": "ออฟ",
    "hello": "เฮลโล",
    "world": "เวิลด์",
    "home": "โฮม",
    "assistant": "แอสซิสแทนต์",
    "wifi": "ไวไฟ",
    "google": "กูเกิล",
    "xiaomi": "เสียวหมี่",
    "samsung": "ซัมซุง",
}


def _thai_word(word: str) -> str:
    if word.lower() in _LOANWORDS:
        return _LOANWORDS[word.lower()]
    if word.isupper() and len(word) <= 3:
        return spell_letters(word)
    raw = _phones(word, Separator(phone=" ", word=" | "))
    phones = raw.replace("|", " ").split()
    syllables: list[str] = []
    start = 0
    for index, phone in enumerate(phones):
        vowel = _VOWELS.get(phone.rstrip("ɹ"))
        if not vowel:
            continue
        consonants = phones[start:index]
        if syllables and len(consonants) > 1:
            syllables[-1] += _FINAL.get(consonants.pop(0), "")
        onset = "".join(_ONSET.get(c, "") for c in consonants) or "อ"
        syllables.append(vowel.format(onset))
        start = index + 1
    if not syllables:
        return spell_letters(word)
    syllables[-1] += "".join(_FINAL.get(c, "") for c in phones[start:])
    return "".join(s.replace("ั", "ะ") if s.endswith("ั") else s.removesuffix("็") for s in syllables)


def english_to_thai(text: str) -> str:
    """Render English words for a Thai-only VITS tokenizer."""

    return " ".join(_WORD.sub(lambda m: f" {_thai_word(m[0])} ", text).split())
