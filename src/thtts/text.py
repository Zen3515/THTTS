"""Thai preprocessing and request-local streaming text segmentation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from itertools import accumulate

from pythainlp.tokenize import syllable_tokenize, word_tokenize
from pythainlp.tokenize.tcc import tcc

from util.cleantext import process_thai_repeat

from .english import normalize_english_states
from .readings import expand_readings, mask_nonterminal_periods, protected_cuts

_EMOJI_PATTERN = re.compile(
    "[\U0001f300-\U0001f6ff\U0001f900-\U0001f9ff\U0001fa70-\U0001faff\u2600-\u27bf\ufe0e\ufe0f]+",
    flags=re.UNICODE,
)
_CONTROL_PATTERN = re.compile(r"[\u0000-\u001F\u007F]")
_ZERO_WIDTH_PATTERN = re.compile(r"[\u00AD\u200B-\u200D\u2060\uFEFF]")
_MULTISPACE_PATTERN = re.compile(r"[ \t\u00A0]{2,}")
# Thai text can run directly into a leading decimal ("ประมาณ.5"). Hold
# the final dot for lookahead or synthesize-stop, as for a dot after a digit.
_SENTENCE_END = re.compile(r"(?:(?<=[A-Za-z])\.(?!\d)|\.(?=[^\d])|[!?…।ฯ\n])+")
# A space confirms a Thai ending. Without it, wait for a pause
# because the next packet can still extend ครับ to ครับผม.
_THAI_ENDING = r"(?:ครับผม|ครับ|ค่ะ|(?:นะ|ไหม)คะ)"
_IDLE_ENDING = re.compile(rf"{_THAI_ENDING}\Z")
_CLAUSE_END = re.compile(rf"(?P<ending>{_THAI_ENDING})(?=\s+[^\sๆ.!?…])|(?<!\d)[,，;]")
_CONJUNCTION = re.compile(r"(?i:and|but|or|then)\b|และ|หรือ|แต่|จากนั้น|ส่วน|ขณะที่")


def normalize_thai_text(text: str) -> str:
    """Normalize visible text without changing its language-specific content."""

    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = (
        normalized.replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .replace("‘", "'")
        .replace("–", "-")
        .replace("—", "-")
    )
    normalized = _EMOJI_PATTERN.sub("", normalized)
    normalized = _ZERO_WIDTH_PATTERN.sub("", normalized)
    normalized = _CONTROL_PATTERN.sub("", normalized)
    return _MULTISPACE_PATTERN.sub(" ", normalized).strip()


def preprocess_thai_text(text: str, *, compact_decimals: bool = False) -> str:
    """Expand measurements before stripping symbols or processing repetitions."""

    text = expand_readings(_ZERO_WIDTH_PATTERN.sub("", text), compact_decimals=compact_decimals)
    text = normalize_english_states(text)
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text)
    return normalize_thai_text(process_thai_repeat(text))


# Preserve the original helper for F5 callers.
preprocess_f5_text = preprocess_thai_text


def split_inference_text(text: str, max_size: int, *, utf8: bool = False) -> list[str]:
    """Batch expanded text at word boundaries, falling back to character clusters."""
    if max_size < 1:
        raise ValueError("Batch limit must be positive")

    def size(token: str) -> int:
        return len(token.encode()) if utf8 else len(token)

    if size(text) <= max_size:
        return [text.strip()] if text.strip() else []
    chunks = []
    current = ""
    used = 0
    for word in word_tokenize(text, engine="newmm-safe"):
        units = tcc(word) if size(word) > max_size else (word,)
        for unit in units:
            amount = size(unit)
            if used and used + amount > max_size:
                if current.strip():
                    chunks.append(current.strip())
                current = ""
                used = 0
            current += unit
            used += amount
    if current.strip():
        chunks.append(current.strip())
    return chunks


@dataclass
class TextSegmenter:
    """Buffers streamed text and yields safe request-local synthesis segments.

    An unambiguous terminator flushes even a very short Thai answer.
    The minimum threshold only avoids emitting an unterminated partial segment.
    """

    minimum_chars: int
    target_chars: int
    maximum_chars: int
    _buffer: str = field(default="", init=False)
    _repeat_source: str = field(default="", init=False)

    def __post_init__(self) -> None:
        if self.minimum_chars < 1:
            raise ValueError("minimum_chars must be positive")
        if self.target_chars < self.minimum_chars:
            raise ValueError("target_chars must be at least minimum_chars")
        if self.maximum_chars < self.target_chars:
            raise ValueError("maximum_chars must be at least target_chars")

    @property
    def pending_text(self) -> str:
        return self._buffer

    def add(self, text: str) -> list[str]:
        return self._take_ready(text, final=False)

    def idle_flush(self) -> list[str]:
        if re.search(r"\d\.\Z", self._buffer):
            return []
        text = self._buffer.rstrip()
        if _IDLE_ENDING.search(text):
            self._repeat_source = text
            self._buffer = ""
            return [text]
        if text.endswith(".") and re.search(r"[ก-ฺเ-๎]\.\Z", mask_nonterminal_periods(text)):
            # Speak the preceding words, but keep the dot in case the next
            # input completes a leading decimal, e.g. "ประมาณ." + "5".
            self._buffer = "."
            return [text[:-1]]
        # A pause is not evidence that the last word (or even its last
        # character cluster) is complete. Only emit through known whitespace.
        protected = protected_cuts(self._buffer, hold_for_repeat=False)
        for index in range(len(self._buffer) - 1, self.minimum_chars - 1, -1):
            if self._buffer[index].isspace() and index not in protected:
                prefix = self._buffer[:index].strip()
                if len(prefix) >= self.minimum_chars:
                    self._buffer = self._buffer[index:].lstrip()
                    if not self._buffer and re.search(r"[ก-ฺเ-๎]\Z", prefix):
                        self._repeat_source = prefix
                    return [prefix]
        return []

    def final_flush(self, text: str = "") -> list[str]:
        """Finish the stream, or split a complete one-shot request."""
        return self._take_ready(text, final=True)

    def _take_ready(self, text: str, *, final: bool) -> list[str]:
        # Ignore invisible separators inside units such as กม./ชม. Keep a
        # space for visible icons so two readings like 28°C🌡️30°C stay separate.
        text = _EMOJI_PATTERN.sub(" ", _ZERO_WIDTH_PATTERN.sub("", text))
        if self._repeat_source and (final or text.strip()):
            # A late ๆ must still repeat the last syllable spoken on idle.
            text = text.lstrip()
            if text.startswith("ๆ"):
                text = syllable_tokenize(self._repeat_source)[-1] + text[1:]
            self._repeat_source = ""
        self._buffer += text
        ready: list[str] = []
        start = 0
        while start < len(self._buffer):
            # Include one character of lookahead at the hard limit.
            window = self._buffer[start : start + self.maximum_chars + 1]
            cut = self._next_cut(window, final=final)
            if not cut:
                break
            candidate = window[:cut].strip()
            if candidate and not re.fullmatch(r"[.!?…।ฯ]+", candidate):
                ready.append(candidate)
            start += cut
            while start < len(self._buffer) and self._buffer[start].isspace():
                start += 1

        self._buffer = self._buffer[start:].lstrip()
        # A chunk can stop right after the separating space. Start synthesis
        # now, retaining the same late ๆ handling as an idle flush.
        if not final and self._buffer[-1:].isspace() and _IDLE_ENDING.search(self._buffer.rstrip()):
            ready.extend(self.idle_flush())
        return ready

    def _next_cut(self, window: str, *, final: bool) -> int:
        end = _SENTENCE_END.search(mask_nonterminal_periods(window) if "." in window else window)
        sentence = window[: end.end()] if end else window
        complete = (end is not None or final) and len(sentence) <= self.maximum_chars
        if complete and len(sentence) <= self.target_chars:
            return len(sentence)

        # A large first chunk can contain a whole long sentence. Prefer an
        # earlier clause over waiting for the model to render all of it.
        for match in _CLAUSE_END.finditer(sentence):
            cut = match.end()
            if cut > self.target_chars or (complete and len(sentence) - cut < self.minimum_chars):
                break
            if match["ending"] or cut >= self.minimum_chars:
                return cut
        # Keep a known ending together when a split at the target would
        # leave too little text for a natural second segment.
        if complete and len(sentence) < self.target_chars + self.minimum_chars:
            return len(sentence)
        if len(sentence) >= self.target_chars:
            if cut := self._word_boundary(sentence):
                return cut
        return len(sentence) if complete else 0

    def _word_boundary(self, text: str) -> int:
        """Prefer phrase breaks, then complete words in unspaced Thai."""

        # Leave context even at whitespace. A cut at the last available
        # space can otherwise leave a single word for the next model call.
        forced = len(text) > self.maximum_chars
        limit = (
            self.target_chars if forced else min(self.target_chars, len(text) - self.minimum_chars)
        )
        protected = protected_cuts(text)
        space = 0
        for index in range(min(limit, len(text) - 1), self.minimum_chars - 1, -1):
            if text[index].isspace() and index not in protected:
                if _CONJUNCTION.match(text, index + 1):
                    return index
                if not space:
                    space = index
        if space:
            return space

        boundary = 0
        for offset in accumulate(map(len, word_tokenize(text))):
            if offset >= len(text):
                break
            if offset in protected:
                continue
            if unicodedata.category(text[offset]).startswith("M") or text[offset] == "ๆ":
                continue
            if offset > limit:
                if forced and not boundary:
                    return offset
                break
            boundary = offset
        if boundary >= self.minimum_chars or (forced and boundary):
            return boundary
        if not forced:
            return 0

        # An overlong single token still needs a bounded fallback. Avoid
        # detaching a vowel or tone mark from its base where possible.
        cut = self.maximum_chars
        while cut > 1 and unicodedata.category(text[cut]).startswith("M"):
            cut -= 1
        return cut
