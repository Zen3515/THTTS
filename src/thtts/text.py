"""Thai preprocessing and request-local streaming text segmentation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from itertools import accumulate

from pythainlp.tokenize import word_tokenize
from pythainlp.tokenize.tcc import tcc

from util.cleantext import process_thai_repeat

from .english import normalize_english_states
from .readings import expand_readings, mask_unit_periods, protected_cuts

_EMOJI_PATTERN = re.compile(
    "[\U0001f300-\U0001f6ff\U0001f900-\U0001f9ff\U0001fa70-\U0001faff\u2600-\u27bf\ufe0e\ufe0f]+",
    flags=re.UNICODE,
)
_CONTROL_PATTERN = re.compile(r"[\u0000-\u001F\u007F]")
_ZERO_WIDTH_PATTERN = re.compile(r"[\u200B-\u200D\u2060]")
_MULTISPACE_PATTERN = re.compile(r"[ \t\u00A0]{2,}")
# Thai text can run directly into a leading decimal ("ประมาณ.5"). Hold
# the final dot for lookahead or synthesize-stop, as for a dot after a digit.
_SENTENCE_END = re.compile(r"(?:(?<=[A-Za-z])\.(?!\d)|\.(?=[^\d])|[!?…।ฯ\n])+")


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
        self._buffer += text
        return self._take_ready()

    def idle_flush(self) -> list[str]:
        if re.search(r"\d\.\Z", self._buffer):
            return []
        # A pause is not evidence that the last word (or even its last
        # character cluster) is complete. Only emit through known whitespace.
        protected = protected_cuts(self._buffer)
        for index in range(len(self._buffer) - 1, self.minimum_chars - 1, -1):
            if self._buffer[index].isspace() and index not in protected:
                prefix = self._buffer[:index].strip()
                if len(prefix) >= self.minimum_chars:
                    self._buffer = self._buffer[index:].lstrip()
                    return [prefix]
        return []

    def final_flush(self) -> list[str]:
        return self._take_all()

    def _take_ready(self) -> list[str]:
        ready: list[str] = []
        start = 0
        while start < len(self._buffer):
            # Include one character of lookahead at the hard limit.
            window = self._buffer[start : start + self.maximum_chars + 1]
            end = _SENTENCE_END.search(mask_unit_periods(window) if "." in window else window)
            if end and end.end() <= self.maximum_chars:
                cut = end.end()
            elif len(window) >= self.target_chars:
                cut = self._word_boundary(window)
                if not cut:
                    break
            else:
                break
            candidate = window[:cut].strip()
            if candidate and not re.fullmatch(r"[.!?…।ฯ]+", candidate):
                ready.append(candidate)
            start += cut
            while start < len(self._buffer) and self._buffer[start].isspace():
                start += 1

        self._buffer = self._buffer[start:].lstrip()
        return ready

    def _word_boundary(self, text: str) -> int:
        """Prefer phrase breaks, then complete words in unspaced Thai."""

        protected = protected_cuts(text)
        for index in range(min(self.target_chars, len(text) - 1), self.minimum_chars - 1, -1):
            if text[index].isspace() and index not in protected:
                return index

        # The last transport chunk may end partway through a word. Leave
        # context for the tokenizer and avoid synthesizing a tiny final tail.
        forced = len(text) > self.maximum_chars
        limit = (
            self.target_chars if forced else min(self.target_chars, len(text) - self.minimum_chars)
        )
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

    def _take_all(self) -> list[str]:
        text = self._buffer.strip()
        self._buffer = ""
        return [text] if text else []
