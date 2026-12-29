# src: https://github.com/VYNCX/F5-TTS-THAI/blob/99b8314f66a14fc2f0a6b53e5122829fbdf9c59c/src/f5_tts/cleantext/th_repeat.py
# src: https://github.com/VYNCX/F5-TTS-THAI/blob/99b8314f66a14fc2f0a6b53e5122829fbdf9c59c/src/f5_tts/cleantext/number_tha.py

import re
import unicodedata

from pythainlp.tokenize import syllable_tokenize
from pythainlp.util import num_to_thaiword


def remove_symbol(text: str):
    symbols = r"{}[]()-_?/\\|!*%$&@#^<>+-\";:~\`=“”"
    for symbol in symbols:
        text = text.replace(symbol, "")
    text = re.sub(r"\s+ๆ", "ๆ", text)
    text = text.lstrip(" ๆ")
    return text


def process_thai_repeat(text: str):
    cleaned_symbols = remove_symbol(text)
    if "ๆ" not in cleaned_symbols:
        return cleaned_symbols

    words = syllable_tokenize(cleaned_symbols)

    result = []
    i = 0
    while i < len(words):
        if i + 1 < len(words) and words[i + 1] == "ๆ":
            result.append(words[i])
            result.append(words[i])
            i += 2
        else:
            result.append(words[i])
            i += 1

    return "".join(result)


# A comma groups exactly three digits. A trailing comma is punctuation.
# Keep fractional digits as text so that 1.050 never becomes 1.05.
NUMBER = r"(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)*|(?<!\.)\.\d+)"
_NUMBER = re.compile(NUMBER)
_DIGITS = tuple(num_to_thaiword(i) for i in range(10))


def _spell_digits(digits: str) -> str:
    return " ".join(_DIGITS[int(d)] for d in digits)


def number_to_thai_text(num: int, digit_by_digit: bool = False) -> str:
    if digit_by_digit:
        return ("ลบ " if num < 0 else "") + _spell_digits(str(abs(num)))
    words = num_to_thaiword(num)
    # PyThaiNLP handles สิบเอ็ด. Use เอ็ด also after higher places, e.g. 101.
    if abs(num) > 1 and words.endswith("หนึ่ง"):
        words = words.removesuffix("หนึ่ง") + "เอ็ด"
    return words


def _read_number(value: str, compact_decimals: bool) -> str:
    integer, *fractions = value.split(".")
    digits = integer.replace(",", "") or "0"
    # Keep phone numbers and identifiers readable, including their leading
    # zeros. Explicit grouping or a decimal indicates a quantity.
    identifier = len(digits) > 7 and "," not in integer and not fractions
    if identifier or len(digits) > 36 or (len(digits) > 1 and digits.startswith("0")):
        spoken = _spell_digits(digits)
    else:
        spoken = number_to_thai_text(int(digits))
    for part in fractions:
        decimal = "จุด " + _spell_digits(part)
        spoken += decimal.replace(" ", "") if compact_decimals else decimal
    return f" {spoken} "


def replace_numbers_with_thai(text: str, *, compact_decimals: bool = False) -> str:
    """Read numbers in place, preserving adjacent words and significant zeros."""
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    text = re.sub(r"(?<![A-Za-z])[-–—] *(?=\.?\d)", " ลบ ", text)
    spoken = _NUMBER.sub(lambda m: _read_number(m[0], compact_decimals), text)
    return " ".join(spoken.split())
