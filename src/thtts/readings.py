"""Thai readings for measurements and symbols in Home Assistant messages."""

from __future__ import annotations

import re
from datetime import date

from util.cleantext import NUMBER, number_to_thai_text, replace_numbers_with_thai

# One-to-one substitutions keep the original character offsets during streaming.
_ALIASES = str.maketrans(
    "，．：／⁄∕％＋－ºμ๐๑๒๓๔๕๖๗๘๙０１２３４５６７８９",
    ",.:///%+-°µ01234567890123456789",
)

# Only expand short unit names next to numbers. For example, "A" in an
# English sentence and the "m" in "Home" are not measurements.
_UNITS = {
    "กม./ชม.": "กิโลเมตรต่อชั่วโมง",
    "มม./ชม.": "มิลลิเมตรต่อชั่วโมง",
    "ม./วินาที": "เมตรต่อวินาที",
    "มก./ล.": "มิลลิกรัมต่อลิตร",
    "ล./นาที": "ลิตรต่อนาที",
    "กม.": "กิโลเมตร",
    "ซม.": "เซนติเมตร",
    "มม.": "มิลลิเมตร",
    "ม.": "เมตร",
    "ตร.ม.": "ตารางเมตร",
    "ลบ.ม.": "ลูกบาศก์เมตร",
    "กก.": "กิโลกรัม",
    "มก.": "มิลลิกรัม",
    "มล.": "มิลลิลิตร",
    "ล.": "ลิตร",
    "ชม.": "ชั่วโมง",
    "น.": "นาฬิกา",
    "°C": "องศาเซลเซียส",
    "°c": "องศาเซลเซียส",
    "°F": "องศาฟาเรนไฮต์",
    "°f": "องศาฟาเรนไฮต์",
    "°": "องศา",
    "%": "เปอร์เซ็นต์",
    "%RH": "เปอร์เซ็นต์ความชื้นสัมพัทธ์",
    "‰": "ต่อพัน",
    "ppm": "พีพีเอ็ม",
    "ppb": "พีพีบี",
    "µg/m³": "ไมโครกรัมต่อลูกบาศก์เมตร",
    "ug/m³": "ไมโครกรัมต่อลูกบาศก์เมตร",
    "mg/m³": "มิลลิกรัมต่อลูกบาศก์เมตร",
    "kg/m³": "กิโลกรัมต่อลูกบาศก์เมตร",
    "m/s": "เมตรต่อวินาที",
    "m/s²": "เมตรต่อวินาทีกำลังสอง",
    "m³/s": "ลูกบาศก์เมตรต่อวินาที",
    "m³/h": "ลูกบาศก์เมตรต่อชั่วโมง",
    "km/h": "กิโลเมตรต่อชั่วโมง",
    "km/hr": "กิโลเมตรต่อชั่วโมง",
    "kmh": "กิโลเมตรต่อชั่วโมง",
    "mph": "ไมล์ต่อชั่วโมง",
    "mm/h": "มิลลิเมตรต่อชั่วโมง",
    "L/min": "ลิตรต่อนาที",
    "Pa": "ปาสกาล",
    "hPa": "เฮกโตปาสกาล",
    "kPa": "กิโลปาสกาล",
    "mmHg": "มิลลิเมตรปรอท",
    "bar": "บาร์",
    "mbar": "มิลลิบาร์",
    "W": "วัตต์",
    "kW": "กิโลวัตต์",
    "MW": "เมกะวัตต์",
    "mW": "มิลลิวัตต์",
    "Wh": "วัตต์ชั่วโมง",
    "kWh": "กิโลวัตต์ชั่วโมง",
    "MWh": "เมกะวัตต์ชั่วโมง",
    "V": "โวลต์",
    "mV": "มิลลิโวลต์",
    "A": "แอมแปร์",
    "mA": "มิลลิแอมแปร์",
    "Ah": "แอมแปร์ชั่วโมง",
    "mAh": "มิลลิแอมแปร์ชั่วโมง",
    "Hz": "เฮิรตซ์",
    "kHz": "กิโลเฮิรตซ์",
    "MHz": "เมกะเฮิรตซ์",
    "GHz": "กิกะเฮิรตซ์",
    "dB": "เดซิเบล",
    "lx": "ลักซ์",
    "lux": "ลักซ์",
    "Mbps": "เมกะบิตต่อวินาที",
    "GB": "กิกะไบต์",
    "MB": "เมกะไบต์",
    "km²": "ตารางกิโลเมตร",
    "m²": "ตารางเมตร",
    "cm²": "ตารางเซนติเมตร",
    "m³": "ลูกบาศก์เมตร",
    "cm³": "ลูกบาศก์เซนติเมตร",
    "km": "กิโลเมตร",
    "m": "เมตร",
    "cm": "เซนติเมตร",
    "mm": "มิลลิเมตร",
    "kg": "กิโลกรัม",
    "g": "กรัม",
    "mg": "มิลลิกรัม",
    "µg": "ไมโครกรัม",
    "L": "ลิตร",
    "ml": "มิลลิลิตร",
    "mL": "มิลลิลิตร",
    "ms": "มิลลิวินาที",
    "s": "วินาที",
    "min": "นาที",
    "h": "ชั่วโมง",
    "THB": "บาท",
    "USD": "ดอลลาร์",
}


def _unit_pattern(names: list[str]) -> str:
    return "|".join(
        re.escape(s).replace("/", r" */ *") for s in sorted(names, key=len, reverse=True)
    )


_STANDALONE = [s for s in _UNITS if any(c in s for c in "°%‰²³/")]
# A range can end in a signed or fractional value, as in -.5–-.2°C.
_RANGE_END = r"[+−-]?\.?\d"
_UNIT = re.compile(
    rf"(?P<unit>(?<![a-zA-Z])(?:{_unit_pattern(_STANDALONE)})"
    rf"|(?<=\d) *(?:{_unit_pattern(list(_UNITS))}))(?![a-zA-Z\d])"
    rf"(?P<range> *[-–—] *(?={_RANGE_END}))?"
)
_TIME = r"(?:[01]?\d|2[0-3])[:.][0-5]\d(?::[0-5]\d)?(?: *น\.)?"
_TIME_RANGE = re.compile(rf"(?<![\d:])({_TIME}) *[-–—] *({_TIME})(?![\d:])")
_CLOCK = re.compile(
    r"(?<![\d:])([01]?\d|2[0-3])(:|\.(?=[0-5]\d *น\.))([0-5]\d)(?::([0-5]\d))?"
    r"(?![\d:])(?: *น\.)?"
)
_PHONE = re.compile(r"(?<!\d)0\d{1,2}[- ]\d{3}[- ]\d{4}(?!\d)")
_ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_MONTHS = (
    "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม"
).split()
_MONTH_NAMES = dict(
    zip(
        "ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.".split(), _MONTHS, strict=True
    )
)
_SHORT_DATE = re.compile(
    rf"(?<![\d.])(?P<day>0?[1-9]|[12]\d|3[01]) *(?P<month>{_unit_pattern(list(_MONTH_NAMES))})"
)
_MONEY = {"฿": "บาท", "$": "ดอลลาร์", "€": "ยูโร", "£": "ปอนด์"}
_EXPLICIT_BAHT = re.compile(rf"฿ *([+−-]?{NUMBER}) *บาท")
_PRICE = re.compile(rf"(?<!\d)([฿$€£]) *([+−-]?{NUMBER})")
_PRICE_RANGE = re.compile(
    rf"([฿$€£] *[+−-]?{NUMBER}|(?<=\d) *(?:บาท|[฿$€£])) *[-–—] *(?=[฿$€£]? *{_RANGE_END})"
)
_EXPRESSION = rf"{NUMBER}(?: *[+*/xX×÷−-] *[+−-]?{NUMBER})*"
_EQUATION = re.compile(rf"(?<![\d.]){_EXPRESSION} *= *[+−-]?{_EXPRESSION}")
_SYMBOLS = {
    **_MONEY,
    "/": "ทับ",
    ":": "ต่อ",
    "+": "บวก",
    "−": "ลบ",
    "±": "บวกลบ",
    "×": "คูณ",
    "x": "คูณ",
    "X": "คูณ",
    "*": "คูณ",
    "÷": "หาร",
    "=": "เท่ากับ",
    ">": "มากกว่า",
    "<": "น้อยกว่า",
    ">=": "มากกว่าหรือเท่ากับ",
    "<=": "น้อยกว่าหรือเท่ากับ",
    "≥": "มากกว่าหรือเท่ากับ",
    "≤": "น้อยกว่าหรือเท่ากับ",
    "≈": "ประมาณ",
}
_SYMBOL = re.compile(r">=|<=|(?<=\d) *(?::|[xX*]) *(?=\d)|[/฿$€£+−±×÷=><≥≤≈]")

# Include unfinished prefixes since the next chunk may complete a unit,
# e.g. "16 µg / m" + "³". Spaces after a number or unit can still be
# followed by a unit or range. Keep them until there is more context.
_THAI_ABBREVIATIONS = [unit for unit in _UNITS if "." in unit] + list(_MONTH_NAMES)
_ABBREVIATION_PREFIX = _unit_pattern(
    list({unit[:i] for unit in _THAI_ABBREVIATIONS for i in range(1, len(unit) + 1)})
)
_AFTER_NUMBER = re.compile(rf"(?<=\d) *(?:{_ABBREVIATION_PREFIX})")
# Keep titles, initials and numbered list markers with their following words.
# Include a single initial at the end of a chunk ("p." + "m.").
_NONTERMINAL = re.compile(
    r"\A[ \t]*\d{1,3}\.(?= )"
    r"|(?<![A-Za-z\d°])(?:(?i:dr|mrs?|ms|prof)\.|(?:[A-Za-z]\.){2,}|[A-Za-z]\.(?=[A-Za-z]|\Z))"
    r"|(?<![ก-๎])(?:ดร\.|กทม\.|รพ\.|[พค]\.(?:ศ\.?|\Z)|น\.(?:ส\.?|\Z))"
)
# The Thai word tokenizer can put a boundary inside a spoken number,
# for example between ยี่สิบ and แปด in a weather report.
_THAI_NUMBER_WORDS = re.compile(
    r"(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ยี่|เอ็ด|ร้อย|พัน|หมื่น|แสน|ล้าน|จุด){2,}"
)
_STREAM_EXPRESSION = re.compile(
    r"(?:[฿$€£] *)?(?:[+−–—-] *)?\.?\d[\d.,:]*"
    r"(?: *[-–—xX*:/=+×÷−] *[฿$€£]? *[+−-]?[\d.,:]*)*"
    rf" *(?:° *[CcFf]?|[℃℉‰฿$€£]|%[RH]*|น\.?|บ(?:า(?:ท)?)?|{_ABBREVIATION_PREFIX}|"
    r"[a-zA-Zµ]+\^?[²³23]?(?: */ *[a-zA-Z]*\^?[²³23]?)?)?"
    r"(?: *[-–—] *[+−-]?)? *"
)
_PENDING_PREFIX = re.compile(r"(?:[฿$€£°−–—+-] *\.?|0\d{1,2}[- ]\d{0,3}(?:[- ]\d{0,4})?)\Z")


def mask_nonterminal_periods(text: str) -> str:
    """Ignore internal dots for sentence detection without changing offsets."""
    text = re.sub(r"[^\S\n]", " ", text)
    for pattern in (_NONTERMINAL, _AFTER_NUMBER):
        text = pattern.sub(lambda match: match[0].replace(".", " "), text)
    return text


def protected_cuts(text: str, *, hold_for_repeat: bool = True) -> set[int]:
    """Offsets where a stream break could change a number or unit reading."""
    text = re.sub(r"[^\S\n]", " ", text.translate(_ALIASES))
    cuts = set()
    # Keep ๆ attached across spaces. At the end of an incoming chunk a
    # trailing space may still be followed by this Thai repetition mark.
    for match in re.finditer(r"(?<=[ก-๎]) +(?:ๆ|\Z)", text):
        if hold_for_repeat or match[0].endswith("ๆ"):
            cuts.update(range(match.start(), match.end()))
    for pattern in (_STREAM_EXPRESSION, _PHONE, _PENDING_PREFIX, _THAI_NUMBER_WORDS):
        for match in pattern.finditer(text):
            cuts.update(range(match.start() + 1, match.end()))
            # The next digit starts a second match for "20°C - 30°C".
            if match[0].rstrip().endswith(("-", "–", "—")):
                cuts.add(match.end())
            # A following word confirms that this space is safe to use.
            elif match[0].endswith(" ") and match.end() < len(text):
                cuts.discard(match.end() - 1)
    for match in _NONTERMINAL.finditer(text):
        end = match.end()
        while end < len(text) and text[end] == " ":
            end += 1
        cuts.update(range(match.start() + 1, end + 1))
    return cuts


def _read_clock(match: re.Match[str]) -> str:
    hour, _, minute, second = match.groups()
    parts = [number_to_thai_text(int(hour)), "นาฬิกา"]
    if int(minute):
        parts.extend([number_to_thai_text(int(minute)), "นาที"])
    if second and int(second):
        parts.extend([number_to_thai_text(int(second)), "วินาที"])
    return " " + " ".join(parts) + " "


def _read_time_range(match: re.Match[str]) -> str:
    first, last = match.groups()
    if ":" not in first and ":" not in last and not match[0].endswith("น."):
        return match[0]  # Decimal range, e.g. 12.25-13.50.
    first = first.removesuffix("น.").strip().replace(".", ":")
    last = last.removesuffix("น.").strip().replace(".", ":")
    return f"{first} ถึง {last}"


def _read_unit(match: re.Match[str]) -> str:
    unit = _UNITS[match["unit"].replace(" ", "")]
    return f" {unit} ถึง " if match["range"] else f" {unit} "


def _read_date(match: re.Match[str]) -> str:
    # Only unambiguous ISO dates use month names. Keep slashed dates literal.
    try:
        day = date.fromisoformat(match[0])
    except ValueError:
        return match[0]
    return f" {day.day} {_MONTHS[day.month - 1]} {day.year} "


def expand_readings(text: str, *, compact_decimals: bool = False) -> str:
    """Resolve structured forms before their separators lose their meaning."""
    text = text.translate(_ALIASES).replace("℃", "°C").replace("℉", "°F")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"° +(?=[CcFf](?![a-zA-Z]))", "°", text)
    text = re.sub(
        r"(?<![a-zA-Z])([ck]?m|s)\^?([23])(?![a-zA-Z\d])",
        lambda m: m[1] + ("²" if m[2] == "2" else "³"),
        text,
    )
    text = _TIME_RANGE.sub(_read_time_range, text)
    text = _CLOCK.sub(_read_clock, text)
    text = _PHONE.sub(lambda m: re.sub(r"[- ]", "", m[0]), text)
    text = _ISO_DATE.sub(_read_date, text)
    # Expand dates before the unit matcher can read the ม. in ม.ค. as metres.
    text = _SHORT_DATE.sub(lambda m: f"{int(m['day'])} {_MONTH_NAMES[m['month']]} ", text)
    if "=" in text:
        text = _EQUATION.sub(lambda m: m[0].replace("-", "−"), text)
    # Keep the written unit in ฿50 บาทครับ, including any attached Thai text.
    text = _EXPLICIT_BAHT.sub(r"\1 บาท", text)
    text = _PRICE_RANGE.sub(r"\1 ถึง ", text)
    text = _PRICE.sub(lambda m: f" {m[2]} {_MONEY[m[1]]} ", text)
    text = _UNIT.sub(_read_unit, text)
    text = re.sub(rf"(?<=\d) *[-–—] *(?={_RANGE_END})", " ถึง ", text)
    text = _SYMBOL.sub(lambda m: f" {_SYMBOLS[m[0].strip()]} ", text)
    return replace_numbers_with_thai(text, compact_decimals=compact_decimals)
