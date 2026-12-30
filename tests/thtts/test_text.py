"""Target streaming behavior and shared audio helper tests."""

from __future__ import annotations

import numpy as np

from thtts.audio import float32_to_int16_pcm, iter_pcm_chunks
from thtts.text import TextSegmenter, normalize_thai_text, preprocess_f5_text


def test_explicit_terminator_flushes_short_target_segment() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("สวัสดี!") == ["สวัสดี!"]
    assert segmenter.pending_text == ""


def test_abbreviations_and_list_numbers_do_not_become_separate_utterances() -> None:
    for sentence in (
        "Dr. Smith arrives at 8 p.m. today.",
        "The U.S. office is open.",
        "1. ปิดไฟห้องครัว!",
        "นัด ดร. สมชาย วันที่ 5 ม.ค. พ.ศ. 2569!",
    ):
        segmenter = TextSegmenter(15, 48, 180)
        assert segmenter.final_flush(sentence) == [sentence]
        assert [s for char in sentence for s in segmenter.add(char)] == [sentence]
        assert segmenter.final_flush() == []

    assert segmenter.final_flush("1. Turn off the fan.\n2. Open the window.") == [
        "1. Turn off the fan.",
        "2. Open the window.",
    ]
    assert segmenter.add("ขอแสดงความเคารพ. ") == ["ขอแสดงความเคารพ."]


def test_stream_leaves_a_phrase_instead_of_a_single_word_at_the_target() -> None:
    for opening, rest in (
        ("Turn on the living room light", "and the front door."),
        ("อุณหภูมิภายในบ้านอยู่ที่ 23.5°C", "และความชื้น 54% ครับ"),
    ):
        segmenter = TextSegmenter(15, 48, 180)
        text = f"{opening} {rest}"
        assert [part for c in text[:48] for part in segmenter.add(c)] == [opening]
        assert segmenter.add(text[48:]) + segmenter.final_flush() == [rest]


def test_invisible_characters_do_not_break_units_or_hide_thai_endings() -> None:
    segmenter = TextSegmenter(15, 48, 180)
    message = "ความเร็ว 60 ก\u200bม./ชม. ครั\ufeffบ ✅"
    parts = [part for char in message for part in segmenter.add(char)]
    assert parts == ["ความเร็ว 60 กม./ชม. ครับ"]
    assert segmenter.idle_flush() == []
    assert segmenter.final_flush() == []
    assert segmenter.add("28°C🌡️") == []
    assert segmenter.final_flush("30°C") == ["28°C 30°C"]


def test_unterminated_short_text_waits_until_final_flush() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("สวัสดี") == []
    assert segmenter.idle_flush() == []
    assert segmenter.final_flush() == ["สวัสดี"]


def test_idle_flush_accepts_short_thai_endings_and_preserves_late_repetition() -> None:
    for text in ("เรียบร้อยครับ", "เสร็จแล้วค่ะ", "ได้ครับผม", "รอสักครู่นะคะ", "ได้ไหมคะ"):
        segmenter = TextSegmenter(15, 48, 180)
        assert segmenter.add(text) == []
        assert segmenter.idle_flush() == [text]
        assert segmenter.idle_flush() == []
        assert segmenter.add(" ") == []
        parts = segmenter.add("ๆ!") + segmenter.final_flush()
        assert text + "".join(map(preprocess_f5_text, parts)) == preprocess_f5_text(text + " ๆ!")


def test_idle_thai_period_allows_a_later_decimal_without_speaking_a_dot() -> None:
    segmenter = TextSegmenter(15, 48, 180)
    assert segmenter.add("คำตอบสั้น.") == []
    assert segmenter.idle_flush() == ["คำตอบสั้น"]
    assert segmenter.final_flush() == []
    assert segmenter.add("ปริมาณน้ำฝนประมาณ.") == []
    assert segmenter.idle_flush() == ["ปริมาณน้ำฝนประมาณ"]
    assert segmenter.add("5 มม./ชม.!") == [".5 มม./ชม.!"]


def test_stream_starts_at_a_confirmed_clause_before_the_length_target() -> None:
    segmenter = TextSegmenter(15, 48, 180)
    assert segmenter.add("เรียบร้อยครับ ") == ["เรียบร้อยครับ"]
    assert segmenter.add("ตอนนี้") == []
    assert segmenter.final_flush() == ["ตอนนี้"]
    assert segmenter.add("The kitchen light is on,") == ["The kitchen light is on,"]
    assert segmenter.add(" the total is now 1,") == []
    assert segmenter.add("234.50 baht!") == ["the total is now 1,234.50 baht!"]


def test_space_confirms_thai_ending_without_splitting_an_unfinished_word() -> None:
    segmenter = TextSegmenter(15, 48, 180)
    assert segmenter.add("ได้ครับ") == []
    assert segmenter.add("ผม") == []
    assert segmenter.add(" ") == ["ได้ครับผม"]
    assert segmenter.idle_flush() == []
    parts = segmenter.add("ๆ!") + segmenter.final_flush()
    assert "ได้ครับผม" + "".join(map(preprocess_f5_text, parts)) == preprocess_f5_text("ได้ครับผม ๆ!")
    assert segmenter.add("อุณหภูมิ 26.5 ") == []
    assert segmenter.add("°C ค่ะ ") == ["อุณหภูมิ 26.5 °C ค่ะ"]
    assert segmenter.final_flush() == []


def test_long_terminated_chunk_uses_an_early_break_and_preserves_the_rest() -> None:
    first = "เปิดไฟห้องนั่งเล่นให้แล้วครับ"
    last = "ตอนนี้อุณหภูมิภายในห้องอยู่ที่ยี่สิบแปดองศาเซลเซียส!"
    segmenter = TextSegmenter(15, 48, 180)
    parts = segmenter.add(f"{first} {last}")
    assert parts == [first, last]
    assert segmenter.final_flush() == []
    assert segmenter.final_flush(f"{first} {last[:-1]}") == [first, last[:-1]]


def test_target_does_not_split_spoken_thai_numbers() -> None:
    text = "ตอนนี้อุณหภูมิภายในห้องอยู่ที่ยี่สิบแปดองศาเซลเซียส"
    segmenter = TextSegmenter(15, 48, 180)
    parts = segmenter.add(text) + segmenter.final_flush()
    assert len(parts) > 1
    assert any("ยี่สิบแปด" in part for part in parts)
    assert "".join(parts) == text


def test_segmenter_buffers_across_transport_chunks() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("คำตอบส") == []
    assert segmenter.add("ั้น.") == []
    assert segmenter.add(" ") == ["คำตอบสั้น."]
    assert segmenter.add("คำตอบสั้น.") == []
    assert segmenter.final_flush() == ["คำตอบสั้น."]


def test_stream_target_keeps_thai_vowels_and_tone_marks_with_their_word() -> None:
    text = "วันนี้อากาศดีมากเลยครับ ทางภาคเหนือมีอากาศหนาวเย็นในตอนเช้า"
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    parts = [part for char in text for part in segmenter.add(char)]
    assert parts == ["วันนี้อากาศดีมากเลยครับ"]
    assert segmenter.final_flush() == ["ทางภาคเหนือมีอากาศหนาวเย็นในตอนเช้า"]


def test_stream_target_finds_word_boundaries_without_spaces() -> None:
    text = "อุณหภูมิภายนอกอยู่ที่ยี่สิบแปดองศาเซลเซียสความชื้นสัมพัทธ์เจ็ดสิบเปอร์เซ็นต์"
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    parts = [part for char in text for part in segmenter.add(char)]
    assert parts
    parts.extend(segmenter.final_flush())
    assert "".join(parts) == text
    assert any("ความชื้น" in part for part in parts)


def test_decimal_point_across_chunks_and_idle_is_not_a_sentence_end() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("ตอนนี้อุณหภูมิอยู่ที่ 28.") == []
    assert segmenter.idle_flush() == []
    assert segmenter.add("5 องศาเซลเซียส!") == ["ตอนนี้อุณหภูมิอยู่ที่ 28.5 องศาเซลเซียส!"]
    assert segmenter.add("ข้อ 2. ต่อไป") == ["ข้อ 2."]
    assert segmenter.final_flush() == ["ต่อไป"]


def test_long_input_respects_maximum_even_when_terminated_in_one_chunk() -> None:
    segmenter = TextSegmenter(minimum_chars=4, target_chars=10, maximum_chars=16)
    text = "สวัสดีครับวันนี้อากาศดีมากเลยครับ" * 5 + "!"
    parts = segmenter.add(text) + segmenter.final_flush()
    assert "".join(parts) == text
    assert all(0 < len(part) <= 16 for part in parts)


def test_hard_limit_does_not_detach_marks_from_a_partial_thai_word() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=15, maximum_chars=15)
    text = "ฉันเดินทางไปเที่ยวที่จังหวัด"
    parts = segmenter.add(text) + segmenter.final_flush()
    assert "".join(parts) == text
    assert any("เที่ยว" in part for part in parts)


def test_shared_f5_preprocess_preserves_legacy_result() -> None:
    assert preprocess_f5_text("ราคา 12 บาท คำๆ 🙂") == "ราคา สิบสอง บาท คำคำ"
    assert normalize_thai_text("“ทดสอบ”—🙂\u200b") == '"ทดสอบ"-'


def test_pcm_chunks_are_deterministic_and_nonempty() -> None:
    waveform = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    chunks = list(iter_pcm_chunks(waveform, sample_rate=10, chunk_milliseconds=300))
    assert [len(chunk) for chunk in chunks] == [6, 6, 6, 2]
    assert b"".join(chunks) == float32_to_int16_pcm(waveform)


def test_idle_pause_inside_thai_cluster_does_not_commit_incomplete_word() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert not segmenter.add("วันนี้อากาศหนาวเย")
    assert not segmenter.idle_flush()
    assert segmenter.add("็นมากครับ!") == ["วันนี้อากาศหนาวเย็นมากครับ!"]


def test_thai_repeat_mark_survives_pause_at_space_and_target() -> None:
    prefix = "ช่วยปิดเครื่องปรับอากาศเร็ว "
    sentence = prefix + "ๆ! แล้วปิดไฟด้วยครับ"
    for target in (len(prefix), 48):
        segmenter = TextSegmenter(15, target, 180)
        parts = segmenter.add(prefix) + segmenter.idle_flush()
        assert parts == [prefix.strip()]
        parts += segmenter.add(sentence[len(prefix) :]) + segmenter.final_flush()
        assert all(not p.startswith("ๆ") for p in parts)
        assert "เร็วเร็ว" in "".join(preprocess_f5_text(p) for p in parts)
        assert parts[-1].endswith("แล้วปิดไฟด้วยครับ")


def test_idle_flush_emits_complete_phrase_and_keeps_partial_word() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert not segmenter.add("The kitchen light is swit")
    assert segmenter.idle_flush() == ["The kitchen light is"]
    assert segmenter.add("ched on.") == ["switched on."]


def test_measurements_and_mixed_text_keep_words_and_decimals() -> None:
    assert preprocess_f5_text("พื้นที่ 30m²") == "พื้นที่ สามสิบ ตารางเมตร"
    assert preprocess_f5_text("ฝุ่น 16 µg/m³") == "ฝุ่น สิบหก ไมโครกรัมต่อลูกบาศก์เมตร"
    assert preprocess_f5_text("25.5°C") == "ยี่สิบห้าจุด ห้า องศาเซลเซียส"
    assert preprocess_f5_text("PM2.5") == "PM สองจุด ห้า"
    assert preprocess_f5_text("x²") == "x สอง"
