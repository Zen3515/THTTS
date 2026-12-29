"""Target streaming behavior and shared audio helper tests."""

from __future__ import annotations

import numpy as np

from thtts.audio import float32_to_int16_pcm, iter_pcm_chunks
from thtts.text import TextSegmenter, normalize_thai_text, preprocess_f5_text


def test_explicit_terminator_flushes_short_target_segment() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("สวัสดี!") == ["สวัสดี!"]
    assert segmenter.pending_text == ""


def test_unterminated_short_text_waits_until_final_flush() -> None:
    segmenter = TextSegmenter(minimum_chars=15, target_chars=48, maximum_chars=180)
    assert segmenter.add("สวัสดี") == []
    assert segmenter.idle_flush() == []
    assert segmenter.final_flush() == ["สวัสดี"]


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
