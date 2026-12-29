"""Speech preparation and frame-budget tests with no model downloads."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thtts import english
from thtts.backends.f5 import F5Backend
from thtts.config import Settings
from thtts.text import preprocess_f5_text
from util import custom_infer, ipa


def test_mixed_ipa_preserves_order_and_language_switches(monkeypatch) -> None:
    monkeypatch.setattr(ipa, "english_ipa", lambda text: f"EN({text})")
    monkeypatch.setattr(ipa, "th_to_g2p", lambda text: f"TH({text})")
    assert ipa.any_ipa("เปิดHome Assistant แล้วเปิดไฟ WiFi") == (
        "TH(เปิด) EN(Home Assistant) TH(แล้วเปิดไฟ) EN(WiFi)"
    )
    assert ipa.any_ipa("Hello world!") == "EN(Hello world)"
    assert ipa.any_ipa("...") == ""


def test_english_phones_fit_f5_and_thai_alphabets(monkeypatch) -> None:
    def phones(text, separator):
        if separator.phone:
            return "k æ t"
        return "kæt ɐ ɚ ᵻ"

    monkeypatch.setattr(english, "_phones", phones)
    assert ipa.any_ipa("cat") == "kæt ə əɹ ɪ"
    assert english.english_to_thai("แมวcatอยู่บ้าน") == "แมว แคต อยู่บ้าน"
    assert english.english_to_thai("Home Assistant") == "โฮม แอสซิสแทนต์"


def test_missing_espeak_uses_letter_names_instead_of_losing_words(monkeypatch) -> None:
    monkeypatch.setattr(english, "_espeak", lambda: None)
    assert english.english_to_thai("usb") == "ยู เอส บี"
    assert ipa.any_ipa("USB") == ipa.th_to_g2p("ยู เอส บี") != ""


def test_english_syllables_count_words_and_initialisms() -> None:
    assert custom_infer.words_to_frame("Home Assistant", 10) == 40
    assert custom_infer.words_to_frame("USB", 10) == 30


def test_appliance_states_are_words_and_acronyms_keep_their_letters() -> None:
    text = preprocess_f5_text("TV ON USB OFF")
    assert text == "TV on USB off"
    assert english.english_to_thai(text) == "ที วี ออน ยู เอส บี ออฟ"
    assert custom_infer.words_to_frame(text, 10) == 70


def test_orphan_repeat_does_not_crash_ipa_or_hide_the_next_word() -> None:
    assert not ipa.any_ipa("ๆ")
    assert not preprocess_f5_text("ๆ!")
    assert ipa.any_ipa("ๆ สวัสดี") == ipa.any_ipa("สวัสดี") != ""


@pytest.mark.parametrize("backend_id", ["f5-v1", "f5-v2"])
@pytest.mark.asyncio
async def test_measurements_reach_inference_without_errors(backend_id, monkeypatch) -> None:
    backend = F5Backend(Settings(backend=backend_id))
    backend._model = object()
    backend._contexts = backend._load_voice_contexts(lambda audio, text: (audio, text))
    seen = []

    def infer(text, context):
        seen.append(text)
        return np.ones(2, dtype=np.float32), 24000

    monkeypatch.setattr(backend, "_synthesize_sync", infer)
    await backend.synthesize("พื้นที่ 30 m² และฝุ่น 16 µg/m³", voice_name=None)
    assert seen == ["พื้นที่ สามสิบ ตารางเมตร และฝุ่น สิบหก ไมโครกรัมต่อลูกบาศก์เมตร"]


def test_long_thai_batches_preserve_the_complete_message() -> None:
    message = "ฉันเดินทางไปเที่ยวที่จังหวัดเชียงใหม่ในช่วงฤดูหนาวเพื่อสัมผัสอากาศเย็นสบาย" * 12
    batches = custom_infer.custom_chunk_text(preprocess_f5_text(message), max_chars=250)
    assert len(batches) > 1
    assert all(0 < len(part.encode()) <= 250 for part in batches)
    assert "".join(batches) == message


@pytest.mark.parametrize("use_ipa", [True, False])
def test_sampler_keeps_every_part_after_duration_split(monkeypatch, use_ipa) -> None:
    # Force the frame safeguard independently of the UTF-8 batching step.
    reference = custom_infer.PreparedReference(torch.ones(1, 2560), 0.2, "ref")
    captured = []
    generated_sizes = []
    monkeypatch.setattr(custom_infer, "_MAX_FRAMES", 150)
    monkeypatch.setattr(custom_infer, "any_ipa", lambda s: s)
    monkeypatch.setattr(custom_infer, "convert_char_to_pinyin", lambda texts: texts)

    def sample(*, text, duration, **kwargs):
        assert 10 < duration <= 150
        generated_sizes.append(duration - 10)
        captured.append(text[0].removeprefix("ref ").strip())
        return torch.ones((1, duration, 2)), None

    message = "red blue green yellow purple black white gold " * 3
    audio, rate, _ = custom_infer.custom_infer_process(
        None,
        "ref",
        message,
        SimpleNamespace(sample=sample),
        SimpleNamespace(decode=lambda mel: mel[:, 0, :]),
        prepared_reference=reference,
        progress=None,
        cross_fade_duration=0,
        use_ipa=use_ipa,
        device="cpu",
    )
    assert len(captured) > 1
    assert " ".join(captured).split() == message.split()
    assert len(audio) == sum(generated_sizes)
    assert rate == 24000


@pytest.mark.parametrize("tokens_per_char", [2, 4])
def test_vits_limits_attention_after_expansion_and_retains_tail(tokens_per_char):
    from thtts.backends.vits import VitsBackend

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def get_vocab(self):
            return {"ก": 1, "เ": 2, "ำ": 3}

        def __call__(self, *, text, return_tensors):
            return Inputs(input_ids=torch.zeros((1, tokens_per_char * len(text) + 1)), text=text)

    heard = []

    def infer(*, input_ids, text):
        assert input_ids.shape[1] <= 512
        heard.append(text)
        return SimpleNamespace(waveform=torch.tensor([[len(heard)]], dtype=torch.float32))

    backend = VitsBackend(Settings())
    backend._model = infer
    backend._tokenizer = Tokenizer()
    backend._torch = torch
    audio = backend._synthesize_sync("9" * 5000 + " จบแล้ว")
    assert len(heard) > 100
    assert "".join(heard).replace(" ", "") == "เก้า" * 5000 + "จบแล้ว"
    np.testing.assert_array_equal(audio, np.arange(1, len(heard) + 1))
