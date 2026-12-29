"""Transformers VITS implementation of the THTTS backend contract."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import numpy as np

from ..config import Settings
from ..english import english_to_thai
from ..text import preprocess_thai_text, split_inference_text
from .base import (
    AdmissionController,
    BackendError,
    BackendMetadata,
    SynthesisResult,
    UnknownVoiceError,
    VoiceMetadata,
)

# Bound the quadratic attention matrix after number and English expansion.
_BATCH_CHARS = 200
_MAX_INPUT_TOKENS = 512


class VitsBackend:
    def __init__(self, settings: Settings) -> None:
        self.model_id = settings.vits_model
        self._requested_device = settings.device
        self._controller = AdmissionController(
            maximum_active=settings.max_concurrent_syntheses,
            maximum_queued=settings.max_queued_syntheses,
            maximum_wait_seconds=settings.max_queue_seconds,
        )
        self._load_lock = asyncio.Lock()
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._resolved_device: str | None = None
        self._sample_rate = 22_050
        label = "male" if "-MALE" in self.model_id.upper() else "female"
        attribution_url = f"https://huggingface.co/{self.model_id}"
        self._metadata = BackendMetadata(
            backend_id="vits",
            program_name="thai-vits",
            program_description=f"Thai VITS ({label}) via {self.model_id}",
            attribution_name="VIZINTZOR",
            attribution_url=attribution_url,
        )
        self._voices = (
            VoiceMetadata(
                name="default",
                languages=("th", "th-TH", "en", "en-US"),
                description=f"Thai VITS {label} ({self.model_id})",
                attribution_name="VIZINTZOR",
                attribution_url=attribution_url,
            ),
        )

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    @property
    def voices(self) -> tuple[VoiceMetadata, ...]:
        return self._voices

    @property
    def resolved_device(self) -> str | None:
        return self._resolved_device

    async def load(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is None:
                await asyncio.to_thread(self._load_sync)

    def reserve_stream(self) -> contextlib.AbstractAsyncContextManager[None]:
        return self._controller.reserve_stream()

    async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
        await self.load()
        if voice_name not in {None, "", "default"}:
            raise UnknownVoiceError(f"Unknown VITS voice: {voice_name}")
        if not text.strip():
            return SynthesisResult(
                waveform=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                queue_seconds=0.0,
                inference_seconds=0.0,
            )
        waveform, queue_seconds, inference_seconds = await self._controller.run(
            lambda: self._synthesize_sync(text)
        )
        return SynthesisResult(
            waveform=waveform,
            sample_rate=self._sample_rate,
            queue_seconds=queue_seconds,
            inference_seconds=inference_seconds,
        )

    def _load_sync(self) -> None:
        try:
            import torch
            from transformers import VitsModel, VitsTokenizer, set_seed
        except ImportError as err:  # pragma: no cover - dependency packaging guard
            raise BackendError("VITS dependencies are unavailable; run uv sync") from err

        if self._requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self._requested_device == "cuda" and not torch.cuda.is_available():
            raise BackendError("CUDA was requested but torch.cuda.is_available() is false")
        else:
            device = self._requested_device

        try:
            tokenizer = VitsTokenizer.from_pretrained(self.model_id)
            model = VitsModel.from_pretrained(self.model_id)
            model.eval()
            model.to(device)
            set_seed(456)
        except Exception:
            raise BackendError(
                "Unable to load the configured VITS model on the requested device"
            ) from None

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._resolved_device = device
        self._sample_rate = int(getattr(model.config, "sampling_rate", 22_050))

    def _synthesize_sync(self, text: str) -> np.ndarray:
        if self._model is None or self._tokenizer is None or self._torch is None:
            raise BackendError("VITS model was not loaded")
        try:
            vocab = self._tokenizer.get_vocab()
            if "ก" in vocab and "a" not in vocab:
                # Spaces between fractional digits can cause long pauses or
                # skipped digits in the Thai MMS voices.
                text = english_to_thai(preprocess_thai_text(text, compact_decimals=True))
                if "ำ" not in vocab:
                    text = text.replace("ำ", "ํา")
                if not any(c.isalpha() and c in vocab for c in text):
                    return np.zeros(0, dtype=np.float32)
            audio = []
            with self._torch.inference_mode():
                for batch in split_inference_text(text, _BATCH_CHARS):
                    self._append_audio(batch, audio)
            if not audio:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(audio) if len(audio) > 1 else audio[0]
        except Exception:
            raise BackendError("VITS synthesis failed") from None

    def _append_audio(self, text: str, audio: list[np.ndarray]) -> None:
        """Enforce a token budget even with a custom tokenizer or phonemizer."""
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(text=text, return_tensors="pt")
        tokens = inputs["input_ids"].shape[-1]
        if tokens > _MAX_INPUT_TOKENS:
            parts = split_inference_text(text, max(1, len(text) // 2))
            if len(parts) < 2:
                raise BackendError("VITS token limit exceeded by a single cluster")
            for part in parts:
                self._append_audio(part, audio)
            return
        if tokens == 0 or not any(c.isalnum() for c in text):
            return
        output = self._model(**inputs.to(self._resolved_device))
        audio.append(output.waveform[0].detach().cpu().numpy().astype(np.float32))
