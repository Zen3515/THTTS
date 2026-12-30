"""Common Wyoming TTS event handler for every selected backend."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Iterable
from typing import Any

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .audio import iter_pcm_chunks
from .backends.base import (
    BackendBusyError,
    BackendError,
    BackendQueueTimeoutError,
    SynthesisResult,
    TtsBackend,
    UnknownVoiceError,
)
from .config import StreamSettings
from .protocol import read_frame
from .text import TextSegmenter

_LOGGER = logging.getLogger(__name__)
_MAX_PENDING_STREAM_SEGMENTS = 4


class TtsEventHandler(AsyncEventHandler):
    """Owns one client connection and all request-local streaming state."""

    def __init__(
        self,
        wyoming_info: Info,
        backend: TtsBackend,
        *args: Any,
        stream_settings: StreamSettings,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._info_event = wyoming_info.event()
        self._backend = backend
        self._stream_settings = stream_settings
        self._draining = False
        self._in_frame = False
        self._streaming = False
        self._voice_name: str | None = None
        self._segmenter: TextSegmenter | None = None
        self._audio_started = False
        self._audio_sample_rate: int | None = None
        self._first_text_at: float | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._stream_queue: asyncio.Queue[str | None] | None = None
        self._stream_worker: asyncio.Task[None] | None = None
        self._stream_failure: BackendError | None = None
        self._stream_closing = False
        self._state_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    def begin_shutdown(self) -> None:
        """Let one in-flight reply finish without accepting another."""
        self._draining = True
        if not self._in_frame and not self._streaming:
            self.writer.close()

    async def run(self) -> None:
        """Allow idle connections but bound the time to finish a started frame."""
        self._is_running = True
        try:
            while self._is_running and (self._streaming or not self._draining):
                first = await self.reader.read(1)
                if not first or self.writer.is_closing():
                    break
                self._in_frame = True
                try:
                    event = await asyncio.wait_for(
                        read_frame(self.reader, first), self._stream_settings.idle_timeout_seconds
                    )
                except asyncio.TimeoutError:
                    await self._reset()
                    await self._write_error("Incomplete Wyoming event", "tts-timeout")
                    break
                except (ValueError, RecursionError):
                    await self._reset()
                    await self._write_error("Invalid Wyoming frame", "tts-invalid-event")
                    break
                if not await self.handle_event(event):
                    break
                self._in_frame = False
        except (asyncio.IncompleteReadError, ConnectionError):
            _LOGGER.debug("Wyoming client disconnected")
        finally:
            await self.disconnect()
            self.writer.close()

    async def handle_event(self, event: Event) -> bool:
        try:
            return await self._dispatch_event(event)
        except ConnectionError:
            await self._reset()
            return False

    async def _dispatch_event(self, event: Event) -> bool:
        try:
            if Describe.is_type(event.type):
                await self._send_event(self._info_event)
                return True
            if self._streaming and Synthesize.is_type(event.type):
                # Home Assistant mirrors the entire message before stop for
                # older servers. Never replay it, even after a stream failure.
                return True
            if SynthesizeStop.is_type(event.type):
                return await self._handle_stop()
            if self._stream_failure is not None:
                return True
            if not isinstance(event.data, dict):
                raise ValueError("Invalid event data")
            if Synthesize.is_type(event.type) or SynthesizeChunk.is_type(event.type):
                if not isinstance(event.data.get("text"), str):
                    raise ValueError("Expected text")
            if Synthesize.is_type(event.type) or SynthesizeStart.is_type(event.type):
                voice = event.data.get("voice", {})
                if not isinstance(voice, dict) or not isinstance(voice.get("name", ""), str):
                    raise ValueError("Invalid voice")
            if Synthesize.is_type(event.type):
                return await self._handle_oneshot(Synthesize.from_event(event))
            if SynthesizeStart.is_type(event.type):
                return await self._handle_start(SynthesizeStart.from_event(event))
            if SynthesizeChunk.is_type(event.type):
                return await self._handle_chunk(SynthesizeChunk.from_event(event))
            await self._write_error("Unsupported Wyoming TTS event", "tts-invalid-event")
            return True
        except (KeyError, TypeError, ValueError):
            _LOGGER.warning("Malformed Wyoming TTS event")
            if self._streaming or SynthesizeStart.is_type(event.type):
                # Retain the protocol state and audio header until stop. This
                # also prevents a bad start from falling back to the wrong voice.
                await self._cancel_idle_task()
                await self._cancel_worker()
                self._streaming = True
                self._stream_failure = BackendError()
                await self._write_error("Malformed Wyoming TTS event", "tts-invalid-event")
                return True
            await self._write_error("Malformed Wyoming TTS event", "tts-invalid-event")
        except BackendError as err:
            await self._write_backend_error(err)

        if Synthesize.is_type(event.type) and not self._streaming:
            await self._send_event(AudioStop().event())
        await self._reset()
        return True

    async def disconnect(self) -> None:
        await self._reset()

    def _new_segmenter(self) -> TextSegmenter:
        return TextSegmenter(
            minimum_chars=self._stream_settings.min_segment_chars,
            target_chars=self._stream_settings.target_chars,
            maximum_chars=self._stream_settings.max_segment_chars,
        )

    async def _handle_oneshot(self, synthesize: Synthesize) -> bool:
        async with self._state_lock:
            if self._streaming:
                await self._write_error(
                    "Cannot use one-shot synthesis while a streamed request is active",
                    "tts-invalid-event-order",
                )
                return True
            voice_name = synthesize.voice.name if synthesize.voice else None
            self._first_text_at = time.monotonic()
            segments = self._new_segmenter().final_flush(synthesize.text)
            # Keep one admission for the entire reply, including later
            # sentences that haven't been synthesized when playback begins.
            reservation = (
                self._backend.reserve_stream() if len(segments) > 1 else contextlib.nullcontext()
            )
            async with reservation:
                for text in segments:
                    await self._synthesize_segment(text, voice_name)
            # HA's one-shot reader waits for audio-stop even for empty audio.
            await self._send_event(AudioStop().event())
            await self._reset_audio_state()
        return True

    async def _handle_start(self, start: SynthesizeStart) -> bool:
        async with self._state_lock:
            if self._streaming:
                await self._write_error(
                    "A streamed synthesis request is already active", "tts-invalid-event-order"
                )
                return True
            self._streaming = True
            self._stream_closing = False
            self._stream_failure = None
            self._voice_name = start.voice.name if start.voice else None
            self._segmenter = self._new_segmenter()
            await self._reset_audio_state()
            self._stream_queue = asyncio.Queue(maxsize=_MAX_PENDING_STREAM_SEGMENTS)
            self._stream_worker = asyncio.create_task(
                self._run_stream_worker(self._stream_queue, self._voice_name)
            )
        return True

    async def _handle_chunk(self, chunk: SynthesizeChunk) -> bool:
        async with self._state_lock:
            if not self._streaming or self._stream_closing or self._segmenter is None:
                await self._write_error(
                    "Received synthesize-chunk without synthesize-start",
                    "tts-invalid-event-order",
                )
                return True
            if self._stream_failure is not None:
                # Stay in stream mode until stop so the full-text mirror can't
                # replay an already partially spoken request.
                return True
            if not chunk.text:
                return True
            received_at = time.monotonic()
            previous = self._segmenter.pending_text
            segments = self._segmenter.add(chunk.text)
            pending = self._segmenter.pending_text
            if not segments and previous == pending:
                return True
            if (
                not segments
                and self._idle_task is not None
                and not self._idle_task.done()
                and previous.rstrip() == pending.rstrip()
            ):
                # Spaces can complete a word, but shouldn't restart an
                # already running timer for the same spoken text.
                return True
            if not self._audio_started and self._first_text_at is None:
                self._first_text_at = received_at
            await self._cancel_idle_task()
            await self._queue_stream_segments(segments)
            if self._stream_failure is None and pending:
                self._idle_task = asyncio.create_task(self._idle_flush())
        return True

    async def _handle_stop(self) -> bool:
        async with self._state_lock:
            if not self._streaming:
                await self._write_error(
                    "Received synthesize-stop without synthesize-start",
                    "tts-invalid-event-order",
                )
                return True
            self._stream_closing = True
            await self._cancel_idle_task()
            if self._stream_failure is None and self._segmenter is not None:
                await self._queue_stream_segments([*self._segmenter.final_flush(), None])
            worker = self._stream_worker

        if worker is not None:
            await worker

        # Home Assistant waits for synthesize-stopped even after an error.
        if self._audio_started:
            await self._send_event(AudioStop().event())
        await self._send_event(SynthesizeStopped().event())
        await self._reset()
        return True

    async def _idle_flush(self) -> None:
        await asyncio.sleep(self._stream_settings.idle_flush_ms / 1000.0)
        async with self._state_lock:
            if (
                not self._streaming
                or self._stream_closing
                or self._stream_failure is not None
                or self._segmenter is None
            ):
                return
            await self._queue_stream_segments(self._segmenter.idle_flush())

    async def _queue_stream_segments(self, texts: Iterable[str | None]) -> None:
        """Keep the queue bounded and pause the reader only when it fills."""

        queue = self._stream_queue
        worker = self._stream_worker
        if queue is None or worker is None:
            raise BackendError("TTS stream worker is unavailable")
        for text in texts:
            if worker.done() or self._stream_failure is not None:
                return
            if not queue.full():
                queue.put_nowait(text)
                continue

            # A failed worker won't drain the queue. Race it against put so
            # failure or disconnect also releases a blocked producer.
            put = asyncio.create_task(queue.put(text))
            try:
                await asyncio.wait((put, worker), return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not put.done():
                    put.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await put

    async def _run_stream_worker(
        self, queue: asyncio.Queue[str | None], voice_name: str | None
    ) -> None:
        """Serialize synthesis/output while the handler keeps accepting text chunks."""

        try:
            async with contextlib.AsyncExitStack() as request:
                admitted = False
                while True:
                    if admitted and queue.empty():
                        # A stalled client should not monopolize an admission
                        # slot. Preserve its text and audio state if it resumes.
                        try:
                            text = await asyncio.wait_for(
                                queue.get(), self._stream_settings.idle_timeout_seconds
                            )
                        except asyncio.TimeoutError:
                            await request.aclose()
                            admitted = False
                            continue
                    else:
                        text = await queue.get()
                    try:
                        if text is None:
                            return
                        if not admitted:
                            # A client waiting to send its first word uses no capacity.
                            await request.enter_async_context(self._backend.reserve_stream())
                            admitted = True
                        await self._synthesize_segment(text, voice_name)
                    finally:
                        queue.task_done()
        except ConnectionError:
            raise
        except Exception as err:
            # Producers may hold the state lock waiting for this worker. Record
            # failure before yielding, and never expose source text in errors.
            self._stream_failure = err if isinstance(err, BackendError) else BackendError()
            await self._write_backend_error(self._stream_failure)

    async def _synthesize_segment(self, text: str, voice_name: str | None) -> None:
        started = time.monotonic()
        try:
            result = await self._backend.synthesize(text, voice_name=voice_name)
        except BackendError:
            raise
        except Exception:
            raise BackendError("TTS synthesis failed") from None
        await self._write_result(result, started, len(text))

    async def _write_backend_error(self, error: BackendError) -> None:
        if isinstance(error, BackendBusyError):
            await self._write_error("TTS inference queue is full; retry later", "tts-busy")
        elif isinstance(error, BackendQueueTimeoutError):
            await self._write_error("Timed out waiting for TTS capacity", "tts-timeout")
        elif isinstance(error, UnknownVoiceError):
            await self._write_error("Unknown TTS voice", "tts-voice-not-found")
        else:
            _LOGGER.error("TTS backend failed")
            await self._write_error("TTS synthesis failed", "tts-stream-failed")

    async def _write_result(
        self, result: SynthesisResult, started: float, segment_chars: int
    ) -> None:
        waveform = np.asarray(result.waveform, dtype=np.float32)
        if waveform.ndim != 1:
            raise BackendError("TTS backend returned non-mono audio")
        if not np.isfinite(waveform).all():
            raise BackendError("TTS backend returned non-finite audio")
        if len(waveform) == 0:
            return
        if self._audio_sample_rate is None:
            self._audio_sample_rate = result.sample_rate
        elif self._audio_sample_rate != result.sample_rate:
            raise BackendError("Backend changed sample rate during one synthesis stream")

        if not self._audio_started:
            await self._send_event(AudioStart(rate=result.sample_rate, width=2, channels=1).event())
            self._audio_started = True
        for payload in iter_pcm_chunks(
            waveform,
            sample_rate=result.sample_rate,
            chunk_milliseconds=self._stream_settings.output_chunk_milliseconds,
        ):
            await self._send_event(
                AudioChunk(rate=result.sample_rate, width=2, channels=1, audio=payload).event()
            )
            if self._first_text_at is not None:
                _LOGGER.debug(
                    "First audio mode=%s input_done=%s chars=%d "
                    "text_to_synthesis_ms=%.0f text_to_audio_ms=%.0f",
                    "stream" if self._streaming else "oneshot",
                    self._stream_closing or not self._streaming,
                    segment_chars,
                    (started - self._first_text_at) * 1000,
                    (time.monotonic() - self._first_text_at) * 1000,
                )
                self._first_text_at = None

    async def _cancel_idle_task(self) -> None:
        task = self._idle_task
        self._idle_task = None
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _reset_audio_state(self) -> None:
        self._audio_started = False
        self._audio_sample_rate = None
        self._first_text_at = None

    async def _cancel_worker(self) -> None:
        worker = self._stream_worker
        self._stream_worker = None
        if worker is not None and worker is not asyncio.current_task():
            if not worker.done():
                worker.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await worker

    async def _reset(self) -> None:
        await self._cancel_idle_task()
        await self._cancel_worker()
        self._stream_queue = None
        self._streaming = False
        self._stream_closing = False
        self._stream_failure = None
        self._voice_name = None
        self._segmenter = None
        await self._reset_audio_state()

    async def _send_event(self, event: Event) -> None:
        async with self._write_lock:
            try:
                await asyncio.wait_for(
                    self.write_event(event), self._stream_settings.idle_timeout_seconds
                )
            except asyncio.TimeoutError as err:
                # A peer that stops reading must also relinquish model capacity.
                if self.writer is not None:
                    self.writer.transport.abort()
                raise ConnectionError("Wyoming write stalled") from err

    async def _write_error(self, text: str, code: str) -> None:
        await self._send_event(Event(type="error", data={"text": text, "code": code}))
