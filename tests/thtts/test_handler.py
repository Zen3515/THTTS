"""Protocol state-machine tests with a fake backend, no model required."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.event import Event
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeVoice,
)

from thtts.backends.base import (
    BackendBusyError,
    BackendMetadata,
    SynthesisResult,
    UnknownVoiceError,
    VoiceMetadata,
)
from thtts.config import StreamSettings
from thtts.handler import TtsEventHandler
from thtts.info import make_info


class _FakeBackend:
    metadata = BackendMetadata(
        backend_id="fake",
        program_name="fake",
        program_description="fake backend",
        attribution_name="test",
        attribution_url="https://example.test",
    )
    voices = (
        VoiceMetadata(
            name="default",
            description="default test voice",
            attribution_name="test",
            attribution_url="https://example.test",
        ),
    )
    resolved_device = "cpu"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def reserve_stream(self) -> contextlib.nullcontext:
        return contextlib.nullcontext()

    async def load(self) -> None:
        return None

    async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
        self.calls.append((text, voice_name))
        if voice_name not in {None, "default"}:
            raise UnknownVoiceError(voice_name)
        return SynthesisResult(
            waveform=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
            sample_rate=24_000,
            queue_seconds=0.0,
            inference_seconds=0.0,
        )


class _NonFiniteBackend(_FakeBackend):
    async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
        return SynthesisResult(
            waveform=np.array([float("nan")], dtype=np.float32),
            sample_rate=24_000,
            queue_seconds=0.0,
            inference_seconds=0.0,
        )


class _SlowBackend(_FakeBackend):
    async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
        await asyncio.sleep(0.05)
        return await super().synthesize(text, voice_name=voice_name)


class _Handler(TtsEventHandler):
    def __init__(self, backend: _FakeBackend) -> None:
        self.events: list[Event] = []
        super().__init__(
            make_info(backend),
            backend,
            None,
            None,
            stream_settings=StreamSettings(
                idle_flush_ms=1000,
                min_segment_chars=15,
                target_chars=48,
                max_segment_chars=180,
                output_chunk_milliseconds=200,
            ),
        )

    async def write_event(self, event: Event) -> None:
        self.events.append(event)


@pytest.mark.asyncio
async def test_describe_uses_backend_metadata() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    assert await handler.handle_event(Event(type="describe"))
    assert handler.events[0].type == "info"


@pytest.mark.asyncio
async def test_oneshot_writes_one_complete_audio_stream() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    event = Synthesize(text="hello", voice=SynthesizeVoice(name="default")).event()
    await handler.handle_event(event)
    assert backend.calls == [("hello", "default")]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]


@pytest.mark.asyncio
async def test_oneshot_sends_first_audio_before_synthesizing_the_next_sentence() -> None:
    class CheckOrderBackend(_FakeBackend):
        async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
            if self.calls:
                assert [event.type for event in handler.events] == ["audio-start", "audio-chunk"]
            return await super().synthesize(text, voice_name=voice_name)

    backend = CheckOrderBackend()
    handler = _Handler(backend)
    await handler.handle_event(
        Synthesize(
            text="First sentence! Another sentence.", voice=SynthesizeVoice(name="default")
        ).event()
    )
    assert backend.calls == [("First sentence!", "default"), ("Another sentence.", "default")]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "audio-chunk",
        "audio-stop",
    ]


@pytest.mark.asyncio
async def test_first_audio_timing_is_per_request_and_omits_the_transcript(caplog) -> None:
    caplog.set_level("DEBUG", logger="thtts.handler")
    handler = _Handler(_FakeBackend())
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="private! second!").event())
    await asyncio.wait_for(handler._stream_queue.join(), 1)
    await handler.handle_event(SynthesizeStop().event())
    await handler.handle_event(Synthesize(text="private!").event())
    timings = [msg for msg in caplog.messages if msg.startswith("First audio")]
    assert len(timings) == 2
    assert "mode=stream input_done=False" in timings[0]
    assert "mode=oneshot input_done=True" in timings[1]
    assert all("text_to_audio_ms=" in msg and "private" not in msg for msg in timings)


@pytest.mark.asyncio
async def test_streaming_short_terminated_text_uses_one_audio_stream() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart(voice=SynthesizeVoice(name="default")).event())
    await handler.handle_event(SynthesizeChunk(text="สวัสดี!").event())
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == [("สวัสดี!", "default")]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]


@pytest.mark.asyncio
async def test_streaming_ignores_home_assistant_legacy_synthesize_mirror() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart(voice=SynthesizeVoice(name="default")).event())
    await handler.handle_event(SynthesizeChunk(text="สวัสดี!").event())
    # Home Assistant sends the full one-shot request after chunks for legacy
    # Wyoming servers. The modern stream must not synthesize it twice.
    await handler.handle_event(
        Synthesize(text="สวัสดี!", voice=SynthesizeVoice(name="default")).event()
    )
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == [("สวัสดี!", "default")]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]


@pytest.mark.asyncio
async def test_streaming_accepts_following_text_while_prior_segment_synthesizes() -> None:
    backend = _SlowBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart().event())

    await handler.handle_event(SynthesizeChunk(text="first.").event())
    started = asyncio.get_running_loop().time()
    await handler.handle_event(SynthesizeChunk(text="second.").event())
    accepted_in = asyncio.get_running_loop().time() - started
    await handler.handle_event(SynthesizeStop().event())

    assert accepted_in < 0.025
    assert backend.calls == [("first.", None), ("second.", None)]


@pytest.mark.asyncio
async def test_stream_burst_waits_for_capacity_and_keeps_the_final_tail() -> None:
    backend = _SlowBackend()
    handler = _Handler(backend)
    sentences = ["เริ่มต้น.", "หนึ่ง.", "สอง.", "สาม.", "สี่.", "ห้า.", "หก.", "จบ"]
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text=sentences[0] + " ").event())
    await asyncio.wait_for(handler._stream_queue.join(), timeout=1)
    assert handler.events[-1].type == "audio-chunk"

    await asyncio.wait_for(
        handler.handle_event(SynthesizeChunk(text=" ".join(sentences[1:])).event()), timeout=2
    )
    await handler.handle_event(Synthesize(text=" ".join(sentences)).event())
    await asyncio.wait_for(handler.handle_event(SynthesizeStop().event()), timeout=2)

    assert backend.calls == [(sentence, None) for sentence in sentences]
    assert [event.type for event in handler.events] == [
        "audio-start",
        *(["audio-chunk"] * len(sentences)),
        "audio-stop",
        "synthesize-stopped",
    ]


@pytest.mark.asyncio
async def test_failed_worker_releases_blocked_input_and_ignores_mirror() -> None:
    class BusyBackend(_FakeBackend):
        async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
            if text == "busy.":
                raise BackendBusyError()
            return await super().synthesize(text, voice_name=voice_name)

    backend = BusyBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart().event())
    burst = "first. busy. third. fourth. fifth. sixth. seventh."
    await asyncio.wait_for(handler.handle_event(SynthesizeChunk(text=burst).event()), timeout=1)
    await handler.handle_event(SynthesizeChunk(text="last.").event())
    await handler.handle_event(Synthesize(text=burst + "last.").event())
    await asyncio.wait_for(handler.handle_event(SynthesizeStop().event()), timeout=1)
    assert backend.calls == [("first.", None)]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]
    assert handler.events[2].data["code"] == "tts-busy"
    await handler.handle_event(Synthesize(text="next").event())
    assert backend.calls[-1] == ("next", None)


@pytest.mark.asyncio
async def test_streaming_empty_input_has_no_placeholder_audio() -> None:
    handler = _Handler(_FakeBackend())
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeStop().event())
    assert [event.type for event in handler.events] == ["synthesize-stopped"]


@pytest.mark.asyncio
async def test_unknown_voice_becomes_stable_error() -> None:
    handler = _Handler(_FakeBackend())
    await handler.handle_event(Synthesize(text="hello", voice=SynthesizeVoice(name="nope")).event())
    assert [event.type for event in handler.events] == ["error", "audio-stop"]
    assert handler.events[0].data["code"] == "tts-voice-not-found"


@pytest.mark.asyncio
async def test_nonfinite_backend_audio_becomes_a_safe_stream_error() -> None:
    handler = _Handler(_NonFiniteBackend())
    await handler.handle_event(Synthesize(text="hello").event())
    assert [event.type for event in handler.events] == ["error", "audio-stop"]
    assert handler.events[0].data["code"] == "tts-stream-failed"


@pytest.mark.asyncio
async def test_stream_chunk_without_start_is_protocol_error() -> None:
    handler = _Handler(_FakeBackend())
    await handler.handle_event(SynthesizeChunk(text="hello").event())
    assert handler.events[-1].data["code"] == "tts-invalid-event-order"


@pytest.mark.asyncio
async def test_disconnect_cancels_idle_flush_task() -> None:
    handler = _Handler(_FakeBackend())
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="short").event())
    await handler.disconnect()
    await asyncio.sleep(0)
    assert handler.events == []


@pytest.mark.asyncio
async def test_formatting_chunks_do_not_restart_a_pending_speech_timer() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="อุณหภูมิ").event())
    timer = handler._idle_task
    assert timer is not None
    for decoration in ("", " ", "😊", "\u200b", " "):
        await handler.handle_event(SynthesizeChunk(text=decoration).event())
        assert handler._idle_task is timer
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == [("อุณหภูมิ", None)]


@pytest.mark.asyncio
async def test_space_after_thai_ending_starts_synthesis_and_cancels_idle_timer() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="เรียบร้อยครับ").event())
    timer = handler._idle_task
    assert timer is not None
    await handler.handle_event(SynthesizeChunk(text=" ").event())
    assert timer.cancelled()
    assert handler._idle_task is None
    await asyncio.sleep(0)
    assert backend.calls == [("เรียบร้อยครับ", None)]
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == [("เรียบร้อยครับ", None)]


@pytest.mark.asyncio
async def test_idle_flush_processes_a_complete_unterminated_segment_once() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    handler._stream_settings = StreamSettings(  # type: ignore[attr-defined]
        idle_flush_ms=1,
        min_segment_chars=15,
        target_chars=48,
        max_segment_chars=180,
    )
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="The kitchen light ").event())
    await asyncio.sleep(0.02)
    assert backend.calls == [("The kitchen light", None)]
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == [("The kitchen light", None)]
    assert [event.type for event in handler.events] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]


@pytest.mark.asyncio
async def test_oneshot_empty_result_ends_and_connection_remains_usable() -> None:
    class EmptyBackend(_FakeBackend):
        async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
            if not text.strip():
                return SynthesisResult(np.zeros(0, dtype=np.float32), 24000, 0.0, 0.0)
            return await super().synthesize(text, voice_name=voice_name)

    handler = _Handler(EmptyBackend())
    await handler.handle_event(Synthesize(text=" ").event())
    await handler.handle_event(Synthesize(text="hello").event())
    assert [event.type for event in handler.events] == [
        "audio-stop",
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]


@pytest.mark.asyncio
async def test_unexpected_segment_failure_ends_without_replaying_or_leaking_text() -> None:
    class BrokenBackend(_FakeBackend):
        async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
            if text == "bad.":
                raise ValueError("private message")
            return await super().synthesize(text, voice_name=voice_name)

    handler = _Handler(BrokenBackend())
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="ok. bad. more.").event())
    await handler.handle_event(Synthesize(text="ok. bad. more.").event())
    await handler.handle_event(SynthesizeStop().event())
    assert [e.type for e in handler.events] == [
        "audio-start",
        "audio-chunk",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]
    assert handler.events[2].data["code"] == "tts-stream-failed"
    assert "private" not in str(handler.events[2].data)
    await handler.handle_event(Synthesize(text="bad.").event())
    assert [event.type for event in handler.events[-2:]] == ["error", "audio-stop"]
    assert handler.events[-2].data["code"] == "tts-stream-failed"


@pytest.mark.asyncio
async def test_ongoing_stream_keeps_its_place_when_competing_requests_arrive() -> None:
    from thtts.backends.base import AdmissionController

    class SharedBackend(_FakeBackend):
        def __init__(self):
            super().__init__()
            self.controller = AdmissionController(
                maximum_active=1, maximum_queued=0, maximum_wait_seconds=1
            )

        def reserve_stream(self):
            return self.controller.reserve_stream()

        async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult:
            await self.controller.run(lambda: None)
            return await super().synthesize(text, voice_name=voice_name)

    backend = SharedBackend()
    stream, other = _Handler(backend), _Handler(backend)
    await stream.handle_event(SynthesizeStart().event())
    assert backend.controller._pending == 0
    await stream.handle_event(SynthesizeChunk(text="first.").event())
    await asyncio.wait_for(stream._stream_queue.join(), timeout=1)
    await other.handle_event(Synthesize(text="second client").event())
    assert other.events[0].data["code"] == "tts-busy"
    assert other.events[-1].type == "audio-stop"
    await stream.handle_event(SynthesizeChunk(text="last.").event())
    await stream.handle_event(SynthesizeStop().event())
    await other.handle_event(Synthesize(text="retry").event())
    assert backend.calls == [("first.", None), ("last.", None), ("retry", None)]
    assert backend.controller._pending == 0


@pytest.mark.asyncio
async def test_stalled_writer_disconnects_and_cleans_up_stream(monkeypatch) -> None:
    handler = _Handler(_FakeBackend())
    handler._stream_settings = StreamSettings(idle_timeout_seconds=0.02)
    aborted = asyncio.Event()
    handler.writer = SimpleNamespace(transport=SimpleNamespace(abort=aborted.set))

    async def stall(event: Event) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(handler, "write_event", stall)
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="first.").event())
    assert not await asyncio.wait_for(handler.handle_event(SynthesizeStop().event()), 1)
    assert aborted.is_set()
    assert handler._stream_worker is None


@pytest.mark.asyncio
async def test_idle_clients_release_capacity_then_resume_without_replay() -> None:
    from thtts.backends.base import AdmissionController

    class Shared(_FakeBackend):
        controller = AdmissionController(maximum_active=1, maximum_queued=2, maximum_wait_seconds=1)

        def reserve_stream(self):
            return self.controller.reserve_stream()

        async def synthesize(self, text, *, voice_name):
            await self.controller.run(lambda: None)
            return await super().synthesize(text, voice_name=voice_name)

    backend = Shared()
    clients = [_Handler(backend) for _ in range(3)]
    for client in clients:
        client._stream_settings = StreamSettings(idle_timeout_seconds=0.04)
        await client.handle_event(SynthesizeStart().event())
        await client.handle_event(SynthesizeChunk(text="first.").event())
        await asyncio.wait_for(client._stream_queue.join(), 1)
    for _ in range(100):
        if backend.controller._pending == 0:
            break
        await asyncio.sleep(0.005)
    assert backend.controller._pending == 0
    other = _Handler(backend)
    await other.handle_event(Synthesize(text="other").event())
    assert other.events[0].type == "audio-start"
    for client in clients:
        await client.handle_event(SynthesizeChunk(text="last.").event())
        await client.handle_event(Synthesize(text="first. last.").event())
        await client.handle_event(SynthesizeStop().event())
        assert [e.type for e in client.events] == [
            "audio-start",
            "audio-chunk",
            "audio-chunk",
            "audio-stop",
            "synthesize-stopped",
        ]
    assert backend.controller._pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [{}, {"text": 23}, {"text": None}, {"text": [123]}])
async def test_malformed_chunk_keeps_mirror_suppressed_until_stop(data) -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="first.").event())
    await asyncio.wait_for(handler._stream_queue.join(), 1)
    await handler.handle_event(Event(type="synthesize-chunk", data=data))
    await handler.handle_event(SynthesizeChunk(text="ignored.").event())
    await handler.handle_event(Synthesize(text="first. ignored.").event())
    await handler.handle_event(SynthesizeStop().event())
    assert [e.type for e in handler.events] == [
        "audio-start",
        "audio-chunk",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]
    await handler.handle_event(Synthesize(text="next").event())
    assert backend.calls == [("first.", None), ("next", None)]


@pytest.mark.asyncio
async def test_bad_start_never_plays_mirror_in_default_voice() -> None:
    backend = _FakeBackend()
    handler = _Handler(backend)
    await handler.handle_event(Event(type="synthesize-start", data={"voice": "invalid"}))
    await handler.handle_event(SynthesizeChunk(text="ignored.").event())
    await handler.handle_event(Synthesize(text="ignored.").event())
    await handler.handle_event(SynthesizeStop().event())
    assert backend.calls == []
    assert [e.type for e in handler.events] == ["error", "synthesize-stopped"]
