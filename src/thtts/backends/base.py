"""Stable backend contract shared by every THTTS inference method."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

_T = TypeVar("_T")


class BackendError(RuntimeError):
    """Base error returned by an inference backend."""


class BackendBusyError(BackendError):
    """Raised when bounded synthesis admission rejects a request."""


class BackendQueueTimeoutError(BackendError):
    """Raised when an admitted request waits too long for inference."""


class UnknownVoiceError(BackendError):
    """Raised when a request selects a voice unavailable from this backend."""


@dataclass(frozen=True)
class VoiceMetadata:
    name: str
    description: str | None
    attribution_name: str
    attribution_url: str
    languages: tuple[str, ...] = ("th", "th-TH")
    version: str = "1.0"


@dataclass(frozen=True)
class BackendMetadata:
    backend_id: str
    program_name: str
    program_description: str
    attribution_name: str
    attribution_url: str
    version: str = "1.0"
    supports_synthesize_streaming: bool = True


@dataclass(frozen=True)
class SynthesisResult:
    waveform: np.ndarray
    sample_rate: int
    queue_seconds: float
    inference_seconds: float


class TtsBackend(Protocol):
    """Interface consumed by Wyoming metadata and the event handler."""

    @property
    def metadata(self) -> BackendMetadata: ...

    @property
    def voices(self) -> tuple[VoiceMetadata, ...]: ...

    @property
    def resolved_device(self) -> str | None: ...

    async def load(self) -> None: ...

    def reserve_stream(self) -> contextlib.AbstractAsyncContextManager[None]: ...

    async def synthesize(self, text: str, *, voice_name: str | None) -> SynthesisResult: ...


class AdmissionController:
    """Bound model execution without allowing an unbounded waiting queue."""

    def __init__(
        self, *, maximum_active: int, maximum_queued: int, maximum_wait_seconds: float
    ) -> None:
        if maximum_active < 1:
            raise ValueError("maximum_active must be at least one")
        if maximum_queued < 0:
            raise ValueError("maximum_queued cannot be negative")
        if maximum_wait_seconds <= 0:
            raise ValueError("maximum_wait_seconds must be positive")
        self._maximum_pending = maximum_active + maximum_queued
        self._maximum_wait_seconds = maximum_wait_seconds
        self._semaphore = asyncio.Semaphore(maximum_active)
        self._pending = 0
        # False until the first successful segment. Only the initial wait
        # for the model is subject to the admission deadline.
        self._streams: dict[asyncio.Task, bool] = {}

    @contextlib.asynccontextmanager
    async def reserve_stream(self) -> AsyncIterator[None]:
        """Reserve one admission across segments, releasing the GPU between them."""

        owner = asyncio.current_task()
        assert owner is not None
        self._admit()
        self._streams[owner] = False
        try:
            yield
        finally:
            if owner in self._streams:
                del self._streams[owner]
                self._pending -= 1

    async def run(self, operation: Callable[[], _T]) -> tuple[_T, float, float]:
        owner = asyncio.current_task()
        assert owner is not None
        release_pending = owner not in self._streams
        if release_pending:
            self._admit()
        acquired = False
        queued_at = time.monotonic()
        try:
            if self._streams.get(owner):
                # Share the model fairly without truncating an accepted stream.
                await self._semaphore.acquire()
            else:
                try:
                    await asyncio.wait_for(
                        self._semaphore.acquire(), timeout=self._maximum_wait_seconds
                    )
                except asyncio.TimeoutError as err:
                    raise BackendQueueTimeoutError("Timed out waiting for TTS capacity") from err
            acquired = True

            inference_started = time.monotonic()
            operation_task = asyncio.create_task(asyncio.to_thread(operation))
            try:
                # A cancelled client must not release model capacity while its
                # synchronous vendor call is still running in a worker thread.
                result = await asyncio.shield(operation_task)
            except asyncio.CancelledError:
                acquired = False
                release_pending = False
                # Transfer the admission to the operation, even for a stream.
                self._streams.pop(owner, None)
                operation_task.add_done_callback(self._release_cancelled_operation)
                raise
            if not release_pending:
                self._streams[owner] = True
            return result, inference_started - queued_at, time.monotonic() - inference_started
        finally:
            if acquired:
                self._semaphore.release()
            if release_pending:
                self._pending -= 1

    def _release_cancelled_operation(self, operation_task: asyncio.Task[object]) -> None:
        """Release admission only after an abandoned worker-thread call ends."""

        with contextlib.suppress(asyncio.CancelledError, Exception):
            operation_task.result()
        self._semaphore.release()
        self._pending -= 1

    def _admit(self) -> None:
        # The counter and task mapping only change on the event loop, without awaits.
        if self._pending >= self._maximum_pending:
            raise BackendBusyError("TTS inference queue is full")
        self._pending += 1
