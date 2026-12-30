"""Small Wyoming-aware readiness probe for the selected THTTS listener."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence

from wyoming.event import async_write_event
from wyoming.info import Describe, Info

from .config import DEFAULT_HOST, DEFAULT_PORT
from .protocol import read_frame


async def check(host: str, port: int, timeout: float) -> bool:
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        try:
            await asyncio.wait_for(async_write_event(Describe().event(), writer), timeout)
            first = await asyncio.wait_for(reader.readexactly(1), timeout)
            event = await asyncio.wait_for(read_frame(reader, first), timeout)
            if not Info.is_type(event.type):
                return False
            return any(
                program.installed and any(voice.installed for voice in program.voices)
                for program in Info.from_event(event).tts
            )
        finally:
            writer.close()
            await writer.wait_closed()
    except (
        OSError,
        asyncio.TimeoutError,
        asyncio.IncompleteReadError,
        AttributeError,
        KeyError,
        RecursionError,
        TypeError,
        ValueError,
    ):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check a local THTTS Wyoming listener")
    host = os.environ.get("THTTS_HOST", DEFAULT_HOST).strip("[]")
    parser.add_argument("--host", default={"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host))
    parser.add_argument("--port", default=os.environ.get("THTTS_PORT", DEFAULT_PORT), type=int)
    parser.add_argument("--timeout", default=5.0, type=float)
    return parser


def run(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not asyncio.run(check(args.host, args.port, args.timeout)):
        raise SystemExit(1)


if __name__ == "__main__":
    run()
