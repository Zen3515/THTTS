"""Bounded reads for Wyoming control messages."""

from __future__ import annotations

import asyncio
import json

from wyoming.event import Event

_MAX_SECTION_BYTES = 1024 * 1024


def _length(header: dict, name: str) -> int:
    value = header.get(name, 0)
    if type(value) is not int or not 0 <= value <= _MAX_SECTION_BYTES:
        raise ValueError("Invalid Wyoming section length")
    return value


async def read_frame(reader: asyncio.StreamReader, first: bytes) -> Event:
    """Finish a frame after its first byte, validating lengths before reading."""
    if first == b"\n":
        raise ValueError("Empty Wyoming header")
    line = await reader.readline()
    if not line.endswith(b"\n"):
        raise ValueError("Incomplete Wyoming header")
    header = json.loads(first + line)
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise ValueError("Missing Wyoming event type")

    data = header.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("Invalid Wyoming data")
    data_length = _length(header, "data_length")
    payload_length = _length(header, "payload_length")
    if data_length:
        extra = json.loads(await reader.readexactly(data_length))
        if not isinstance(extra, dict):
            raise ValueError("Invalid Wyoming data")
        data.update(extra)

    payload = await reader.readexactly(payload_length) if payload_length else None
    return Event(type=header["type"], data=data, payload=payload)
