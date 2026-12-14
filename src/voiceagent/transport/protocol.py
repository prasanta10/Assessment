"""Wire protocol shared by the browser client, the server and the benchmark client.

Binary WebSocket messages carry media and start with a fixed 20-byte header::

    offset 0  u8   kind
    offset 1  3x   padding (keeps the PCM payload 2-byte aligned)
    offset 4  u32  seq        (per-kind sequence number)
    offset 8  u32  stream_id  (turn id for agent audio, 0 otherwise)
    offset 12 f64  ts_ms      (sender clock, milliseconds)
    offset 20 ...  payload

Text messages are JSON control/events: ``{"type": ..., ...}``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

HEADER = struct.Struct("<B3xIId")
HEADER_SIZE = HEADER.size  # 20

AUDIO_IN = 0x01  # PCM16LE mono 16 kHz from the microphone
VIDEO_IN = 0x02  # JPEG frame from the camera
AUDIO_OUT = 0x11  # PCM16LE mono agent speech (sample rate announced in "hello")


@dataclass(slots=True)
class Packet:
    kind: int
    seq: int
    stream_id: int
    ts_ms: float
    payload: bytes | memoryview


def pack(kind: int, seq: int, payload: bytes, stream_id: int = 0, ts_ms: float = 0.0) -> bytes:
    return HEADER.pack(kind, seq & 0xFFFFFFFF, stream_id & 0xFFFFFFFF, ts_ms) + payload


def unpack(buf: bytes) -> Packet:
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"packet too short: {len(buf)} bytes")
    kind, seq, stream_id, ts_ms = HEADER.unpack_from(buf, 0)
    return Packet(kind, seq, stream_id, ts_ms, memoryview(buf)[HEADER_SIZE:])
