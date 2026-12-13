"""LXS stream container (Python side). Gear Comp's `workflow/stream.rs` writes and reads the same bytes.

Record: magic b"LXS1" | kind u8 | flags u8 | rsvd u16 | len u32 | payload
Frame payload: frame_idx u32 | frame_count u16 | tier u8 | codec u8 | layer u8 | rsvd[7] | codestream
"""
from __future__ import annotations

import json
import struct
import threading
from typing import BinaryIO, Iterator

MAGIC = b"LXS1"
KIND_MANIFEST, KIND_FRAME, KIND_INDEX, KIND_END = 1, 2, 3, 4
CODEC_IDS = {"raw": 0, "zstd": 1, "htj2k": 2, "hevc": 3, "av1": 4}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}
_REC_HDR = struct.Struct("<4sBBHI")
_FRAME_HDR = struct.Struct("<IHBBB7x")
FRAME_HEADER_LEN = _FRAME_HDR.size  # 16


def record(kind: int, payload: bytes) -> bytes:
    return _REC_HDR.pack(MAGIC, kind, 0, 0, len(payload)) + payload


def manifest_record(manifest: dict) -> bytes:
    return record(KIND_MANIFEST, json.dumps(manifest).encode("utf-8"))


def frame_record(frame_idx: int, tier: int, codec: str, data: bytes, layer: int = 0, frame_count: int = 1) -> bytes:
    hdr = _FRAME_HDR.pack(frame_idx, frame_count, tier, CODEC_IDS[codec], layer)
    return record(KIND_FRAME, hdr + data)


def index_record(index: dict) -> bytes:
    return record(KIND_INDEX, json.dumps(index).encode("utf-8"))


def end_record() -> bytes:
    return record(KIND_END, b"")


def acescct_color_spec(bits: int) -> dict:
    return {
        "encoding": "acescct",
        "primaries": "ap1",
        "range": [0.0, 1.0],
        "chromaticities": [0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767],
    }


def color_spec(encoding: str, bits: int) -> dict:
    """What the codes hold: "acescct" (log, AP1), or "srgb" display values 0..1 (Rec.709 primaries),
    kept as they are so an SDR graph's frames lose nothing on the wire."""
    if encoding == "srgb":
        return {"encoding": "srgb", "primaries": "rec709", "range": [0.0, 1.0],
                "chromaticities": [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290]}
    return acescct_color_spec(bits)


def iter_records(f: BinaryIO) -> Iterator[tuple[int, bytes]]:
    """Yield (kind, payload) from a complete stream."""
    while True:
        hdr = f.read(_REC_HDR.size)
        if len(hdr) < _REC_HDR.size:
            return
        magic, kind, _flags, _rsvd, length = _REC_HDR.unpack(hdr)
        if magic != MAGIC:
            raise ValueError("bad LXS magic")
        payload = f.read(length)
        if len(payload) != length:
            raise EOFError("truncated record")
        yield kind, payload


def parse_frame_header(payload: bytes) -> dict:
    frame_idx, frame_count, tier, codec, layer = _FRAME_HDR.unpack_from(payload, 0)
    return {"frame_idx": frame_idx, "frame_count": frame_count, "tier": tier, "codec": CODEC_NAMES.get(codec, codec), "layer": layer}


class StreamWriter:
    """Append-only writer; every record is flushed so an HTTP tailer sees it immediately."""

    def __init__(self, path: str, manifest: dict):
        self.path = path
        self._f = open(path, "wb")
        self._lock = threading.Lock()
        self.bytes_written = 0
        self.frames_written = 0
        self.manifest = manifest
        self._write(manifest_record(manifest))

    def _write(self, b: bytes) -> None:
        with self._lock:
            self._f.write(b)
            self._f.flush()
            self.bytes_written += len(b)

    def add_frame(self, frame_idx: int, tier: int, codec: str, data: bytes, layer: int = 0) -> None:
        self._write(frame_record(frame_idx, tier, codec, data, layer))
        self.frames_written += 1

    def finish(self, index: dict | None = None) -> None:
        if index is not None:
            self._write(index_record(index))
        self._write(end_record())
        with self._lock:
            self._f.close()
