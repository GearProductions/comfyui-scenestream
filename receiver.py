"""Decode an uploaded LXS stream (possibly still arriving) into ACEScct or linear frames."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import encoder as enc
from . import lxs


@dataclass
class Received:
    images: np.ndarray        # [N,H,W,3] float32
    fps: float
    manifest: dict
    seconds: float


def _cct_to_lin(ct: np.ndarray) -> np.ndarray:
    return np.where(ct > enc.Y_BRK, np.exp2(ct * enc.LOG_M - enc.LOG_B), (ct - enc.B_LIN) / enc.A_LIN).astype(np.float32)


class _Tail:
    """File reader that waits for more bytes while the stream is still being written."""

    def __init__(self, path: str, is_done: Callable[[], bool], timeout: float):
        self.f = open(path, "rb")
        self.is_done, self.deadline = is_done, time.time() + timeout

    def read_exact(self, n: int) -> bytes | None:
        out = bytearray()
        while len(out) < n:
            chunk = self.f.read(n - len(out))
            if chunk:
                out += chunk
                continue
            if self.is_done():
                chunk = self.f.read(n - len(out))
                if chunk:
                    out += chunk
                    continue
                return None if not out else bytes(out)
            if time.time() > self.deadline:
                raise TimeoutError("upload stalled")
            time.sleep(0.01)
        return bytes(out)

    def close(self):
        self.f.close()


MAX_SIDE, MAX_FRAMES, MAX_MANIFEST = 16384, 100000, 16 << 20


def _checked(manifest) -> tuple[int, int, int, int, int, int]:
    """(frames, height, width, bits, tier index, layers) of a client's manifest, or what is wrong
    with it: a stream comes from the network, and its numbers size the tables and the batch."""
    try:
        frames, height, width = int(manifest["frames"]), int(manifest["height"]), int(manifest["width"])
        tiers = manifest["tiers"]
        tier_idx = next((i for i, t in enumerate(tiers) if t.get("lossless")), 0)
        tier = tiers[tier_idx]
        bits = int(tier["bits"])
        nlayers = len((tier.get("params") or {}).get("layers") or []) or 1
        lo, hi = (float(v) for v in manifest["color"]["range"])
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        raise ValueError(f"scenestream: the stream's manifest is not usable ({type(e).__name__}: {e})") from None
    if not (1 <= frames <= MAX_FRAMES and 1 <= height <= MAX_SIDE and 1 <= width <= MAX_SIDE):
        raise ValueError(f"scenestream: {frames} frames of {width} x {height} is outside what a stream may hold")
    if not 8 <= bits <= 16:
        raise ValueError(f"scenestream: {bits}-bit codes (8 to 16 are read)")
    if nlayers > 8 or not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("scenestream: the stream's manifest is not usable (layers or range)")
    return frames, height, width, bits, tier_idx, nlayers


def _post_transform(wire: str, output_space: str):
    """Per-frame conversion after the code table, from what the stream holds to what the graph wants;
    None when the table alone does it."""
    if wire == "srgb":
        if output_space == "srgb":
            return None
        to_lin = lambda f: enc.srgb_eotf_np(f) @ enc.REC709_TO_AP1.T
        if output_space == "linear_acescg":
            return to_lin
        return lambda f: np.clip(enc.lin_to_cct_np(np.maximum(to_lin(f), 0.0)), 0.0, 1.0)
    if output_space == "srgb":
        # linear AP1 (the table gives it) -> linear Rec.709 -> sRGB display values, clipped
        return lambda f: enc.srgb_oetf_np(f @ enc.AP1_TO_REC709.T)
    return None


def receive(sid: str, output_space: str = "acescct", lookup=None, done=None, timeout: float = 3600.0,
            workers: int = 16, progress: Callable[[int, int], None] | None = None) -> Received:
    """Decode stream `sid` (registered upload or file path) frame by frame as it arrives, into
    `output_space`: acescct, linear_acescg or srgb (display values 0..1)."""
    if output_space not in ("acescct", "linear_acescg", "srgb"):
        raise ValueError(f"scenestream: unknown output space {output_space}")
    e = lookup(sid) if lookup else None
    path = e["path"] if e else sid
    if not os.path.isfile(path):
        raise FileNotFoundError(f"scenestream: no stream {sid}")
    is_done = (lambda: done(sid)) if (done and e) else (lambda: True)
    t0 = time.perf_counter()
    tail = _Tail(path, is_done, timeout)
    manifest = None
    tier_idx = 0
    pending: dict[int, list] = {}
    futures: dict[int, object] = {}
    nlayers = 1
    out = None
    lut = None
    post = None

    def work(i: int, data: bytes):
        # decode + code->float through a LUT, straight into the output slot (runs in parallel, GIL released)
        codes = enc.decode_htj2k(data)
        np.take(lut, codes, out=out[i])
        if post is not None:
            out[i] = post(out[i])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        try:
            while True:
                hdr = tail.read_exact(12)
                if hdr is None or len(hdr) < 12:
                    break
                if hdr[:4] != lxs.MAGIC:
                    raise ValueError("bad LXS stream")
                kind = hdr[4]
                length = int.from_bytes(hdr[8:12], "little")
                # no record is larger than a manifest, or than a frame's codes as they are (twice, for a
                # codestream that compresses nothing)
                if length > (MAX_MANIFEST if out is None else max(MAX_MANIFEST, out[0].size * 4)):
                    raise ValueError(f"scenestream: a record of {length} bytes is larger than this stream's frames")
                payload = tail.read_exact(length) or b""
                if len(payload) < length:
                    break                      # the upload ended inside a record
                if kind == lxs.KIND_MANIFEST:
                    if manifest is not None:
                        raise ValueError("scenestream: a stream has one manifest")
                    import json
                    try:
                        manifest = json.loads(payload)
                    except (ValueError, RecursionError):
                        raise ValueError("scenestream: the stream's manifest is not JSON") from None
                    if not isinstance(manifest, dict):
                        raise ValueError("scenestream: the stream's manifest is not usable (not an object)")
                    frames, height, width, bits, tier_idx, nlayers = _checked(manifest)
                    lo, hi = (float(v) for v in manifest["color"]["range"])
                    ct = (np.arange(1 << bits, dtype=np.float64) * ((hi - lo) / ((1 << bits) - 1)) + lo).astype(np.float32)
                    wire = manifest["color"].get("encoding", "acescct")
                    # the table gives the wire's values (sRGB display, or ACEScct) or, from ACEScct, linear AP1
                    lut = ct if (wire == "srgb" or output_space == "acescct") else _cct_to_lin(ct)
                    post = _post_transform(wire, output_space)
                    out = np.empty((frames, height, width, 3), dtype=np.float32)
                elif kind == lxs.KIND_FRAME:
                    if len(payload) < lxs.FRAME_HEADER_LEN:
                        raise ValueError("scenestream: a frame record is shorter than its header")
                    h = lxs.parse_frame_header(payload)
                    if h["tier"] != tier_idx or out is None:
                        continue
                    if h["frame_idx"] >= out.shape[0] or h["layer"] >= nlayers or h["frame_idx"] in futures:
                        raise ValueError(f"scenestream: frame {h['frame_idx']} layer {h['layer']} is not one this stream announced")
                    parts = pending.setdefault(h["frame_idx"], [None] * nlayers)
                    parts[h["layer"]] = payload[lxs.FRAME_HEADER_LEN:]
                    if all(p is not None for p in parts):
                        i = h["frame_idx"]
                        futures[i] = ex.submit(work, i, b"".join(pending.pop(i)))
                        if progress:
                            progress(len(futures), manifest["frames"])
                elif kind == lxs.KIND_END:
                    break
        finally:
            tail.close()      # also when the stream is refused: an open file cannot be deleted
        if manifest is None:
            raise ValueError(f"scenestream: stream {sid} has no manifest")
        for fu in futures.values():
            fu.result()
    n = len(futures)
    if n == 0:
        raise ValueError(f"scenestream: stream {sid} has no frames")
    if n != out.shape[0] or sorted(futures) != list(range(n)):
        out = out[sorted(futures)]
    return Received(images=out, fps=float(manifest.get("fps", 24.0)), manifest=manifest, seconds=time.perf_counter() - t0)
