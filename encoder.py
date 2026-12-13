"""ACEScct quantisation + HTJ2K (OpenJPH via imagecodecs) encoding of frame batches.

Tiers are encoded in order; each finished frame is appended to the LXS stream right away so a
client pulling the stream can start decoding while the server is still encoding. The master tier
can be split into byte layers along HTJ2K tile-part (resolution) boundaries: the first layer of
every frame decodes to a 1/4-size lossless image from ~8 % of the bytes, with zero overhead.
"""
from __future__ import annotations

import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np

try:
    import imagecodecs as ic
except ImportError as e:  # pragma: no cover
    raise ImportError("scenestream needs `imagecodecs` (pip install imagecodecs)") from e

from .lxs import StreamWriter, color_spec

# ACEScct, the constants of its specification (AMPAS S-2016-001)
A_LIN, B_LIN, X_BRK, Y_BRK, LOG_M, LOG_B = 10.5402377416545, 0.0729055341958355, 0.0078125, 0.155251141552511, 17.52, 9.72

# linear Rec.709 (D65) -> ACEScg (AP1, ACES white), Bradford CAT (colour-science)
REC709_TO_AP1 = np.array(
    [[0.6130974, 0.3395231, 0.0473795], [0.0701937, 0.9163539, 0.0134524], [0.0206156, 0.1095698, 0.8698146]],
    dtype=np.float32,
)
AP1_TO_REC709 = np.linalg.inv(REC709_TO_AP1.astype(np.float64)).astype(np.float32)


def srgb_eotf_np(v: np.ndarray) -> np.ndarray:
    """sRGB display values 0..1 -> linear Rec.709 (IEC 61966-2-1)."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb_oetf_np(v: np.ndarray) -> np.ndarray:
    """Linear Rec.709 -> sRGB display values, clipped to 0..1 (above display white is lost)."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055).astype(np.float32)


def srgb_to_linear_rec709_torch(x):
    import torch
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_cct_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    log_part = (np.log2(np.maximum(x, 1e-12)) + LOG_B) / LOG_M
    lin_part = A_LIN * x + B_LIN
    return np.where(x > X_BRK, log_part, lin_part).astype(np.float32)


def wire_encoding(input_space: str) -> str:
    """What the codes of a stream made from `input_space` frames hold."""
    return "srgb" if input_space == "srgb" else "acescct"


def to_cct_codes(images, input_space: str, bits: int) -> np.ndarray:
    """images: torch tensor or numpy [N,H,W,3] float. Returns uint16 codes [N,H,W,3]: ACEScct over
    [0,1], or the sRGB display values themselves for `srgb` frames (nothing lost on the wire)."""
    maxcode = (1 << bits) - 1
    is_torch = hasattr(images, "device") and hasattr(images, "clamp")
    if is_torch:
        import torch
        x = images[..., :3].float()
        if input_space == "linear_rec709":
            x = x @ torch.as_tensor(REC709_TO_AP1, device=x.device).T
        if input_space in ("linear_acescg", "linear_rec709"):
            x = x.clamp(min=0.0)
            log_part = (torch.log2(x.clamp(min=1e-12)) + LOG_B) / LOG_M
            x = torch.where(x > X_BRK, log_part, A_LIN * x + B_LIN)
        q = torch.round(x.clamp(0.0, 1.0) * maxcode).to(torch.int32)
        return q.cpu().numpy().astype(np.uint16)
    x = np.asarray(images, dtype=np.float32)[..., :3]
    if input_space == "linear_rec709":
        x = x @ REC709_TO_AP1.T
    if input_space in ("linear_acescg", "linear_rec709"):
        x = lin_to_cct_np(np.maximum(x, 0.0))
    return np.rint(np.clip(x, 0.0, 1.0) * maxcode).astype(np.uint16)


def encode_htj2k(codes_hw3: np.ndarray, bits: int, lossless: bool = True, qstep: Optional[float] = None,
                 tileparts: bool = True, decomps: int = 5, block: int = 64) -> bytes:
    """One frame -> HTJ2K codestream. RPCL progression + TLM + one tile-part per resolution so a
    byte prefix decodes to a lower resolution (progressive delivery)."""
    kw = dict(bitspersample=bits, reversible=lossless, prog_order="RPCL", tlm=True,
              resolutions=decomps + 1, block_size=(block, block))
    if not lossless:
        kw["level"] = float(qstep if qstep else 1e-3)
    if tileparts:
        kw["tilepart"] = ic.HTJ2K.TILEPART.RESOLUTIONS
    return bytes(ic.htj2k_encode(np.ascontiguousarray(codes_hw3), **kw))


def decode_htj2k(data: bytes, skipres: int = 0) -> np.ndarray:
    return np.asarray(ic.htj2k_decode(data, skipres=skipres, resilient=True))


def tilepart_end_offsets(cs: bytes) -> list[int]:
    """Cumulative end offsets of the tile-parts of a single-tile codestream, read from its TLM
    marker (one tile-part per resolution level when encoded with tileparts=True). The prefix
    cs[:offsets[n-1-k]] decodes at skipres=k."""
    pos = 2
    lengths: list[int] = []
    hdr_end = None
    while pos + 4 <= len(cs):
        marker = struct.unpack(">H", cs[pos:pos + 2])[0]
        if marker == 0xFF90:          # SOT: main header ends
            hdr_end = pos
            break
        seglen = struct.unpack(">H", cs[pos + 2:pos + 4])[0]
        if marker == 0xFF55:          # TLM
            seg = cs[pos + 4:pos + 2 + seglen]
            stlm = seg[1]
            tsz = (0, 1, 2)[(stlm >> 4) & 3]
            psz = 4 if (stlm >> 6) & 1 else 2
            i = 2
            while i + tsz + psz <= len(seg):
                i += tsz
                lengths.append(struct.unpack(">I" if psz == 4 else ">H", seg[i:i + psz])[0])
                i += psz
        pos += 2 + seglen
    if hdr_end is None or not lengths:
        raise ValueError("codestream has no TLM tile-part table")
    out, cum = [], hdr_end
    for length in lengths:
        cum += length
        out.append(cum)
    return out


def split_layers(cs: bytes, skipres_list: list[int]) -> list[bytes]:
    """Split a codestream into consecutive byte layers such that the concatenation of
    layers[:j+1] decodes at skipres_list[j]. skipres_list is decreasing and ends with 0."""
    offs = tilepart_end_offsets(cs)
    n = len(offs)
    cuts = [len(cs) if k <= 0 else offs[max(0, n - 1 - k)] for k in skipres_list]
    layers, prev = [], 0
    for c in cuts:
        layers.append(cs[prev:c])
        prev = c
    return layers


def make_manifest(width: int, height: int, frames: int, fps: float, bits: int, tiers: list[dict], source: dict,
                  encoding: str = "acescct") -> dict:
    return {
        "version": 1,
        "width": int(width),
        "height": int(height),
        "channels": 3,
        "frames": int(frames),
        "fps": float(fps),
        "color": color_spec(encoding, bits),
        "tiers": tiers,
        "source": source,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def tier_specs(bits: int, master: bool, preview_qstep: float, progressive_skipres: int = 2) -> list[dict]:
    """Tier order == streaming order: lossy preview first (optional), then the master.
    With progressive_skipres > 0 the master is sent in two byte layers: layer 0 = the resolution
    prefix (decodes to 1/2^skipres size, lossless at that size, ~8 % of the bytes for skipres 2),
    layer 1 = the rest. The layers concatenate back into the original codestream (no overhead)."""
    tiers = []
    if preview_qstep and preview_qstep > 0:
        tiers.append({"name": "preview", "codec": "htj2k", "lossless": False, "bits": bits,
                      "params": {"reversible": False, "qstep": float(preview_qstep), "decomps": 5, "block": 64,
                                 "prog": "RPCL", "tileparts": True}})
    if master:
        params = {"reversible": True, "decomps": 5, "block": 64, "prog": "RPCL", "tileparts": True}
        if progressive_skipres and progressive_skipres > 0:
            params["layers"] = [{"skipres": int(progressive_skipres)}, {"skipres": 0}]
        tiers.append({"name": "master", "codec": "htj2k", "lossless": True, "bits": bits, "params": params})
    if not tiers:
        raise ValueError("at least one tier (master or preview) must be enabled")
    return tiers


class LazyCodes:
    """Per-frame quantisation on demand, so quantising overlaps encoding in the worker threads
    (quantising a 121x1080p float batch up front took ~10 s). Codes are cached
    only when more than one tier will read them."""

    def __init__(self, images, input_space: str, bits: int):
        self.images, self.input_space, self.bits = images, input_space, bits
        self.shape = (int(images.shape[0]), int(images.shape[1]), int(images.shape[2]), 3)
        self.cache_enabled = False
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i: int) -> np.ndarray:
        c = self._cache.get(i)
        if c is None:
            c = to_cct_codes(self.images[i:i + 1], self.input_space, self.bits)[0]
            if self.cache_enabled:
                self._cache[i] = c
        return c


def encode_sequence(codes, writer: StreamWriter, tiers: list[dict], workers: int = 8,
                    progress: Optional[Callable[[str, int, int], None]] = None) -> dict:
    """codes: uint16 [N,H,W,3] array or LazyCodes. Encodes every tier in order, appending frames as
    they finish."""
    n = codes.shape[0]
    stats = {"tiers": []}
    if isinstance(codes, LazyCodes):
        codes.cache_enabled = len(tiers) > 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tier_idx, tier in enumerate(tiers):
            p = tier["params"]
            t0 = time.perf_counter()

            def fn(i, p=p, tier=tier):
                return encode_htj2k(codes[i], tier["bits"], lossless=tier["lossless"], qstep=p.get("qstep"),
                                    tileparts=p.get("tileparts", True), decomps=p.get("decomps", 5), block=p.get("block", 64))

            nbytes = 0
            layers = p.get("layers")
            if not layers or len(layers) < 2:
                for i, data in enumerate(ex.map(fn, range(n))):
                    writer.add_frame(i, tier_idx, tier["codec"], data)
                    nbytes += len(data)
                    if progress:
                        progress(tier["name"], i + 1, n)
            else:
                # pass A: encode everything, emit only the low-resolution prefix layer of each frame
                skips = [int(l["skipres"]) for l in layers]
                tails: list[list[bytes]] = []
                for i, data in enumerate(ex.map(fn, range(n))):
                    parts = split_layers(data, skips)
                    writer.add_frame(i, tier_idx, tier["codec"], parts[0], layer=0)
                    tails.append(parts[1:])
                    nbytes += len(data)
                    if progress:
                        progress(tier["name"] + ":L0", i + 1, n)
                # pass B..: the remaining layers, frame by frame
                for li in range(1, len(skips)):
                    for i in range(n):
                        writer.add_frame(i, tier_idx, tier["codec"], tails[i][li - 1], layer=li)
                    if progress:
                        progress(tier["name"] + f":L{li}", n, n)
            dt = time.perf_counter() - t0
            stats["tiers"].append({"name": tier["name"], "bytes": nbytes, "seconds": dt, "fps": n / dt if dt > 0 else 0.0})
    return stats
