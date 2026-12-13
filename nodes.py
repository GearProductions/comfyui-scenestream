"""ComfyUI nodes for scene-referred streaming. No file paths in the graph:

- SceneStream: Receive  - frames a client pushed from its own memory (POST /scenestream/upload), decoded
                          into the IMAGE the model expects (ACEScct by default). Replaces EXR loaders.
- SceneStream: Send     - IMAGE (ACEScct from the VAE, or linear) -> live progressive stream that clients pull
                          straight into memory (GET /scenestream/<id>). Replaces EXR savers.
"""
from __future__ import annotations

import glob
import math
import os
import time

import numpy as np

from . import encoder as enc
from . import lxs
from . import receiver
from . import stream_server

try:
    import folder_paths  # type: ignore
    from server import PromptServer  # type: ignore
except Exception:  # standalone import (tests)
    folder_paths = None
    PromptServer = None


def _notify(payload: dict):
    if PromptServer is not None and PromptServer.instance is not None:
        try:
            PromptServer.instance.send_sync("scenestream", payload)
        except Exception:
            pass


AUDIO_RATE = 44100


def _silence(frames: int, fps: float) -> dict:
    """ComfyUI AUDIO: stereo silence that covers the frames, for a graph whose model also wants a
    sound track. Never under a second, so that a short clip still gives an audio encoder enough."""
    import torch
    samples = math.ceil(frames * AUDIO_RATE / fps)
    return {"waveform": torch.zeros((1, 2, max(samples, AUDIO_RATE))), "sample_rate": AUDIO_RATE}


class SceneStreamSend:
    """ACEScct IMAGE -> integer codes -> HTJ2K tiers -> live LXS stream (no files for the user)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Frames in ACEScct [0,1] straight from the VAE decode (LTX HDR), or scene-linear."}),
                "input_space": (["acescct", "linear_acescg", "linear_rec709", "srgb"], {"default": "acescct", "tooltip": "What the IMAGE holds: ACEScct from the HDR VAE decode, scene-linear (sent as ACEScct codes), or sRGB display values from an SDR graph (sent as they are)."}),
                "bits": (["12", "14", "16", "10"], {"default": "12", "tooltip": "ACEScct code depth. 12 = 0.3% per code (below Barten), 14 = at the VAE noise floor, 16 = finer than half-float."}),
                "master": ("BOOLEAN", {"default": True, "tooltip": "Lossless HTJ2K tier of the quantised codes (bit-exact)."}),
                "progressive": ("BOOLEAN", {"default": True, "tooltip": "Send the master in two byte layers: a quarter-size lossless prefix of every frame first (~8% of the bytes), then the rest. Zero overhead."}),
                "preview_qstep": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.05, "step": 0.0001, "tooltip": "Optional lossy full-resolution preview tier streamed before the master. 0.0032 ~ 35x smaller than raw half at 1080p; 0 disables."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "name": ("STRING", {"default": "ltx_hdr", "tooltip": "Stream id prefix shown to clients."}),
                "workers": ("INT", {"default": 16, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("stream_id", "image")
    FUNCTION = "send"
    OUTPUT_NODE = True
    CATEGORY = "Gear/SceneStream"
    DESCRIPTION = ("Streams the frames to connected clients as they are encoded (lossless 12-bit ACEScct by default, "
                   "quarter-size previews first). `image` passes the input through, to chain anything that must run after.")

    def send(self, image, input_space, bits, master, progressive, preview_qstep, fps, name, workers):
        bits = int(bits)
        t_start = time.perf_counter()
        codes = enc.LazyCodes(image, input_space, bits)              # quantised per frame inside the workers
        n, h, w, _ = codes.shape
        tiers = enc.tier_specs(bits, master, preview_qstep, progressive_skipres=2 if progressive else 0)
        # the name is one word of the stream's id, and so of a file name in output/scenestream
        sid = f"{stream_server.safe_name(name, 128, 'stream')}_{time.strftime('%Y%m%d_%H%M%S')}"
        out_root = folder_paths.get_output_directory() if folder_paths else os.path.abspath("output")
        out_dir = os.path.join(out_root, "scenestream")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, sid + ".lxs")
        manifest = enc.make_manifest(w, h, n, fps, bits, tiers, {"node": "SceneStreamSend", "input_space": input_space},
                                     encoding=enc.wire_encoding(input_space))
        writer = lxs.StreamWriter(path, manifest)
        stream_server.register(sid, path, manifest, kind="output")
        _notify({"event": "start", "sid": sid, "frames": n, "width": w, "height": h, "tiers": [t["name"] for t in tiers]})

        def progress(tier_name, i, total):
            stream_server.update(sid, frames=i, tier=tier_name)
            if i == total or i % 8 == 0:
                _notify({"event": "progress", "sid": sid, "tier": tier_name, "frame": i, "frames": total})

        stats = enc.encode_sequence(codes, writer, tiers, workers=workers, progress=progress)
        writer.finish({"tiers": stats["tiers"]})
        stream_server.mark_done(sid)
        total_bytes = os.path.getsize(path)
        dt = time.perf_counter() - t_start
        summary = (f"[scenestream] sent {sid}: {n}x{w}x{h} {bits}-bit, {total_bytes/1e6:.1f} MB "
                   f"(x{n*h*w*6/total_bytes:.1f} vs raw half) in {dt:.1f}s; " +
                   ", ".join(f"{t['name']} {t['bytes']/1e6:.1f} MB @ {t['fps']:.0f} fps" for t in stats["tiers"]))
        print(summary, flush=True)
        _notify({"event": "done", "sid": sid, "bytes": total_bytes, "seconds": dt, "tiers": stats["tiers"]})
        return {"ui": {"text": [summary]}, "result": (sid, image)}


class SceneStreamReceive:
    """Frames pushed by a client (from its own memory) -> IMAGE, decoded while the upload is still arriving."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stream_id": ("STRING", {"default": "latest", "tooltip": "'latest' = the most recent upload, or the id the upload returned."}),
                "output_space": (["acescct", "linear_acescg", "srgb"], {"default": "acescct", "tooltip": "What the graph wants: acescct (the LTX HDR VAE's working space), scene-linear ACEScg, or sRGB display values 0..1 for an SDR graph (above display white clipped). Converted from whatever the stream holds."}),
                "trim_to_8k1": ("BOOLEAN", {"default": True, "tooltip": "Keep the longest 8k+1 prefix (LTX video VAE requirement)."}),
                "max_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "0 = all"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "INT", "INT", "INT", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "frame_rate", "width", "height", "frame_count", "audio", "stream_id")
    FUNCTION = "receive"
    CATEGORY = "Gear/SceneStream"
    DESCRIPTION = "Frames a client pushed from its own memory (POST /scenestream/upload), decoded while the upload is still arriving."

    @classmethod
    def _resolve(cls, stream_id: str) -> str:
        sid = (stream_id or "latest").strip()
        if sid != "latest" and not stream_server.valid_sid(sid):
            raise ValueError("scenestream: a stream id is one word of letters, digits, '_', '-' and '.'")
        if sid == "latest":
            e = stream_server.latest("upload")
            if e:
                return e["sid"]
            d = os.path.join(folder_paths.get_input_directory(), "scenestream") if folder_paths else None
            files = sorted(glob.glob(os.path.join(d, "*.lxs")), key=os.path.getmtime) if d else []
            if not files:
                raise ValueError("scenestream: no upload yet (a client pushes frames with POST /scenestream/upload)")
            return os.path.splitext(os.path.basename(files[-1]))[0]
        return sid

    @classmethod
    def IS_CHANGED(cls, stream_id, **kw):
        try:
            return cls._resolve(stream_id)        # a new upload re-triggers 'latest'
        except Exception:
            return float("nan")

    def receive(self, stream_id, output_space, trim_to_8k1, max_frames):
        import torch
        sid = self._resolve(stream_id)

        def lookup(s):
            e = stream_server.get_entry(s)
            if e is None and folder_paths is not None:
                e = stream_server.find_on_disk(s, [folder_paths.get_input_directory()])
            return e

        res = receiver.receive(sid, output_space=output_space, lookup=lookup, done=stream_server.is_done,
                               progress=lambda i, n: _notify({"event": "receive", "sid": sid, "frame": i, "frames": n}) if i % 8 == 0 else None)
        x = res.images
        if max_frames:
            x = x[:max_frames]
        if trim_to_8k1:
            x = x[: ((x.shape[0] - 1) // 8) * 8 + 1]
        n, h, w, _ = x.shape
        print(f"[scenestream] received {sid}: {n}x{w}x{h} ({output_space}) in {res.seconds:.1f}s", flush=True)
        return (torch.from_numpy(np.ascontiguousarray(x)), float(res.fps), w, h, n, _silence(n, res.fps), sid)


NODE_CLASS_MAPPINGS = {
    "SceneStreamSend": SceneStreamSend,
    "SceneStreamReceive": SceneStreamReceive,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SceneStreamSend": "SceneStream: Send (stream to client)",
    "SceneStreamReceive": "SceneStream: Receive (stream from client)",
}
