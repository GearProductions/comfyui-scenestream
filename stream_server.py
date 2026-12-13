"""HTTP transport for LXS streams, both directions; no file paths are exposed to the user.

Download (server -> client): the encode node appends to output/scenestream/<sid>.lxs and the GET route
tails that file, so clients receive frames while encoding is still running.
Upload (client -> server): a client POSTs an LXS stream (chunked, encoded on the fly from the host
app's buffers); the body lands in input/scenestream/<sid>.lxs as it arrives and the Receive node can
decode it while it grows.

Routes:
  GET  /scenestream                     -> JSON list of streams ({kind: "output" | "upload", ...})
  GET  /scenestream/{sid}               -> LXS byte stream (live); ?offset=N or Range: bytes=N- to resume
  GET  /scenestream/{sid}/manifest      -> manifest JSON
  POST /scenestream/upload?name=<n>     -> body = LXS stream; returns {"sid": ..., "bytes": ...}
  DELETE /scenestream/{sid}             -> removes a finished stream's file (a client cleans up after itself)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time

from aiohttp import web

from . import lxs

_REGISTRY: dict[str, dict] = {}
_LOCK = threading.Lock()


def register(sid: str, path: str, manifest: dict | None, kind: str = "output") -> None:
    with _LOCK:
        _REGISTRY[sid] = {"sid": sid, "kind": kind, "path": path, "manifest": manifest, "done": False,
                          "started": time.time(), "frames": 0}


def update(sid: str, **kw) -> None:
    with _LOCK:
        if sid in _REGISTRY:
            _REGISTRY[sid].update(kw)


def mark_done(sid: str) -> None:
    update(sid, done=True, finished=time.time())


def get_entry(sid: str) -> dict | None:
    with _LOCK:
        e = _REGISTRY.get(sid)
        return dict(e) if e else None


def is_done(sid: str) -> bool:
    with _LOCK:
        e = _REGISTRY.get(sid)
        return True if e is None else bool(e.get("done"))


def latest(kind: str) -> dict | None:
    with _LOCK:
        items = [dict(e) for e in _REGISTRY.values() if e.get("kind") == kind]
    return max(items, key=lambda e: e["started"]) if items else None


_SID = re.compile(r"[A-Za-z0-9_.-]{1,200}")


def valid_sid(sid) -> bool:
    """A stream id is one word (what `upload` and the Send node make): it names a file of the
    scenestream folders and nothing else, so no separator, no drive, no parent folder."""
    return isinstance(sid, str) and _SID.fullmatch(sid) is not None


def find_on_disk(sid: str, dirs: list) -> dict | None:
    if not valid_sid(sid):
        return None
    for d in dirs:
        if not d:
            continue
        p = os.path.join(d, "scenestream", sid + ".lxs")
        if os.path.isfile(p):
            return {"sid": sid, "path": p, "manifest": None, "done": True}
    return None


def safe_name(s, limit: int = 64, default: str = "upload") -> str:
    """The name a client or a graph gives, as one word of a stream id."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))[:limit] or default


def _offset(request: web.Request) -> tuple[int, int]:
    """(offset, status) asked by `?offset=N` or `Range: bytes=N-`; a bad one is the client's error."""
    try:
        offset, status = int(request.query.get("offset", "0")), 200
        rng = request.headers.get("Range")
        if rng and rng.startswith("bytes="):
            offset, status = int(rng[6:].split("-")[0] or 0), 206
    except ValueError:
        raise web.HTTPBadRequest(text="offset and Range take a byte position")
    if offset < 0:
        raise web.HTTPBadRequest(text="offset and Range take a byte position")
    return offset, status


def make_handlers(output_dir_getter=lambda: None, input_dir_getter=lambda: None):
    """[(method, path, handler)] for aiohttp."""

    async def list_streams(request: web.Request):
        with _LOCK:
            items = []
            for e in _REGISTRY.values():
                m = e.get("manifest") or {}
                it = {k: v for k, v in e.items() if k != "manifest"}
                it.update({"width": m.get("width"), "height": m.get("height"), "frames_total": m.get("frames")})
                items.append(it)
        for it in items:
            try:
                it["bytes"] = os.path.getsize(it["path"])
            except OSError:
                it["bytes"] = 0
        items.sort(key=lambda e: e["started"])
        return web.json_response(items)

    async def manifest(request: web.Request):
        sid = request.match_info["sid"]
        e = get_entry(sid) or find_on_disk(sid, [output_dir_getter(), input_dir_getter()])
        if not e:
            raise web.HTTPNotFound()
        return web.json_response(e.get("manifest") or {})

    async def stream(request: web.Request):
        sid = request.match_info["sid"]
        live = get_entry(sid)
        e = live or find_on_disk(sid, [output_dir_getter(), input_dir_getter()])
        if not e:
            raise web.HTTPNotFound(text=f"unknown stream {sid}")
        offset, status = _offset(request)
        resp = web.StreamResponse(status=status, headers={
            "Content-Type": "application/x-lxs-stream", "X-SceneStream-Id": sid,
            "Cache-Control": "no-store", "Accept-Ranges": "bytes",
        })
        if status == 206:
            resp.headers["Content-Range"] = f"bytes {offset}-"
        await resp.prepare(request)
        loop = asyncio.get_running_loop()
        with open(e["path"], "rb") as f:
            f.seek(offset)
            idle = 0.0
            while True:
                chunk = await loop.run_in_executor(None, f.read, 4 << 20)
                if chunk:
                    await resp.write(chunk)
                    idle = 0.0
                    continue
                if live is None or is_done(sid):
                    chunk = f.read(4 << 20)   # bytes that landed between the read and the done flag
                    if chunk:
                        await resp.write(chunk)
                        continue
                    break
                await asyncio.sleep(0.02)
                idle += 0.02
                if idle > 3600:
                    break
        await resp.write_eof()
        return resp

    async def upload(request: web.Request):
        name = safe_name(request.query.get("name", "upload"))
        sid = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
        root = input_dir_getter() or os.path.abspath("input")
        d = os.path.join(root, "scenestream")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, sid + ".lxs")
        register(sid, path, None, kind="upload")
        loop = asyncio.get_running_loop()
        head = bytearray()
        nbytes = 0
        try:
            with open(path, "wb") as f:
                async for chunk in request.content.iter_chunked(4 << 20):
                    await loop.run_in_executor(None, f.write, chunk)
                    f.flush()
                    nbytes += len(chunk)
                    update(sid, bytes=nbytes)
                    if get_entry(sid).get("manifest") is None and len(head) < (1 << 20):
                        head += chunk[: (1 << 20)]
                        if len(head) >= 12 and head[:4] == lxs.MAGIC and head[4] == lxs.KIND_MANIFEST:
                            ln = int.from_bytes(head[8:12], "little")
                            if len(head) >= 12 + ln:
                                try:
                                    m = json.loads(bytes(head[12:12 + ln]))
                                except (ValueError, RecursionError):
                                    m = None
                                # what is not an object is kept out of the list every client reads;
                                # the Receive node says what is wrong with it
                                update(sid, manifest=m if isinstance(m, dict) else {})
        finally:
            mark_done(sid)
        print(f"[scenestream] upload {sid}: {nbytes/1e6:.1f} MB", flush=True)
        return web.json_response({"sid": sid, "bytes": nbytes})

    async def delete(request: web.Request):
        sid = request.match_info["sid"]
        e = get_entry(sid) or find_on_disk(sid, [output_dir_getter(), input_dir_getter()])
        if not e:
            raise web.HTTPNotFound(text=f"unknown stream {sid}")
        if not e.get("done"):
            raise web.HTTPConflict(text=f"stream {sid} is still being written")
        try:
            os.remove(e["path"])
        except FileNotFoundError:
            pass
        with _LOCK:
            _REGISTRY.pop(sid, None)
        return web.json_response({"sid": sid, "deleted": True})

    return [
        ("GET", "/scenestream", list_streams),
        ("POST", "/scenestream/upload", upload),
        ("GET", "/scenestream/{sid}/manifest", manifest),
        ("GET", "/scenestream/{sid}", stream),
        ("DELETE", "/scenestream/{sid}", delete),
    ]


def make_routes(output_dir_getter=lambda: None, input_dir_getter=lambda: None):
    routes = web.RouteTableDef()
    for method, path, handler in make_handlers(output_dir_getter, input_dir_getter):
        routes.route(method, path)(handler)
    return routes


def install_into_comfy() -> bool:
    """Attach routes to ComfyUI's PromptServer route table (called at custom-node import time,
    before ComfyUI calls server.add_routes())."""
    try:
        from server import PromptServer  # type: ignore
        import folder_paths  # type: ignore
    except Exception:
        return False
    srv = PromptServer.instance
    if srv is None:
        return False
    if getattr(srv, "_scenestream_routes_installed", False):
        return True
    for method, path, handler in make_handlers(folder_paths.get_output_directory, folder_paths.get_input_directory):
        srv.routes.route(method, path)(handler)
    srv._scenestream_routes_installed = True
    print("[scenestream] routes installed: GET /scenestream[/{sid}[/manifest]], POST /scenestream/upload, DELETE /scenestream/{sid}", flush=True)
    return True


# ------------------------------------------------------------------ standalone test server
def _standalone():
    """python -m comfyui-scenestream.stream_server [--exr-dir DIR] [--echo]     (from the folder above the pack)
    --exr-dir: encode DIR into an output stream (download test).
    --echo:    every upload is decoded (as the Receive node does) and re-encoded into an output
               stream, mimicking a graph whose model is the identity (round-trip test without ComfyUI)."""
    import argparse
    import glob
    import numpy as np
    import imagecodecs as ic

    from . import encoder as enc
    from . import receiver as rcv
    lxs_mod = lxs

    ap = argparse.ArgumentParser()
    ap.add_argument("--exr-dir")
    ap.add_argument("--echo", action="store_true")
    ap.add_argument("--input-space", default="linear_acescg", choices=["acescct", "linear_acescg", "linear_rec709"])
    ap.add_argument("--bits", type=int, default=12)
    ap.add_argument("--preview-qstep", type=float, default=0.0)
    ap.add_argument("--no-progressive", action="store_true")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--out", default="scenestream_out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out_dir = os.path.abspath(os.path.join(args.out, "output"))
    in_dir = os.path.abspath(os.path.join(args.out, "input"))
    os.makedirs(os.path.join(out_dir, "scenestream"), exist_ok=True)

    def encode_to_stream(images, input_space, name, fps=24.0):
        codes = enc.LazyCodes(images, input_space, args.bits)
        n, h, w, _ = codes.shape
        sid = time.strftime(f"{name}_%Y%m%d_%H%M%S")
        path = os.path.join(out_dir, "scenestream", sid + ".lxs")
        tiers = enc.tier_specs(args.bits, True, args.preview_qstep, progressive_skipres=0 if args.no_progressive else 2)
        manifest = enc.make_manifest(w, h, n, fps, args.bits, tiers, {"standalone": name})
        writer = lxs_mod.StreamWriter(path, manifest)
        register(sid, path, manifest, kind="output")
        t0 = time.perf_counter()
        stats = enc.encode_sequence(codes, writer, tiers, workers=args.workers,
                                    progress=lambda tn, i, n_: update(sid, frames=i, tier=tn))
        writer.finish()
        mark_done(sid)
        print(f"[standalone] {sid}: encoded in {time.perf_counter()-t0:.2f}s {json.dumps(stats)}", flush=True)

    if args.exr_dir:
        files = sorted(glob.glob(os.path.join(args.exr_dir, "*.exr")))[: args.limit or None]
        frames = np.stack([np.asarray(ic.exr_decode(open(f, "rb").read()))[..., :3].astype(np.float32) for f in files])

        def run():
            time.sleep(args.delay)
            encode_to_stream(frames, args.input_space, "demo")
        threading.Thread(target=run, daemon=True).start()

    if args.echo:
        def echo_loop():
            seen = set()
            while True:
                time.sleep(0.1)
                with _LOCK:
                    ups = [dict(e) for e in _REGISTRY.values() if e.get("kind") == "upload" and e["sid"] not in seen]
                for e in ups:
                    seen.add(e["sid"])
                    t0 = time.perf_counter()
                    res = rcv.receive(e["sid"], output_space="acescct", lookup=get_entry, done=is_done)
                    print(f"[standalone] received {e['sid']}: {res.images.shape} in {time.perf_counter()-t0:.2f}s "
                          f"(decoding overlapped the upload)", flush=True)
                    encode_to_stream(res.images, "acescct", "echo", res.fps)
        threading.Thread(target=echo_loop, daemon=True).start()

    app = web.Application(client_max_size=1 << 20)
    app.add_routes(make_routes(lambda: out_dir, lambda: in_dir))
    print(f"serving http://127.0.0.1:{args.port}/scenestream", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    _standalone()
