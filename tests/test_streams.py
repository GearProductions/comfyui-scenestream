"""The pack without ComfyUI: a stream goes up, is read back bit for bit, comes down and is deleted;
the routes and the nodes stay inside their two folders; a reader refuses a manifest it cannot trust.

    python tests/test_streams.py        (or pytest; needs aiohttp, numpy, imagecodecs)
"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from yarl import URL

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _pack():
    """The pack's folder as a package (its name has a dash; ComfyUI loads it the same way)."""
    if "scenestream_pack" not in sys.modules:
        spec = importlib.util.spec_from_file_location("scenestream_pack", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["scenestream_pack"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["scenestream_pack"]


pack = _pack()
from scenestream_pack import encoder as enc, lxs, nodes, receiver, stream_server  # noqa: E402


def _frames(n=5, h=48, w=64, seed=1) -> np.ndarray:
    return np.random.default_rng(seed).random((n, h, w, 3), dtype=np.float32)


def _stream_bytes(images: np.ndarray, bits=12, progressive=True, manifest_edit=None) -> bytes:
    """An upload as a client makes it: ACEScct codes of `images` (taken as ACEScct already)."""
    codes = enc.to_cct_codes(images, "acescct", bits)
    tiers = enc.tier_specs(bits, True, 0.0, progressive_skipres=2 if progressive else 0)
    manifest = enc.make_manifest(images.shape[2], images.shape[1], images.shape[0], 24.0, bits, tiers, {"test": True})
    if manifest_edit:
        manifest = json.loads(json.dumps(manifest))     # what the manifest says, not how the frames are coded
        manifest_edit(manifest)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.lxs")
        writer = lxs.StreamWriter(p, manifest)
        enc.encode_sequence(codes, writer, tiers, workers=2)
        writer.finish()
        return open(p, "rb").read()


async def _with_server(root: str, fn):
    out_dir, in_dir = os.path.join(root, "a", "output"), os.path.join(root, "a", "input")
    app = web.Application()
    app.add_routes(stream_server.make_routes(lambda: out_dir, lambda: in_dir))
    async with TestClient(TestServer(app)) as client:
        return await fn(client, out_dir, in_dir)


def test_a_stream_goes_up_is_read_exactly_and_is_deleted():
    images = _frames()
    body = _stream_bytes(images)

    async def run(client, out_dir, in_dir):
        r = await client.post("/scenestream/upload", params={"name": "plate one/../x"}, data=body)
        assert r.status == 200, await r.text()
        sid = (await r.json())["sid"]
        assert stream_server.valid_sid(sid) and sid.startswith("plate_one_.._x_"), sid
        assert os.path.isfile(os.path.join(in_dir, "scenestream", sid + ".lxs"))
        got = await asyncio.get_running_loop().run_in_executor(
            None, lambda: receiver.receive(sid, "acescct", lookup=stream_server.get_entry, done=stream_server.is_done, workers=2)
        )
        want = enc.to_cct_codes(images, "acescct", 12).astype(np.float32) / 4095.0
        assert got.images.shape == images.shape and np.array_equal(got.images, want), "the codes come back as they went"
        r = await client.get(f"/scenestream/{sid}/manifest")
        assert (await r.json())["frames"] == 5
        r = await client.get(f"/scenestream/{sid}", params={"offset": "12"})
        assert r.status == 200 and await r.read() == body[12:]
        for bad in ({"offset": "x"}, {"offset": "-4"}):
            assert (await client.get(f"/scenestream/{sid}", params=bad)).status == 400
        assert (await client.get(f"/scenestream/{sid}", headers={"Range": "bytes=abc-"})).status == 400
        assert (await client.delete(f"/scenestream/{sid}")).status == 200
        assert not os.path.exists(os.path.join(in_dir, "scenestream", sid + ".lxs"))
        assert (await client.get(f"/scenestream/{sid}")).status == 404

    with tempfile.TemporaryDirectory() as root:
        asyncio.run(_with_server(root, run))


def test_the_routes_reach_their_two_folders_only():
    async def run(client, out_dir, in_dir):
        os.makedirs(os.path.join(in_dir, "scenestream"))
        os.makedirs(os.path.join(out_dir, "scenestream"))
        # a stream file two folders above input/scenestream and output/scenestream
        outside = os.path.join(os.path.dirname(in_dir), "outside.lxs")
        open(outside, "wb").write(b"LXS1 not yours")
        for sid in ("..%5C..%5Coutside", "..%2F..%2Foutside", "..%5C..%2Foutside", "%2E%2E%5C%2E%2E%5Coutside"):
            for path in (f"/scenestream/{sid}", f"/scenestream/{sid}/manifest"):
                r = await client.get(URL(path, encoded=True))
                assert r.status == 404, (path, r.status, await r.read())
            r = await client.delete(URL(f"/scenestream/{sid}", encoded=True))
            assert r.status == 404, (sid, r.status)
        assert open(outside, "rb").read() == b"LXS1 not yours"
        assert not stream_server.valid_sid("..\\..\\outside") and not stream_server.valid_sid("a/b") and not stream_server.valid_sid("")
        assert stream_server.find_on_disk("..\\..\\outside", [in_dir, out_dir]) is None

    with tempfile.TemporaryDirectory() as root:
        asyncio.run(_with_server(root, run))


def test_a_bad_upload_does_not_break_the_list_for_the_others():
    async def run(client, out_dir, in_dir):
        good = await client.post("/scenestream/upload", params={"name": "good"}, data=_stream_bytes(_frames(2, 16, 16)))
        good = (await good.json())["sid"]
        sids = [good]
        for manifest in (b"[1, 2]", b"7", b'"x"', b"{nope", b"[" * 100000, b"\xff\xfe"):
            r = await client.post("/scenestream/upload", params={"name": "bad"}, data=lxs.record(lxs.KIND_MANIFEST, manifest) + lxs.end_record())
            assert r.status == 200, (manifest[:8], r.status)
            sids.append((await r.json())["sid"])
            r = await client.get("/scenestream")
            assert r.status == 200, (manifest[:8], r.status)
            assert good in [e["sid"] for e in await r.json()]
            assert (await client.get(f"/scenestream/{sids[-1]}/manifest")).status == 200
            await asyncio.sleep(0.005)     # an upload's id ends with the millisecond
        for sid in sids:
            assert (await client.delete(f"/scenestream/{sid}")).status == 200

    with tempfile.TemporaryDirectory() as root:
        asyncio.run(_with_server(root, run))


def test_the_nodes_stay_in_their_folders():
    images = _frames(3)
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as root:
        os.chdir(root)  # outside ComfyUI the Send node writes under ./output
        try:
            res = nodes.SceneStreamSend().send(images, "acescct", "12", True, True, 0.0, 24.0, "..\\..\\up/../there", 2)
            sid = res["result"][0]
            assert stream_server.valid_sid(sid), sid
            path = os.path.join(root, "output", "scenestream", sid + ".lxs")
            assert os.path.isfile(path), os.listdir(root)
            assert sorted(os.listdir(root)) == ["output"], "nothing written elsewhere"
            # what it sent reads back exactly
            got = receiver.receive(path, "acescct", workers=2)
            assert np.array_equal(got.images, enc.to_cct_codes(images, "acescct", 12).astype(np.float32) / 4095.0)
        finally:
            os.chdir(here)
    try:
        nodes.SceneStreamReceive._resolve("..\\..\\outside")
    except ValueError as e:
        assert "one word" in str(e)
    else:
        raise AssertionError("a stream id with a separator was taken")
    assert set(nodes.NODE_CLASS_MAPPINGS) == {"SceneStreamSend", "SceneStreamReceive"}


def test_a_reader_refuses_what_it_cannot_trust():
    images = _frames(2, 16, 16)

    def refused(body: bytes, word: str):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.lxs")
            open(p, "wb").write(body)
            try:
                receiver.receive(p, "acescct", workers=1)
            except ValueError as e:
                assert word in str(e), (word, str(e))
            else:
                raise AssertionError(f"read a stream that should be refused ({word})")

    def edit(key, value):
        def f(m):
            if key == "bits":
                m["tiers"][0]["bits"] = value
            elif key == "range":
                m["color"]["range"] = value
            else:
                m[key] = value
        return f

    refused(_stream_bytes(images, manifest_edit=edit("bits", 40)), "40-bit")
    refused(_stream_bytes(images, manifest_edit=edit("frames", 10**9)), "outside what a stream may hold")
    refused(_stream_bytes(images, manifest_edit=edit("width", 10**6)), "outside what a stream may hold")
    refused(_stream_bytes(images, manifest_edit=edit("tiers", [])), "not usable")
    refused(_stream_bytes(images, manifest_edit=edit("range", ["a", "b"])), "not usable")
    refused(_stream_bytes(images, manifest_edit=edit("frames", 1)), "is not one this stream announced")
    refused(lxs.record(lxs.KIND_MANIFEST, b"[1, 2]") + lxs.end_record(), "not usable")
    refused(lxs.record(lxs.KIND_MANIFEST, b"{nope") + lxs.end_record(), "not JSON")
    # a record that claims more bytes than a frame of this stream can hold
    good = _stream_bytes(images)
    first = 12 + int.from_bytes(good[8:12], "little")
    huge = good[:first] + b"LXS1" + bytes([lxs.KIND_FRAME, 0, 0, 0]) + (1 << 31).to_bytes(4, "little") + b"\0" * 64
    refused(huge, "larger than this stream's frames")
    refused(good[:first] + lxs.record(lxs.KIND_FRAME, b"\0" * 4) + lxs.end_record(), "shorter than its header")
    # an upload cut inside a record gives the frames that arrived whole, as before
    whole = _stream_bytes(_frames(4, 16, 16), progressive=False)
    recs, f = [], io.BytesIO(whole)
    for kind, payload in lxs.iter_records(f):
        recs.append(lxs.record(kind, payload))
    cut = b"".join(recs[:3]) + recs[3][: len(recs[3]) // 2]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cut.lxs")
        open(p, "wb").write(cut)
        assert receiver.receive(p, "acescct", workers=1).images.shape[0] == 2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
    print(json.dumps({"passed": True}))
