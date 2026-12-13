# comfyui-scenestream

Frames in and out of ComfyUI as live streams, with no file paths in the graph and nothing left on
the server. Made for Gear Comp's AI Workflow node; any client that speaks the format below works.

The host application already holds decoded pixels. It pushes them from memory and receives results
into memory; on the wire the frames are integer codes (ACEScct log codes for scene-referred frames,
sRGB display values for SDR ones, 12 bits by default), each frame one HTJ2K codestream (lossless by
default), inside LXS records:

```
host app memory --push--> POST /scenestream/upload --> [SceneStream: Receive] --> model ...
                                                                                    |
host app memory <--recv-- GET /scenestream/<id> (live) <-- [SceneStream: Send] <-- VAE decode
```

Both directions are pipelined: the server decodes an upload while it is still arriving, and clients
decode a result while the server is still encoding it. Progressive results (optional) deliver a
quarter-size lossless version of every frame first (~8 % of the bytes), then the full-resolution
master. When the client has what it needs it deletes its streams (`DELETE /scenestream/<id>`).

## Nodes (`Gear/SceneStream`)

**SceneStream: Receive (stream from client)** replaces the loaders. `stream_id` = the id the upload
returned (what Gear Comp writes), or `latest` (the most recent upload; a new upload re-triggers the
node). `output_space` = what the graph wants: `acescct` (the LTX HDR VAE's working space),
`linear_acescg`, or `srgb` (display values 0..1 for an SDR graph, above display white clipped);
converted from whatever the stream holds. Outputs `images`, `frame_rate`, `width`, `height`,
`frame_count`, `audio` (silent, for LTX AV graphs), `stream_id`: the contract of `LTXVLoadEXRSequence`.

**SceneStream: Send (stream to client)** replaces the savers. Wire it to the IMAGE out of the VAE
decode. `input_space` = what the IMAGE holds: `acescct` (HDR graphs), `linear_acescg`,
`linear_rec709`, or `srgb` (an SDR graph's display values, sent as they are). `bits` 12 (default:
0.3 % per ACEScct code, under what the eye tells apart; for sRGB, 16 times finer than 8-bit video) /
14 / 16; `master` lossless; `progressive` quarter-size first; optional lossy `preview_qstep`; `name`
is the prefix of the stream's id (letters, digits, `_`, `-` and `.`; anything else becomes `_`; the
server appends a time stamp). It is an output node, so no save node is needed; `image` passes
through for anything that must run after it.

## Install

Gear Comp installs the pack itself with its AI server (*AI > AI server…*). By hand:

```
cd ComfyUI/custom_nodes && git clone https://github.com/GearProductions/comfyui-scenestream
<comfyui python> -m pip install --no-deps imagecodecs     # OpenJPH (HTJ2K) + OpenEXR; only needs numpy
```
Restart ComfyUI; the log prints `[scenestream] routes installed`.

## Clients

- Gear Comp's AI Workflow node (`adam-engine`, `workflow/stream.rs`): the reference client. Its
  shipped LTX presets stream by default and fall back on files when a server lacks these nodes.
- Any program: the HTTP API and the format below are small, and `lxs.py`, `encoder.py` and
  `receiver.py` read and write them without ComfyUI.

## HTTP API

```
GET    /scenestream                 streams: {kind: output|upload, sid, frames, bytes, done, started}
GET    /scenestream/<id>            LXS byte stream, grows while encoding; Range / ?offset= to resume
GET    /scenestream/<id>/manifest   manifest JSON
POST   /scenestream/upload?name=n   body = LXS stream (chunked); returns {"sid", "bytes"}
DELETE /scenestream/<id>            removes a finished stream (409 while it is still being written)
```

Uploads land in `input/scenestream/<sid>.lxs`, results in `output/scenestream/<sid>.lxs`; a client
that cleans up after itself leaves nothing there. A stream id is one word (letters, digits, `_`, `-`
and `.`): the routes reach those two folders and nothing else.

## Who can reach it

These routes are ComfyUI's own server: they have what it has, no sign-in. Anyone who reaches the
port can list, read and delete streams, and upload as much as the disk takes, as they can already
queue graphs and upload pictures. Keep ComfyUI on the machine itself (its default, `127.0.0.1`) or
on a network you trust; never open the port to the internet.

`python -m comfyui-scenestream.stream_server --echo`, from the folder above the pack, serves the same
routes without ComfyUI (every upload comes back as a result stream), and `python tests/test_streams.py`
checks the pack that way.

## Stream format (LXS v1)

Little-endian records: `magic "LXS1" | kind u8 | flags u8 | rsvd u16 | len u32 | payload`.
Kinds: 1 manifest (JSON: width, height, frames, fps, `color` = what the codes hold (`encoding`
"acescct" over AP1 or "srgb" over Rec.709, `range`, chromaticities), tiers), 2 frame (`frame_idx
u32, frame_count u16, tier u8, codec u8, layer u8, rsvd[7]` + codestream), 3 index (JSON), 4 end.
A layered frame's records concatenate into one HTJ2K codestream; layer 0 alone decodes at
1/2^skipres resolution. References: `lxs.py`, and `workflow/stream.rs` in Gear Comp.

A reader takes at most 100 000 frames of 16 384 pixels a side, in 8 to 16-bit codes.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). Copyright 2026 Gear Productions.
