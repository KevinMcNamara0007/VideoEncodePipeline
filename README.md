# EWORLD

Entangled world. This folder is the runnable demo for the EHC aerial encode:
objects from YOLOv8x and YOLO-World, deduplicated across frames, each
object's stencil read by Florence-2 on a few of its frames, and the keyframe
vectors in one index. The object layer is `config/object_layer.json`. The
object layer (worker threads), the tracker and the OCR reader run as
concurrent stages; the reader takes an object the moment its track closes.

EHC stays the library. The recipe pipeline lives in this folder and is
native C++: `src/aerial_encode.cpp` (the encode driver) and
`src/aerial_paint.cpp` (the preview), described in `recipe_aerial_overlay.md`.
`./run.sh` builds them and runs them.

## Upload from L3M

For the shared file picker, use [HaloAgent's video setup](https://github.com/KevinMcNamara0007/HaloAgent/blob/main/docs/VIDEO_INGEST.md).
The C++ tools need the streaming video API from EHC `31659fc`. Build them separately from the
server. With current HaloEdge headers the reader uses HaloEdge OCR. The legacy HaloCore
build uses Florence-2. HaloAgent runs each upload with corrections disabled.

## Run

Put 1–5 minute aerial clips in `input/` (`.mp4`, `.mov`, `.mkv`, `.webm`).

```bash
./run.sh
```

That builds `build/` if the binaries are missing (it needs EHC's
`build/libehc_core.a`, OpenCV, Tesseract and nlohmann-json), exports the YOLO
heads to ONNX the first time, encodes `input/` into `out/`, and writes
`output/preview.mp4`: the survivor keyframes with their boxes drawn, each
labelled `class #object_id  TEXT`. `out/objects.jsonl` is the object index.
An object becomes a fact for the appliance only when it is corroborated
(seen on two frames, or once at confidence 0.4 or better; `objects` in the
layer config); a withheld one is painted grey in the preview. What the
heads get wrong, `config/corrections.json` can relabel or drop by object
id, applied at encode so the preview, the index and the lake agree.

Put the clip into the appliance:

```bash
./publish.sh eworld
```

That ingests `out/triples.jsonl` through the appliance's HaloCore front
door (`POST /v1/ingest`) into the native store `/opt/mpl/data/stores/eworld`,
mounted as the pool `eworld`, places `preview.mp4`, `preview.index.json`,
`frames.lsh` and `objects.jsonl` beside its shards under `media/`, checks
the relics and the mount, and asks one question. On the appliance page a
fact that names a frame then plays five frames of the preview from that
frame (recipe section 6). The pool answers to the names in
`config/scope.json` (`camera feed`, `drone`, plus any `--alias`) in a
question's scope prefix: `camera feed: find all people near fuel` runs over
this pool only, so a question the clip cannot answer declines instead of
reading a passage from another corpus. "People near
fuel" means the two are in one frame: the reasoning layer joins the
frames' depicts rows (frames 318 to 320), no new fact needed. Two facts
whose boxes come within half a box of each other in a frame are beside
each other, the strict reading: `person beside tank` is a subject of its
own, shown in the frames where the crew stands at the tank, and the
encoder ships the wordings it goes by (`people beside a tank`, `person
beside the tank`) as the store's aliases.

Build by hand:

```bash
cmake -S . -B build -DEHC_ROOT=/path/to/EHC -DHALOCORE_ROOT=/path/to/HaloCore
cmake --build build -j
```

Query a token the encoder stored:

```bash
../EHC/build/tools/ehc_video_concept_query out truck --filter-matched
../EHC/build/tools/ehc_video_concept_query out ocr:B127 --filter-matched
```

`./run.sh --smoke` builds a 4 second plate with the stencil `B127` when
`input/` is empty, then encodes that. It checks that the toolchain runs.
COCO `yolov8n` will not label that plate as a tank.

## What is still Python

Only `tools/export_onnx.py`: it converts the Ultralytics checkpoints to ONNX
once per checkpoint (it needs `ultralytics`, `onnx`, and CLIP for
YOLO-World). Nothing in the per-clip path runs Python.

The earlier Python tools (the pass-2 HaloCore front-door scripts, the range
catalog, the Higgsfield clip generators, `florence_gap.py`,
`halocore_florence.py`) were removed; they are in commit `c38c477` if one is
needed again (`git show c38c477:pass2_frontdoor.py`).
