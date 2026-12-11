"""model.safetensors.index.json of a Flash-family checkpoint, rebuilt from the files it holds.

The engine scans every top-level *.safetensors of the directory; the server resolves model.visual.* through the index
(server/vision.py). Earlier writers left stale indexes in the official checkpoints: the Qwen4 builders linked
checkpoint A's index (A-KF / A-INT6 / A-NF4 / B miss their expert tensors and list entries no file holds), and
convert_flash_next.py indexed linked calibrated expert files only when their stats said "gptq" (they say "linked");
Flash-Next D2 / 1.3.4 miss the 128 ngram_q8 shards. `rebuild` lists every tensor of every top-level *.safetensors
(links followed; converter assets qengine_*.safetensors are not checkpoint files and stay out) and keeps no entry that
points nowhere; a name held by several files (the MTP pair: duplicates must be byte-identical, docs/formats.md) keeps
the old index's file when that file holds it, else the first file by name.
"""
import json
import os

from .st import FormatError, read_header, tensor_files

NAME = "model.safetensors.index.json"


def rebuild(d, old=None):
    """(weight_map, stats) for directory d; old: the current weight_map (or None: read d's index if present)"""
    if old is None:
        p = os.path.join(d, NAME)
        old = {}
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    old = json.load(f).get("weight_map") or {}
            except (OSError, ValueError):
                old = {}
    held = {}
    for fn in tensor_files(d):
        fp = os.path.join(d, fn)
        if not os.path.isfile(fp):  # (a dangling link holds nothing)
            continue
        try:
            h = read_header(fp)[0]
        except (OSError, FormatError) as ex:
            raise ValueError(f"{fp}: {ex}") from None
        for k in h:
            held.setdefault(k, []).append(fn)
    wm = {}
    kept = 0
    for k, f in old.items():  # the old order first, for a small diff
        if k in held and f in held[k]:
            wm[k] = f
            kept += 1
    added = 0
    for k in sorted(held):
        if k not in wm:
            wm[k] = held[k][0]
            added += 1
    moved = sum(1 for k, f in old.items() if k in held and f not in held[k])
    stale = sum(1 for k in old if k not in held)
    return wm, {"tensors": len(wm), "kept": kept, "added": added - moved, "moved": moved, "stale_removed": stale,
                "files": len({f for v in held.values() for f in v})}


def write(path, wm):
    """the index file (atomic); a path that is a symlink is replaced by a file, never written through"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f, indent=1)
    if os.path.islink(path):
        os.remove(path)
    os.replace(tmp, path)


__all__ = ["NAME", "rebuild", "write"]
