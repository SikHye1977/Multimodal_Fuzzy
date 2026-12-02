"""Extract the predeclared finger from Dryad and cache frozen DeepPrint features.

Source archives are read-only. Output is resumable and kept out of Git.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256, write_json, duration

DEFAULT_CACHE = ROOT / "feature_extractors/results/dryad_2d_finger2"
PATTERN = re.compile(r"(\d+)_(\d+)_(\d+)\.(bmp)", re.I)


def parse_name(name):
    match = PATTERN.fullmatch(PurePosixPath(name).name)
    if not match:
        raise ValueError(f"Unrecognized Dryad image: {name}")
    return tuple(map(int, match.groups()[:3]))


def inventory(archive):
    result = subprocess.run(["7z", "l", "-slt", str(archive)], check=True,
                            capture_output=True, text=True)
    entries = []
    for block in result.stdout.split("\n\n"):
        row = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        path = row.get("Path", "")
        if PurePosixPath(path).suffix.lower() != ".bmp":
            continue
        if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError("Unsafe archive member")
        person, finger, capture = parse_name(path)
        if not (1 <= person <= 150 and 1 <= finger <= 10 and 1 <= capture <= 4):
            raise ValueError(path)
        entries.append((person, finger, capture, path))
    if len(entries) != 6000 or len({v[:3] for v in entries}) != 6000:
        raise ValueError("Expected exactly 150 people x 10 fingers x 4 captures")
    return sorted(entries)


def audit_images(directory):
    """Content duplicates must not masquerade as independent captures."""
    rows = json.loads((directory/'manifest.json').read_text())
    groups = defaultdict(list)
    for row in rows:
        source = directory/'source_images'/row['file']
        if sha256(source) != row['sha256']:
            raise ValueError('Extracted source image changed: '+str(source))
        with Image.open(source) as image:
            pixels = np.asarray(image.convert('L'), dtype=np.uint8)
        digest = hashlib.sha256(str(pixels.shape).encode()+pixels.tobytes()).hexdigest()
        groups[digest].append({k: row[k] for k in ('file','person','finger','capture')})
    duplicates = [v for v in groups.values() if len(v)>1]
    if any(len({r['person'] for r in v})>1 for v in duplicates):
        raise ValueError('Cross-person duplicate images require dataset review')
    excluded = sorted({str(row['person']) for group in duplicates for row in group}, key=int)
    report = dict(rule='Exclude whole participants without four pixel-distinct captures for the fixed 3+1 protocol',
                  total_files=len(rows), unique_pixel_images=len(groups), duplicate_groups=duplicates,
                  excluded_people=excluded, manifest_sha256=sha256(directory/'manifest.json'))
    write_json(directory/'duplicate_audit.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path.home()/"Downloads/2D_Database.7z")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--finger-id", type=int, choices=range(1, 11), default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and threads must be positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.threads)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    destination = args.cache_dir/"fingerprint_embeddings.npz"
    from feature_extractors.deepprint_flx.extractor import DeepPrintFlx
    weights = ROOT/"feature_extractors/deepprint_flx/weights/best_model.pyt"
    signature = dict(archive_sha256=sha256(args.archive), checkpoint_sha256=sha256(weights),
                     extractor_sha256=sha256(ROOT/"feature_extractors/deepprint_flx/extractor.py"),
                     finger_id=args.finger_id, ridge_width=3.8, batch_size=args.batch_size,
                     device=args.device, torch=str(torch.__version__))
    # Completed and partial caches must refer to the same sources and preprocessing.
    if (args.cache_dir/"source.json").exists():
        if json.loads((args.cache_dir/"source.json").read_text()) != signature:
            raise ValueError("Cache configuration changed; choose a fresh --cache-dir")
    else:
        write_json(args.cache_dir/"source.json", signature)
    if destination.exists() and (args.cache_dir/"report.json").exists():
        with np.load(destination, allow_pickle=False) as z:
            if z["embeddings"].shape != (600, 512) or len(z["files"]) != 600:
                raise ValueError("Incomplete final cache")
        audit = audit_images(args.cache_dir)
        print(f"Complete cache reused: {destination}; excluded duplicate participants={audit['excluded_people']}", flush=True)
        return
    all_entries = inventory(args.archive)
    entries = [entry for entry in all_entries if entry[1] == args.finger_id]
    write_json(args.cache_dir/"inventory.json", dict(total_images=len(all_entries),
        selected_images=len(entries), people=150, finger_id=args.finger_id,
        selection="One finger per real person, fixed before any feature/performance inspection",
        members=[entry[-1] for entry in entries]))
    images = args.cache_dir/"source_images"
    images.mkdir(exist_ok=True)
    include = args.cache_dir/"archive_members.txt"
    include.write_text("\n".join(entry[-1] for entry in entries)+"\n")
    print("Extracting 600 selected source images; originals are unchanged.", flush=True)
    result = subprocess.run(["7z", "x", str(args.archive), "-aos", f"-o{images}",
                             f"-i@{include}", "-bsp0"], capture_output=True, text=True)
    (args.cache_dir/"extraction.log").write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError("Archive extraction failed; see extraction.log")
    for name in ("README.md", "ReadMe.pdf", "2D_and_3D_Fingerprint_Database_License.pdf"):
        source = args.archive.parent/name
        if source.exists():
            shutil.copyfile(source, args.cache_dir/name)
    chunks = args.cache_dir/"chunks"
    chunks.mkdir(exist_ok=True)
    model = DeepPrintFlx(device=args.device)
    started, processed, manifest, arrays = time.perf_counter(), 0, [], []
    for start in range(0, len(entries), args.batch_size):
        batch = entries[start:start+args.batch_size]
        files = [entry[-1] for entry in batch]
        paths = [images/file for file in files]
        chunk = chunks/f"{start:04d}.npz"
        rows = []
        for entry, path in zip(batch, paths):
            with Image.open(path) as image:
                rows.append(dict(file=entry[-1], person=entry[0], finger=entry[1], capture=entry[2],
                                 width=image.width, height=image.height, mode=image.mode,
                                 sha256=sha256(path)))
        if chunk.exists():
            with np.load(chunk, allow_pickle=False) as z:
                if z["files"].tolist() != files:
                    raise ValueError("Partial cache file order mismatch")
                embedded = z["embeddings"].copy()
        else:
            embedded = model.extract_batch(paths)
            temp = chunk.with_suffix(".tmp.npz")
            np.savez_compressed(temp, embeddings=embedded, files=np.asarray(files))
            temp.replace(chunk)
            processed += len(batch)
        if embedded.shape != (len(files), 512) or not np.isfinite(embedded).all():
            raise ValueError("Invalid feature chunk")
        arrays.append(embedded); manifest.extend(rows)
        elapsed = time.perf_counter()-started
        done = start+len(batch)
        eta = elapsed/processed*(len(entries)-done) if processed else None
        print(f"DeepPrint {done}/600 ({done/6:.1f}%) | {args.device} | elapsed {duration(elapsed)} | ETA {duration(eta)}", flush=True)
        write_json(args.cache_dir/"status.json", dict(state="extracting", done=done, total=600,
                                                     elapsed_seconds=elapsed, eta_seconds=eta))
    combined = np.concatenate(arrays)
    if not np.allclose(np.linalg.norm(combined, axis=1), 1, atol=1e-5):
        raise ValueError("Feature norm check failed")
    temp = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temp, embeddings=combined, files=np.asarray([row["file"] for row in manifest]))
    temp.replace(destination)
    write_json(args.cache_dir/"manifest.json", manifest)
    audit_images(args.cache_dir)
    write_json(args.cache_dir/"report.json", dict(images=600, people=150,
        shapes_modes=dict(Counter(f"{r['width']}x{r['height']}:{r['mode']}" for r in manifest)),
        elapsed_seconds=time.perf_counter()-started, newly_embedded_images=processed,
        timing_scope="Current feature loop only; excludes prior cached inference and archive extraction",
        embedding_sha256=sha256(destination), **signature))
    write_json(args.cache_dir/"status.json", dict(state="complete", done=600, total=600))
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
