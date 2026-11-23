#!/usr/bin/env python3
"""Pack directories into uncompressed ZIP archives to save inodes on shared scratch.

Every directory matching one of the glob patterns (relative to ROOT) is written to
`<dir>.zip` with member names relative to that directory, verified (CRC check, file
count and sizes), and only then deleted. Images are already compressed (PNG/JPG), so
members are stored without compression: bytes are identical and reads stay fast.

The class scratch quota (~1M files) is shared by the whole class, which is why the
datasets are kept as a few hundred archives instead of ~100k loose files.

Examples:
  python tools/pack_dirs.py DATA/argoverse 'rectified_stereo_images_v1.1/*/*' 'disparity_maps_v1.1/*/*'
  python tools/pack_dirs.py DATA/dsec/train '*/disparity/image'
  python tools/pack_dirs.py ROOT 'pattern' --dry-run
"""
import argparse
import glob
import os
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed


def list_files(directory):
    """Return (relative_path, size) for every regular file under directory, sorted."""
    entries = []
    for dirpath, _, filenames in os.walk(directory):
        for name in filenames:
            path = os.path.join(dirpath, name)
            entries.append((os.path.relpath(path, directory), os.path.getsize(path)))
    entries.sort()
    return entries


def pack_one(directory, keep_source=False):
    """Pack one directory into <directory>.zip; return a one-line status message."""
    directory = directory.rstrip("/")
    archive = directory + ".zip"
    if os.path.exists(archive) and not os.path.exists(directory):
        return f"skip  {archive} (already packed)"

    files = list_files(directory)
    if not files:
        return f"skip  {directory} (empty)"

    tmp = archive + ".part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for rel, _ in files:
            zf.write(os.path.join(directory, rel), arcname=rel)

    # Verify before deleting anything.
    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC check failed for {bad} in {tmp}")
        packed = sorted((i.filename, i.file_size) for i in zf.infolist())
    if packed != files:
        raise RuntimeError(f"Archive contents do not match source directory: {tmp}")

    os.replace(tmp, archive)
    if not keep_source:
        shutil.rmtree(directory)
    total = sum(size for _, size in files)
    return f"ok    {archive} ({len(files)} files, {total / 1e9:.2f} GB)"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="Base directory the patterns are relative to")
    parser.add_argument("patterns", nargs="+", help="Glob(s) selecting directories to pack")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-source", action="store_true", help="Do not delete packed dirs")
    parser.add_argument("--dry-run", action="store_true", help="Only list what would be packed")
    args = parser.parse_args()

    targets = sorted({d for pat in args.patterns
                      for d in glob.glob(os.path.join(args.root, pat)) if os.path.isdir(d)})
    print(f"[pack] {len(targets)} directories to pack under {args.root}", flush=True)
    if args.dry_run:
        for d in targets:
            print(f"  {d}")
        return

    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(pack_one, d, args.keep_source): d for d in targets}
        for fut in as_completed(futures):
            try:
                print(f"[pack] {fut.result()}", flush=True)
            except Exception as exc:  # noqa: BLE001 - report and continue with other dirs
                failures += 1
                print(f"[pack] FAIL  {futures[fut]}: {exc}", file=sys.stderr, flush=True)
    if failures:
        sys.exit(f"[pack] {failures} directories failed; their sources were left in place")


if __name__ == "__main__":
    main()
