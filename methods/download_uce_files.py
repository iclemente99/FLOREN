"""Parallel, resumable download of the UCE 33-layer model files from figshare.

figshare throttles each connection (~100-250 KB/s here), so files are fetched as
many byte-range chunks in parallel and written in place. Finished chunks are
recorded in <file>.chunks.json, so the script can be re-run after interruption.
Bytes already present from a plain sequential download are kept.

Usage:  python download_uce_files.py --dest <PULSAR>/external/UCE/model_files [--workers 16]
(setup_envs.sh calls it for you.)
"""
import argparse
import json
import tarfile
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

DEST = None  # set from --dest
FILES = {  # figshare file id -> (name, bytes)
    42706555: ("species_offsets.pkl", 139),
    42706558: ("species_chrom.csv", 4097781),
    42706585: ("all_tokens.torch", 2979205876),
    42715213: ("protein_embeddings.tar.gz", 2735410523),
    43423236: ("33l_8ep_1024t_1280.torch", 5686283829),
}
CHUNK = 32 * 1024 * 1024
# figshare API endpoint: redirects to a short-lived signed storage URL; ndownloader.figshare.com now
# answers scripted requests with 403
URL = "https://api.figshare.com/v2/file/download/{}"

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=16)
parser.add_argument("--dest", required=True, help="UCE model_files folder (external/UCE/model_files)")
args = parser.parse_args()
DEST = Path(args.dest)
DEST.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


def fetch(fid, path, start, end, state_path, done):
    for attempt in range(20):
        try:
            r = requests.get(URL.format(fid), headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            r.raise_for_status()
            data = r.content
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            with lock:
                with open(path, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                done.add(start)
                state_path.write_text(json.dumps(sorted(done)))
            return end - start + 1
        except Exception as e:  # retry on throttling (403/429) / network errors, with a growing pause
            last = e
            time.sleep(min(120, 5 * 2 ** min(attempt, 5)))
    raise RuntimeError(f"chunk {start} of {path.name} failed: {last}")


jobs = []
for fid, (name, size) in FILES.items():
    path, state = DEST / name, DEST / f"{name}.chunks.json"
    if path.exists() and path.stat().st_size == size and not state.exists():
        print(f"ok   {name}")
        continue
    done = set(json.loads(state.read_text())) if state.exists() else set()
    if not state.exists() and path.exists():  # keep a partial sequential download
        have = path.stat().st_size // CHUNK * CHUNK
        done = set(range(0, have, CHUNK))
    if not path.exists():
        path.touch()
    with open(path, "r+b") as f:  # pre-allocate
        f.truncate(size)
    state.write_text(json.dumps(sorted(done)))
    todo = [s for s in range(0, size, CHUNK) if s not in done]
    print(f"get  {name}: {len(todo)} chunks left ({len(done)} already done)")
    jobs += [(fid, path, s, min(s + CHUNK, size) - 1, state, done) for s in todo]

total = sum(j[3] - j[2] + 1 for j in jobs)
got, failed = 0, []
with ThreadPoolExecutor(args.workers) as pool:
    for fut in as_completed([pool.submit(fetch, *j) for j in jobs]):
        try:
            got += fut.result()
        except RuntimeError as e:  # keep going; the chunk is retried on the next run
            failed.append(str(e))
            continue
        print(f"{got / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
if failed:
    print(f"{len(failed)} chunk(s) failed (figshare throttling?), e.g. {failed[0]}\n"
          f"Re-run the same command (or setup_envs.sh pulsar) to fetch only the missing chunks; "
          f"--workers 4 is gentler on figshare.", flush=True)
    sys.exit(1)

for fid, (name, size) in FILES.items():
    path, state = DEST / name, DEST / f"{name}.chunks.json"
    assert path.stat().st_size == size, name
    state.unlink(missing_ok=True)
if not (DEST / "protein_embeddings").is_dir():
    with tarfile.open(DEST / "protein_embeddings.tar.gz") as tar:
        tar.extractall(DEST)
print("UCE model files ready in", DEST)
