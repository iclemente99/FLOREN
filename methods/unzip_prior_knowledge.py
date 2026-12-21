"""Unpack FLOREN's prior-knowledge table (standard library only; setup_envs.sh calls it).

    python unzip_prior_knowledge.py <FLOREN clone>

<FLOREN>/data/Prior_Knowledge_PRECISEADS_compI_compII.zip holds one inner zip that holds one csv;
the csv is written to <FLOREN>/data/Prior_Knowledge_PRECISEADS.csv (same as the FLOREN README, step 3).
"""
import io
import shutil
import sys
import zipfile
from pathlib import Path

data = Path(sys.argv[1]) / "data"
out = data / "Prior_Knowledge_PRECISEADS.csv"
if out.exists():
    print(f"[skip] {out} exists")
    sys.exit(0)
with zipfile.ZipFile(data / "Prior_Knowledge_PRECISEADS_compI_compII.zip") as outer:
    inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
    with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
        csv_name = next(n for n in inner.namelist() if n.endswith(".csv"))
        tmp = out.with_suffix(".csv.part")
        with inner.open(csv_name) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
tmp.replace(out)
print(f"prior knowledge -> {out} ({out.stat().st_size / 1e9:.2f} GB)")
