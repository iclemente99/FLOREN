################################################################
#
# ADD LOGCOUNTS LAYER TO SIMULATION FILES
#
# The FLOREN simulator writes only raw counts to adata.X (no
# log-normalized layer). floren_input.py / floren_training.py both
# default to reading a layer called 'logcounts' (--count_layer).
# This script backfills that layer with standard CP10K + log1p
# normalization, computed from the raw counts in adata.X, for every
# simulation file in a directory (excluding "*_donors.h5ad" files).
#
# adata.X (raw counts) is left untouched, so floren_training.py's
# raw-count auto-detection (--min_count thresholding) keeps working.
#
# Usage:
#   python add_logcounts.py --sim_dir /path/to/simulations --out_dir /path/to/simulations_norm
#   python add_logcounts.py --sim_dir /path/to/simulations --in_place   # overwrites originals
#
################################################################

import argparse
import glob
import os
import sys

import scanpy as sc


def add_logcounts(adata, layer_name="logcounts", target_sum=1e4):
    """Add a CP10K + log1p layer to *adata*, computed from adata.X.

    Only adata.X is duplicated (into the new layer) — the rest of the
    AnnData object (obs, var, obsm, uns, ...) is not copied, which keeps
    memory overhead low for large simulation files.
    """
    adata.layers[layer_name] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=target_sum, layer=layer_name)
    sc.pp.log1p(adata, layer=layer_name)
    return adata


def main():
    p = argparse.ArgumentParser(
        description="Add a log-normalized 'logcounts' layer to FLOREN simulation .h5ad files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--sim_dir", required=True,
                    help="Folder containing the *.h5ad simulation files")
    p.add_argument("--out_dir", default=None,
                    help="Folder to write updated .h5ad files to (created if missing). "
                         "Mutually exclusive with --in_place.")
    p.add_argument("--in_place", action="store_true",
                    help="Overwrite the original files instead of writing to --out_dir.")
    p.add_argument("--layer_name", default="logcounts",
                    help="Name of the layer to create (default: logcounts)")
    p.add_argument("--target_sum", type=float, default=1e4,
                    help="Target sum for normalize_total (default: 1e4, i.e. CP10K)")
    p.add_argument("--overwrite", action="store_true",
                    help="Redo files even if the output already exists / layer already present")
    args = p.parse_args()

    if args.in_place and args.out_dir:
        sys.exit("Use either --out_dir or --in_place, not both.")
    if not args.in_place and args.out_dir is None:
        sys.exit("Specify either --out_dir <path> or --in_place.")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.sim_dir, "*.h5ad")))
    files = [f for f in files if "_donors" not in os.path.basename(f)]

    if not files:
        sys.exit(f"No non-donor .h5ad files found in {args.sim_dir}")

    print(f"Found {len(files)} simulation file(s) to process (donor files excluded).")

    for f in files:
        basename = os.path.basename(f)
        out_path = f if args.in_place else os.path.join(args.out_dir, basename)

        if not args.in_place and os.path.exists(out_path) and not args.overwrite:
            print(f"  [skip] {basename}: output already exists at {out_path} (use --overwrite to redo)")
            continue

        print(f"  Processing {basename} ...")
        adata = sc.read_h5ad(f)

        if args.layer_name in adata.layers and not args.overwrite:
            print(f"    '{args.layer_name}' already present, skipping normalization for this file")
        else:
            add_logcounts(adata, layer_name=args.layer_name, target_sum=args.target_sum)
            print(f"    Added layer '{args.layer_name}' (shape {adata.layers[args.layer_name].shape})")

        adata.write_h5ad(out_path)
        print(f"    Saved -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
