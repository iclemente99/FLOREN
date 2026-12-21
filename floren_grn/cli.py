"""Command line: infer one FLOREN gene-gene network per sample from an h5ad file.

    floren-grn --h5ad data.h5ad --sample patient_id --out results/
    python infer_grn.py --h5ad data.h5ad --sample patient_id --out results/      (without installing)
"""
import argparse


def build_parser():
    ap = argparse.ArgumentParser(prog="floren-grn", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    io = ap.add_argument_group("input / output")
    io.add_argument("--h5ad", required=True, help="AnnData file (cells x genes)")
    io.add_argument("--sample", required=True, help="obs column with the sample / patient id (one network each)")
    io.add_argument("--out", required=True, help="output folder")
    io.add_argument("--layer", default="auto",
                    help="log-normalised expression: a layer name or 'X' (default: layers['logcounts'] if present, else X)")
    io.add_argument("--pca", default="auto",
                    help="obsm key of a cell embedding used to build metacells, e.g. X_pca or X_pca_harmony "
                         "(default: X_pca if present; 'none' = PCA of each sample's expression)")
    io.add_argument("--var-subset", default=None,
                    help="boolean var column to keep only some genes, e.g. highly_variable")
    io.add_argument("--samples", nargs="+", default=None, help="only these samples (default: all)")
    pk = ap.add_argument_group("prior knowledge")
    pk.add_argument("--prior", default=None,
                    help="edge list csv(.gz) with gene_a, gene_b, score [symbol_a, symbol_b] "
                         "(default: the bundled FLOREN InnateDB + STRING table; 'none' = no prior)")
    pk.add_argument("--gene-key", default=None,
                    help="var column with Ensembl ids or symbols to match the prior "
                         "(default: best of var_names, gene_ids, feature_name, ...)")
    em = ap.add_argument_group("gene embeddings")
    em.add_argument("--embedding", choices=["ae", "expression"], default="ae",
                    help="ae = FLOREN gene autoencoder (default); expression = each gene's expression across the sample's cells")
    em.add_argument("--latent-dim", type=int, default=256, help="autoencoder bottleneck (default 256)")
    em.add_argument("--epochs", type=int, default=1000, help="autoencoder epochs (default 1000)")
    em.add_argument("--ae-cells", type=int, default=None,
                    help="train the autoencoder on this many random cells (its input width = number of cells)")
    em.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    bayes = ap.add_argument_group("Bayesian edge posterior")
    bayes.add_argument("--pi-base", type=float, default=0.03, help="prior edge probability without PK support")
    bayes.add_argument("--pi-max", type=float, default=0.5, help="prior edge probability with full PK support")
    bayes.add_argument("--cutoff", type=float, default=0.7, help="posterior cutoff for data-driven edges")
    bayes.add_argument("--n-perm", type=int, default=3, help="permutations for the null distribution")
    bayes.add_argument("--min-meta-frac", type=float, default=0.1,
                       help="genes detected in fewer metacells than this fraction carry no evidence (BF = 1)")
    bayes.add_argument("--cells-per-metacell", type=int, default=20)
    bayes.add_argument("--association", choices=["pearson", "dcor"], default="pearson",
                       help="pearson (default) or distance correlation (slow; needs the dcor package)")
    ex = ap.add_argument_group("extra outputs")
    ex.add_argument("--save-matrices", action="store_true",
                    help="also write dense genes x genes association / posterior / log_bf csv per sample (large)")
    ex.add_argument("--save-embeddings", action="store_true", help="also write each sample's gene embeddings")
    ex.add_argument("--seed", type=int, default=42)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    import anndata as ad
    from .pipeline import run

    print(f"reading {args.h5ad}", flush=True)
    adata = ad.read_h5ad(args.h5ad)
    if args.var_subset:
        if args.var_subset not in adata.var:
            raise SystemExit(f"--var-subset {args.var_subset!r} is not a var column")
        adata = adata[:, adata.var[args.var_subset].astype(bool).values].copy()
    run(adata, args.sample, args.out, layer=args.layer, pca_key=args.pca, prior_path=args.prior,
        gene_key=args.gene_key, embedding=args.embedding, latent_dim=args.latent_dim, epochs=args.epochs,
        ae_cells=args.ae_cells, device=args.device, pi_base=args.pi_base, pi_max=args.pi_max,
        cutoff=args.cutoff, n_perm=args.n_perm, min_meta_frac=args.min_meta_frac,
        cells_per_metacell=args.cells_per_metacell, association=args.association, samples=args.samples,
        save_matrices=args.save_matrices, save_embeddings=args.save_embeddings, seed=args.seed)


if __name__ == "__main__":
    main()
