#------------------------------------------------------------------------------
# scFeatures sample features (R library from envs/r; CPU only; needs a cell-type column).
#
#   Rscript run_scfeatures.R <out>          (run_benchmark.py calls it for you)
#
# Settings of the published runs:
#   raw counts -> library size 1e4 + log1p -> scFeatures(type = "scrna", species = "Homo sapiens")
#   one call per feature type (a failing type is logged and skipped), the 13 scRNA types:
#     proportion_raw, proportion_logit, proportion_ratio, gene_mean_celltype, gene_prop_celltype,
#     gene_cor_celltype, pathway_gsva, pathway_mean, pathway_prop, CCI,
#     gene_mean_aggregated, gene_prop_aggregated, gene_cor_aggregated
#   cells with a missing cell type are dropped; all successful matrices are concatenated
#   (columns <type>__<feature>). The metrics step z-scores the features and keeps <= 50 PCs.
#   scFeatures does not use batch or disease labels.
# Environment variables: N_CORES (default 1), SEED (0), FEATURE_TYPES (comma list), SPECIES
#
# Outputs: <out>/methods/scFeatures/feature_types.csv, <out>/embeddings/scFeatures.csv
#------------------------------------------------------------------------------
suppressPackageStartupMessages({ library(scFeatures); library(Matrix); library(rhdf5); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: Rscript run_scfeatures.R <benchmark output folder>")
out <- args[1]
script_dir <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(script_dir, "read_h5ad.R"))

env_chr <- function(k, d) { v <- Sys.getenv(k, ""); if (nzchar(v)) v else d }
N_CORES <- max(1L, as.integer(env_chr("N_CORES", "1")))
RNGkind("L'Ecuyer-CMRG"); set.seed(as.integer(env_chr("SEED", "0")))
SPECIES <- env_chr("SPECIES", "Homo sapiens")
ALL_TYPES <- c("proportion_raw", "proportion_logit", "proportion_ratio",
               "gene_mean_celltype", "gene_prop_celltype", "gene_cor_celltype",
               "pathway_gsva", "pathway_mean", "pathway_prop", "CCI",
               "gene_mean_aggregated", "gene_prop_aggregated", "gene_cor_aggregated")
TYPES <- trimws(strsplit(env_chr("FEATURE_TYPES", paste(ALL_TYPES, collapse = ",")), ",")[[1]])

cfg <- jsonlite::fromJSON(file.path(out, "input", "config.json"))
if (is.null(cfg$celltype) || !nzchar(cfg$celltype)) stop("scFeatures needs --celltype")
cells <- file.path(out, "input", "cells.h5ad")
work <- file.path(out, "methods", "scFeatures"); dir.create(work, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out, "embeddings"), showWarnings = FALSE)

X <- read_layer_csr(cells, "raw_counts")
colnames(X) <- read_var_names(cells)
sample_ids <- read_obs_column(cells, "bench_sample")
ct <- read_obs_column(cells, cfg$celltype)
keep <- !is.na(ct) & ct != "" & ct != "nan"
if (any(!keep)) cat(sprintf("Dropping %d cells with no '%s'\n", sum(!keep), cfg$celltype))
X <- X[keep, , drop = FALSE]; sample_ids <- sample_ids[keep]; ct <- ct[keep]
donor_ids <- sort(unique(sample_ids))
# scFeatures builds feature names from cell-type labels: use safe integer-like labels
ct_levels <- sort(unique(ct)); ct_safe <- paste0("ct", seq_along(ct_levels))
write.csv(data.frame(cell_type = ct_levels, scfeatures_label = ct_safe), file.path(work, "celltype_map.csv"),
          row.names = FALSE)
ct <- ct_safe[match(ct, ct_levels)]

X <- as(X, "CsparseMatrix")
rs <- Matrix::rowSums(X); rs[rs == 0] <- 1
X@x <- log1p(X@x / rs[X@i + 1L] * 1e4)
X_t <- Matrix::t(X); rm(X); invisible(gc())             # genes x cells, as scFeatures expects
cat(sprintf("%d genes x %d cells, %d samples, %d cell types\n", nrow(X_t), ncol(X_t), length(donor_ids),
            length(ct_levels)))

feats <- list(); log_rows <- list()
for (ft in TYPES) {
  t0 <- Sys.time()
  res <- tryCatch(scFeatures::scFeatures(data = X_t, sample = sample_ids, celltype = ct,
                                         feature_types = ft, type = "scrna",
                                         ncores = N_CORES, species = SPECIES),
                  error = function(e) e)
  secs <- round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)
  if (inherits(res, "error")) {
    cat(sprintf("  %-22s FAILED (%ss): %s\n", ft, secs, conditionMessage(res)))
    log_rows[[ft]] <- data.frame(feature_type = ft, status = "failed", seconds = secs,
                                 error = substr(conditionMessage(res), 1, 300))
    next
  }
  m <- as.matrix(if (!is.null(res[[ft]])) res[[ft]] else res[[1]])
  m <- m[match(donor_ids, rownames(m)), , drop = FALSE]; rownames(m) <- donor_ids
  colnames(m) <- paste0(ft, "__", colnames(m))
  feats[[ft]] <- m
  cat(sprintf("  %-22s ok (%ss): %d features\n", ft, secs, ncol(m)))
  log_rows[[ft]] <- data.frame(feature_type = ft, status = "ok", seconds = secs, error = NA)
}
write.csv(do.call(rbind, log_rows), file.path(work, "feature_types.csv"), row.names = FALSE)
if (!length(feats)) stop("every scFeatures feature type failed")
all_f <- do.call(cbind, feats)
write.csv(data.frame(bench_sample = donor_ids, all_f, check.names = FALSE),
          file.path(out, "embeddings", "scFeatures.csv"), row.names = FALSE)
cat(sprintf("[scFeatures] %d samples x %d features (%d types ok)\n", nrow(all_f), ncol(all_f), length(feats)))
