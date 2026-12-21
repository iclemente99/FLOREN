#------------------------------------------------------------------------------
# GloScope sample embedding (R library from envs/r; CPU only).
#
#   Rscript run_gloscope.R <out>            (run_benchmark.py calls it for you)
#
# Settings of the published runs:
#   cell space = the input's cell PCA (obsm['X_pca'], e.g. Harmony-corrected, from --pca), first N_PCS
#   dims; without one: normalised counts (layers['logcounts'], from --normalized) -> top 2000 genes by
#   variance -> PCA 50 (irlba, centred, not scaled)
#   -> GloScope::gloscope() with its defaults (GMM densities, KL
#   divergence) -> sample x sample divergence -> MASS::isoMDS(k = 2) (what GloScope::plotMDS does)
#   embedding = the 2 MDS coordinates. GloScope does not use batch or disease labels.
# Environment variables: N_CORES (default 1), SEED (0), N_PCS (50), N_HVG (2000)
#
# Outputs: <out>/methods/GloScope/gmm_divergence.csv, <out>/embeddings/GloScope.csv
#------------------------------------------------------------------------------
suppressPackageStartupMessages({ library(GloScope); library(Matrix); library(rhdf5); library(BiocParallel) })
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: Rscript run_gloscope.R <benchmark output folder>")
out <- args[1]
script_dir <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(script_dir, "read_h5ad.R"))

env_int <- function(k, d) { v <- Sys.getenv(k, ""); if (nzchar(v)) as.integer(v) else d }
N_CORES <- max(1L, env_int("N_CORES", 1L)); SEED <- env_int("SEED", 0L)
N_PCS <- env_int("N_PCS", 50L); N_HVG <- env_int("N_HVG", 2000L)
pdf(NULL)

cells <- file.path(out, "input", "cells.h5ad")
work <- file.path(out, "methods", "GloScope"); dir.create(work, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out, "embeddings"), showWarnings = FALSE)

cat("Reading", cells, "\n")
sample_ids <- read_obs_column(cells, "bench_sample")
donor_ids <- sort(unique(sample_ids))
if (has_obsm(cells, "X_pca")) {
  emb <- read_obsm(cells, "X_pca")
  emb <- emb[, seq_len(min(N_PCS, ncol(emb))), drop = FALSE]
  cat(sprintf("Cell space: input obsm['X_pca'], %d cells x %d dims, %d samples\n", nrow(emb), ncol(emb),
              length(donor_ids)))
} else {
  X <- as(read_layer_csr(cells, "logcounts"), "CsparseMatrix")   # normalised counts
  cat(sprintf("Cell space: PCA of layers['logcounts'], %d cells x %d genes, %d samples\n", nrow(X), ncol(X),
              length(donor_ids)))
  if (ncol(X) > N_HVG) {   # top-N variance genes
    mu <- Matrix::colMeans(X); X2 <- X; X2@x <- X2@x^2
    v <- Matrix::colMeans(X2) - mu^2; rm(X2)
    X <- X[, order(v, decreasing = TRUE)[seq_len(N_HVG)]]
  }
  set.seed(SEED)
  pca <- irlba::prcomp_irlba(X, n = N_PCS, center = TRUE, scale. = FALSE)
  emb <- pca$x[, seq_len(N_PCS), drop = FALSE]
  rm(X); invisible(gc())
}

bp <- if (N_CORES <= 1L) SerialParam() else MulticoreParam(workers = N_CORES, RNGseed = SEED)
gl_args <- list(emb, sample_ids)
if ("BPPARAM" %in% names(formals(GloScope::gloscope))) gl_args$BPPARAM <- bp
set.seed(SEED)
t0 <- Sys.time()
div <- as.matrix(do.call(GloScope::gloscope, gl_args))
cat(sprintf("GloScope divergence %dx%d in %.0fs\n", nrow(div), ncol(div),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))
if (any(!is.finite(div))) stop("divergence matrix has non-finite entries (failed density fits?)")
div <- div[donor_ids, donor_ids]
write.csv(div, file.path(work, "gmm_divergence.csv"))

fit <- MASS::isoMDS(div, k = 2, trace = FALSE)
pts <- fit$points; colnames(pts) <- c("Coordinate1", "Coordinate2")
write.csv(data.frame(bench_sample = rownames(div), pts, check.names = FALSE),
          file.path(out, "embeddings", "GloScope.csv"), row.names = FALSE)
cat(sprintf("[GloScope] %d samples x 2 (isoMDS stress %.2f)\n", nrow(pts), fit$stress))
