# Installs everything run_gloscope.R and run_scfeatures.R need into one R library.
#
#   R_LIBS_USER=<benchmarking>/envs/r/Rlib Rscript envs/r/install_r_pkgs.R
#
# Pinned by Bioconductor release: R 4.5.x + Bioconductor 3.21 gives the versions used on HPC
#   GloScope 1.6.0, scFeatures 1.8.0, GSVA 2.2.1, rhdf5 2.52.1, BiocParallel 1.42.2,
#   irlba 2.3.7, mclust 6.1.3, FNN 1.1.4.1, msigdbr 26.1.1 (Seurat 5.6.0 was pulled in by scFeatures).
# Needs internet. Seurat and friends compile from source: 30-60+ min the first time.
# Run it as a FILE (some container Rscript wrappers break `Rscript -e '...'`).

lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib)) stop("R_LIBS_USER is not set")
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))
options(Ncpus = 4L, timeout = 1200L, repos = c(CRAN = "https://cloud.r-project.org"))

if (getRversion() < "4.5.0")
  warning("R ", getRversion(), ": the pinned versions come from R 4.5 / Bioconductor 3.21")
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager", lib = lib)
BiocManager::install(version = "3.21", ask = FALSE, update = FALSE)
cat(R.version.string, "| Bioconductor", as.character(BiocManager::version()), "\n")

have <- function(p) requireNamespace(p, quietly = TRUE)
want <- c("Matrix", "MASS", "rhdf5", "BiocParallel", "irlba", "mclust", "FNN", "peakRAM",
          "msigdbr", "jsonlite", "remotes", "GloScope", "scFeatures")
miss <- want[!vapply(want, have, logical(1))]
cat("Installing:", if (length(miss)) paste(miss, collapse = ", ") else "nothing", "\n")
if (length(miss)) BiocManager::install(miss, ask = FALSE, update = FALSE, lib = lib)

# msigdbr >= 10 keeps the gene sets in a data package that is not on CRAN (scFeatures pathway_* types)
hallmark <- function() tryCatch(msigdbr::msigdbr(species = "Homo sapiens", collection = "H"),
                                error = function(e) msigdbr::msigdbr(species = "Homo sapiens", category = "H"))
if (inherits(try(hallmark(), silent = TRUE), "try-error")) {
  for (pk in c("msigdbdf", "msigdbrdata"))
    try(install.packages(pk, lib = lib, repos = c("https://igordot.r-universe.dev", getOption("repos"))),
        silent = TRUE)
}

need <- c(want, "GSVA", "Seurat")
ok <- vapply(need, have, logical(1))
for (p in need) cat(sprintf("%-14s %s\n", p, if (ok[[p]]) as.character(packageVersion(p)) else "MISSING"))
if (!all(ok[c("GloScope", "scFeatures", "rhdf5", "Matrix", "MASS")]))
  stop("Missing packages: ", paste(need[!ok], collapse = ", "))
if (inherits(try(hallmark(), silent = TRUE), "try-error"))
  cat("WARNING: msigdbr hallmark sets unavailable -> scFeatures pathway_* feature types will be skipped.\n")
cat("R environment ready in", lib, "\n")
