# Minimal h5ad reader shared by run_gloscope.R and run_scfeatures.R (rhdf5 only, no Python).
# Reads one CSR matrix (a layer) as a cells x genes dgCMatrix, plus requested obs columns.

read_obs_column <- function(path, col) {
  node <- paste0("/obs/", col)
  info <- rhdf5::h5ls(path, recursive = TRUE)
  is_group <- any(info$group == node)
  if (is_group) {                                   # anndata >= 0.8 categorical
    codes <- as.integer(rhdf5::h5read(path, paste0(node, "/codes")))
    cats  <- as.character(rhdf5::h5read(path, paste0(node, "/categories")))
    out <- rep(NA_character_, length(codes))
    ok <- codes >= 0
    out[ok] <- cats[codes[ok] + 1L]
    return(out)
  }
  as.character(rhdf5::h5read(path, node))
}

read_obs_names <- function(path) {
  key <- tryCatch(rhdf5::h5readAttributes(path, "/obs")[["_index"]], error = function(e) "_index")
  as.character(rhdf5::h5read(path, paste0("/obs/", key)))
}

read_var_names <- function(path) {
  key <- tryCatch(rhdf5::h5readAttributes(path, "/var")[["_index"]], error = function(e) "_index")
  as.character(rhdf5::h5read(path, paste0("/var/", key)))
}

has_obsm <- function(path, key) {
  info <- rhdf5::h5ls(path, recursive = TRUE)
  any(info$group == "/obsm" & info$name == key)
}

read_obsm <- function(path, key) {               # dense cells x dims matrix
  m <- rhdf5::h5read(path, paste0("/obsm/", key))
  t(m)                                           # rhdf5 returns the transpose of the numpy array
}

read_layer_csr <- function(path, layer) {
  node <- paste0("/layers/", layer)
  shape <- as.integer(rhdf5::h5readAttributes(path, node)[["shape"]])
  data    <- as.numeric(rhdf5::h5read(path, paste0(node, "/data")))
  indices <- as.integer(rhdf5::h5read(path, paste0(node, "/indices")))
  indptr  <- as.integer(rhdf5::h5read(path, paste0(node, "/indptr")))
  # CSR (cells x genes) == CSC of the transpose: build genes x cells, then transpose
  m <- Matrix::sparseMatrix(i = indices + 1L, p = indptr, x = data, dims = rev(shape), index1 = TRUE)
  Matrix::t(m)                                      # cells x genes, dgCMatrix
}
