"""FLOREN-grn: per-sample gene-gene networks from single-cell data (Bayesian prior-knowledge posterior)."""
__version__ = "1.0.0"

from .infer import infer_sample  # noqa: F401
from .prior import align_prior, load_prior  # noqa: F401
