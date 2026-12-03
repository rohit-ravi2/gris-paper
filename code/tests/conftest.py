"""Suite-wide: single-threaded BLAS so replays are bit-reproducible (see movement_law/cli.py)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
