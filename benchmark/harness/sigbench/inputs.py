"""Inputs: generated once per case from a fixed seed, shared by every library."""

import hashlib
import zlib
from pathlib import Path

import numpy as np

from .cases import Case
from .ops import DTYPES, OPERATIONS

SEED = 20261215


def _key(case: Case) -> str:
    return "_".join(f"{k}{case.params[k]}" for k in OPERATIONS[case.op].params)


def _rng(case: Case) -> np.random.Generator:
    # The seed depends on the case's parameters, not on its dtype or mode:
    # Float32 and Float64 cases see the same path, rounded.
    return np.random.default_rng([SEED, zlib.crc32(_key(case).encode())])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(case: Case, directory: Path) -> dict[str, Path]:
    """Write the case's inputs as .npy files (C order) and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    arrays = OPERATIONS[case.op].inputs(case.params, _rng(case), DTYPES[case.dtype])
    stem = f"{case.op}_{_key(case)}_{case.dtype}"
    paths = {}
    for name, array in arrays.items():
        path = directory / f"{stem}.{name}.npy"
        if not path.exists():  # each library prepares the same files: write once
            np.save(path, np.ascontiguousarray(array))
        paths[name] = path
    return paths
