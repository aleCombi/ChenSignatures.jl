"""Cases: concrete instances of an operation, expanded from a suite file.

A suite is TOML. Each operation has a ``base`` case, a ``sweep`` table whose
axes vary one at a time around the base, and optional hand-picked ``case``
entries that override the base. ``modes``, ``dtypes`` and ``devices`` are lists
in the base (or a case) and every combination of them is run.

A case's id is built from its parameters only, so adding a case never renames
another one and results stay comparable across runs.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .ops import DEVICES, DTYPES, MODES, OPERATIONS

_LISTS = {"modes": ["forward"], "dtypes": ["Float64"], "devices": ["cpu"]}


@dataclass(frozen=True)
class Case:
    op: str
    params: dict = field(hash=False)
    mode: str
    dtype: str
    device: str
    label: str = ""

    @property
    def id(self) -> str:
        p = "/".join(f"{k}={self.params[k]}" for k in OPERATIONS[self.op].params)
        return f"{self.op}/{p}/{self.mode}/{self.dtype}/{self.device}"


def _variants(op: str, spec: dict, label: str = "") -> list[Case]:
    operation = OPERATIONS[op]
    missing = [k for k in operation.params if k not in spec]
    if missing:
        raise ValueError(f"{op}: case {spec} is missing {missing}")
    unknown = set(spec) - set(operation.params) - set(_LISTS) - {"name"}
    if unknown:
        raise ValueError(f"{op}: unknown keys {sorted(unknown)}")
    params = {k: spec[k] for k in operation.params}
    lists = {k: spec.get(k, default) for k, default in _LISTS.items()}
    for mode in lists["modes"]:
        if mode not in MODES:
            raise ValueError(f"{op}: unknown mode {mode!r}")
    for dtype in lists["dtypes"]:
        if dtype not in DTYPES:
            raise ValueError(f"{op}: unknown dtype {dtype!r}")
    for device in lists["devices"]:
        if device not in DEVICES:
            raise ValueError(f"{op}: unknown device {device!r}")
    return [
        Case(op, params, mode, dtype, device, label)
        for mode in lists["modes"]
        for dtype in lists["dtypes"]
        for device in lists["devices"]
    ]


def expand(suite: dict) -> list[Case]:
    """All cases of a parsed suite, in order, without duplicates."""
    cases: list[Case] = []
    for op, spec in suite.items():
        if op not in OPERATIONS:
            raise ValueError(f"unknown operation {op!r}; known: {sorted(OPERATIONS)}")
        base = spec.get("base")
        if base is None:
            raise ValueError(f"{op}: a suite needs a [{op}.base] table")
        cases += _variants(op, base, "base")
        for axis, values in spec.get("sweep", {}).items():
            if axis not in OPERATIONS[op].params:
                raise ValueError(f"{op}: cannot sweep {axis!r}")
            for v in values:
                cases += _variants(op, {**base, axis: v}, f"sweep {axis}")
        for extra in spec.get("case", []):
            cases += _variants(op, {**base, **extra}, extra.get("name", ""))
    seen, unique = set(), []
    for c in cases:
        if c.id not in seen:
            seen.add(c.id)
            unique.append(c)
    return unique


def load(path: str | Path) -> list[Case]:
    with open(path, "rb") as f:
        return expand(tomllib.load(f))
