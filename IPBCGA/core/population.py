"""Evaluated population and constraint bookkeeping."""
from dataclasses import dataclass, field
from types import MappingProxyType
from collections.abc import Mapping
import numpy as np


@dataclass(frozen=True)
class Population:
    X: np.ndarray
    F: np.ndarray
    G: np.ndarray
    H: np.ndarray
    CV: np.ndarray
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.X)
        for name in ("X", "F", "G", "H", "CV"):
            arr = np.array(getattr(self, name), copy=True)
            if arr.ndim != 2 or len(arr) != n:
                raise ValueError(f"Invalid population field {name}")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        extras = {}
        for key, value in self.metadata.items():
            if key in ("X", "F", "G", "H", "CV", "feasible", "metadata"):
                raise ValueError(f"Reserved population field: {key}")
            arr = np.array(value, copy=True)
            if arr.ndim < 1 or len(arr) != n or arr.dtype.hasobject:
                raise ValueError(f"Metadata {key} needs one non-object array entry per candidate")
            arr.setflags(write=False)
            extras[key] = arr
        object.__setattr__(self, "metadata", MappingProxyType(extras))
        if self.CV.shape[1] != 1:
            raise ValueError("CV must have one column")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            index = [index]
        return Population(*(getattr(self, key)[index] for key in ("X", "F", "G", "H", "CV")),
                          metadata={key: v[index] for key, v in self.metadata.items()})

    def __deepcopy__(self, memo):
        copy = Population(self.X, self.F, self.G, self.H, self.CV, dict(self.metadata))
        memo[id(self)] = copy
        return copy

    def with_fields(self, **fields):
        """Return a new snapshot with per-candidate rank/association/etc."""
        return Population(self.X, self.F, self.G, self.H, self.CV,
                          metadata={**self.metadata, **fields})

    @property
    def feasible(self):
        return self.CV[:, 0] == 0

    def get(self, *keys):
        values = tuple(self.metadata[key] if key in self.metadata else getattr(self, key) for key in keys)
        return values[0] if len(values) == 1 else values

    @classmethod
    def merge(cls, *populations):
        if not populations:
            raise ValueError("Provide at least one population")
        # Offspring do not yet have survival metadata. Preserve fields shared
        # by every input; survival recomputes rank/association for the pool.
        keys = set(populations[0].metadata)
        for p in populations[1:]:
            keys.intersection_update(p.metadata)
        metadata = {key: np.concatenate([p.metadata[key] for p in populations], axis=0)
                    for key in keys}
        return cls(*(np.concatenate([getattr(p, key) for p in populations], axis=0)
                     for key in ("X", "F", "G", "H", "CV")), metadata=metadata)
