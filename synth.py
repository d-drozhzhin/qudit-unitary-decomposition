from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import networkx as nx


rtype = np.float64
ctype = np.complex128


@dataclass(init=False)
class RpGate:
    theta: float
    phi: float
    lvls: Tuple[int, int]
    dim: int

    def __init__(self, theta: float, phi: float, lvls: Tuple[int, int], dim: int):
        dim = int(dim)
        assert 2 <= dim, f"Expected dimention at least dim=2, got {dim=}"
        self.dim = dim

        i = int(lvls[0])
        assert 0 <= i < dim, f"Expeted level shoud be within {dim=}, got lvls[0]={i}"

        j = int(lvls[1])
        assert 0 <= j < dim, f"Expeted level shoud be within {dim=}, got lvls[1]={j}"

        assert i != j, f"Levels should be different"
        self.lvls = (i, j)

        self.theta = float(theta)
        self.phi = float(phi)

    def __array__(self, dtype=None, copy=None) -> npt.NDArray[ctype]:
        utry = np.eye(self.dim, dtype=ctype)
        i, j = self.lvls
        utry[i, i] = utry[j, j] = np.cos(self.theta / 2)
        utry[i, j] = -1j * np.exp(-1j * self.phi) * np.sin(self.theta / 2)
        utry[j, i] = -1j * np.exp(+1j * self.phi) * np.sin(self.theta / 2)
        return utry


@dataclass(init=False)
class PhGate:
    phase: float
    lvl: int
    dim: int

    def __init__(self, phase: float, lvl: int, dim: int):
        dim = int(dim)
        assert 2 <= dim, f"Expected dimention at least dim=2, got {dim=}"
        self.dim = dim

        lvl = int(lvl)
        assert 0 <= lvl < dim, f"Expeted level shoud be within {dim=}, got {lvl=}"
        self.lvl = lvl

        self.phase = float(phase)

    def __array__(self, dtype=None, copy=None) -> npt.NDArray[ctype]:
        utry = np.eye(self.dim, dtype=ctype)
        utry[self.lvl, self.lvl] = np.exp(1j * self.phase)
        return utry


@dataclass
class Decomposition:
    ops: Sequence[RpGate | PhGate]
    mapping: Optional[List[int]]
    dim: int

    def __array__(self, dtype=None, copy=None) -> npt.NDArray[ctype]:
        utry = np.eye(self.dim, dtype=ctype)

        for op in self.ops:
            utry = np.array(op) @ utry

        if self.mapping is not None:
            utry = utry[:, self.mapping]

        return utry

    def is_allowed(self, trans: nx.Graph) -> bool:
        allowed = True

        for op in self.ops:
            assert isinstance(op, (RpGate, PhGate))
            if isinstance(op, RpGate):
                i, j = op.lvls
                if not trans.has_edge(i, j):
                    # print(f"Transition ({i},{j}) is not allowed!")
                    allowed = False

        return allowed


class QuditDecompose(ABC):
    @abstractmethod
    def decompose(self, utry: npt.NDArray[ctype], trans: nx.Graph) -> Decomposition:
        raise NotImplementedError()


def norm_angle(x: float) -> float:
    return np.pi * (1 - ((1 - x / np.pi) % 2))


def gate_fidelity(utry: Any, orig: npt.NDArray[np.complex128]) -> float:
    """
    Returns fidelity of operations `utry` as approximation of operations `orig`

    * `1.0 = 100%` - `utry` and `orig` are the same operations;
    * `x%` - `utry` and `orig` differ in approximatelly `x%` of elements;
    * `0.0 = 0%` - `utry` and `orig` differ in all rows/columns.
    """

    utry = np.asarray(utry, dtype=np.complex128)
    return np.abs(np.sum(utry.conj() * orig)) / orig.shape[0]
