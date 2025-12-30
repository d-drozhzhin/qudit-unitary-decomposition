from typing import Any
import numpy.typing as npt
import networkx as nx

from synth import Decomposition, PhGate, QuditDecompose, RpGate, ctype, norm_angle

from mqt.qudits.core import LevelGraph
from mqt.qudits.compiler import QuditCompiler
from mqt.qudits.quantum_circuit import QuantumCircuit, gates
from mqt.qudits.simulation import MQTQuditProvider
from mqt.qudits.simulation.backends.backendv2 import Backend


class FakeBackend(Backend):
    def __init__(self, trans: nx.Graph, dim: int):
        super().__init__(provider=MQTQuditProvider(), name="FakeBackend")

        graph = LevelGraph(
            edges=trans.edges,
            nodes=list(range(dim)),
            nodes_physical_mapping=list(range(dim)),
            initialization_nodes=[0],
        )
        self._energy_level_graphs: list[LevelGraph] = [graph]

    @property
    def energy_level_graphs(self) -> list[LevelGraph]:
        return self._energy_level_graphs

    def run(self, circuit: QuantumCircuit, **options):
        raise NotImplementedError

    def execute(self, circuit: QuantumCircuit, noise_model: Any | None = None):
        raise NotImplementedError


class MqtQudits(QuditDecompose):
    def __init__(self, method: str):
        assert method == "qr" or method == "adaptive"
        self.method = method

    def __str__(self):
        if self.method == "qr":
            return "LocQRPass"
        elif self.method == "adaptive":
            return "LocAdaPass"

    def decompose(self, utry: npt.NDArray[ctype], trans: nx.Graph) -> Decomposition:
        assert len(utry.shape) == 2 and utry.shape[0] == utry.shape[1]
        d = utry.shape[0]

        circuit = QuantumCircuit(1, [d])
        circuit.cu_one(0, utry)

        backend = FakeBackend(trans, d)
        if self.method == "qr":
            qudit_passes = ["LocQRPass"]
        elif self.method == "adaptive":
            qudit_passes = ["LocAdaPass"]
        circuit = QuditCompiler().compile(backend, circuit, qudit_passes)
        assert circuit.mappings is not None

        decomp: list[RpGate | PhGate] = []
        for instr in circuit.instructions:
            assert isinstance(instr, (gates.VirtRz, gates.R))

            if isinstance(instr, gates.R):
                theta = 2 * norm_angle(-instr.theta / 2)
                phi = norm_angle(instr.phi)
                i, j = instr.lev_a, instr.lev_b
                decomp += [RpGate(theta, phi, (i, j), d)]
            elif isinstance(instr, gates.VirtRz):
                phase = norm_angle(instr.phi)
                k = instr.lev_a
                decomp += [PhGate(phase, k, d)]

        return Decomposition(decomp, circuit.mappings[0], d)
