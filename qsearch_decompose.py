import numpy.typing as npt
import networkx as nx

from synth import Decomposition, PhGate, QuditDecompose, RpGate, ctype, norm_angle

from bqskit.ir import Circuit
from bqskit.ir.gates import EmbeddedGate, U1Gate, U1qGate
from bqskit.ir.opt.cost import HilbertSchmidtCostGenerator
from bqskit.ir.opt.minimizers import LBFGSMinimizer
from bqskit.ir.opt.instantiaters import Minimization
from bqskit.qis import UnitaryMatrix
from bqskit.compiler import MachineModel, Compiler, Workflow
from bqskit.passes import SetTargetPass, SetModelPass
from bqskit.passes import QSearchSynthesisPass, SingleQuditLayerGenerator
from bqskit.passes import ScanningGateRemovalPass


class QSearch(QuditDecompose):
    def __str__(self):
        return "QSearchPass"

    def decompose(self, utry: npt.NDArray[ctype], trans: nx.Graph) -> Decomposition:
        assert len(utry.shape) == 2 and utry.shape[0] == utry.shape[1]
        d = utry.shape[0]

        target = UnitaryMatrix(utry, [d])

        model = MachineModel(
            1,
            None,
            [EmbeddedGate(U1Gate(), [d], [0, k]) for k in range(1, d)]
            + [EmbeddedGate(U1qGate(), [d], [i, j]) for i, j in trans.edges],
            [d],
        )

        workflow = Workflow(
            [
                SetTargetPass(target),
                SetModelPass(model),
                QSearchSynthesisPass(
                    max_layer=d**2,
                    layer_generator=SingleQuditLayerGenerator(
                        None, allow_repeats=False
                    ),
                    instantiate_options={
                        "method": Minimization(
                            cost_fn_gen=HilbertSchmidtCostGenerator(),
                            minimizer=LBFGSMinimizer(),
                        )
                    },
                ),
                ScanningGateRemovalPass(
                    instantiate_options={
                        "multistarts": 2,
                        "max_iters": 1000,
                        "min_iters": 10,
                    }
                ),
            ]
        )

        with Compiler(num_workers=8, runtime_log_level=40) as compiler:
            circuit = compiler.compile(Circuit(1, [d]), workflow=workflow)

        decomp: list[RpGate | PhGate] = []
        for instr in circuit:
            assert isinstance(instr.gate, EmbeddedGate)
            op, params = instr.gate, instr.params
            assert isinstance(op.gate, (U1Gate, U1qGate))

            if isinstance(op.gate, U1qGate):
                ((i, j),) = op.level_maps
                theta = 2 * norm_angle(params[0] / 2)
                phi = norm_angle(params[1])
                decomp += [RpGate(theta, phi, (i, j), d)]
            elif isinstance(op.gate, U1Gate):
                ((_, k),) = op.level_maps
                phase = norm_angle(params[0])
                decomp += [PhGate(phase, k, d)]

        return Decomposition(decomp, None, d)
