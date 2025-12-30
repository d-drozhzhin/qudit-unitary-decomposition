import numpy.typing as npt

from synth import Decomposition, PhGate, QuditDecompose, RpGate, ctype, norm_angle

from bqskit.qis import UnitaryMatrix
from bqskit.ir.gates import EmbeddedGate, U1Gate, U1qGate
from qsweep import QSweepPass


class QSweep(QuditDecompose):
    def __str__(self):
        return "QSweepPass"

    def decompose(self, utry: npt.NDArray[ctype], _trans) -> Decomposition:
        assert len(utry.shape) == 2 and utry.shape[0] == utry.shape[1]
        d = utry.shape[0]

        target = UnitaryMatrix(utry, [d])
        qsweep_pass = QSweepPass({U1Gate(), U1qGate()})
        circuit = qsweep_pass.synthesize_non_async(target)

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
