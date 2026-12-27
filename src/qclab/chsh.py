"""CHSH test: entangled qubits violate the classical bound |S| <= 2.

Qubit 0 is Alice's and qubit 1 is Bob's. Qiskit labels are little-endian, so the
label "XZ" means X on Bob's qubit and Z on Alice's.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from qclab.runner import Runner

CLASSICAL_BOUND = 2.0
TSIRELSON_BOUND = 2 * np.sqrt(2)


def bell_pair() -> QuantumCircuit:
    """Prepare |Φ+> = (|00> + |11>) / √2."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def correlators() -> dict[str, SparsePauliOp]:
    """The four correlators at the settings that maximise S for |Φ+>.

    Alice measures Q = Z or R = X; Bob measures S = (Z + X)/√2 or T = (X - Z)/√2.
    """
    alice = {"Q": SparsePauliOp("Z"), "R": SparsePauliOp("X")}
    bob = {
        "S": SparsePauliOp(["Z", "X"], [1, 1]) / np.sqrt(2),
        "T": SparsePauliOp(["Z", "X"], [-1, 1]) / np.sqrt(2),
    }
    return {a + b: bob[b].tensor(alice[a]) for a in alice for b in bob}


def chsh_value(runner: Runner) -> tuple[float, dict[str, float]]:
    """Return S = <QS> - <QT> + <RS> + <RT> and the individual correlators."""
    observables = correlators()
    values = runner.expectation(bell_pair(), list(observables.values()))
    terms = {name: float(value) for name, value in zip(observables, values, strict=True)}
    return terms["QS"] - terms["QT"] + terms["RS"] + terms["RT"], terms


def rotated_bell_pair() -> QuantumCircuit:
    """Bell pair in which Alice's measurement axes are rotated by a free angle θ."""
    qc = bell_pair()
    qc.ry(Parameter("θ"), 0)
    return qc


def witnesses() -> list[SparsePauliOp]:
    """Two CHSH combinations of ZZ, ZX, XZ, XX, differing in which term is negative."""
    labels = ["ZZ", "ZX", "XZ", "XX"]
    return [SparsePauliOp(labels, [1, -1, 1, 1]), SparsePauliOp(labels, [1, 1, -1, 1])]


def sweep(runner: Runner, thetas: Sequence[float]) -> np.ndarray:
    """Both CHSH witnesses at each angle, as an array of shape ``(2, len(thetas))``."""
    return runner.expectation(rotated_bell_pair(), witnesses(), thetas)
