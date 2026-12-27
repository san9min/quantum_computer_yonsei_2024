"""Uncertainty relation between incompatible Pauli observables.

For any single-qubit state, ``ΔX ΔZ >= |<Y>|``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from qclab.runner import Runner


@dataclass(frozen=True)
class UncertaintySweep:
    thetas: np.ndarray
    delta_x: np.ndarray
    delta_z: np.ndarray
    bound: np.ndarray
    """The lower limit ``|<Y>|``."""

    @property
    def product(self) -> np.ndarray:
        return self.delta_x * self.delta_z


def sequential_measurement_circuit(first: str = "z") -> QuantumCircuit:
    """Measure |0> along ``first`` ("z" or "x"), then along the other axis."""
    if first not in ("z", "x"):
        raise ValueError("first must be 'z' or 'x'")
    qc = QuantumCircuit(1, 2)
    if first == "x":
        qc.h(0)
    qc.measure(0, 0)
    qc.barrier()
    qc.h(0)  # Switches between the Z and X bases in either direction.
    qc.measure(0, 1)
    return qc


def state_circuit(phi: float) -> QuantumCircuit:
    """|0> tilted by a free angle θ from the z axis, then rotated by ``phi`` around it."""
    qc = QuantumCircuit(1)
    qc.ry(Parameter("θ"), 0)
    qc.rz(phi, 0)
    return qc


def standard_deviation(expectation: np.ndarray) -> np.ndarray:
    """ΔP = sqrt(1 - <P>²) for a Pauli P, because P² = I."""
    # Noise can push an estimate of <P> slightly outside [-1, 1].
    return np.sqrt(np.clip(1 - np.square(expectation), 0, None))


def sweep(runner: Runner, thetas: Sequence[float], phi: float = 0.0) -> UncertaintySweep:
    x, y, z = runner.expectation(
        state_circuit(phi), [SparsePauliOp(pauli) for pauli in "XYZ"], thetas
    )
    return UncertaintySweep(
        np.asarray(thetas), standard_deviation(x), standard_deviation(z), np.abs(y)
    )
