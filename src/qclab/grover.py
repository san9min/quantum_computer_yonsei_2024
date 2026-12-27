"""Grover search for one or more marked bit-strings."""

from __future__ import annotations

import math
from collections.abc import Sequence

from qiskit import QuantumCircuit
from qiskit.circuit.library import ZGate, grover_operator


def _validate(marked: Sequence[str]) -> int:
    if isinstance(marked, str):
        raise TypeError("marked must be a list of bit-strings, for example ['01']")
    if not marked:
        raise ValueError("at least one marked state is required")
    n = len(marked[0])
    if n < 2 or any(len(state) != n or set(state) - {"0", "1"} for state in marked):
        raise ValueError("marked states must be bit-strings of one length, at least 2")
    if len(set(marked)) != len(marked):
        raise ValueError("marked states must be distinct")
    return n


def oracle(marked: Sequence[str]) -> QuantumCircuit:
    """Flip the phase of every marked state."""
    n = _validate(marked)
    qc = QuantumCircuit(n, name="oracle")
    for state in marked:
        # A Z on the last qubit that fires only when all qubits match ``state``.
        # The leftmost character of a Qiskit bit-string is the highest qubit.
        controlled_z = ZGate().control(n - 1, ctrl_state=state[1:], annotated=False)
        if state[0] == "0":
            qc.x(n - 1)
        qc.append(controlled_z, range(n))
        if state[0] == "0":
            qc.x(n - 1)
    return qc


def optimal_iterations(num_qubits: int, num_marked: int) -> int:
    """Number of Grover iterations that brings the state closest to the marked subspace."""
    angle = math.asin(math.sqrt(num_marked / 2**num_qubits))
    return math.floor(math.pi / (4 * angle))


def success_probability(num_qubits: int, num_marked: int, iterations: int) -> float:
    """Ideal probability of measuring a marked state: sin²((2k + 1)θ)."""
    angle = math.asin(math.sqrt(num_marked / 2**num_qubits))
    return math.sin((2 * iterations + 1) * angle) ** 2


def grover_circuit(marked: Sequence[str], iterations: int | None = None) -> QuantumCircuit:
    """Full Grover search. Uses the optimal number of iterations by default."""
    n = _validate(marked)
    if iterations is None:
        iterations = optimal_iterations(n, len(marked))
    qc = QuantumCircuit(n)
    qc.h(range(n))
    step = grover_operator(oracle(marked))
    for _ in range(iterations):
        qc.compose(step, inplace=True)
    qc.measure_all()
    return qc
