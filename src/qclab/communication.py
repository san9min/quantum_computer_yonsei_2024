"""Quantum teleportation and superdense coding, two protocols built on a shared Bell pair."""

from __future__ import annotations

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UGate


def random_state_gate(seed: int | None = None) -> UGate:
    """A single-qubit gate with random angles, used to prepare an arbitrary state."""
    return UGate(*np.random.default_rng(seed).uniform(0, 2 * np.pi, size=3))


def teleportation_circuit(state_gate: UGate, *, deferred: bool = False) -> QuantumCircuit:
    """Teleport ``state_gate|0>`` from Alice to Bob and verify that it arrived.

    Bob undoes ``state_gate`` at the end, so the ``check`` bit is always 0 when
    teleportation works.

    By default Alice measures and Bob applies classically controlled corrections.
    With ``deferred=True`` the corrections are CX and CZ gates instead, which is
    equivalent but needs no mid-circuit measurement.
    """
    message = QuantumRegister(1, "message")
    alice = QuantumRegister(1, "alice")
    bob = QuantumRegister(1, "bob")
    check = ClassicalRegister(1, "check")
    qc = QuantumCircuit(message, alice, bob)

    qc.append(state_gate, message)
    qc.barrier()

    # Alice and Bob share a Bell pair.
    qc.h(alice)
    qc.cx(alice, bob)
    qc.barrier()

    # Alice rotates her two qubits into the Bell basis.
    qc.cx(message, alice)
    qc.h(message)
    qc.barrier()

    if deferred:
        qc.cx(alice, bob)
        qc.cz(message, bob)
    else:
        m_z = ClassicalRegister(1, "m_z")
        m_x = ClassicalRegister(1, "m_x")
        qc.add_register(m_z, m_x)
        qc.measure(message, m_z)
        qc.measure(alice, m_x)
        with qc.if_test((m_x, 1)):
            qc.x(bob)
        with qc.if_test((m_z, 1)):
            qc.z(bob)
    qc.barrier()

    qc.append(state_gate.inverse(), bob)
    qc.add_register(check)
    qc.measure(bob, check)
    return qc


def superdense_circuit(message: str) -> QuantumCircuit:
    """Send two classical bits by transmitting one qubit.

    The measured bit-string equals ``message``.
    """
    if len(message) != 2 or set(message) - {"0", "1"}:
        raise ValueError("message must be two bits, for example '10'")
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()

    # Alice encodes both bits on her half of the pair (qubit 0).
    if message[1] == "1":
        qc.z(0)
    if message[0] == "1":
        qc.x(0)
    qc.barrier()

    # Bob receives qubit 0 and decodes with a Bell measurement.
    qc.cx(0, 1)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    return qc
