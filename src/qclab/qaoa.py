"""QAOA for a Max-Cut problem in which every node also has a preferred side.

Each node of a graph is assigned to one of two networks: 1 for the ground network,
0 for the alternative. Neighbouring nodes should use different networks (Max-Cut)
and, all else being equal, nodes should use the ground network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import rustworkx as rx
from qiskit import QuantumCircuit
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from qclab.runner import Runner

Edge = tuple[int, int, float]
DEFAULT_EDGES: list[Edge] = [(0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0), (4, 3, 1.0)]


@dataclass
class QAOAResult:
    parameters: np.ndarray
    counts: dict[str, int]
    best_bitstring: str
    """Lowest-energy bit-string among the samples."""
    best_energy: float
    history: list[float] = field(repr=False)


def build_graph(num_nodes: int = 5, edges: Sequence[Edge] = DEFAULT_EDGES) -> rx.PyGraph:
    graph = rx.PyGraph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(list(edges))
    return graph


def cost_hamiltonian(graph: rx.PyGraph, preference: float = 0.1) -> SparsePauliOp:
    """H = Σ (w_ij / 2) Z_i Z_j + λ Σ Z_i, whose ground state is the best assignment."""
    terms = [("ZZ", [i, j], w / 2) for i, j, w in graph.weighted_edge_list()]
    terms += [("Z", [i], preference) for i in graph.node_indices()]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=graph.num_nodes())


def assignment(bitstring: str) -> list[int]:
    """Network of each node, in node order (Qiskit writes qubit 0 on the right)."""
    return [int(bit) for bit in reversed(bitstring)]


def energy(bitstring: str, graph: rx.PyGraph, preference: float = 0.1) -> float:
    """Classical energy of one assignment. Bit 0 has Z = +1 and bit 1 has Z = -1."""
    z = [1 - 2 * bit for bit in assignment(bitstring)]
    coupling = sum(w / 2 * z[i] * z[j] for i, j, w in graph.weighted_edge_list())
    return coupling + preference * sum(z)


def cut_size(bitstring: str, graph: rx.PyGraph) -> float:
    """Total weight of the edges whose endpoints use different networks."""
    x = assignment(bitstring)
    return sum(w for i, j, w in graph.weighted_edge_list() if x[i] != x[j])


def brute_force(graph: rx.PyGraph, preference: float = 0.1) -> tuple[str, float]:
    """Exact optimum by checking all 2^n assignments, as a reference."""
    n = graph.num_nodes()
    best = min(
        (format(k, f"0{n}b") for k in range(2**n)), key=lambda b: energy(b, graph, preference)
    )
    return best, energy(best, graph, preference)


def ansatz(graph: rx.PyGraph, preference: float = 0.1, reps: int = 3) -> QuantumCircuit:
    return qaoa_ansatz(cost_hamiltonian(graph, preference), reps=reps)


def solve(
    runner: Runner,
    graph: rx.PyGraph,
    preference: float = 0.1,
    reps: int = 3,
    shots: int = 4096,
    maxiter: int = 200,
    seed: int | None = None,
) -> QAOAResult:
    """Optimise the QAOA angles classically, then sample the optimised circuit."""
    hamiltonian = cost_hamiltonian(graph, preference)
    circuit = runner.transpile(ansatz(graph, preference, reps))
    observable = hamiltonian.apply_layout(circuit.layout)
    history: list[float] = []

    def cost(parameters: np.ndarray) -> float:
        value = float(
            runner.estimator.run([(circuit, observable, parameters)]).result()[0].data.evs
        )
        history.append(value)
        return value

    # All-zero angles leave the uniform superposition unchanged, which is a stationary
    # point of the cost, so start from small random angles.
    start = np.random.default_rng(seed).uniform(0, np.pi / 4, circuit.num_parameters)
    optimum = minimize(cost, start, method="COBYLA", options={"maxiter": maxiter})

    measured = ansatz(graph, preference, reps).assign_parameters(optimum.x)
    measured.measure_all()
    counts = runner.sample(measured, shots)
    best = min(counts, key=lambda b: energy(b, graph, preference))
    return QAOAResult(optimum.x, counts, best, energy(best, graph, preference), history)
