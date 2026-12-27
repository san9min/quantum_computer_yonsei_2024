"""Command line entry point: ``qclab <experiment> [--ibm [BACKEND]]``."""

from __future__ import annotations

import argparse

import numpy as np

from qclab import chsh, communication, grover, qaoa, uncertainty
from qclab.runner import Runner


def run_uncertainty(runner: Runner, args: argparse.Namespace) -> None:
    result = uncertainty.sweep(runner, np.linspace(0, np.pi, 9), phi=np.pi / 4)
    print("theta   dX*dZ   |<Y>|")
    for theta, product, bound in zip(result.thetas, result.product, result.bound, strict=True):
        print(f"{theta:5.2f}  {product:6.3f}  {bound:6.3f}")


def run_chsh(runner: Runner, args: argparse.Namespace) -> None:
    value, terms = chsh.chsh_value(runner)
    for name, term in terms.items():
        print(f"<{name}> = {term:+.4f}")
    print(f"S = {value:.4f}  (classical limit 2, quantum limit {chsh.TSIRELSON_BOUND:.4f})")


def run_teleport(runner: Runner, args: argparse.Namespace) -> None:
    gate = communication.random_state_gate(args.seed)
    counts = runner.sample(communication.teleportation_circuit(gate), args.shots)
    # ``check`` is the last register added, so it is the leftmost bit.
    success = sum(n for bits, n in counts.items() if bits[0] == "0") / args.shots
    print(f"State recovered by Bob in {success:.1%} of {args.shots} shots")


def run_superdense(runner: Runner, args: argparse.Namespace) -> None:
    for message in ("00", "01", "10", "11"):
        counts = runner.sample(communication.superdense_circuit(message), args.shots)
        print(f"sent {message} -> received {counts}")


def run_grover(runner: Runner, args: argparse.Namespace) -> None:
    circuit = grover.grover_circuit(args.marked, args.iterations)
    counts = runner.sample(circuit, args.shots)
    for bits, n in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"{bits}  {n / args.shots:6.1%}{'  <- marked' if bits in args.marked else ''}")


def run_qaoa(runner: Runner, args: argparse.Namespace) -> None:
    graph = qaoa.build_graph()
    result = qaoa.solve(runner, graph, shots=args.shots, seed=args.seed)
    exact, exact_energy = qaoa.brute_force(graph)
    print(f"QAOA best sample : {result.best_bitstring}  energy {result.best_energy:+.3f}")
    probability = result.counts[result.best_bitstring] / args.shots
    print(f"Its probability  : {probability:.1%}  (uniform: {1 / 2 ** graph.num_nodes():.1%})")
    print(f"Exact optimum    : {exact}  energy {exact_energy:+.3f}")
    print(f"Edges cut        : {qaoa.cut_size(result.best_bitstring, graph):g}")


EXPERIMENTS = {
    "uncertainty": run_uncertainty,
    "chsh": run_chsh,
    "teleport": run_teleport,
    "superdense": run_superdense,
    "grover": run_grover,
    "qaoa": run_qaoa,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qclab", description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument(
        "--ibm",
        nargs="?",
        const="",
        metavar="BACKEND",
        help="run on IBM Quantum hardware (least busy backend if no name is given)",
    )
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--marked", nargs="+", default=["01"], help="Grover: states to find")
    parser.add_argument("--iterations", type=int, default=None, help="Grover: override the optimum")
    args = parser.parse_args(argv)

    runner = Runner(seed=args.seed) if args.ibm is None else Runner.from_ibm(args.ibm or None)
    EXPERIMENTS[args.experiment](runner, args)


if __name__ == "__main__":
    main()
