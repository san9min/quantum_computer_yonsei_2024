"""Regenerate every image in ``assets/`` (run from the repository root)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rustworkx as rx
from qiskit.circuit.library import UGate
from rustworkx.visualization import mpl_draw

from qclab import Runner, chsh, communication, grover, qaoa, uncertainty

ASSETS = Path(__file__).resolve().parent.parent / "assets"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#c4c4c4"
INK, MUTED = "#191919", "#666666"
PI_TICKS = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
PI_LABELS = ["0", "π/2", "π", "3π/2", "2π"]

plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#ececec",
        "lines.linewidth": 2,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def save(fig, name: str) -> None:
    fig.savefig(ASSETS / name)
    plt.close(fig)


def circuits() -> None:
    drawings = {
        "circuit_bell.png": chsh.bell_pair(),
        "circuit_superdense.png": communication.superdense_circuit("11"),
        "circuit_teleportation.png": communication.teleportation_circuit(
            UGate(np.pi / 3, np.pi / 4, 0)
        ),
        "circuit_grover_oracle.png": grover.oracle(["011", "010", "100"]),
    }
    for name, circuit in drawings.items():
        save(circuit.draw("mpl", style="iqp", fold=-1), name)


def uncertainty_figure(runner: Runner) -> None:
    thetas = np.linspace(0, np.pi, 61)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, phi, label in zip(axes, [0, np.pi / 4, np.pi / 2], ["0", "π/4", "π/2"], strict=True):
        result = uncertainty.sweep(runner, thetas, phi)
        ax.plot(thetas, result.product, color=BLUE, label="ΔX ΔZ")
        ax.plot(thetas, result.bound, color=ORANGE, ls="--", label="|⟨Y⟩| (lower bound)")
        ax.set(title=f"φ = {label}", xlabel="θ", xticks=PI_TICKS[:3], xticklabels=PI_LABELS[:3])
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "uncertainty.png")


def chsh_figure(runner: Runner) -> None:
    thetas = np.linspace(0, 2 * np.pi, 101)
    first, second = chsh.sweep(runner, thetas)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhspan(-2, 2, color="#f5f5f5", zorder=0)
    ax.text(np.pi, 0.9, "classically allowed\n|S| ≤ 2", color=MUTED, ha="center")
    ax.plot(thetas, first, color=BLUE, label="ZZ − ZX + XZ + XX")
    ax.plot(thetas, second, color=ORANGE, label="ZZ + ZX − XZ + XX")
    for sign in (1, -1):
        ax.axhline(sign * chsh.TSIRELSON_BOUND, color=MUTED, ls=":", lw=1.2)
    ax.text(2 * np.pi, chsh.TSIRELSON_BOUND + 0.1, "quantum limit 2√2", color=MUTED, ha="right")
    ax.set(xlabel="rotation of Alice's axes θ", ylabel="S", ylim=(-3.3, 3.5))
    ax.set_xticks(PI_TICKS, PI_LABELS)
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save(fig, "chsh.png")


def grover_figure(runner: Runner) -> None:
    n, shots, ks = 5, 4096, np.arange(13)
    measured = [
        runner.sample(grover.grover_circuit(["10110"], int(k)), shots).get("10110", 0) / shots
        for k in ks
    ]
    smooth = np.linspace(0, 12, 300)
    theory = [grover.success_probability(n, 1, k) for k in smooth]
    best = grover.optimal_iterations(n, 1)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(smooth, theory, color=GRAY, label="theory: sin²((2k+1)θ)")
    ax.plot(ks, measured, "o", ms=8, color=BLUE, label=f"simulated, {shots} shots")
    ax.annotate(
        f"optimal k = {best}",
        (best, measured[best]),
        (0, 12),
        textcoords="offset points",
        ha="center",
    )
    ax.set(xlabel="Grover iterations k", ylabel="P(marked state)", ylim=(0, 1.15), xticks=ks)
    ax.grid(axis="y")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "grover.png")


def qaoa_figure(runner: Runner) -> None:
    graph = qaoa.build_graph()
    result = qaoa.solve(runner, graph, seed=7)
    top = sorted(result.counts.items(), key=lambda item: -item[1])[:10]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[1, 1.9])

    networks = qaoa.assignment(result.best_bitstring)
    mpl_draw(
        graph,
        pos=rx.shell_layout(graph),
        ax=left,
        with_labels=True,
        font_color="white",
        node_size=600,
        edge_color=MUTED,
        node_color=[BLUE if x else ORANGE for x in networks],
    )
    left.set_title("Best assignment found")
    for color, label in ((BLUE, "1: ground"), (ORANGE, "0: alternative")):
        left.plot([], [], "o", ms=9, color=color, label=label)
    left.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, -0.16), handletextpad=0.1)
    left.margins(0.15)

    total = sum(result.counts.values())
    right.bar(
        [bits for bits, _ in top],
        [count / total for _, count in top],
        color=[BLUE if bits == result.best_bitstring else GRAY for bits, _ in top],
        width=0.65,
    )
    right.axhline(1 / 32, color=MUTED, ls=":", lw=1.2)
    right.text(9.45, 1 / 32 + 0.006, "uniform guessing", color=MUTED, ha="right")
    right.set(title="Ten most frequent samples (optimum in blue)", ylabel="probability")
    right.tick_params(axis="x", rotation=35)
    right.grid(axis="y")
    save(fig, "qaoa.png")
    print("QAOA:", result.best_bitstring, result.best_energy, "evaluations", len(result.history))
    print("P(optimum) =", result.counts[result.best_bitstring] / total, "top:", top[:3])


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    runner = Runner(seed=7)
    circuits()
    uncertainty_figure(runner)
    chsh_figure(runner)
    grover_figure(runner)
    qaoa_figure(runner)


if __name__ == "__main__":
    main()
