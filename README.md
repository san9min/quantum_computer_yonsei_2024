<h1 align="center">Quantum Computing with Qiskit</h1>

<p align="center">
  Core ideas of quantum computing, each with the math, a circuit and a runnable experiment.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Qiskit 2.x" src="https://img.shields.io/badge/Qiskit-2.x-6929C4?logo=qiskit&logoColor=white">
</p>

<p align="center">
  <img src="assets/chsh.png" width="620" alt="CHSH value against measurement angle, exceeding the classical limit of 2 and reaching 2√2">
</p>

This started as coursework at Yonsei University and was rewritten as a small, tested package.
Every experiment runs on a laptop simulator, and the same code can target IBM Quantum hardware.

| # | Topic | What it shows | Code | Notebook |
|:-:|---|---|---|---|
| 1 | [Uncertainty](#1-uncertainty) | Some properties cannot both be certain | [`uncertainty.py`](src/qclab/uncertainty.py) | [open](notebooks/01_uncertainty.ipynb) |
| 2 | [CHSH inequality](#2-entanglement-and-the-chsh-inequality) | Entanglement beats every classical strategy | [`chsh.py`](src/qclab/chsh.py) | [open](notebooks/02_chsh.ipynb) |
| 3 | [Teleportation and superdense coding](#3-teleportation-and-superdense-coding) | Entanglement as a communication resource | [`communication.py`](src/qclab/communication.py) | [open](notebooks/03_communication.ipynb) |
| 4 | [Grover search](#4-grover-search) | Quadratic speedup for unstructured search | [`grover.py`](src/qclab/grover.py) | [open](notebooks/04_grover.ipynb) |
| 5 | [QAOA](#5-qaoa-for-network-assignment) | Hybrid quantum-classical optimization | [`qaoa.py`](src/qclab/qaoa.py) | [open](notebooks/05_qaoa.ipynb) |

**Contents:** [Quick start](#quick-start) · [Concepts](#concepts-in-five-minutes) · [Qiskit guide](#qiskit-guide) · [Experiments](#experiments) · [Real hardware](#running-on-real-hardware) · [References](#references)

---

## Quick start

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

qclab chsh                              # violate a Bell inequality
qclab teleport                          # teleport a random state
qclab grover --marked 011 010 100       # search for three marked states
qclab qaoa --seed 7                     # solve a small Max-Cut problem

pytest                                  # check everything against theory
jupyter lab notebooks                   # explore interactively
```

---

## Concepts in five minutes

### Qubits and superposition

A qubit is a unit vector in a two-dimensional complex space:

```math
|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \qquad |\alpha|^2 + |\beta|^2 = 1
```

Up to a global phase, two angles describe it, so every pure state is a point on the **Bloch sphere**:

```math
|\psi\rangle = \cos\tfrac{\theta}{2}\,|0\rangle + e^{i\varphi}\sin\tfrac{\theta}{2}\,|1\rangle
```

### Measurement

Measuring in the computational (Z) basis returns 0 with probability $|\alpha|^2$ and 1 with probability $|\beta|^2$. The state then **collapses** to the outcome, so one shot reveals one bit. Probabilities are estimated by repeating the circuit many times.

Hardware measures along Z. To measure another axis, rotate it onto Z first:

| Axis | Gates before `measure` |
|:-:|---|
| Z | none |
| X | `h` |
| Y | `sdg`, then `h` |

### Gates

Gates are unitary matrices, so they are reversible.

| Gate | Qiskit | Effect |
|---|---|---|
| Pauli X | `qc.x(q)` | Swaps $\vert 0\rangle$ and $\vert 1\rangle$ (bit flip) |
| Pauli Z | `qc.z(q)` | Flips the sign of $\vert 1\rangle$ (phase flip) |
| Hadamard | `qc.h(q)` | Creates an equal superposition from $\vert 0\rangle$ or $\vert 1\rangle$ |
| Rotations | `qc.ry(θ, q)`, `qc.rz(φ, q)` | Rotate around an axis of the Bloch sphere |
| CNOT | `qc.cx(c, t)` | Flips the target when the control is 1 |
| CZ | `qc.cz(a, b)` | Flips the sign of $\vert 11\rangle$ |

### Interference

Amplitudes can be negative or complex, so they can cancel. A quantum algorithm does not simply "try all answers at once", because measurement would return a random one. It arranges for wrong answers to **cancel** and right answers to **reinforce** each other.

### Entanglement

Some multi-qubit states cannot be written as a product of single-qubit states. The simplest is the Bell state:

```math
|\Phi^+\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}
```

<p align="center"><img src="assets/circuit_bell.png" width="230" alt="Bell state circuit: a Hadamard followed by a CNOT"></p>

Each qubit alone looks like a fair coin, yet the two outcomes always agree.

### Observables and expectation values

An observable is a Hermitian operator. Its average over many measurements is $\langle O \rangle = \langle\psi|O|\psi\rangle$. In Qiskit, observables are written as sums of Pauli strings such as `0.5 * ZZ + 0.1 * ZI`.

---

## Qiskit guide

Most Qiskit programs follow four steps: **map → optimize → execute → post-process**.

```python
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2

# 1. Map: express the problem as a circuit
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

# 2. Optimize: rewrite it with the backend's own gates and connectivity
backend = AerSimulator()
pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
isa_circuit = pm.run(qc)

# 3. Execute: run it with a primitive
result = SamplerV2().run([isa_circuit], shots=1024).result()

# 4. Post-process
print(result[0].data.meas.get_counts())  # about half '00' and half '11'
```

### Choosing a primitive

| | Sampler | Estimator |
|---|---|---|
| Returns | Counts of bit-strings | Expectation values $\langle O \rangle$ |
| Circuit | Must contain measurements | Must not contain measurements |
| One input (a PUB) | `(circuit, parameters)` | `(circuit, observables, parameters)` |
| Used here for | Teleportation, Grover, final QAOA readout | Uncertainty, CHSH, QAOA cost |

### Things that often go wrong

- **Bit order is little-endian.** Qubit 0 is the *rightmost* character. In the result `'10'`, qubit 0 gave 0 and qubit 1 gave 1. Pauli labels follow the same rule: `"XZ"` is X on qubit 1 and Z on qubit 0.
- **Transform observables along with the circuit.** Transpiling can move qubits, so call `observable.apply_layout(isa_circuit.layout)` before using an Estimator.
- **Counts are stored under the classical register's name.** `measure_all()` creates `meas`, while `QuantumCircuit(2, 2)` creates `c`. `result[0].join_data()` merges all registers.
- **Use `Parameter` for sweeps.** Build and transpile once, then pass all values in a single PUB.

### The `Runner` helper

[`Runner`](src/qclab/runner.py) wraps steps 2 and 3, so experiments only describe circuits and observables:

```python
from qiskit.quantum_info import SparsePauliOp
from qclab import Runner
from qclab.chsh import bell_pair

runner = Runner(seed=7)  # local simulator
# runner = Runner.from_ibm()               # real quantum computer

runner.expectation(bell_pair(), [SparsePauliOp("ZZ"), SparsePauliOp("XX")])  # [1. 1.]
```

---

## Experiments

All plots below come from the noiseless local simulator. Regenerate them with `python scripts/make_figures.py`.

### 1. Uncertainty

Observables that do not commute cannot both have certain values. For any operators $A$ and $B$:

```math
\Delta A\,\Delta B \ge \tfrac{1}{2}\,\bigl|\langle [A, B] \rangle\bigr|
```

Since $[X, Z] = -2iY$, a qubit must satisfy

```math
\Delta X\,\Delta Z \ge \bigl|\langle Y \rangle\bigr|, \qquad \Delta P = \sqrt{1 - \langle P \rangle^2} \ \text{ for a Pauli operator } P
```

The experiment prepares $R_z(\varphi)R_y(\theta)|0\rangle$ and compares both sides for many states.

<p align="center"><img src="assets/uncertainty.png" width="800" alt="The uncertainty product stays on or above its lower bound for three values of φ"></p>

The product never drops below the bound. At $\varphi = \pi/2$ the two are equal for every $\theta$.

### 2. Entanglement and the CHSH inequality

Alice and Bob each hold one qubit of a Bell pair and choose between two measurements: $Q, R$ for Alice and $S, T$ for Bob. If outcomes were fixed in advance by local hidden variables, then

```math
\bigl|\langle QS \rangle - \langle QT \rangle + \langle RS \rangle + \langle RT \rangle\bigr| \le 2
```

Quantum mechanics allows up to $2\sqrt{2} \approx 2.83$ (the **Tsirelson bound**). For $|\Phi^+\rangle$ these settings reach it:

```math
Q = Z, \qquad R = X, \qquad S = \frac{Z + X}{\sqrt{2}}, \qquad T = \frac{X - Z}{\sqrt{2}}
```

```console
$ qclab chsh
<QS> = +0.7071
<QT> = -0.7071
<RS> = +0.7071
<RT> = +0.7071
S = 2.8284  (classical limit 2, quantum limit 2.8284)
```

The plot at the top of this page rotates Alice's axes. Wherever a curve leaves the shaded band, no local classical model can explain the data.

### 3. Teleportation and superdense coding

The two protocols mirror each other, and both consume one shared Bell pair:

| Protocol | Sends | Uses |
|---|---|---|
| Teleportation | 1 qubit state | 1 Bell pair + 2 classical bits |
| Superdense coding | 2 classical bits | 1 Bell pair + 1 transmitted qubit |

**Teleportation**

<p align="center"><img src="assets/circuit_teleportation.png" width="850" alt="Teleportation circuit with mid-circuit measurements and conditional X and Z gates"></p>

1. Alice and Bob share a Bell pair, and Alice holds an unknown state.
2. Alice makes a Bell measurement on her two qubits and gets two random bits.
3. She sends the bits to Bob, who applies X and Z depending on their values.

The circuit prepares a random state $U|0\rangle$ and applies $U^{-1}$ on Bob's side, so his final measurement must be 0. In simulation it is 0 in every shot.

Nothing travels faster than light, because Bob's qubit is useless until the classical bits arrive. Nothing is cloned either, because Alice's measurement destroys the original.

**Superdense coding**

<p align="center"><img src="assets/circuit_superdense.png" width="480" alt="Superdense coding circuit for the message 11"></p>

Alice applies one of $I, Z, X, XZ$ to her half of the pair. This produces one of four orthogonal Bell states, which Bob can tell apart perfectly.

### 4. Grover search

Finding one of $M$ marked items among $N = 2^n$ takes about $N/M$ classical guesses, but only $O(\sqrt{N/M})$ oracle calls with Grover's algorithm. Each iteration does two things:

1. The **oracle** flips the sign of the marked states.
2. The **diffusion operator** reflects all amplitudes about their mean, which enlarges the marked ones.

Geometrically, each iteration rotates the state by $2\theta$ towards the marked subspace:

```math
P(k) = \sin^2\bigl((2k+1)\theta\bigr), \qquad \sin\theta = \sqrt{M/N}, \qquad k_{\text{opt}} = \left\lfloor \frac{\pi}{4\theta} \right\rfloor
```

<p align="center"><img src="assets/grover.png" width="620" alt="Success probability oscillates with the number of iterations and peaks at four"></p>

This is a search for one state among 32. **More iterations are not better**: past the optimum, the state rotates away from the answer.

**Hardware result.** The coursework version searched for `01` on two qubits on the `ibm_yonsei` quantum computer, with 4096 shots per run:

| Iterations | `00` | `01` | `10` | `11` | P(marked) | Theory |
|:-:|--:|--:|--:|--:|--:|--:|
| 1 (optimal) | 25 | **4024** | 11 | 36 | 98.2% | 100% |
| 2 (too many) | 1060 | **1029** | 1020 | 987 | 25.1% | 25% |

### 5. QAOA for network assignment

The **Quantum Approximate Optimization Algorithm** alternates two evolutions, $p$ times each, on a uniform superposition:

```math
|\gamma, \beta\rangle = \prod_{l=1}^{p} e^{-i\beta_l H_M}\, e^{-i\gamma_l H_C}\, |+\rangle^{\otimes n}
```

$H_C$ encodes the cost, and $H_M = \sum_i X_i$ mixes the solutions. A classical optimizer (COBYLA) tunes the $2p$ angles to minimize $\langle H_C \rangle$.

**The problem.** Assign each of five nodes to a ground network (1) or an alternative network (0). Connected nodes should use different networks, which is a **Max-Cut** problem, and a small weight $\lambda$ favors the ground network:

```math
H_C = \sum_{(i,j) \in E} \frac{w_{ij}}{2}\, Z_i Z_j + \lambda \sum_i Z_i
```

<p align="center"><img src="assets/qaoa.png" width="820" alt="Best assignment on the graph, and the most frequent QAOA samples"></p>

With $p = 3$, two assignments dominate the samples. Both cut all four edges, and they differ only by swapping the two networks. The preference term makes `10101` (nodes 0, 2 and 4 on the ground network) the true optimum, with energy −2.1 against −1.9 for `01010`.

In this run the optimum appears in 37% of samples, compared with 3% for uniform guessing. The slightly worse `01010` is sampled a little more often, so the code picks the **lowest-energy** sample rather than the most frequent one. A brute-force search confirms the answer. At this size brute force is instant, so the example illustrates the method and is not a speedup.

---

## Running on real hardware

```bash
pip install -e ".[hardware]"
```

Create an API key on the [IBM Quantum Platform](https://quantum.cloud.ibm.com/) and expose it as an environment variable:

```bash
export QISKIT_IBM_TOKEN="<your API key>"
qclab chsh --ibm                 # least busy backend
qclab grover --ibm <backend>     # a specific backend
```

> [!WARNING]
> Never write an API key in a notebook or commit it. Anyone who can read the repository can use it.

Real devices are noisy, so expect a few wrong Grover outcomes and CHSH values that differ from 2.83. Statistical error can even push an estimate slightly past a theoretical limit. `qclab qaoa --ibm` submits one job per optimizer step (up to 200), so watch your quota.

---

## Project structure

```text
├── src/qclab/
│   ├── runner.py          # simulator / hardware execution
│   ├── uncertainty.py     # 1. uncertainty relation
│   ├── chsh.py            # 2. Bell pairs and CHSH
│   ├── communication.py   # 3. teleportation, superdense coding
│   ├── grover.py          # 4. Grover search
│   ├── qaoa.py            # 5. QAOA for Max-Cut
│   └── __main__.py        # command line interface
├── notebooks/             # one executed walkthrough per topic
├── coursework/            # original 2024 notebooks (Qiskit 1.x), kept for reference
├── ibm_tutorials/         # IBM Quantum tutorials run during the course (see its README)
├── scripts/               # regenerates the figures in assets/
└── tests/                 # compares every experiment with theory
```

## References

- M. Nielsen and I. Chuang, *Quantum Computation and Quantum Information*
- J. Clauser, M. Horne, A. Shimony, R. Holt, [Proposed Experiment to Test Local Hidden-Variable Theories](https://doi.org/10.1103/PhysRevLett.23.880) (1969)
- C. Bennett et al., [Teleporting an Unknown Quantum State](https://doi.org/10.1103/PhysRevLett.70.1895) (1993)
- L. Grover, [A Fast Quantum Mechanical Algorithm for Database Search](https://arxiv.org/abs/quant-ph/9605043) (1996)
- E. Farhi, J. Goldstone, S. Gutmann, [A Quantum Approximate Optimization Algorithm](https://arxiv.org/abs/1411.4028) (2014)
- [IBM Quantum documentation](https://quantum.cloud.ibm.com/docs) and [IBM Quantum Learning](https://quantum.cloud.ibm.com/learning), whose tutorials on uncertainty, CHSH, Grover and QAOA inspired these experiments
