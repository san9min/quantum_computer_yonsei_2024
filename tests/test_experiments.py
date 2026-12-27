import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qclab import Runner, chsh, communication, grover, qaoa, uncertainty

SEED = 7


@pytest.fixture(scope="module")
def runner():
    return Runner(seed=SEED)


def test_z_then_x_measurement(runner):
    counts = runner.sample(uncertainty.sequential_measurement_circuit("z"), 4000)
    assert set(counts) == {"00", "10"}  # The first outcome (right bit) is certain.
    assert counts["10"] / 4000 == pytest.approx(0.5, abs=0.05)


def test_x_then_z_measurement_is_fully_random(runner):
    counts = runner.sample(uncertainty.sequential_measurement_circuit("x"), 4000)
    assert all(counts[b] / 4000 == pytest.approx(0.25, abs=0.05) for b in ("00", "01", "10", "11"))


@pytest.mark.parametrize("phi", [0, np.pi / 4, np.pi / 2])
def test_uncertainty_relation_holds(runner, phi):
    thetas = np.linspace(0, np.pi, 13)
    result = uncertainty.sweep(runner, thetas, phi)
    np.testing.assert_allclose(result.bound, np.abs(np.sin(thetas) * np.sin(phi)), atol=1e-6)
    assert np.all(result.product >= result.bound - 1e-6)


def test_chsh_reaches_tsirelson_bound(runner):
    value, terms = chsh.chsh_value(runner)
    assert value == pytest.approx(chsh.TSIRELSON_BOUND, abs=1e-6)
    assert terms["QT"] == pytest.approx(-1 / np.sqrt(2), abs=1e-6)


def test_chsh_sweep(runner):
    values = chsh.sweep(runner, np.linspace(0, 2 * np.pi, 17))
    assert values.shape == (2, 17)
    assert np.abs(values).max() == pytest.approx(chsh.TSIRELSON_BOUND, abs=1e-6)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_teleportation(runner, seed, deferred):
    gate = communication.random_state_gate(seed)
    counts = runner.sample(communication.teleportation_circuit(gate, deferred=deferred), 500)
    assert all(bits[0] == "0" for bits in counts)
    if not deferred:
        assert len(counts) == 4  # Alice sees all four outcomes, so she learns nothing.


@pytest.mark.parametrize("message", ["00", "01", "10", "11"])
def test_superdense_coding(runner, message):
    assert runner.sample(communication.superdense_circuit(message), 100) == {message: 100}


@pytest.mark.parametrize("marked", [["01"], ["011", "010", "100"], ["0110"], ["1000", "0001"]])
def test_oracle_flips_only_marked_states(marked):
    diagonal = np.ones(2 ** len(marked[0]))
    diagonal[[int(state, 2) for state in marked]] = -1
    np.testing.assert_allclose(Operator(grover.oracle(marked)).data, np.diag(diagonal), atol=1e-9)


@pytest.mark.parametrize("marked", [["01"], ["011", "010", "100"], ["0110"]])
@pytest.mark.parametrize("iterations", [None, 0, 2])
def test_grover_matches_theory(runner, marked, iterations):
    counts = runner.sample(grover.grover_circuit(marked, iterations), 4000)
    n = len(marked[0])
    k = grover.optimal_iterations(n, len(marked)) if iterations is None else iterations
    measured = sum(counts.get(state, 0) for state in marked) / 4000
    assert measured == pytest.approx(grover.success_probability(n, len(marked), k), abs=0.05)


@pytest.mark.parametrize("marked", [[], ["1"], ["01", "011"], ["0a"], ["01", "01"]])
def test_grover_rejects_bad_input(marked):
    with pytest.raises(ValueError):
        grover.oracle(marked)


def test_qaoa_energy_matches_hamiltonian():
    graph = qaoa.build_graph(4, [(0, 1, 1.0), (1, 3, 2.0)])
    diagonal = np.real(np.diag(qaoa.cost_hamiltonian(graph, 0.3).to_matrix()))
    expected = [qaoa.energy(format(k, "04b"), graph, 0.3) for k in range(16)]
    np.testing.assert_allclose(diagonal, expected)


def test_qaoa_finds_optimum(runner):
    graph = qaoa.build_graph()
    result = qaoa.solve(runner, graph, seed=SEED)
    exact, exact_energy = qaoa.brute_force(graph)
    assert exact == "10101"
    assert result.best_bitstring == exact
    assert result.best_energy == pytest.approx(exact_energy)
    assert min(result.history) < -1.0
