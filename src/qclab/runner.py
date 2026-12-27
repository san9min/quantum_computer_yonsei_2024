"""One interface for running circuits on a local simulator or on IBM Quantum hardware."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager


class Runner:
    """Transpile circuits for a backend and execute them with the V2 primitives.

    Use ``Runner()`` for the local Aer simulator and ``Runner.from_ibm()`` for a real QPU.
    """

    def __init__(self, backend=None, sampler=None, estimator=None, *, seed: int | None = None):
        if backend is None:
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import EstimatorV2, SamplerV2

            backend = AerSimulator()
            options = {} if seed is None else {"seed_simulator": seed}
            sampler = SamplerV2(seed=seed)
            estimator = EstimatorV2(options={"run_options": options})
        elif sampler is None or estimator is None:
            raise ValueError("A custom backend needs both a sampler and an estimator.")

        self.backend = backend
        self.sampler = sampler
        self.estimator = estimator
        self._pass_manager = generate_preset_pass_manager(
            optimization_level=3, backend=backend, seed_transpiler=seed
        )

    @classmethod
    def from_ibm(cls, name: str | None = None) -> Runner:
        """Connect to an IBM Quantum backend (the least busy one if ``name`` is omitted).

        Credentials come from the account saved on this machine or from the
        ``QISKIT_IBM_TOKEN`` environment variable. Never hard-code them.
        """
        from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, SamplerV2

        service = QiskitRuntimeService()
        backend = (
            service.backend(name) if name else service.least_busy(operational=True, simulator=False)
        )
        return cls(backend, SamplerV2(mode=backend), EstimatorV2(mode=backend))

    def transpile(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Rewrite a circuit using only the gates and connectivity of the backend."""
        return self._pass_manager.run(circuit)

    def sample(self, circuit: QuantumCircuit, shots: int = 1024) -> dict[str, int]:
        """Measure a circuit ``shots`` times and return counts over all classical bits."""
        result = self.sampler.run([self.transpile(circuit)], shots=shots).result()
        return result[0].join_data().get_counts()

    def expectation(
        self,
        circuit: QuantumCircuit,
        observables: Sequence[SparsePauliOp],
        parameter_values: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Estimate each observable, optionally at each value of the circuit's one parameter.

        The result has shape ``(n_observables,)`` without a sweep and
        ``(n_observables, n_values)`` with one.
        """
        isa_circuit = self.transpile(circuit)
        isa_observables = [obs.apply_layout(isa_circuit.layout) for obs in observables]
        if parameter_values is None:
            pub = (isa_circuit, isa_observables)
        else:
            # Shapes (n_observables, 1) and (n_values,) broadcast to a full grid.
            pub = (
                isa_circuit,
                [[obs] for obs in isa_observables],
                [[value] for value in parameter_values],
            )
        return np.asarray(self.estimator.run([pub]).result()[0].data.evs)
