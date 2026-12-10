import numpy as np
import torch
import torch.nn as nn

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector


class QuantumTemporalEncoder(nn.Module):
    """
    Encodes a 1D time window into a quantum embedding.
    Output dimension = num_qubits
    """
    def __init__(self, window_size=50, num_qubits=4, depth=3):
        super().__init__()
        self.window_size = window_size
        self.num_qubits = num_qubits

        x = ParameterVector("x", window_size)
        theta = ParameterVector("θ", depth * num_qubits * 3)

        qc = QuantumCircuit(num_qubits, name="TemporalEncoder")

        # Angle embedding
        per_q = int(np.ceil(window_size / num_qubits))
        idx = 0
        for q in range(num_qubits):
            for _ in range(per_q):
                if idx >= window_size:
                    break
                qc.ry(x[idx], q)
                idx += 1
        qc.barrier()

        # Variational layers
        idx = 0
        for _ in range(depth):
            for q in range(num_qubits):
                qc.ry(theta[idx], q); idx += 1
                qc.rz(theta[idx], q); idx += 1
                qc.rx(theta[idx], q); idx += 1
            for q in range(num_qubits):
                qc.cz(q, (q + 1) % num_qubits)
            qc.barrier()

        observables = []
        for q in range(num_qubits):
            pauli = ['I'] * num_qubits
            pauli[q] = 'Z'
            observables.append(SparsePauliOp(''.join(reversed(pauli))))

        qnn = EstimatorQNN(
            circuit=qc,
            observables=observables,
            input_params=list(x),
            weight_params=list(theta)
        )

        self.connector = TorchConnector(qnn)

    def forward(self, window):
        if window.dim() == 1:
            window = window.unsqueeze(0)
        return self.connector(window).squeeze(0)
