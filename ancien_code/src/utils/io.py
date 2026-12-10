import os
import numpy as np
from qiskit.visualization import circuit_drawer

def save_quantum_circuit(model, out_dir):
    """
    Save the quantum circuit diagram.
    """
    os.makedirs(out_dir, exist_ok=True)
    qnn = model.encoder.connector._neural_network
    circuit_drawer(
        qnn.circuit,
        output="mpl",
        filename=os.path.join(out_dir, "quantum_circuit.png"),
        fold=30
    )
