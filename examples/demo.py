# examples/demo.py
import numpy as np
from src.quantum_states import two_qubit_state_from_amplitudes

# Example: Bell state |Φ+> = (|00> + |11>)/sqrt(2)
psi = two_qubit_state_from_amplitudes(1.0, 0.0, 0.0, 1.0)

print("State vector |ψ>:", psi)
print("Norm:", np.linalg.norm(psi))
