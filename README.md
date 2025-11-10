# Cohort 11 – Screening Task 2: Complex Amplitudes

This repo implements **Task 2 – Complex Amplitudes** for the QOSF QC Mentorship Cohort 11 screenig task.

The goal is to:
- Represent **n-qubit quantum states** as complex vectors.
- **Normalize** arbitrary complex amplitude lists into valid state vectors.
- **Validate** that a given vector is a proper n-qubit state (dimension + norm).
- Demonstrate **tensor products** and **matrix–vector representations** via small examples (Bell state, basis kets).

## Environment & Installation

### 1. Create and activate conda environment

```bash
conda create -n qscreen python=3.11
conda activate qscreen
````

### 2. Install dependencies

```bash
conda install numpy pytest jupyter
```

(If you already have NumPy/pytest/Jupyter in another environment, you can skip this and just ensure they’re available.)

## Project Structure

```text
Cohort11_Task2/
  src/
    __init__.py
    quantum_states.py
  tests/
    __init__.py
    test_quantum_states.py
  notebooks/
    Task2_demo.ipynb
  README.md
```

* `src/quantum_states.py` – core implementation.
* `tests/test_quantum_states.py` – unit tests.
* `notebooks/Task2_demo.ipynb` – interactive demo and explanation.


## Core Functionality

All functions live in `src/quantum_states.py`.

### Exceptions

* `InvalidStateError`
  Raised whenever a candidate state is invalid (zero vector, wrong dimension, not normalized, etc.).

### State construction & validation

* `normalize_state(amplitudes)`

  * Input: iterable of complex-like values (e.g. `[1, 1j, 0, -0.5]`).
  * Output: 1D complex NumPy array with **L2 norm = 1**.
  * Rejects the zero vector.

* `validate_qubit_state(state, num_qubits=2)`

  * Checks:

    * `state` is 1D.
    * Length is `2**num_qubits`.
    * `||state||^2 ≈ 1` within tolerance.
  * Raises `InvalidStateError` if any of these fail.

* `n_qubit_state_from_amplitudes(amplitudes)`

  * General constructor:

    * Normalizes the input.
    * Infers `n` from vector length (must be a power of 2).
    * Validates dimension and normalization.
  * Returns a **normalized n-qubit state** as a 1D NumPy array.

* `two_qubit_state_from_amplitudes(a00, a01, a10, a11)`

  * Thin wrapper over `n_qubit_state_from_amplitudes` for **2-qubit** states.
  * Basis ordering: `|00>, |01>, |10>, |11>`.

### Tensor products & example states

* `KET_0`, `KET_1`

  * Single-qubit computational basis states:

    * `KET_0 = [1, 0]^T`
    * `KET_1 = [0, 1]^T`

* `kron_n(*vectors)`

  * Computes the **Kronecker (tensor) product** of any number of vectors.
  * Example: `kron_n(KET_0, KET_1)` -> `|0> ⊗ |1>` -> `[0, 1, 0, 0]^T`.

* `bell_state_phi_plus()`

  * Constructs the Bell state
    $$[
    |\Phi^+\rangle = \frac{|00\rangle + |11\rangle}{\sqrt{2}}
    ]$$
  * Uses tensor products: builds `|00>` and `|11>`, adds them, then normalizes.


## Running Tests

From the project root:

```bash
conda activate qscreen
pytest -q
```

The tests cover:

* Correct normalization (real and complex).
* Rejection of zero vectors.
* Dimension checks (2-qubit and 3-qubit).
* Power-of-two length requirement.
* Tensor product helpers (e.g., `|0> ⊗ |1>`).
* Equivalence of two constructions of the Bell state.


## Usage Examples

### Constructing a 2-qubit state from amplitudes

```python
import numpy as np
from src.quantum_states import two_qubit_state_from_amplitudes

# Build and normalize a Bell state (|00> + |11>)/sqrt(2)
psi = two_qubit_state_from_amplitudes(1.0, 0.0, 0.0, 1.0)

print("State vector |ψ>:", psi)
print("Norm:", np.linalg.norm(psi))
```

Expected output (up to numerical precision):

```text
State vector |ψ>: [0.7071+0.j 0.+0.j 0.+0.j 0.7071+0.j]
Norm: 1.0
```

### Constructing a 3-qubit state

```python
from src.quantum_states import n_qubit_state_from_amplitudes

amps = [1, 2, 3, 4, 5, 6, 7, 8]  # any non-zero complex vector of length 8
psi_3q = n_qubit_state_from_amplitudes(amps)

print(psi_3q.shape)   # (8,)
print((psi_3q.conj() @ psi_3q).real)  # approx 1.0
```

### Tensor product and Bell state

```python
from src.quantum_states import KET_0, KET_1, kron_n, bell_state_phi_plus

psi_01 = kron_n(KET_0, KET_1)         # |0>⊗|1> = [0, 1, 0, 0]^T
phi_plus = bell_state_phi_plus()      # (|00> + |11>)/√2
```
