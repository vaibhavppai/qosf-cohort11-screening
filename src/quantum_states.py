import math
import numpy as np
from typing import Iterable


class InvalidStateError(ValueError):
    """Raised when a candidate quantum state is not valid."""


def to_complex_array(amplitudes: Iterable[complex]) -> np.ndarray:
    """
    Convert an iterable of amplitudes into a 1D complex numpy array.

    Parameters:
    - amplitudes : iterable of complex-like
        The amplitude values, e.g. [1, 0, 1j, -0.5].

    Returns:
    - np.ndarray
        1D array of dtype complex128.
    """
    arr = np.asarray(list(amplitudes), dtype=np.complex128)
    if arr.ndim != 1:
        raise InvalidStateError(f"Amplitudes must be 1D, got shape {arr.shape}.")
    return arr


def normalize_state(amplitudes: Iterable[complex],
                    rtol: float = 1e-10,
                    atol: float = 1e-12) -> np.ndarray:
    """
    Normalize a list/array of complex amplitudes to unit length.

    Parameters:
    - amplitudes : iterable of complex-like
        Raw (possibly unnormalized) amplitudes.
    - rtol, atol : float
        Relative/absolute tolerances for treating the norm as zero.

    Returns:
    - np.ndarray
        1D complex array with L2 norm == 1.

    Raises
    - InvalidStateError
        If the input is the zero vector (cannot be normalized).
    """
    vec = to_complex_array(amplitudes)
    norm = np.linalg.norm(vec)

    if np.isclose(norm, 0.0, rtol=rtol, atol=atol):
        raise InvalidStateError("Zero vector cannot be normalized into a quantum state.")

    return vec / norm


def validate_qubit_state(state: np.ndarray,
                         num_qubits: int = 2,
                         tol: float = 1e-10) -> None:
    """
    Validate that a state is a proper num_qubits-qubit state vector.

    Checks:
    - dimension == 2**num_qubits
    - L2 norm == 1 (within tolerance)

    Parameters:
    - state : np.ndarray
        Candidate state vector.
    - num_qubits : int
        Number of qubits (default 2).
    - tol : float
        Absolute tolerance for norm ≈ 1.

    Raises:
    - InvalidStateError
        If shape or norm is invalid.
    """
    state = np.asarray(state, dtype=np.complex128)

    if state.ndim != 1:
        raise InvalidStateError(f"State must be 1D, got shape {state.shape}.")

    dim_expected = 2 ** num_qubits
    if state.shape[0] != dim_expected:
        raise InvalidStateError(
            f"State dimension {state.shape[0]} does not match 2**{num_qubits}={dim_expected}."
        )

    norm_sq = np.vdot(state, state).real  # inner product (complex-safe)
    if not np.isclose(norm_sq, 1.0, atol=tol):
        raise InvalidStateError(
            f"State is not normalized: ||psi||^2 = {norm_sq:.12f}, expected 1.0."
        )


# def two_qubit_state_from_amplitudes(a00: complex,
#                                     a01: complex,
#                                     a10: complex,
#                                     a11: complex) -> np.ndarray:
#     """
#     Construct and normalize a 2-qubit state from four complex amplitudes.
#
#     NOTE: Old implementation before stretch goal n-qubit generalization
#
#     The basis ordering is:
#         |00>, |01>, |10>, |11>
#
#     Parameters
#     - a00, a01, a10, a11 : complex-like
#         Amplitudes for the computational basis states.
#
#     Returns
#     - np.ndarray
#         Normalized 2-qubit state vector of length 4.
#
#     Raises
#     - InvalidStateError
#         If the input amplitudes form the zero vector.
#     """
#     raw = [a00, a01, a10, a11]
#     psi = normalize_state(raw)
#     validate_qubit_state(psi, num_qubits=2)
#     return psi

def two_qubit_state_from_amplitudes(a00: complex,
                                    a01: complex,
                                    a10: complex,
                                    a11: complex) -> np.ndarray:
    """
    Construct and normalize a 2-qubit state from four complex amplitudes.

    Basis ordering: |00>, |01>, |10>, |11>.
    """
    return n_qubit_state_from_amplitudes([a00, a01, a10, a11])


# STRETCH GOAL

def n_qubit_state_from_amplitudes(amplitudes: Iterable[complex]) -> np.ndarray:
    """
    Generalize state preparation to an arbitrary number of qubits.
    Length of amplitudes must be a power of 2.

    Parameters:
    - amplitudes : iterable of complex-like
        Raw (possibly unnormalized) complex amplitudes.

    Returns:
    - np.ndarray
        Normalized state vector of length 2**n, where n = number of qubits.

    Raises:
    - InvalidStateError
        If the length of amplitudes is not a power of 2, or the vector is zero.
    """
    # Normalize first
    psi = normalize_state(amplitudes)

    dim = psi.shape[0]
    if dim <= 0:
        raise InvalidStateError("Amplitude list must be non-empty.")

    # Check dimension is a power of 2
    log2_dim = math.log2(dim)
    if not log2_dim.is_integer():
        raise InvalidStateError(
            f"State dimension {dim} is not a power of 2, "
            "cannot interpret as an n-qubit state."
        )

    num_qubits = int(log2_dim)
    validate_qubit_state(psi, num_qubits=num_qubits)
    return psi


# Single-qubit computational basis states
KET_0 = np.array([1.0, 0.0], dtype=np.complex128)
KET_1 = np.array([0.0, 1.0], dtype=np.complex128)


def kron_n(*vectors: np.ndarray) -> np.ndarray:
    """
    Compute the Kronecker (tensor) product of an arbitrary number of vectors.

    Example
    -------
    kron_n(KET_0, KET_1) = |0> ⊗ |1> = [0, 1, 0, 0]^T
    """
    if len(vectors) == 0:
        raise ValueError("At least one vector is required for kron_n.")
    result = np.asarray(vectors[0], dtype=np.complex128)
    for v in vectors[1:]:
        result = np.kron(result, np.asarray(v, dtype=np.complex128))
    return result


def bell_state_phi_plus() -> np.ndarray:
    """
    Construct |Φ+> = (|00> + |11>)/√2 using tensor products.

    Demonstrates how a 2-qubit entangled state can be built
    from basis kets and normalized.
    """
    ket_00 = kron_n(KET_0, KET_0)
    ket_11 = kron_n(KET_1, KET_1)
    psi = ket_00 + ket_11
    return normalize_state(psi)
