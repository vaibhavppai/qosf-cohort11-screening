import numpy as np
import pytest

from src.quantum_states import (
    InvalidStateError,
    normalize_state,
    validate_qubit_state,
    two_qubit_state_from_amplitudes,
    n_qubit_state_from_amplitudes,
    KET_0,
    KET_1,
    kron_n,
    bell_state_phi_plus,
)

def test_normalize_state_simple_real():
    psi = normalize_state([1.0, 0.0, 0.0, 0.0])
    assert psi.shape == (4,)
    # Norm should be 1
    assert np.isclose(np.linalg.norm(psi), 1.0)
    # State should be unchanged because it was already normalized
    np.testing.assert_allclose(psi, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128))


def test_normalize_state_complex():
    psi = normalize_state([1 + 1j, 0, 0, 0])
    # Norm = sqrt(2), so normalized amplitude should be (1+i)/sqrt(2)
    expected = (1 + 1j) / np.sqrt(2)
    np.testing.assert_allclose(psi[0], expected)
    assert np.isclose(np.linalg.norm(psi), 1.0)


def test_normalize_state_zero_vector_raises():
    with pytest.raises(InvalidStateError):
        normalize_state([0, 0, 0, 0])


def test_validate_qubit_state_passes_on_valid_state():
    psi = np.array([1, 0, 0, 0], dtype=np.complex128)
    validate_qubit_state(psi, num_qubits=2)  # should not raise


def test_validate_qubit_state_wrong_dimension():
    psi = np.array([1, 0, 0], dtype=np.complex128)  # length 3, invalid
    with pytest.raises(InvalidStateError):
        validate_qubit_state(psi, num_qubits=2)


def test_validate_qubit_state_not_normalized():
    # Norm^2 = 3, not 1
    psi = np.array([1, 1, 1, 0], dtype=np.complex128)
    with pytest.raises(InvalidStateError):
        validate_qubit_state(psi, num_qubits=2)


def test_two_qubit_state_from_amplitudes_normalizes_and_validates():
    psi = two_qubit_state_from_amplitudes(1, 1, 1, 1)
    assert psi.shape == (4,)
    assert np.isclose(np.vdot(psi, psi).real, 1.0)

    # Expect equal amplitudes up to global normalization factor 1/2
    expected = np.full(4, 0.5, dtype=np.complex128)
    np.testing.assert_allclose(psi, expected)


def test_two_qubit_state_zero_input_raises():
    with pytest.raises(InvalidStateError):
        two_qubit_state_from_amplitudes(0, 0, 0, 0)

def test_n_qubit_state_3_qubits_dimension_and_norm():
    # Something arbitrary but non-zero:
    amps = [1, 2, 3, 4, 5, 6, 7, 8]
    psi = n_qubit_state_from_amplitudes(amps)

    # 3 qubits -> dimension 2**3 = 8
    assert psi.shape == (8,)
    # Properly normalized
    norm = np.linalg.norm(psi)
    assert np.isclose(norm, 1.0)


def test_n_qubit_state_rejects_non_power_of_two():
    # Length 3 is not a power of 2
    with pytest.raises(InvalidStateError):
        n_qubit_state_from_amplitudes([1, 0, 0])


def test_kron_n_basic_two_qubits():
    # |0> ⊗ |1> = [0, 1, 0, 0]^T in basis |00>, |01>, |10>, |11>
    psi = kron_n(KET_0, KET_1)
    expected = np.array([0, 1, 0, 0], dtype=np.complex128)
    np.testing.assert_allclose(psi, expected)


def test_bell_state_phi_plus_matches_two_qubit_constructor():
    psi_tensor = bell_state_phi_plus()
    psi_direct = two_qubit_state_from_amplitudes(1.0, 0.0, 0.0, 1.0)

    # They should be identical up to numerical precision and global phase
    # For this particular case, global phase is 1 anyway.
    np.testing.assert_allclose(psi_tensor, psi_direct)