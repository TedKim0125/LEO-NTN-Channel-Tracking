"""Unit test for the linear trackers' shared Kalman step."""
import torch

from leo_channel_tracking.kalman.tracker import kalman_step


def test_kalman_step_exact_numerical_example():
    """Verify kalman_step matches the exact hand-worked 2x1 MIMO example (< 1e-6)."""
    cdtype = torch.complex128
    H_prev_T = torch.tensor([[[1.0 + 0.0j], [0.5 + 0.5j]]], dtype=cdtype)
    P_prev = torch.tensor([[[0.05, 0.0], [0.0, 0.05]]], dtype=cdtype)
    A = torch.eye(2, dtype=cdtype)
    Q = torch.tensor([[0.05, 0.0], [0.0, 0.05]], dtype=cdtype)
    R = torch.tensor([[0.20]], dtype=cdtype)
    D_k_T = torch.tensor([[[1.0 + 0.0j, 0.0 - 1.0j]]], dtype=cdtype)
    Y_k_T = torch.tensor([[[1.1 - 0.4j]]], dtype=cdtype)

    H_hat_T, P_k, H_minus_T, P_minus, K_k = kalman_step(
        H_prev_T, P_prev, Y_k_T, D_k_T, A, Q, R
    )

    expected_K = torch.tensor([[[0.25 + 0.0j], [0.0 + 0.25j]]], dtype=cdtype)
    expected_H = torch.tensor([[[0.9 + 0.025j], [0.475 + 0.4j]]], dtype=cdtype)
    expected_P = torch.tensor(
        [[[0.075 + 0.0j, 0.0 + 0.025j], [0.0 - 0.025j, 0.075 + 0.0j]]],
        dtype=cdtype,
    )

    assert torch.allclose(H_minus_T, H_prev_T, atol=1e-6)
    assert torch.allclose(P_minus, torch.eye(2, dtype=cdtype) * 0.10, atol=1e-6)
    assert torch.allclose(K_k, expected_K, atol=1e-6)
    assert torch.allclose(H_hat_T, expected_H, atol=1e-6)
    assert torch.allclose(P_k, expected_P, atol=1e-6)
