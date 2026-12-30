"""Kalman update for the three linear trackers in Figure 1."""
from typing import Tuple

import torch


def kalman_step(
    H_hat_prev_T: torch.Tensor,
    P_prev: torch.Tensor,
    Y_k_T: torch.Tensor,
    D_k_T: torch.Tensor,
    A: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one exact symbol-by-symbol Kalman predict + update step in transposed matrix form.

    Parameters
    ----------
    H_hat_prev_T : [batch, N_t, N_r], complex
    P_prev       : [batch, N_t, N_t], complex
    Y_k_T        : [batch, 1, N_r], complex
    D_k_T        : [batch, 1, N_t], complex
    A            : [N_t, N_t] or [batch, N_t, N_t], complex
    Q            : [N_t, N_t] or [batch, N_t, N_t], complex
    R            : [1, 1] or [batch, 1, 1], complex

    Returns
    -------
    H_hat_T   : [batch, N_t, N_r] posterior channel estimate
    P_k       : [batch, N_t, N_t] posterior error covariance
    H_minus_T : [batch, N_t, N_r] prior predicted channel
    P_minus   : [batch, N_t, N_t] prior error covariance
    K_k       : [batch, N_t, 1] Kalman gain
    """
    # 1. Predict
    H_minus_T = torch.matmul(A, H_hat_prev_T)
    P_minus = torch.matmul(torch.matmul(A, P_prev), A.mH) + Q

    # 2. Kalman Gain
    D_H = D_k_T.mH                                      # [batch, N_t, 1]
    Pm_DH = torch.matmul(P_minus, D_H)                  # [batch, N_t, 1]
    S_k = torch.matmul(D_k_T, Pm_DH) + R                # [batch, 1, 1]

    if S_k.shape[-1] == 1:
        K_k = Pm_DH / S_k
    else:
        K_k = torch.linalg.solve(S_k.mH, Pm_DH.mH).mH

    # 3. Measurement Update
    innovation = Y_k_T - torch.matmul(D_k_T, H_minus_T) # [batch, 1, N_r]
    H_hat_T = H_minus_T + torch.matmul(K_k, innovation)

    D_Pm = torch.matmul(D_k_T, P_minus)                 # [batch, 1, N_t]
    P_k = P_minus - torch.matmul(K_k, D_Pm)
    P_k = 0.5 * (P_k + P_k.mH)

    return H_hat_T, P_k, H_minus_T, P_minus, K_k
