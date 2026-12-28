"""Replay the lowest SNR and diagnose the two feedback paths without changing them."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .exp_core import Observation, TRACKERS, core_config
from .estimators import Paper2Estimators
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import ut_differential_power


@torch.no_grad()
def check(out):
    env = json.loads((out / 'environment.json').read_text())
    cfg = core_config(env['config']['channel_backend'])
    device = env['device']
    torch.set_num_threads(env['threads'])
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=env['seed'])
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s,
                           ch.xi_16qam, device=device)
    n, b, s = env['frames'], env['batch_size'], cfg.num_pilots
    batches = [ch.sample_batch(min(b, n-i)) for i in range(0, n, b)]
    totals = np.zeros((2, 7))
    with np.load(out / 'paired.npz') as data:
        snr = float(data['snr'][0])
        ids = [list(data['methods']).index(name) for name in TRACKERS]
        sse = data['sse'][0, ids]
        energy = data['channel_energy']
    for j, batch in enumerate(batches):
        power = ut_differential_power(ch, batch.elev_deg).flatten()
        obs = Observation(ch, batch, est, snr, power)
        st = obs.pilot()
        for i, name in enumerate(TRACKERS):
            result = obs.estimate(name, st, audit=True)
            # Truth is used only to score the completed estimates.
            truth = batch.h_true.reshape_as(obs.y)
            err = (truth - result.h_hat_all).abs().square().double()
            replay = err.reshape(obs.frames, -1).sum(1).cpu().numpy()
            np.testing.assert_allclose(replay, sse[i, j*b:j*b+obs.frames], rtol=1e-8, atol=1e-10)
            h = result.h_hat_all[:, s:].cdouble()
            target = truth[:, s:].cdouble()
            # Replace only the estimated magnitude for scoring. Preserve pilot errors.
            same_magnitude = torch.polar(target.abs(), h.angle())
            corrected = (same_magnitude - target).abs().square().sum() + err[:, :s].sum()
            tail = result.feedback_data[:, -15:]
            totals[i] += [corrected.item(), h[:, -15:].abs().sum().item(),
                          target[:, -15:].abs().sum().item(), (tail.abs() < 0.6).sum().item(),
                          tail.numel(), tail.abs().square().sum().item(), err.sum().item()]
    for name, (corrected, amp, ref, inner, count, power, actual) in zip(TRACKERS, totals):
        print(f'{snr:g} dB  {name}  NMSE={actual/energy.sum():.6f}  '
              f'NMSE with true data magnitudes={corrected/energy.sum():.6f}  '
              f'last 15 symbols: magnitude ratio={amp/ref:.6f}, '
              f'inner QAM fraction={inner/count:.6f}, feedback energy={power/count:.6f}')
    # Resample whole frames in pairs so each frame retains all ten users.
    idx = np.random.default_rng(42).integers(n, size=(5000, n))
    gap = (sse[0]-sse[1])[idx].sum(1) / energy[idx].sum(1)
    print('DD minus PB, paired 95% bootstrap interval', np.quantile(gap, [.025, .975]))


if __name__ == '__main__':
    check(Path(sys.argv[1]))
