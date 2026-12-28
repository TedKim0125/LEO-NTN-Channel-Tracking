"""Matched EKF benchmark with five channel estimators and a perfect-CSI BER reference."""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..kalman.channel_wrapper import resolve_device
from ..kalman.exp_kalman import _build_16qam_bit_lut, _syms_to_bits, collect_environment
from .config import Paper2Config
from .estimators import Paper2Estimators, kalman_beamspace_tracker
from .exp_kalman_hypothesis import _hard_16qam_data
from .openntn_channel import OpenNTNPaper2Channel
from .residual_doppler import amplitude_phase_ekf, ut_differential_power

OUT = Path(__file__).resolve().parents[2] / 'results' / 'core'
# Same pilot fit, A = exp(j*omega), P, Q and R for all three linear trackers.
# Only the symbol used by kalman_step differs. Score one-step prior decisions.
KF = {'DD-Kalman': 'dd_kalman', 'PB-Kalman': 'pb_kalman', 'GA-Kalman': 'ga_kalman'}
METHODS = ('EKF', 'DD-Kalman', 'PB-Kalman', 'DD-MMSE', 'EM', 'GA-Kalman')
PERFECT = 'Perfect CSI'
TRACKERS = ('DD-Kalman', 'PB-Kalman')


def core_config(backend):
    """Keep the three-iteration budget local to this benchmark."""
    return Paper2Config(channel_backend=backend, num_em_iters=3)


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class Observation:
    """One common noisy draw. Only GA-Kalman receives known payload symbols."""
    def __init__(self, ch, batch, est, snr, power):
        self.est, self.cfg, self.xi = est, ch.cfg, ch.xi_16qam
        self.S, self.T = est.S, est.T_sd
        y, r = ch.add_awgn_and_decouple(batch, snr)
        self.y, self.r = y.reshape(-1, est.S_tot), r.flatten()
        self.xp = batch.x_pilots.reshape(-1, self.S)
        self.xd = batch.x_data.reshape(-1, self.cfg.num_data_symbols)
        self.beta, self.power = batch.beta_norm.flatten(), power
        self.frames = len(y)

    def pilot(self):
        return self.est.stage1_pb_mmse(self.y, self.xp, self.r)

    def detect(self, h):
        return _hard_16qam_data(self.y[:, self.S:], h[:, self.S:], self.r, self.xi)

    def estimate(self, name, st, audit=False):
        if name == 'DD-MMSE':
            res = self.est.stage2_dd_mmse(self.y, self.xp, st, self.r)
            # The internal first decisions seed the fit. Score the refined channel.
            res.syms_hat = self.detect(res.h_hat_all)
            return res
        if name == 'EM':
            return self.est.stage2_em(self.y, self.xp, st, self.r, num_iters=self.cfg.num_em_iters)
        if name in KF:
            return kalman_beamspace_tracker(
                self.y, self.xp, self.xd if name == 'GA-Kalman' else None, st,
                self.r, self.xi, self.T, mode=KF[name], doppler_aided_a=True, record_prior=audit,
            )
        if name == 'EKF':
            return amplitude_phase_ekf(self.y, st, self.r, self.xi, self.cfg, self.beta,
                                       self.power, record_prior=audit)
        raise ValueError(f'Unknown estimator {name}')

    def end_to_end(self, name):
        """Timed path: from decoupled observations through hard decisions, including pilots."""
        return self.estimate(name, self.pilot())


def check_initialization(obs, st, dd, pb, ekf, audit):
    first = ekf.h_prior_data[:, 0]
    eq12 = st.alpha_hat.cdouble() * torch.exp(
        2j * torch.pi * st.nu_hat_hz.double() * obs.T * (obs.S + 1)
    )
    # Stage1Result stores rounded complex64 pilot gains. DD-KF uses the
    # same gains in complex128 to initialize its state at the last pilot.
    for key, a, b in (
        ('first_prior_vs_eq12', first, eq12),
        ('first_prior_vs_dd', first, dd.h_prior_data[:, 0]),
        ('pb_vs_dd_first_prior', pb.h_prior_data[:, 0], dd.h_prior_data[:, 0]),
    ):
        diff = (a - b).abs().max().item()
        if not np.isfinite(diff) or diff > 1e-10:
            raise ArithmeticError(f'{key}: {diff}')
        audit[key] = max(audit.get(key, 0.), diff)
    audit['dd_first_mismatch'] += int((dd.syms_hat[:, 0] != ekf.syms_hat[:, 0]).sum())
    audit['pb_vs_dd_first_mismatch'] += int((dd.syms_hat[:, 0] != pb.syms_hat[:, 0]).sum())
    # Independently check each feedback symbol outside the timed code.
    pb_expected = obs.detect(st.h_pred_all)
    if not torch.equal(pb.feedback_data, pb_expected):
        raise ArithmeticError('PB-Kalman feedback differs from open-loop PB-MMSE decisions')
    if not torch.equal(dd.feedback_data, dd.syms_hat):
        raise ArithmeticError('DD-Kalman feedback differs from its prior decisions')
    audit['feedback_symbols_checked'] += pb_expected.numel()
    audit['pb_vs_dd_feedback_differences'] += int((pb.feedback_data != dd.feedback_data).sum())
    audit['symbols'] += ekf.syms_hat.numel()


def tracker_diagnostics(obs, batch, estimates):
    """Post-hoc sums per data symbol for the two feedback paths, outside timing."""
    truth = batch.h_true.reshape_as(obs.y)[:, obs.S:].cdouble()
    ref = truth.abs()
    totals = [ref.square().sum(0)]
    for name in TRACKERS:
        result = estimates[name]
        h = result.h_hat_all[:, obs.S:].cdouble()
        # |h - truth|² = (|h| - |truth|)² + 2|h||truth|(1 - cos(phase error)).
        delta = (h - truth).abs().square()
        amp = (h.abs() - ref).square()
        wrong = (result.feedback_data - obs.xd).abs() > 1e-4
        phase = (h * truth.conj()).angle().abs()
        totals.extend((delta.sum(0), amp.sum(0), wrong.sum(0), (phase > torch.pi/4).sum(0)))
    return torch.stack(totals).cpu().numpy()


@torch.no_grad()
def simulate(cfg, device, frames, batch_size, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    ch = OpenNTNPaper2Channel(cfg, device=device, seed=seed)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s,
                           ch.xi_16qam, device=device)
    # Preserve the draw order of the full paired experiment (including AWGN).
    batches = [ch.sample_batch(min(batch_size, frames-i)) for i in range(0, frames, batch_size)]
    lut = _build_16qam_bit_lut(ch)
    powers = [ut_differential_power(ch, b.elev_deg).flatten() for b in batches]
    bit_count = frames * cfg.num_ut * cfg.num_data_symbols * cfg.num_bits_per_symbol
    labels = (*METHODS, PERFECT)
    stats = np.zeros((len(cfg.snr_db_list), len(labels), frames, 2))
    profiles = np.zeros((len(cfg.snr_db_list), 1 + 4*len(TRACKERS), cfg.num_data_symbols))
    energy = torch.cat([b.h_true.abs().square().double().sum((1, 2)) for b in batches]).cpu().numpy()
    rows, checks, timing_cases = [], [], {}
    for i, snr in enumerate(cfg.snr_db_list):
        t0 = time.perf_counter()
        audit = dict(snr_db=snr, symbols=0, dd_first_mismatch=0, pb_vs_dd_first_mismatch=0,
                     feedback_symbols_checked=0, pb_vs_dd_feedback_differences=0)
        for j, batch in enumerate(batches):
            obs = Observation(ch, batch, est, snr, powers[j])
            if j == 0:
                timing_cases[snr] = obs
            st = obs.pilot()
            sl = slice(j * batch_size, j * batch_size + obs.frames)

            def score(name, h, decisions):
                errors = _syms_to_bits(decisions, ch.xi_16qam, lut).reshape_as(batch.bits_data) != batch.bits_data
                dest = stats[i, labels.index(name), sl]
                dest[:, 1] = errors.sum((1, 2, 3)).cpu().numpy()
                if h is not None:
                    delta = h.reshape_as(batch.h_true) - batch.h_true
                    dest[:, 0] = delta.abs().square().double().sum((1, 2)).cpu().numpy()

            score(PERFECT, None, obs.detect(batch.h_true.reshape_as(obs.y)))
            estimates = {name: obs.estimate(name, st, audit=name in ('DD-Kalman', 'PB-Kalman', 'EKF'))
                         for name in METHODS}
            for name, result in estimates.items():
                score(name, result.h_hat_all, result.syms_hat)
            check_initialization(obs, st, estimates['DD-Kalman'], estimates['PB-Kalman'], estimates['EKF'], audit)
            profiles[i] += tracker_diagnostics(obs, batch, estimates)
        if not np.isfinite(stats[i]).all():
            raise ArithmeticError('Nonfinite estimates')
        checks.append(audit)
        for name, (sse, nerr) in zip(labels, stats[i].sum(axis=1)):
            rows.append(dict(snr_db=snr, method=name, frames=frames,
                             channel_nmse=sse/energy.sum() if name != PERFECT else None,
                             bit_errors=int(nerr), bits=bit_count, ber=nerr/bit_count))
        print(f'{rows[-len(labels)+labels.index("EM")]} ({time.perf_counter()-t0:.1f}s)', flush=True)
    save_csv(out / 'accuracy.csv', rows)
    save_csv(out / 'verification.csv', checks)
    np.savez_compressed(out / 'paired.npz', snr=cfg.snr_db_list, methods=labels,
                        channel_energy=energy, sse=stats[..., 0], bit_errors=stats[..., 1].astype(int),
                        profile_methods=TRACKERS, data_symbols=np.arange(cfg.num_pilots+1, cfg.frame_length+1),
                        profile_energy=profiles[:, 0], profile_sse=profiles[:, 1::4],
                        profile_amplitude_sse=profiles[:, 2::4],
                        profile_feedback_errors=profiles[:, 3::4].astype(int),
                        profile_phase_over_45=profiles[:, 4::4].astype(int))
    return rows, timing_cases


@torch.no_grad()
def benchmark(cases, seed, out, repeats=11):
    """Time the first matched batch at each SNR. Shuffle all method/SNR pairs per round."""
    rng = np.random.default_rng(seed)
    pairs = [(snr, method) for snr in cases for method in METHODS]
    times = {k: [] for k in pairs}
    for trial in range(-2, repeats):
        for index in rng.permutation(len(pairs)):
            snr, name = pairs[index]
            case = cases[snr]
            if case.y.is_cuda:
                torch.cuda.synchronize(case.y.device)
            start = time.perf_counter_ns()
            case.end_to_end(name)
            if case.y.is_cuda:
                torch.cuda.synchronize(case.y.device)
            elapsed = (time.perf_counter_ns() - start) * 1e-6 / case.frames
            if trial >= 0:
                times[snr, name].append(elapsed)
    rows = []
    for (snr, name), samples in times.items():
        q1, median, q3 = np.percentile(samples, [25, 50, 75])
        rows.append(dict(method=name, snr_db=snr, batch_frames=cases[snr].frames, median_ms=median,
                         q1_ms=q1, q3_ms=q3, **{f'ms_{i+1}': v for i, v in enumerate(samples)}))
    save_csv(out / 'runtime.csv', rows)
    return rows


def run(mode, device, backend, seed):
    cfg = core_config(backend)
    device = resolve_device(device)
    frames, batch = (1000, 50) if mode == 'full' else (100, 25)
    out = OUT / f'{mode}_{backend}_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    env = dict(collect_environment(device), config=asdict(cfg), seed=seed, frames=frames,
               batch_size=batch, threads=torch.get_num_threads(), base_commit='aa8dbfd',
               linear_kf=dict(transition='exp(j*2*pi*nu_PB*T)', modes=KF,
                              ber='one-step prior decisions', initial_symbol=cfg.num_pilots))
    (out / 'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    _, cases = simulate(cfg, device, frames, batch, seed, out)
    print('Timing all methods at all SNRs', flush=True)
    benchmark(cases, seed, out)
    from .plot_core import render
    render(out)
    print(f'Saved {out}')
