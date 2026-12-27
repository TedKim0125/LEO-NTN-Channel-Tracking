"""Symbol-by-symbol attribution diagnostics. Run from project root with PYTHONPATH=."""
from pathlib import Path
import csv
import numpy as np
import torch
from leo_channel_tracking.doppler_aided.exp_transition import (
    OpenNTNPaper2Channel, Paper2Config, Paper2Estimators, _hard_16qam_data,
    kalman_beamspace_tracker, amplitude_phase_ekf, ut_differential_power,
    _build_16qam_bit_lut, _syms_to_bits,
)
from leo_channel_tracking.doppler_aided.estimators import Stage1Result, EstimatorResult
from leo_channel_tracking.doppler_aided.residual_doppler import _drift_powers

out = Path(__file__).resolve().parent


def polar(y, st, r, xi, cfg, beta, power, use_rate=True, use_amp=True, feedback=None):
    """Symbol-by-symbol EKF reference recursion. Setting a slope variance to zero fixes that slope."""
    S, T = cfg.num_pilots, cfg.ofdm_symbol_duration_s
    r = r.double()
    q_ls, q_ut = _drift_powers(r, beta, power.expand_as(r), cfg)
    g = st.alpha_hat.cdouble()
    a, theta = g.abs().clamp_min(1e-8), g.angle()
    p = torch.stack((r / (2 * S), r / (2 * S) / a.square()), 1)
    u = torch.stack((q_ut / 2, (q_ls + q_ut / 2) / a.square()), 1)
    if not use_rate:
        u[:, 1] = 0.0
    if not use_amp:
        u[:, 0] = 0.0
    b, c = torch.zeros_like(p), torch.zeros_like(p)
    rotation = torch.exp(2j * torch.pi * st.nu_hat_hz.double()[:, None] * (T * torch.arange(1, y.shape[1] + 1, dtype=torch.double)))
    residual = y * rotation.conj()
    post = [st.h_pred_all[:, :S]]
    prior, decisions = [], []
    for t in range(S, y.shape[1]):
        D = (S + 1) / 2.0 if t == S else 1.0
        a = (a + D * b[:, 0]).clamp_min(1e-8)
        theta = theta + D * b[:, 1]
        p, c = p + 2 * D * c + D**2 * u, c + D * u
        unit = torch.exp(1j * theta)
        prior.append(a * unit * rotation[:, t])
        eq = residual[:, t] * (a * unit.conj() / (a.square() + r))
        sym = xi[(eq[:, None] - xi.cdouble()).abs().argmin(1)].cdouble()
        decisions.append(sym)
        d = sym if feedback is None else feedback[:, t - S].cdouble()
        energy = d.abs().square()
        z = d.conj() * residual[:, t] * unit.conj() / energy
        innov = torch.stack((z.real - a, z.imag), 1)
        jac = torch.stack((torch.ones_like(a), a), 1)
        noise = (r / (2 * energy))[:, None]
        den = jac.square() * p + noise
        correction = jac * innov / den
        b = b + c * correction
        a = (a + p[:, 0] * correction[:, 0]).clamp_min(1e-8)
        theta = theta + p[:, 1] * correction[:, 1]
        u, p, c = (u - (jac * c).square() / den).clamp_min(0), p * noise / den, c * noise / den
        post.append(((a * torch.exp(1j * theta)) * rotation[:, t])[:, None])
    return EstimatorResult(
        torch.cat(post, 1).to(y.dtype),
        st.nu_hat_hz + b[:, 1] / (2 * torch.pi * T),
        syms_hat=torch.stack(decisions, 1).to(y.dtype),
        h_prior_data=torch.stack(prior, 1),
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg = Paper2Config()
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    xi = ch.xi_16qam
    est = Paper2Estimators(S, L, T, xi, device="cpu")
    lut = _build_16qam_bit_lut(ch)
    batches = [ch.sample_batch(50) for _ in range(20)]
    den = sum(b.h_true.abs().square().double().sum().item() for b in batches)
    den_d = sum(b.h_true[:, :, S:].abs().square().double().sum().item() for b in batches)
    bits = sum(b.bits_data.numel() for b in batches)
    rows = []
    for snr in cfg.snr_db_list:
        values = {}
        for batch in batches:
            y, r = ch.add_awgn_and_decouple(batch, snr)
            if snr not in (0.0, 5.0):
                continue
            y, r = y.reshape(-1, L), r.flatten()
            xp = batch.x_pilots.reshape(-1, S)
            xd = batch.x_data.reshape(-1, L - S)
            st = est.stage1_pb_mmse(y, xp, r)
            beta, power = batch.beta_norm.flatten(), ut_differential_power(ch, batch.elev_deg).flatten()
            sat = batch.nu_sat_hz.flatten().double()
            rot = torch.exp(2j * torch.pi * sat[:, None] * est.t_all)
            alpha = (st.h_pilot_mmse.cdouble() * rot[:, :S].conj()).mean(-1)
            known = Stage1Result(st.h_pilot_mmse, sat, alpha.to(y.dtype), (alpha[:, None] * rot).to(y.dtype))

            def linear(stage=st, mode="dd_kalman", fb=None):
                return kalman_beamspace_tracker(
                    y, xp, fb, stage, r, xi, T, mode=mode, doppler_aided_a=True, record_prior=True
                )

            def ekf(stage=st):
                return amplitude_phase_ekf(y, stage, r, xi, cfg, beta, power, record_prior=True)

            def test(**opts):
                return polar(y, st, r, xi, cfg, beta, power, **opts)

            def score(model, result, det=None):
                est_bits = _syms_to_bits(result.syms_hat if det is None else det, xi, lut)
                errors = est_bits.reshape_as(batch.bits_data) != batch.bits_data
                t = batch.h_true
                hd = t[:, :, S:]
                full = (result.h_hat_all.reshape_as(t) - t).abs().square().double().sum().item()
                pred = (result.h_prior_data.reshape_as(hd) - hd).abs().square().double().sum().item()
                vec = np.array([full, pred, errors.sum().item(), errors.any(-1).sum().item()])
                values[model] = values.get(model, 0.0) + vec

            pb_kf = linear(mode="pb_kalman")
            dd_kf = linear(mode="dd_kalman")
            ga_kf = linear(mode="ga_kalman", fb=xd)
            e = ekf()
            mirror = test()
            torch.testing.assert_close(mirror.h_hat_all, e.h_hat_all, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(mirror.h_prior_data, e.h_prior_data, atol=1e-10, rtol=1e-10)
            assert torch.equal(mirror.syms_hat, e.syms_hat)
            assert torch.equal(e.syms_hat[:, 0], dd_kf.syms_hat[:, 0])
            pb = _hard_16qam_data(y[:, S:], st.h_pred_all[:, S:], r, xi).to(y.dtype)
            assert torch.equal(pb[:, 0], dd_kf.syms_hat[:, 0])
            score("PB_Kalman", pb_kf)
            score("DD_Kalman", dd_kf)
            score("GA_Kalman", ga_kf)
            score("EKF", e)
            score("EKF_no_frequency_update", test(use_rate=False))
            score("EKF_no_amplitude_slope", test(use_amp=False))
            score("EKF_replay_DD_KF_decisions", test(feedback=dd_kf.syms_hat))
            score("known_sat_DD_Kalman", linear(known, mode="dd_kalman"))
            score("known_sat_EKF", ekf(known))
        for label, (f, d, be, se) in values.items():
            row = dict(
                snr_db=snr,
                model=label,
                frame_nmse=f / den,
                prior_nmse=d / den_d,
                bit_errors=int(be),
                bits=bits,
                ber=be / bits,
                symbol_errors=int(se),
            )
            print(label, round(f / den, 7), round(d / den_d, 7), int(be), flush=True)
            rows.append(row)
        if values:
            with (out / "attribution.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        if snr == 5.0:
            break


if __name__ == "__main__":
    main()
