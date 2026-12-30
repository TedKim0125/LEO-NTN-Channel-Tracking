"""Independent raw I/Q reference, time indexing and matched controls."""
import csv
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from leo_channel_tracking.doppler_aided import (
    Paper2Config, Stage1Result, amplitude_phase_ekf, estimators,
)
from leo_channel_tracking.doppler_aided.exp_core import (
    METHODS, PERFECT, TRACKERS, simulate, Observation, core_config,
)
from leo_channel_tracking.doppler_aided.plot_core import make_figure, render


@pytest.mark.parametrize('nu', [-17300.0, 0.0, 23800.0])
def test_native_ekf_from_last_pilot_full_iq(nu):
    """Unprojected EKF using a dense 2x4 Jacobian and Joseph covariance."""
    cfg = Paper2Config()
    S, T, L = cfg.num_pilots, cfg.ofdm_symbol_duration_s, cfg.frame_length
    alpha = 0.72 - 0.41j
    a = abs(alpha)
    omega = nu * 2 * np.pi * T
    t = np.arange(1, L+1)
    h_pb = alpha * np.exp(1j * t * omega)
    h = (a + 0.0002*(t-8))*np.exp(1j*(np.angle(alpha) + t*omega + (t-8)*.006))
    xi = np.array([complex(i,j) for i in (-3,-1,1,3) for j in (-3,-1,1,3)]) / np.sqrt(10)
    rng = np.random.default_rng(127)
    y = h*rng.choice(xi, L) + .055*(rng.normal(size=L)+1j*rng.normal(size=L))
    r, beta, power = .026, 1.11, 37.5
    arr = lambda x: torch.tensor([x], dtype=torch.float64)
    pred = torch.from_numpy(h_pb[None])
    stage = Stage1Result(pred[:, :S], arr(nu), torch.tensor([alpha], dtype=torch.cdouble), pred)
    result = amplitude_phase_ekf(torch.from_numpy(y[None]), stage, arr(r), torch.from_numpy(xi),
                                 cfg, arr(beta), arr(power), record_prior=True)
    assert result.h_prior_data.shape == (1, 75)
    assert result.syms_hat.shape == (1, 75)
    torch.testing.assert_close(result.h_hat_all[:, :S], pred[:, :S])
    assert result.h_prior_data[0, 0].item() == pytest.approx(h_pb[15], abs=1e-13)

    # Initialize exactly at 15. No long step in the data loop.
    x = np.array([abs(h_pb[14]), 0., np.angle(h_pb[14]), omega])
    F = np.array([[1., 1., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 1.], [0., 0., 0., 1.]])
    v = beta * (2*np.pi*T)**2 * power / 2
    w = (6*r/(15*224) + v) / a**2
    p = r/30
    P = np.array([[p+49*v, 7*v, 0, 0], [7*v, v, 0, 0],
                  [0, 0, p/a**2+49*w, 7*w], [0, 0, 7*w, w]])
    R = np.eye(2)*r/2
    for idx, yy in enumerate(y[15:]):
        x = F @ x
        P = F @ P @ F.T
        prior = x[0]*np.exp(1j*x[2])
        assert result.h_prior_data[0, idx].item() == pytest.approx(prior, abs=2e-11)
        d = xi[np.abs(yy*prior.conjugate()/(abs(prior)**2+r)-xi).argmin()]
        assert result.syms_hat[0, idx].item() == d
        b = d*np.exp(1j*x[2])
        H = np.array([[b.real, 0, -x[0]*b.imag, 0], [b.imag, 0, x[0]*b.real, 0]])
        K = np.linalg.solve(H @ P @ H.T + R, H @ P).T
        err = yy - d*prior
        x += K @ np.array([err.real, err.imag])
        I_KH = np.eye(4)-K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T
        post = x[0]*np.exp(1j*x[2])
        assert result.h_hat_all[0, 15+idx].item() == pytest.approx(post, abs=2e-11)
    assert result.nu_hat_hz.item() == pytest.approx(x[3]/(2*np.pi*T), abs=2e-8)


@pytest.fixture(scope='module')
def core_sample(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('ekf_core')
    cfg = core_config('paper2_analytic')
    cfg.snr_db_list = (5.,)
    rows = simulate(cfg, 'cpu', 3, 2, 19, tmp_path)
    env = dict(config=asdict(cfg), frames=3, batch_size=2, device='cpu', threads=1)
    (tmp_path/'environment.json').write_text(json.dumps(env))
    return tmp_path, rows


@pytest.fixture(scope='module')
def observation():
    from leo_channel_tracking.doppler_aided import OpenNTNPaper2Channel, Paper2Estimators
    from leo_channel_tracking.doppler_aided.residual_doppler import ut_differential_power

    cfg = core_config('paper2_analytic')
    ch = OpenNTNPaper2Channel(cfg, device='cpu', seed=19)
    batch = ch.sample_batch(2)
    est = Paper2Estimators(cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s,
                           ch.xi_16qam, device='cpu')
    return Observation(ch, batch, est, 5., ut_differential_power(ch, batch.elev_deg).flatten())


def test_core_counts_and_identical_controls(core_sample):
    tmp_path, rows = core_sample
    measured = {row['method']: row for row in rows}
    assert set(measured) == {'EKF', 'DD-Kalman', 'PB-Kalman', 'DD-MMSE', 'EM', 'GA-Kalman', 'Perfect CSI'}
    assert measured[PERFECT]['channel_nmse'] is None
    assert all(np.isfinite(measured[m]['channel_nmse']) for m in METHODS)
    data = np.load(tmp_path/'paired.npz')
    assert list(data['methods']) == list(measured)
    assert list(data['profile_methods']) == list(TRACKERS)
    np.testing.assert_array_equal(data['data_symbols'], np.arange(16, 91))
    assert data['profile_energy'].shape == (1, 75)
    assert data['profile_sse'].shape == (1, 2, 75)
    assert (data['profile_amplitude_sse'] <= data['profile_sse'] + 1e-12).all()
    assert (data['profile_feedback_errors'] <= 30).all()
    assert (data['profile_phase_over_45'] <= 30).all()
    for i, name in enumerate(METHODS):
        assert measured[name]['channel_nmse'] == pytest.approx(data['sse'][0, i].sum()/data['channel_energy'].sum())
        assert measured[name]['bit_errors'] == data['bit_errors'][0, i].sum()
    for row in rows:
        assert row['bits'] == 9000
        assert row['ber'] == row['bit_errors']/9000
    with (tmp_path/'verification.csv').open() as f:
        audit = next(csv.DictReader(f))
    assert int(audit['symbols']) == 2250
    assert int(audit['dd_first_mismatch']) == 0
    assert int(audit['feedback_symbols_checked']) == 2250
    assert int(audit['pb_vs_dd_first_mismatch']) == 0
    assert float(audit['pb_vs_dd_first_prior']) == 0
    assert int(audit['pb_vs_dd_feedback_differences']) > 0
    assert float(audit['first_prior_vs_dd']) < 1e-12


def test_combined_figure_exports(core_sample):
    tmp_path, _ = core_sample
    render(tmp_path)
    figures = [f for f in tmp_path.iterdir() if f.suffix in ('.pdf', '.svg', '.png')]
    assert {f.name for f in figures} == {'figure1.png', 'figure1.pdf', 'figure1.svg'}
    assert all(f.stat().st_size > 1000 for f in figures)


def test_figure1_layout_and_measured_insets(core_sample):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    tmp_path, rows = core_sample
    env = json.loads((tmp_path/'environment.json').read_text())
    data = [dict(r, snr_db=db) for db in (-5., -2.5, 5.) for r in rows]
    fig = make_figure(env, data)
    try:
        top, bottom = fig.axes
        assert top.get_position().y0 > bottom.get_position().y1
        fig.canvas.draw()
        for ax in (top, bottom):
            assert ax.get_legend() is not None
            box, = [p for p in ax.patches if isinstance(p, Rectangle)]
            inset, = ax.child_axes
            np.testing.assert_allclose(
                ax.transData.transform(inset.viewLim.get_points()),
                box.get_window_extent().get_points(),
            )
            assert inset.get_yscale() == ax.get_yscale()
            assert -2.5 < inset.get_xlim()[1] < 5.
            for main, detail in zip(ax.lines, inset.lines, strict=True):
                np.testing.assert_array_equal(main.get_xydata(), detail.get_xydata())
    finally:
        plt.close(fig)


def test_em_uses_third_iteration_for_accuracy(observation):
    obs = observation
    assert obs.cfg.num_em_iters == core_config('openntn_cdl').num_em_iters == 3
    st = obs.pilot()
    path = obs.est.stage2_em(obs.y, obs.xp, st, obs.r, num_iters=4, record_history=True)
    assert not torch.equal(path.h_iter_history[2], path.h_iter_history[3])
    result = obs.estimate('EM', st)
    torch.testing.assert_close(result.h_hat_all, path.h_iter_history[2], atol=0, rtol=0)


def test_pb_and_dd_change_only_feedback(observation, monkeypatch):
    """Inspect the symbols and system matrices at the Kalman step itself."""
    obs = observation
    st = obs.pilot()
    step = estimators.kalman_step
    calls = []

    def capture(h, p, y, d, a, q, r):
        calls.append((h, p, y, d, a, q, r))
        return step(h, p, y, d, a, q, r)

    monkeypatch.setattr(estimators, 'kalman_step', capture)
    pb = obs.estimate('PB-Kalman', st, audit=True)
    pb_steps = calls.copy()
    calls.clear()
    dd = obs.estimate('DD-Kalman', st, audit=True)
    assert len(pb_steps) == len(calls) == 75
    for j in (0, 1):
        assert torch.equal(pb_steps[0][j], calls[0][j])
    rotation = torch.exp(2j * torch.pi * st.nu_hat_hz.double() * obs.T)
    for left, right in zip(pb_steps, calls):
        torch.testing.assert_close(left[4].flatten(), rotation)
        for j in (2, 4, 5, 6):  # received y, transition, Q and R
            assert torch.equal(left[j], right[j])
    pb_feedback = torch.cat([args[3].squeeze(-1) for args in pb_steps], dim=1)
    dd_feedback = torch.cat([args[3].squeeze(-1) for args in calls], dim=1)
    assert torch.equal(pb_feedback, obs.detect(st.h_pred_all))
    assert torch.equal(dd_feedback, dd.syms_hat)
    assert not torch.equal(pb_feedback, dd_feedback)
    assert not torch.equal(pb_feedback, pb.syms_hat)
    for result in (pb, dd):
        assert torch.equal(result.syms_hat, estimators_decisions(obs, result.h_prior_data))


def estimators_decisions(obs, prior):
    """Direct hard decisions from the one-step predicted CSI, for BER only."""
    y = obs.y[:, obs.S:].cdouble()
    equalized = prior.conj() * y / (prior.abs().square() + obs.r.double()[:, None])
    return obs.xi[(equalized[:, :, None] - obs.xi).abs().argmin(dim=-1)]
