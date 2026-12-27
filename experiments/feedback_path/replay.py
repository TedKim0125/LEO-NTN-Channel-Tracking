"""Paired diagnostic of first decision error propagation. Not a deployable receiver.
From the project root, run PYTHONPATH=. .venv/bin/python /path/to/replay.py
"""
from pathlib import Path
import csv
from unittest.mock import patch

import torch
from leo_channel_tracking.doppler_aided import estimators
from leo_channel_tracking.doppler_aided.exp_transition import (
    OpenNTNPaper2Channel, Paper2Config, Paper2Estimators, _hard_16qam_data,
)

OUT = Path(__file__).resolve().parent
STEP = estimators.kalman_step


def write(name, rows):
    with (OUT / name).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg = Paper2Config()
    ch = OpenNTNPaper2Channel(cfg, device="cpu", seed=42)
    S, L, T = cfg.num_pilots, cfg.frame_length, cfg.ofdm_symbol_duration_s
    xi = ch.xi_16qam
    est = Paper2Estimators(S, L, T, xi, device="cpu")
    batches = [ch.sample_batch(50) for _ in range(20)]
    rows, profile, sensitivity = [], [], []
    for snr in cfg.snr_db_list:
        cases, weights_test = [], []
        for b in batches:
            y, r = ch.add_awgn_and_decouple(b, snr)
            if snr not in (-5., 0., 5.):
                # Draw noise for the skipped SNRs to preserve the project sweep.
                continue
            y, r = y.reshape(-1, L), r.flatten()
            xp = b.x_pilots.reshape(-1, S)
            st = est.stage1_pb_mmse(y, xp, r)

            def run():
                return estimators.kalman_beamspace_tracker(
                    y.cdouble(), xp, None, st, r, xi, T, block_size=1, mode="dd_kalman",
                    doppler_aided_a=True, record_prior=True,
                )

            weights = []
            def baseline_step(h, p, obs, d, a, q, noise):
                result = STEP(h, p, obs, d, a, q, noise)
                weights.append((result[4]*d).real.flatten())
                return result

            with patch.object(estimators, 'kalman_step', baseline_step):
                ref = run()
            w = torch.stack(weights, 1)
            assert (w > 0).all() and (w < 1).all()
            x = b.x_data.reshape(-1, L-S).cdouble()
            wrong = ref.syms_hat != x
            ids = torch.arange(L-S)[None, :]
            first = torch.where(wrong, ids, L-S).min(1).values
            fixed = _hard_16qam_data(y[:, S:], st.h_pred_all[:, S:], r, xi)
            assert torch.equal(fixed[:, 0], ref.syms_hat[:, 0])
            calls = []
            def replay_step(h, p, obs, d, a, q, noise):
                k = len(calls)
                selected = first == k
                calls.append(selected)
                # The regular DD decision has already been recorded. The only
                # intervention is the feedback symbol of this one update.
                assert torch.equal(d[selected, 0, 0], ref.syms_hat[selected, k])
                d = d.clone()
                d[selected, 0, 0] = x[selected, k]
                return STEP(h, p, obs, d, a, q, noise)

            with patch.object(estimators, 'kalman_step', replay_step):
                alt = run()
            assert torch.equal(torch.stack(calls, 1), ids == first[:, None])
            past = ids <= first[:, None]
            assert torch.equal(ref.syms_hat[past], alt.syms_hat[past])
            assert torch.equal(ref.h_prior_data[past], alt.h_prior_data[past])
            assert torch.equal(ref.h_hat_all[:, S:][ids < first[:,None]],
                               alt.h_hat_all[:, S:][ids < first[:,None]])
            if snr == 5.0:
                # Stress test only: change the MEAN update on the first error.
                # Same wrong symbol, same P on that update. No change elsewhere.
                def override(mode):
                    counter = []
                    def step(h, p, obs, d, a, q, noise):
                        k = len(counter)
                        selected = first == k
                        counter.append(selected)
                        post, p_next, pred, p_pred, gain = STEP(h, p, obs, d, a, q, noise)
                        assert torch.equal(d[selected, 0, 0], ref.syms_hat[selected, k])
                        if mode == "skip_mean":
                            post[selected] = pred[selected]
                        elif mode == "half_gain":
                            post[selected] = (pred[selected] + post[selected])/2
                        elif mode == "full_observation":
                            post[selected] = obs[selected] / d[selected]
                        else:
                            raise ValueError(mode)
                        return post, p_next, pred, p_pred, gain
                    with patch.object(estimators, 'kalman_step', step):
                        test = run()
                    assert torch.equal(ref.syms_hat[past], test.syms_hat[past])
                    assert torch.equal(ref.h_prior_data[past], test.h_prior_data[past])
                    return test.syms_hat != x
                weights_test.append(torch.stack([
                    override("skip_mean"), override("half_gain"), wrong,
                    override("full_observation"), alt.syms_hat != x,
                ], 0))
            cases.append((wrong, alt.syms_hat != x, first, w, fixed != x))
        if not cases:
            continue
        ref, alt, first, w, pb = [torch.cat(col) for col in zip(*cases)]
        delay = torch.arange(L-S)[None,:] - first[:,None]
        later = delay > 0
        def count(z):
            return z.sum().item()
        changed_good = count(ref & ~alt & later)
        changed_bad = count(~ref & alt & later)
        assert changed_good-changed_bad == count(ref)-count(alt)
        row = dict(snr_db=snr, user_frames=len(first), data_symbols=ref.numel(),
                   first_errors=count(first < L-S), first_errors_with_later_symbols=count(first < L-S-1),
                   baseline_errors=count(ref), later_positions=count(later),
                   baseline_later_errors=count(ref & later), replay_later_errors=count(alt & later),
                   later_wrong_to_correct=changed_good, later_correct_to_wrong=changed_bad,
                   pb_total_errors=count(pb), pb_last10_ser=count(pb[:, -10:])/(10*len(first)),
                   dd_last10_ser=count(ref[:, -10:])/(10*len(first)),
                   median_weight_first=w[:,0].median().item(), median_weight_data11to75=w[:,10:].median().item())
        rows.append(row)
        for k in range(1,L-S):
            mask = delay == k
            profile.append(dict(snr_db=snr, symbols_after_first_error=k, positions=count(mask),
                                baseline_errors=count(mask & ref), replay_errors=count(mask & alt),
                                wrong_to_correct=count(mask & ref & ~alt), correct_to_wrong=count(mask & ~ref & alt)))
        if weights_test:
            modes = ("skip_mean", "half_gain", "normal", "full_observation", "oracle_first_feedback")
            for name, decisions in zip(modes, torch.cat(weights_test, dim=1)):
                assert torch.equal(ref[~later], decisions[~later])
                sensitivity.append(dict(
                    snr_db=snr, mode=name, first_errors=count(first < L-S),
                    first_with_followup=count(first < L-S-1), later_positions=count(later),
                    later_errors=count(decisions & later),
                    next_errors=count(decisions & (delay == 1)),
                    wrong_to_correct=count(ref & ~decisions & later),
                    correct_to_wrong=count(~ref & decisions & later),
                    affected_frames=count((decisions & later).any(1))))
            write("weight_test.csv", sensitivity)
        print(row, flush=True)
        write("first_error.csv", rows)
        write("by_lag.csv", profile)
        if snr == 5.:
            break


if __name__ == "__main__":
    main()
