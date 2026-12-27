"""Run from the project root with PYTHONPATH=. and the project virtualenv."""
import csv
from pathlib import Path
import torch
from leo_channel_tracking.doppler_aided.exp_transition import (
    OpenNTNPaper2Channel, Paper2Config, Paper2Estimators,
    kalman_beamspace_tracker, _hard_16qam_data, run_group1_raw_y_sb_kalman,
)

out = Path(__file__).resolve().parent

def write(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg=Paper2Config()
    ch=OpenNTNPaper2Channel(cfg,device="cpu",seed=42)
    S,L,T=cfg.num_pilots,cfg.frame_length,cfg.ofdm_symbol_duration_s
    xi=ch.xi_16qam
    est=Paper2Estimators(S,L,T,xi,device="cpu")
    batches=[ch.sample_batch(50) for i in range(20)]
    energy=sum(b.h_true.abs().square().double().sum().item() for b in batches)
    rows=[]
    profile=[]
    for snr in cfg.snr_db_list:
        se={}
        err=torch.zeros((2,L-S),dtype=torch.long)
        links,clean,first_diff,exact_clean=0,0,0,0
        for j,b in enumerate(batches):
            y,r=ch.add_awgn_and_decouple(b,snr)
            y,r=y.reshape(-1,L),r.flatten()
            xp=b.x_pilots.reshape(-1,S)
            st=est.stage1_pb_mmse(y,xp,r)
            pb=_hard_16qam_data(y[:,S:],st.h_pred_all[:,S:],r,xi).to(y.dtype)
            fixed=run_group1_raw_y_sb_kalman(y,xp,None,pb,st,r,T,True,"pb_mmse")
            def kf(feedback=None, mode="dd_kalman", q=None, doppler=True):
                return kalman_beamspace_tracker(y,xp,feedback,st,r,xi,T,block_size=1,mode=mode,
                                                q_var=q,doppler_aided_a=doppler)
            dd=kf()
            # This legacy branch and the Q=2 ablation are project controls.
            raw=kf(doppler=False)
            assert torch.equal(raw.syms_hat,pb)
            big_q=kf(pb,"ga_kalman",torch.full_like(r,2.0))
            x=b.x_data.reshape(-1,L-S)
            ga=kf(x,"ga_kalman")
            raw_ga=kf(x,"ga_kalman",doppler=False)
            if j==0:
                # Supplying false labels must leave the DD results unchanged.
                wrong=kf(-x)
                assert torch.equal(wrong.h_hat_all,dd.h_hat_all)
                assert torch.equal(wrong.syms_hat,dd.syms_hat)
                assert not torch.equal(ga.h_hat_all,kf(-x,"ga_kalman").h_hat_all)
                # Feed PB decisions into exactly the same update as the GA run.
                torch.testing.assert_close(fixed,kf(pb,"ga_kalman").h_hat_all,atol=1e-10,rtol=1e-10)
            for name,h in [('pb_prediction',st.h_pred_all),('legacy_pb',raw.h_hat_all),
                           ('legacy_ga',raw_ga.h_hat_all),('rotation_Q2_pb',big_q.h_hat_all),
                           ('rotation_pb',fixed),('rotation_dd',dd.h_hat_all),('rotation_ga',ga.h_hat_all)]:
                se[name]=se.get(name,0.)+(h.reshape_as(b.h_true)-b.h_true).abs().square().double().sum().item()
            links+=len(x)
            err[0]+=(pb!=x).sum(0)
            err[1]+=(dd.syms_hat!=x).sum(0)
            first_diff+=(dd.syms_hat[:,0]!=pb[:,0]).sum().item()
            ok=(dd.syms_hat==x).all(1)
            clean+=ok.sum().item()
            exact_clean+=((dd.h_hat_all==ga.h_hat_all).all(1)&ok).sum().item()
        assert clean==exact_clean and first_diff==0
        record={'snr_db':snr,**{k+'_nmse':v/energy for k,v in se.items()},'data_symbols':links*(L-S),
                'links':links,'dd_error_free_links':clean,'identical_to_ga_on_clean_links':exact_clean,
                'first_decision_mismatch_pb_dd':first_diff}
        for k,label in enumerate(('pb','dd')):
            record[label+'_errors']=int(err[k].sum())
            for where,e in [('first10',err[k,:10]),('last10',err[k,-10:]),('all',err[k])]:
                record[label+'_'+where+'_ser']=float(e.sum())/(links*len(e))
        rows.append(record)
        for m in range(L-S):
            profile.append(dict(snr_db=snr,data_symbol=m+1,links=links,pb_errors=int(err[0,m]),dd_errors=int(err[1,m])))
        print(snr,round(record["rotation_dd_nmse"],7),round(record["rotation_ga_nmse"],7),clean,flush=True)
        write('feedback.csv',rows)
        write('per_symbol.csv',profile)

if __name__=='__main__':
    main()
