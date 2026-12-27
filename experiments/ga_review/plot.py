"""Make a three-panel diagnostic from existing CSV files."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter
base=Path(__file__).resolve().parent
def read(filename):
    with (base/filename).open() as f:
        return list(csv.DictReader(f))
paper=read('figure1b_approx.csv')
current=read('feedback.csv')
prof=[r for r in read('per_symbol.csv') if float(r['snr_db'])==5]
assert (len(paper),len(current),len(prof))==(16,7,75)
def vals(rows,k):
    return np.array([float(t[k]) for t in rows])
styles={'pb':('#545E6B','s',(0,(1.4,1.6))),'fix':('#B07500','^',(0,(5,1.5,1,1.5))),
        'dd':('#006ABD','o',(0,(3.0,1.35))),'ga':('#181D26','x','-')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#546071',
                     'text.color':'#18283a','axes.labelcolor':'#18283a','xtick.color':'#18283a',
                     'ytick.color':'#18283a','axes.linewidth':.7,'axes.axisbelow':True})
fig,axs=plt.subplots(1,3,figsize=(11.3,3.95))
fig.subplots_adjust(left=.065,right=.986,top=.82,bottom=.24,wspace=.32)
for i,ax in enumerate(axs):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=9))
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(2.,5.),numticks=24))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major',color='#d9e0e8',lw=.55)
    ax.grid(which='minor',axis='y',color='#e6ebf0',lw=.34)
    ax.set_title(['(a) Paper, Fig. 1(b) · approximate','(b) Project · matched Doppler KF','(c) Feedback errors at 5 dB'][i],pad=8,fontsize=10,weight='bold')
    ax.tick_params(labelsize=8)
    if i<2:
        ax.set_ylim(3.5e-4,1)
        ax.set_xlim(-5.6,10.6)
        ax.set_xticks([-5,-2.5,0,2.5,5,7.5,10],['−5','−2.5','0','2.5','5','7.5','10'])
        ax.set_xlabel('SNR (dB)')
        ax.set_ylabel('Frame NMSE',labelpad=3)
    else:
        ax.set_ylabel('Symbol error rate',labelpad=2)
        ax.set_xlabel('Data symbol index (5-symbol bins)')
        ax.set_xticks([1,15,30,45,60,75])
        ax.set_xlim(0,76)
        ax.set_ylim(2e-4,1)
def draw(ax,x,y,key,name,ms=4.2):
    c,m,line=styles[key]
    ax.plot(x,y,label=name,color=c,ls=line,marker=m,lw=1.45,ms=ms,mfc='white',mew=1.15)
for k,label,col in [('pb','PB-MMSE','PB-MMSE'),('fix','Kalman [4]','Kalman [4]'),('ga','GA-Kalman','GA-Kalman')]:
    draw(axs[0],vals(paper,'snr_db'),vals(paper,col),k,label,3.6)
for k,label,col in [('pb','PB-MMSE','pb_prediction'),('fix','KF · PB decisions','rotation_pb'),
                    ('dd','Doppler DD-KF','rotation_dd'),('ga','Matched GA-KF','rotation_ga')]:
    draw(axs[1],vals(current,'snr_db'),vals(current,col+'_nmse'),k,label,4.8)
for k,col,label in [('fix','pb','PB decisions'),('dd','dd','KF decisions')]:
    v=vals(prof,col+'_errors').reshape(-1,5).sum(1)/vals(prof,'links').reshape(-1,5).sum(1)
    draw(axs[2],np.arange(3,75,5),v,k,label,4)
for ax,loc in zip(axs,['lower left','lower left','upper left']):
    ax.legend(loc=loc,frameon=False,fontsize=8,handlelength=2.5,handletextpad=.6,borderaxespad=.3,labelspacing=.33)
fig.text(.5,.054,'Panel (a) uses digitized values from Darya & Abdallah (2026). Panels (b) and (c) use 1,000 OpenNTN frames per SNR with 10 users per frame.',ha='center',fontsize=8.2)
for ext in ['png','svg']:
    fig.savefig(base/('feedback.'+ext),dpi=320)
