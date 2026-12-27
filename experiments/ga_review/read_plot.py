"""Read Fig. 1(b)'s plotted coordinates from the supplied Darya & Abdallah PDF with PyMuPDF. These are approximate graphical readings."""
import sys,csv
from pathlib import Path
import fitz
doc=fitz.open(sys.argv[1])
page=doc[-1]
curves=[d for d in page.get_drawings() if 76.5<d['rect'].x0<76.7 and 154<d['rect'].y0<180 and 173.5<d['rect'].x1<173.7 and len(d['items'])==15]
assert len(curves)==5
assert [d['color'] for d in curves]==[(0.,0.,0.),(1.,0.,0.),(0.,0.,1.),(0.,0.,0.),(0.,0.,0.)]
assert curves[-1]['dashes']=='[] 0'
top,bottom=154.26071,223.63727
cols=[]
for d in curves:
    coords=[d['items'][0][1]]+[seg[2] for seg in d['items']]
    assert all(abs(x-76.57642-i*6.4662)<.01 for i,(x,y) in enumerate(coords))
    cols.append([10**(-3*(y-top)/(bottom-top)) for x,y in coords])
with Path(__file__).with_name('figure1b_approx.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['snr_db','Kalman [4]','PB-MMSE','DD-MMSE','EM','GA-Kalman'])
    for snr,values in enumerate(zip(*cols),-5):
        w.writerow([snr]+[f'{x:.4g}' for x in values])
