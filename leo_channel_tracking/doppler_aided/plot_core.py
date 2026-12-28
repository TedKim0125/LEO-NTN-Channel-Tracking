"""Figure 1: two SNR sweeps with low-SNR insets and a matched timing panel."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.transforms import Affine2D
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import LogLocator, NullLocator, MaxNLocator
import numpy as np

from .exp_core import METHODS, PERFECT

INK = '#102D43'
SUB = '#385268'
GRID = '#D7E1E9'
ACCENT = '#4F5964'
STYLES = {
    'EKF': ('#294D72', 'D', '-'),
    'DD-Kalman': ('#AB5E4C', 'o', '-'),
    'PB-Kalman': ('#A38136', '^', '--'),
    'DD-MMSE': ('#76688B', 'h', '-.'),
    'EM': ('#47858B', 's', '-'),
    'GA-Kalman': ('#537450', '+', '--'),
    PERFECT: ('#52555A', '*', ':'),
}


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def plot_options(name, small=False):
    color, marker, style = STYLES[name]
    strong = name in ('EKF', 'DD-Kalman')
    # Nested open markers keep nearly coincident measurements at -5 dB visible.
    zoom_ms = {'DD-Kalman': 3.4, 'PB-Kalman': 9.1, 'DD-MMSE': 6.1, 'EM': 4.6}
    return dict(color=color, marker=marker, ls=style,
                lw=(1.65 if strong else 1.25) if small else (2.25 if strong else 1.65),
                ms=(zoom_ms.get(name, 5.3) if small else 7.1) + (1.4 if name == PERFECT else 0),
                mew=1.1 if small else 1.45, mfc=color if name == 'EKF' else ('none' if small and name != 'DD-Kalman' else 'white'),
                zorder={'EKF': 6, 'DD-Kalman': 5, 'PB-Kalman': 4}.get(name, 3))


def decorate(ax, title, grid='both'):
    ax.set_title(title, loc='left', weight='bold', fontsize=15.4, pad=12, color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, lw=.75, color=GRID)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#869DAE')
    ax.tick_params(which='both', length=0, pad=7, labelsize=11, colors=SUB)


def low_snr_zoom(ax, snr, values, ber):
    """Enclose every measured negative-SNR sample, even on a log scale."""
    keep = snr < 0
    if not keep.any():
        return
    x = snr[keep]
    trans = ax.transData - ax.transAxes
    pts = np.array([trans.transform(np.c_[x, y[keep]]) for y in values.values()])
    left, right = pts[0, 0, 0], pts[0, -1, 0]
    mid = (pts[:, :, 1].min(0) + pts[:, :, 1].max(0)) / 2
    cx, cy = (left + right)/2, (mid[0] + mid[-1])/2
    slope = (mid[-1]-mid[0])/(right-left) if right > left else 0
    rx = (right-left)/2 + min(.074, left*.8)
    dx = pts[:, :, 0] - cx
    ry = np.max((np.abs(pts[:, :, 1] - cy - slope*dx)+.024)/np.sqrt(1-(dx/rx)**2))
    tr = Affine2D().skew(0, np.arctan(slope)).translate(cx, cy)
    ring = Ellipse((0, 0), 2*rx, 2*ry, transform=tr+ax.transAxes,
                   fc='none', ec=ACCENT, lw=1.25, ls=(0, (4, 2.6)), zorder=8, clip_on=False)
    ax.add_patch(ring)
    rect = [.103, .103, .303, .337] if not ber else [.103, .103, .365, .493]
    zoom = ax.inset_axes(rect, zorder=10)
    margin = .16*(np.ptp(x) or 1)
    zoom.set_xlim(x.min()-margin, x.max()+margin)
    focus = {n: y[keep] for n, y in values.items() if n not in ('GA-Kalman', PERFECT)}
    lo, hi = np.min(list(focus.values())), np.max(list(focus.values()))
    pad = (hi-lo or .1)*.116
    zoom.set_ylim(max(0,lo-pad), hi+pad)
    zoom.set_xticks(x, [f'{v:g} dB'.replace('-', '−') for v in x])
    zoom.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 4, 5, 10]))
    zoom.yaxis.set_minor_locator(NullLocator())
    zoom.tick_params(axis='both', colors=SUB, labelsize=9.3, pad=3, length=0)
    zoom.set_axisbelow(True)
    zoom.grid(axis='both',color=GRID,lw=.65)
    for spine in zoom.spines.values():
        spine.set_color('#82909D')
        spine.set_linewidth(.95)
    for name, y in focus.items():
        zoom.plot(x, y, **plot_options(name, small=True))
    t = 3.98
    start = tr.transform((rx*np.cos(t), ry*np.sin(t)))
    link = ax.annotate('', xy=(rect[0]+.016, rect[1]+rect[3]), xytext=start,
                       xycoords='axes fraction', textcoords='axes fraction', zorder=9,
                       arrowprops=dict(arrowstyle='-|>', color=ACCENT, lw=1.2, mutation_scale=11,
                                       shrinkA=2, shrinkB=3, connectionstyle='arc3,rad=.2'))
    link.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.6, foreground='white')])


def curves(ax, rows, metric):
    ber = metric == 'ber'
    snr = np.array(sorted({float(r['snr_db']) for r in rows}))
    data = {(r['method'], float(r['snr_db'])): r for r in rows}
    methods = (*METHODS, PERFECT) if ber else METHODS
    values = {m: np.array([float(data[m, v][metric]) for v in snr]) for m in methods}
    decorate(ax, '(b)  Bit error rate' if ber else '(a)  Channel NMSE')
    nbits = int(rows[0]['bits'])
    if ber and any((v == 0).any() for v in values.values()):
        # An observed count of zero is drawn at zero, without adding pseudo-errors.
        ax.set_yscale('symlog', linthresh=1/nbits, linscale=.65)
        exponents = np.arange(int(np.ceil(np.log10(1/nbits))), 0)
        ax.set_yticks([0, *10.**exponents], ['0', *(rf'$10^{{{e}}}$' for e in exponents)])
        ax.set_ylim(-.25/nbits, 1.)
    else:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        positive = np.concatenate(list(values.values()))
        positive = positive[positive > 0]
        if len(positive):
            ax.set_ylim(positive.min() / 6.5, positive.max() * 3.8)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(snr, [f'{v:g}'.replace('-', '−') for v in snr])
    ax.set_xlim(snr[0]-1.75, snr[-1]+.45)
    ax.set_xlabel('SNR (dB)', fontsize=12, labelpad=6, color=INK)
    ax.set_ylabel('BER' if ber else 'NMSE', fontsize=12, labelpad=6, color=INK)
    for name, vals in values.items():
        ax.plot(snr, vals, **plot_options(name))
    low_snr_zoom(ax, snr, values, ber)


def runtime(ax, rows):
    """Draw bars and trends on a shared time scale for all estimators."""
    ax.axis('off')
    ax.set_title('(c)  Runtime (ms/frame)', loc='left', weight='bold',
                 fontsize=15.4, pad=12, color=INK)
    snr = sorted({float(r['snr_db']) for r in rows})
    lookup = {(r['method'], float(r['snr_db'])): r for r in rows}
    names = [m for m in METHODS if any(r['method'] == m for r in rows)]
    ymax = max(float(r['q3_ms']) for r in rows)
    top = float(2*np.ceil(ymax*1.02/2))
    stride = 1/len(names)
    for i, name in enumerate(names):
        color, marker, _ = STYLES[name]
        med, q1, q3 = (np.array([float(lookup[name, s][k]) for s in snr])
                       for k in ('median_ms','q1_ms','q3_ms'))
        sub = ax.inset_axes([.205, 1-(i+1)*stride, .795, stride*.866])
        sub.set_ylim(0, top)
        sub.set_xlim(snr[0]-1.3, snr[-1]+1.3)
        sub.set_axisbelow(True)
        sub.set_yticks([0, top/2, top], [f'{y:g}' for y in (0, top/2, top)])
        sub.set_xticks(snr, [f'{v:g}'.replace('-', '−') for v in snr])
        sub.tick_params(axis='both', length=0, colors=SUB, pad=5, labelsize=9.5)
        sub.tick_params(axis='x', labelbottom=(i==len(names)-1), pad=7, labelsize=11)
        sub.grid(axis='y', color=GRID, lw=.7)
        sub.spines[['top','right','left']].set_visible(False)
        sub.spines['bottom'].set_color('#94A0AD')
        sub.bar(snr, med, width=1.33, color=color, alpha=.36, linewidth=0)
        sub.plot(snr, med, lw=1.72, marker=marker, markersize=5.5,
                 mew=1.2, mfc='white', color=color, zorder=4)
        sub.errorbar(snr, med, yerr=[med-q1, q3-med], fmt='none', ecolor=color,
                     elinewidth=1.28, capsize=3.3, capthick=1.15, zorder=3)
        sub.text(-.091, .50, name, color=color, fontsize=11, weight='bold',
                 ha='right', va='center', transform=sub.transAxes)
        if i == len(names)-1:
            sub.set_xlabel('SNR (dB)', fontsize=12, labelpad=6, color=INK)


def make_figure(env, rows, timings):
    cfg = env['config']
    fig = plt.figure(figsize=(15.2, 9.65), facecolor='white')
    top = fig.add_axes([.071, .583, .492, .309])
    bottom = fig.add_axes([.071, .130, .492, .309])
    right = fig.add_axes([.605, .130, .370, .762])
    curves(top, rows, 'channel_nmse')
    curves(bottom, rows, 'ber')
    runtime(right, timings)
    names = [*METHODS, PERFECT]
    labels = [f'EM ({cfg["num_em_iters"]} iterations)' if m == 'EM' else m for m in names]
    legend = fig.legend([Line2D([], [], **plot_options(m)) for m in names], labels,
                        bbox_to_anchor=(.036, .943, .936, .052), loc='center',
                        borderaxespad=0, borderpad=0, ncol=7, mode='expand',
                        frameon=False, fontsize=11.7, labelcolor=INK, handlelength=2.25,
                        handletextpad=.6)
    legend.get_texts()[0].set_color(STYLES['EKF'][0])
    legend.get_texts()[0].set_weight('bold')
    for y in [.940, .052]:
        fig.add_artist(Line2D([.027,.974], [y,y], lw=.85, color='#C6D3DD', transform=fig.transFigure))
    fig.text(.028, .024, 'Figure 1', weight='bold', fontsize=11.4, va='center', color=INK)
    fig.text(.108, .024, f'{env["frames"]:,} frames per SNR   ·   {cfg["num_ut"]} users   ·   '
             f'{cfg["num_pilots"]} pilots + {cfg["frame_length"]-cfg["num_pilots"]} data symbols   ·   Insets omit oracle references',
             fontsize=10.3, va='center', color=SUB)
    fig.text(.973, .024, f'{env["device"].upper()}   ·   {env["batch_size"]} frames per batch   ·   '
             'Median and interquartile range', ha='right', va='center', fontsize=10.3, color=SUB)
    return fig


def render(out):
    out = Path(out)
    env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'figure1', 'axes.unicode_minus': True}):
        fig = make_figure(env, read(out / 'accuracy.csv'), read(out / 'runtime.csv'))
        try:
            fig.savefig(out / 'figure1.png', dpi=300)
            fig.savefig(out / 'figure1.pdf', metadata={'CreationDate': None})
            fig.savefig(out / 'figure1.svg', metadata={'Date': None})
        finally:
            plt.close(fig)


if __name__ == '__main__':
    import sys
    render(sys.argv[1])
