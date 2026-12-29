"""Figure 1: two SNR sweeps with academic low-SNR zoom insets and a sorted runtime bar chart."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator, FixedLocator, LogLocator, MaxNLocator, NullFormatter
import numpy as np

from .exp_core import METHODS, PERFECT

INK = '#111111'
GRID_MAJOR = '#C8C8C8'
GRID_MINOR = '#DCDCDC'
ZOOM_BOX = '#333333'

STYLES = {
    'EKF': ('#1B4F8C', 'D', '-'),
    'DD-Kalman': ('#C0392B', 'o', '-'),
    'PB-Kalman': ('#B7791F', '^', '--'),
    'DD-MMSE': ('#6B4C9A', 'h', '-.'),
    'EM': ('#167D7F', 's', '-'),
    'GA-Kalman': ('#2E7D32', '+', '--'),
    PERFECT: ('#222222', '*', ':'),
}


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def plot_options(name, small=False):
    color, marker, style = STYLES[name]
    strong = name in ('EKF', 'DD-Kalman')
    lw = (2.15 if strong else 1.80) if small else (2.75 if strong else 2.20)
    ms = (5.5 if small else 7.3) + (1.5 if name == PERFECT else 0.0)
    mew = 1.45 if small else 1.75
    mfc = color if name == 'EKF' else 'white'
    return dict(
        color=color,
        marker=marker,
        ls=style,
        lw=lw,
        ms=ms,
        mew=mew,
        mfc=mfc,
        zorder={'EKF': 7, 'DD-Kalman': 6, 'PB-Kalman': 5}.get(name, 4),
    )


def style_ieee_axes(ax, title=None, grid_axis='both'):
    if title:
        ax.set_title(title, loc='left', weight='bold', fontsize=13.5, pad=9, color=INK)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(1.15)
    ax.tick_params(
        which='major',
        direction='in',
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=5.0,
        width=1.05,
        pad=5,
        labelsize=10.8,
        colors=INK,
    )
    ax.tick_params(
        which='minor',
        direction='in',
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=2.8,
        width=0.85,
        colors=INK,
    )
    ax.grid(True, which='major', axis=grid_axis, linestyle='-', linewidth=0.75, color=GRID_MAJOR)
    ax.grid(True, which='minor', axis=grid_axis, linestyle=':', linewidth=0.65, color=GRID_MINOR)


def add_indoor_legend(ax, names, num_em_iters, loc='lower left', ncol=1):
    labels = [f'EM ({num_em_iters} iters)' if m == 'EM' else m for m in names]
    handles = [Line2D([], [], **plot_options(m)) for m in names]
    leg = ax.legend(
        handles,
        labels,
        loc=loc,
        ncol=ncol,
        frameon=True,
        fancybox=False,
        facecolor='white',
        edgecolor=INK,
        framealpha=1.0,
        fontsize=9.4,
        labelcolor=INK,
        handlelength=2.65,
        handletextpad=0.55,
        columnspacing=1.0,
        borderpad=0.45,
        labelspacing=0.34,
    )
    leg.get_frame().set_linewidth(0.95)
    leg.set_zorder(12)
    for text in leg.get_texts():
        if text.get_text() == 'EKF':
            text.set_weight('bold')
    return leg


def low_snr_zoom(ax, snr, values, ber):
    """Academic rectangular zoom box with crisp dashed connectors for negative SNRs."""
    keep = snr < 0
    if not keep.any():
        return
    x = snr[keep]
    focus = {n: y[keep] for n, y in values.items() if n not in ('GA-Kalman', PERFECT)}
    if not focus:
        return

    all_focus = np.concatenate(list(focus.values()))
    lo, hi = float(np.min(all_focus)), float(np.max(all_focus))
    span_x = float(np.ptp(x)) or 1.0
    span_y = (hi - lo) or (0.1 * hi if hi > 0 else 0.1)

    # Tight bounding rectangle in visual axes coordinates around non-oracle points
    trans = ax.transData - ax.transAxes
    pts = np.vstack([trans.transform(np.c_[x, y]) for y in focus.values()])
    ax_x0, ax_y0 = pts.min(axis=0) - np.array([0.020, 0.024])
    ax_x1, ax_y1 = pts.max(axis=0) + np.array([0.020, 0.024])
    box = Rectangle(
        (ax_x0, ax_y0),
        ax_x1 - ax_x0,
        ax_y1 - ax_y0,
        transform=ax.transAxes,
        facecolor='none',
        edgecolor=ZOOM_BOX,
        linewidth=1.05,
        linestyle='--',
        zorder=8,
        clip_on=False,
    )
    ax.add_patch(box)

    # Place each inset in open whitespace so neither curves nor the lower-left legend collide
    if not ber:
        rect = [0.655, 0.660, 0.315, 0.298]
        anchors = (((ax_x1, ax_y1), (0.0, 1.0)), ((ax_x1, ax_y0), (0.0, 0.0)))
    else:
        rect = [0.275, 0.092, 0.275, 0.298]
        anchors = (((ax_x0, ax_y0), (0.0, 1.0)), ((ax_x1, ax_y0), (1.0, 1.0)))

    zoom = ax.inset_axes(rect, zorder=10)
    zoom.set_facecolor('white')
    x_pad = 0.17 * span_x
    y_pad = 0.14 * span_y
    zoom.set_xlim(x.min() - x_pad, x.max() + x_pad)
    zoom.set_ylim(max(0.0, lo - y_pad), hi + y_pad)
    zoom.set_xticks(x, [f'{v:g}'.replace('-', '−') for v in x])
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 2.5, 4, 5, 10]))
    zoom.xaxis.set_minor_locator(AutoMinorLocator(2))
    zoom.yaxis.set_minor_locator(AutoMinorLocator(2))

    for spine in zoom.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(0.95)
    zoom.tick_params(
        which='major',
        direction='in',
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=3.2,
        width=0.85,
        labelsize=8.8,
        pad=3,
        colors=INK,
    )
    zoom.tick_params(
        which='minor',
        direction='in',
        top=True,
        right=True,
        left=True,
        bottom=True,
        length=1.9,
        width=0.7,
        colors=INK,
    )
    zoom.set_axisbelow(True)
    zoom.grid(True, which='major', linestyle='-', linewidth=0.6, color=GRID_MAJOR)
    zoom.grid(True, which='minor', linestyle=':', linewidth=0.5, color=GRID_MINOR)

    for name, y in focus.items():
        zoom.plot(x, y, **plot_options(name, small=True))

    for xy_axes, xy_inset in anchors:
        con = ConnectionPatch(
            xyA=xy_axes,
            coordsA=ax.transAxes,
            xyB=xy_inset,
            coordsB=zoom.transAxes,
            linestyle='--',
            linewidth=0.85,
            color=ZOOM_BOX,
            zorder=9,
        )
        ax.add_artist(con)


def curves(ax, rows, metric, num_em_iters):
    ber = metric == 'ber'
    snr = np.array(sorted({float(r['snr_db']) for r in rows}))
    data = {(r['method'], float(r['snr_db'])): r for r in rows}
    methods = (*METHODS, PERFECT) if ber else METHODS
    values = {m: np.array([float(data[m, v][metric]) for v in snr]) for m in methods}

    style_ieee_axes(ax, '(b)  Bit Error Rate' if ber else '(a)  Channel NMSE')
    nbits = int(rows[0]['bits'])

    if ber and any((v == 0).any() for v in values.values()):
        ax.set_yscale('symlog', linthresh=1 / nbits, linscale=0.65)
        min_exp = int(np.ceil(np.log10(1 / nbits)))
        exponents = np.arange(min_exp, 1)
        ax.set_yticks([0.0, *(10.0 ** exponents)], ['0', *(rf'$10^{{{e}}}$' for e in exponents)])
        minor_ticks = [
            m * (10.0 ** e)
            for e in range(min_exp - 1, 0)
            for m in range(2, 10)
            if (1 / nbits) <= m * (10.0 ** e) <= 1.0
        ]
        ax.yaxis.set_minor_locator(FixedLocator(minor_ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-0.25 / nbits, 1.15)
    else:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        positive = np.concatenate(list(values.values()))
        positive = positive[positive > 0]
        if len(positive):
            ax.set_ylim(positive.min() / 3.8, max(4.2, positive.max() * 5.0))

    ax.set_xticks(snr, [f'{v:g}'.replace('-', '−') for v in snr])
    if len(snr) > 1:
        ax.xaxis.set_minor_locator(FixedLocator(0.5 * (snr[:-1] + snr[1:])))
    pad_x = 0.60 if len(snr) > 1 else 0.5
    ax.set_xlim(snr[0] - pad_x, snr[-1] + pad_x)
    ax.set_xlabel('SNR (dB)', fontsize=12.0, labelpad=5, color=INK)
    ax.set_ylabel('BER' if ber else 'NMSE', fontsize=12.0, labelpad=5, color=INK)

    for name, vals in values.items():
        ax.plot(snr, vals, **plot_options(name))

    add_indoor_legend(ax, methods, num_em_iters, loc='lower left', ncol=1)
    low_snr_zoom(ax, snr, values, ber)


def runtime(ax, rows, num_em_iters):
    """Horizontal bar chart sorted from shortest runtime (top) to longest (bottom)."""
    names = [m for m in METHODS if any(r['method'] == m for r in rows)]
    medians = {
        name: float(np.median([float(r['median_ms']) for r in rows if r['method'] == name]))
        for name in names
    }
    ordered = sorted(names, key=lambda m: (medians[m], METHODS.index(m)))
    vals = np.array([medians[m] for m in ordered])
    y_pos = np.arange(len(ordered))
    colors = [STYLES[m][0] for m in ordered]
    labels = [f'EM ({num_em_iters} iters)' if m == 'EM' else m for m in ordered]

    style_ieee_axes(ax, '(c)  Runtime (ms/frame)', grid_axis='x')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.tick_params(axis='y', which='both', left=True, right=False, length=3.5)

    bars = ax.barh(
        y_pos,
        vals,
        height=0.45,
        color=colors,
        alpha=0.86,
        edgecolor=INK,
        linewidth=1.05,
        zorder=4,
    )
    ax.set_yticks(y_pos, labels)
    for tick, name in zip(ax.get_yticklabels(), ordered):
        if name == 'EKF':
            tick.set_weight('bold')
            tick.set_color(STYLES['EKF'][0])

    ax.invert_yaxis()
    xmax = float(vals.max()) if len(vals) else 1.0
    ax.set_xlim(0.0, xmax * 1.25)
    ax.set_ylim(len(ordered) - 0.35, -0.65)
    ax.set_xlabel('Runtime (ms/frame)', fontsize=12.0, labelpad=5, color=INK)

    for bar, val, name in zip(bars, vals, ordered):
        txt = f'{val:.3f}' if val < 0.1 else f'{val:.2f}'
        ax.text(
            val + xmax * 0.022,
            bar.get_y() + bar.get_height() / 2.0,
            f'{txt} ms',
            va='center',
            ha='left',
            fontsize=10.2,
            weight='bold' if name == 'EKF' else 'normal',
            color=STYLES['EKF'][0] if name == 'EKF' else INK,
            zorder=5,
        )


def make_figure(env, rows, timings):
    cfg = env['config']
    num_em_iters = cfg.get('num_em_iters', 3)
    fig = plt.figure(figsize=(14.5, 8.6), facecolor='white')
    top = fig.add_axes([0.070, 0.558, 0.505, 0.382])
    bottom = fig.add_axes([0.070, 0.082, 0.505, 0.382])
    right = fig.add_axes([0.685, 0.082, 0.288, 0.858])

    curves(top, rows, 'channel_nmse', num_em_iters)
    curves(bottom, rows, 'ber', num_em_iters)
    runtime(right, timings, num_em_iters)
    return fig


def render(out):
    out = Path(out)
    env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
    with plt.rc_context({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'svg.hashsalt': 'figure1',
        'axes.unicode_minus': True,
    }):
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
