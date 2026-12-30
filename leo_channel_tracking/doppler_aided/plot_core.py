"""Figure 1. Channel NMSE and BER with linked low-SNR insets.

Run python -m leo_channel_tracking.doppler_aided.plot_core results/core/full_openntn_cdl_seed42
to redraw from accuracy.csv and environment.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator, NullFormatter
import numpy as np

PERFECT = 'Perfect CSI'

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


def plot_options(name):
    color, marker, style = STYLES[name]
    strong = name in ('EKF', 'DD-Kalman')
    lw = 2.75 if strong else 2.20
    ms = 7.3 + (1.5 if name == PERFECT else 0.0)
    mew = 1.75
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


def style_ieee_axes(ax, title):
    if title:
        # Anchor at the bottom spine and leave room for the ticks and SNR label.
        ax.set_title(title, loc='center', y=0, pad=-48, weight='bold', fontsize=13.5, color=INK)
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
    ax.grid(True, which='major', linestyle='-', linewidth=0.75, color=GRID_MAJOR)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.65, color=GRID_MINOR)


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


def low_snr_zoom(ax, ber, scale):
    """Magnify the boxed region using the parent paths, including outgoing segments."""
    # Only the non-oracle points define the window. Draw every curve that crosses it.
    transform = ax.transData - ax.transAxes
    points = []
    for line in ax.lines:
        if line.get_label() not in ('GA-Kalman', PERFECT):
            xy = line.get_xydata()
            points.append(xy[xy[:, 0] < 0])
    if not any(len(group) for group in points):
        return
    xy = np.vstack(points)
    pts = transform.transform(xy)
    padding = np.array([0.020, 0.024])
    ax_x0, ax_y0 = np.maximum(0, pts.min(axis=0) - padding)
    ax_x1, ax_y1 = np.minimum(1, pts.max(axis=0) + padding)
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
    zoom.set_yscale(**scale)
    (x0, y0), (x1, y1) = transform.inverted().transform(box.get_bbox().get_points())
    zoom.set_xlim(x0, x1)
    zoom.set_ylim(y0, y1)
    x = np.unique(xy[:, 0])
    zoom.set_xticks(x, [f'{v:g}'.replace('-', '−') for v in x])
    # Leave room at the corners for the dashed connectors, in screen coordinates.
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(y0, y1)
    positions = (zoom.transData - zoom.transAxes).transform(
        np.column_stack((np.full_like(ticks, x0), ticks))
    )[:, 1]
    ticks = ticks[(positions > 0.08) & (positions < 0.92)]
    zoom.set_yticks(ticks, [f'{v:g}' for v in ticks])
    zoom.xaxis.set_minor_locator(FixedLocator((x[1:] + x[:-1]) / 2))
    zoom.yaxis.set_minor_locator(FixedLocator((ticks[1:] + ticks[:-1]) / 2))
    zoom.yaxis.set_minor_formatter(NullFormatter())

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

    for source in ax.lines:
        # Preserve all vertices, marker styles and layer order. Only the viewport changes.
        line = Line2D(*source.get_data())
        line.update_from(source)
        line.set_zorder(source.get_zorder())
        line.set_transform(zoom.transData)
        line.set_clip_path(zoom.patch)
        zoom.add_line(line)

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
    methods = [name for name in STYLES if ber or name != PERFECT]
    values = {m: np.array([float(data[m, v][metric]) for v in snr]) for m in methods}

    style_ieee_axes(ax, '(b)  Bit Error Rate' if ber else '(a)  Channel NMSE')
    nbits = int(rows[0]['bits'])

    if ber and any((v == 0).any() for v in values.values()):
        scale = dict(value='symlog', linthresh=1 / nbits, linscale=0.65)
        ax.set_yscale(**scale)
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
        scale = dict(value='log')
        ax.set_yscale(**scale)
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
        ax.plot(snr, vals, label=name, **plot_options(name))

    add_indoor_legend(ax, methods, num_em_iters, loc='lower left', ncol=1)
    low_snr_zoom(ax, ber, scale)


def make_figure(env, rows):
    num_em_iters = env['config'].get('num_em_iters', 3)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.75, 8.6), facecolor='white')
    fig.subplots_adjust(left=0.116, right=0.953, bottom=0.11, top=0.976, hspace=0.30)
    curves(top, rows, 'channel_nmse', num_em_iters)
    curves(bottom, rows, 'ber', num_em_iters)
    return fig


def render(out):
    out = Path(out)
    # Keep quick runs and alternative seeds separate from the published figure.
    root = Path(__file__).resolve().parents[2]
    canonical = root / 'results' / 'core' / 'full_openntn_cdl_seed42'
    figures = root / 'figure' if out.resolve() == canonical else out
    figures.mkdir(parents=True, exist_ok=True)
    env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
    with plt.rc_context({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'svg.hashsalt': 'figure1',
        'axes.unicode_minus': True,
    }):
        fig = make_figure(env, read(out / 'accuracy.csv'))
        try:
            fig.savefig(figures / 'figure1.png', dpi=300)
            fig.savefig(figures / 'figure1.pdf', metadata={'CreationDate': None})
            fig.savefig(figures / 'figure1.svg', metadata={'Date': None})
        finally:
            plt.close(fig)
    return figures


if __name__ == '__main__':
    import sys
    render(sys.argv[1])
