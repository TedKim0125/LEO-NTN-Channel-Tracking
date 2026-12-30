"""Regression tests for the two-panel core figure and its linked insets."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from leo_channel_tracking.doppler_aided.plot_core import make_figure, STYLES


def test_low_snr_insets_preserve_full_curves_and_bounds():
    rows = [
        dict(method=name, snr_db=snr, bits=3000000,
             channel_nmse=nmse * factor, ber=ber * factor)
        for name, factor in zip(STYLES, [0.9, 1.1, 1.0, 0.98, 0.91, 0.4, 0.3], strict=True)
        for snr, nmse, ber in [(-5, .4, .22), (-2.5, .2, .13), (0, .08, .06), (10, .001, 0)]
    ]
    fig = make_figure({'config': {'num_em_iters': 3}}, rows)
    try:
        fig.canvas.draw()
        top, bottom = fig.axes
        assert top.get_position().y0 > bottom.get_position().y1
        assert [ax.get_ylabel() for ax in fig.axes] == ['NMSE', 'BER']
        for ax, lower_edge in [(top, bottom.bbox.y1), (bottom, fig.bbox.y0)]:
            title = ax.title.get_window_extent()
            assert ax.get_title()
            assert lower_edge < title.y0 < title.y1 < ax.xaxis.label.get_window_extent().y0
            np.testing.assert_allclose(title.x0 + title.x1, ax.bbox.x0 + ax.bbox.x1)
        for ax in fig.axes:
            inset, = ax.child_axes
            box, = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
            assert inset.get_yscale() == ax.get_yscale()
            assert inset.get_xlim()[0] < -5 < -2.5 < inset.get_xlim()[1] < 0
            np.testing.assert_allclose(
                ax.transData.transform(inset.viewLim.get_points()),
                box.get_window_extent().get_points(),
            )
            for source, detail in zip(ax.lines, inset.lines, strict=True):
                np.testing.assert_array_equal(detail.get_xydata(), source.get_xydata())
                assert detail.get_color() == source.get_color()
                assert detail.get_marker() == source.get_marker()
                assert detail.get_clip_on()
                np.testing.assert_allclose(detail.get_clip_box().bounds, inset.bbox.bounds)
    finally:
        plt.close(fig)
