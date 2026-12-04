"""Helpers shared by the plot methods: component selection, labels, legend, history plots and the common style."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes

    from statpy.variable import Layout


def select_component(values: np.ndarray, component: int | tuple[int, ...]) -> np.ndarray:
    """``values[:, *component]`` as one value per row; raises unless ``component`` selects one component."""
    selected = values[(slice(None),) + np.index_exp[component]]
    if selected[0].size != 1:
        raise ValueError(f"component {component} leaves shape {selected.shape[1:]}; give one index per axis")
    return selected.reshape(len(selected))


def label_top(ax: Axes, x: float, text: str) -> None:
    """Direct label just right of ``x`` at the top edge of ``ax``."""
    ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(4, -2), textcoords="offset points",
                va="top", fontsize="small")


def legend_above(ax: Axes, handles: Sequence[Artist | tuple[Artist, ...]], labels: Sequence[str],
                 ncols: int | None = None) -> None:
    """Legend above the axes, one row unless ``ncols`` is given; its lines are thicker than thin traces, so the colors
    stay visible."""
    legend = ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1), ncols=ncols or len(labels), frameon=False,
                       fontsize="small", handlelength=1.5)
    for line in legend.get_lines():
        line.set_linewidth(2)


def style_axes(ax: Axes) -> None:
    """Light grid, grey frame and ticks, no top/right frame."""
    ax.grid(color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("0.75")
    ax.tick_params(color="0.75")


def plot_monte_carlo_history(ax: Axes, values: np.ndarray, layout: Layout, reference: float | Mapping[str, float],
                        ylabel: str, reference_name: str = "central value") -> Axes:
    """Plot ``values`` into ``ax`` against Monte Carlo time, the replicas of every ensemble one after another, with
    a line at ``reference`` (a dict by ensemble name: one line per ensemble, over its replicas); legend of the
    ensembles and replicas (if more than one) and the reference line."""
    offset = 0
    segments = []
    for name, replica, rows in layout._replica_rows():
        times = layout.monte_carlo_times[rows] - layout.monte_carlo_times[rows][0]
        if offset:
            ax.axvline(offset - 0.5, color="0.6", linewidth=0.8)
        # NaN at gaps, so the line breaks there
        gaps = np.flatnonzero(np.diff(times) > np.diff(times).min()) + 1
        label = " ".join(([name] if name else []) + ([f"replica {replica}"] if replica is not None else []))
        ax.plot(np.insert((times + offset).astype(float), gaps, np.nan), np.insert(values[rows], gaps, np.nan),
                linewidth=0.7, label=label or None)
        segments.append((name, offset, offset + times[-1]))
        offset += times[-1] + 1
    if isinstance(reference, Mapping):
        names, starts, ends = zip(*segments)
        ax.hlines([reference[name] for name in names], starts, ends, color="0.15", linewidth=1, label=reference_name)
    else:
        ax.axhline(reference, color="0.15", linewidth=1, label=f"{reference_name} = {reference:.4g}")
    legend_above(ax, *ax.get_legend_handles_labels())
    ax.set(xlabel="Monte Carlo time", ylabel=ylabel)
    style_axes(ax)
    return ax
