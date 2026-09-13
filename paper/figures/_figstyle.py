"""Shared style + label placement for the paper figures.

One graph per image, consistent typography, and labels that never collide.

The collision solver is the reason this module exists. Every scatter in this
paper has ten conditions, several of which land almost on top of each other
(tau2's amem/resum are identical to 4dp). Annotating in data coordinates and
hoping is what produced the overlapping labels in the earlier figures, so
placement is solved in DISPLAY space against the labels already drawn.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Syringe is the one series that must read as "ours". The nine baselines share
# a single recessive ramp: with ten conditions on one axis, inventing ten hues
# makes identity harder to read, not easier -- each point carries its own label.
C_OURS = "#C1442E"
C_OURS_SOFT = "#E8A798"
C_BASE = "#5B7FA6"
C_BASE_LIGHT = "#A9BFD4"
C_MUTED = "#B4B4B4"

PRETTY = {"syringe": "Syringe", "syringe_v3": "Syringe", "mem0": "Mem0",
          "zep": "Zep", "amem": "A-Mem", "langmem": "LangMem",
          "llamaindex": "LlamaIndex", "resum": "ReSum",
          "sliding_window_k3": "Sliding window (k=3)",
          "window_k3": "Sliding window (k=3)",
          "recent_history": "Recent history", "full_history": "Full history"}

BENCH = {"convmem": "LoCoMo", "locomo": "LoCoMo", "cosql": "CoSQL",
         "coral": "CORAL", "tau2": r"$\tau^2$-bench"}


def use_paper_style():
    """Apply the shared rcParams. Call once per script/notebook."""
    mpl.rcParams.update({
        # PDFs are vector and ignore dpi; savefig.dpi is what the PNG gets.
        "figure.dpi": 200, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        # Type 42 keeps text as real, selectable/searchable glyphs in the PDF.
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 10, "axes.titlesize": 12.5, "axes.labelsize": 11,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        # Boxed axes + full grid, matching the convention in the venue's
        # published figures (all four spines, light grid, no chartjunk).
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.edgecolor": "#333333", "axes.linewidth": 0.9,
        "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a",
        "axes.labelcolor": "#111111", "text.color": "#111111",
        "axes.grid": True, "grid.color": "#cfcfcf", "grid.linewidth": 0.6,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, path_noext, formats=("pdf", "png")):
    for ext in formats:
        fig.savefig(f"{path_noext}.{ext}")
    print(f"wrote {path_noext}.pdf / .png")


class LabelPlacer:
    """Places point labels so none overlap, working in display space.

    Data-space offsets are unreliable here: the axes are often log-scaled, so
    two points that look far apart in data units can be adjacent on screen (and
    vice versa). Candidate offsets are tried in order and the first one whose
    text box clears every box already placed wins.
    """

    # (dx, dy, ha, va) in points. Order = preference. Right-side placements come
    # first (most natural to read), then left, then above/below -- the vertical
    # ones matter for points pinned against an axis, where a sideways label
    # would hang outside the plot.
    CANDIDATES = [
        (10, 4, "left", "center"), (-10, 4, "right", "center"),
        (10, 13, "left", "bottom"), (-10, 13, "right", "bottom"),
        (10, -14, "left", "top"), (-10, -14, "right", "top"),
        (0, 17, "center", "bottom"), (0, -18, "center", "top"),
        (16, 24, "left", "bottom"), (-16, 24, "right", "bottom"),
        (16, -26, "left", "top"), (-16, -26, "right", "top"),
        (0, 30, "center", "bottom"), (0, -32, "center", "top"),
        (26, 0, "left", "center"), (-26, 0, "right", "center"),
    ]

    def __init__(self, ax, pad_x=9.0, pad_y=4.0):
        self.ax = ax
        self.boxes = []          # display-space (x0, y0, x1, y1)
        self.pad_x = pad_x
        self.pad_y = pad_y

    def _display(self, x, y):
        """Data point -> display pixels, honouring log scales."""
        xs = np.log10(x) if self.ax.get_xscale() == "log" else x
        ys = np.log10(y) if self.ax.get_yscale() == "log" else y
        return self.ax.transData.transform((xs, ys))

    def _pt(self):
        """Pixels per point. annotate() offsets are in POINTS; every collision
        box is computed in PIXELS. Without this conversion the two disagree by
        dpi/72 (2.78x at dpi=200) and labels render far from where they were
        tested for collisions -- which is exactly how overlaps slip through.
        """
        return self.ax.figure.dpi / 72.0

    def _box(self, px, py, dx, dy, ha, va, w, h):
        dx, dy = dx * self._pt(), dy * self._pt()
        if ha == "left":
            x0 = px + dx
        elif ha == "right":
            x0 = px + dx - w
        else:
            x0 = px + dx - w / 2.0
        if va == "bottom":
            y0 = py + dy
        elif va == "top":
            y0 = py + dy - h
        else:
            y0 = py + dy - h / 2.0
        return (x0 - self.pad_x, y0 - self.pad_y,
                x0 + w + self.pad_x, y0 + h + self.pad_y)

    def _measure(self, text, fontsize, weight):
        """Text size in display pixels, via the real renderer."""
        fig = self.ax.figure
        try:
            r = fig.canvas.get_renderer()
        except AttributeError:                       # backend without a renderer
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
        t = self.ax.text(0, 0, text, fontsize=fontsize, fontweight=weight,
                         alpha=0.0)
        bb = t.get_window_extent(renderer=r)
        t.remove()
        return bb.width, bb.height

    def _leader_crosses(self, px, py, dx, dy, ha, va, w, h):
        """True if a leader from (px,py) to this label would cross another label.

        Segment/rect intersection, sampled: the leader is short, so walking it
        in small steps is both simpler and sufficient versus exact clipping.
        """
        box = self._box(px, py, dx, dy, ha, va, w, h)
        # Aim at the label box's nearest edge midpoint, matching how the arrow
        # actually terminates.
        tx = min(max(px, box[0]), box[2])
        ty = min(max(py, box[1]), box[3])
        for t in [i / 24.0 for i in range(1, 24)]:
            sx, sy = px + (tx - px) * t, py + (ty - py) * t
            for b in self.boxes:
                if b is box:
                    continue
                if b[0] <= sx <= b[2] and b[1] <= sy <= b[3]:
                    return True
        return False

    def _clashes(self, box):
        for b in self.boxes:
            if not (box[2] < b[0] or box[0] > b[2] or
                    box[3] < b[1] or box[1] > b[3]):
                return True
        return False

    def add(self, x, y, text, fontsize=8.6, color="#333333", weight="normal",
            zorder=7, prefer=None):
        """Annotate (x, y) with `text` at the first non-colliding offset."""
        px, py = self._display(x, y)
        # Measure the text with the real renderer. A per-character estimate
        # under-measures multi-line labels, which then get placed as if they
        # fit and end up crossing the axis.
        w, h = self._measure(text, fontsize, weight)

        # A label that clears every other label but hangs off the axes is still
        # broken, so candidates must also fit inside the plot area.
        bb = self.ax.get_window_extent()

        def inside(box):
            return (box[0] >= bb.x0 - 2 and box[2] <= bb.x1 + 2 and
                    box[1] >= bb.y0 - 2 and box[3] <= bb.y1 + 2)

        cands = (prefer or []) + self.CANDIDATES
        chosen, fallback = None, None
        for cand in cands:
            box = self._box(px, py, *cand, w, h)
            if self._clashes(box):
                continue
            if inside(box):
                chosen = cand
                break
            fallback = fallback or cand      # clear, but off-axis
        if chosen is None and fallback is None:
            # Every candidate collides. Rather than stack text on text, push the
            # label progressively further out until it finds clear space.
            for scale in (1.6, 2.2, 3.0, 4.0):
                for dx0, dy0, ha0, va0 in self.CANDIDATES:
                    cand = (dx0 * scale, dy0 * scale, ha0, va0)
                    box = self._box(px, py, *cand, w, h)
                    if not self._clashes(box) and inside(box):
                        chosen = cand
                        break
                if chosen:
                    break
        chosen = chosen or fallback or cands[-1]

        dx, dy, ha, va = chosen
        self.boxes.append(self._box(px, py, dx, dy, ha, va, w, h))

        # When a label is pushed well away from its point, which one it belongs
        # to stops being obvious, so a hairline leader restores the link. But a
        # leader that crosses ANOTHER label reads exactly like an overlap, so it
        # is suppressed in that case -- the label stays where it is, unlinked.
        far = ((dx * dx + dy * dy) ** 0.5) * self._pt() > 40
        if far and self._leader_crosses(px, py, dx, dy, ha, va, w, h):
            far = False
        arrowprops = (dict(arrowstyle="-", color=color, lw=0.7, alpha=0.55,
                           shrinkA=1, shrinkB=7) if far else None)

        self.ax.annotate(text, (x, y), xytext=(dx, dy),
                         textcoords="offset points", ha=ha, va=va,
                         fontsize=fontsize, color=color, fontweight=weight,
                         arrowprops=arrowprops, zorder=zorder)

    def reserve(self, x0, y0, x1, y1):
        """Block a display-space region (e.g. a title band) from label use."""
        self.boxes.append((x0, y0, x1, y1))

    def reserve_markers(self, xs, ys, radius=11.0):
        """Block the marker glyphs themselves.

        Without this a label can satisfy every text-vs-text check and still land
        squarely on another series' dot, which reads as a mislabelled point.
        """
        for x, y in zip(xs, ys):
            px, py = self._display(x, y)
            self.boxes.append((px - radius, py - radius,
                               px + radius, py + radius))
