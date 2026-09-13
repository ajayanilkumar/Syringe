"""Architecture schematic for the AAAI-27 demo paper.

Greyscale and shape/dash-encoded so it survives greyscale printing. Sized for a
single column. Geometry is laid out on an explicit grid: the label gutter is
reserved so tier labels can never collide with nodes.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, RegularPolygon

fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 112); ax.axis("off")

INK, MID, LIGHT = "#1a1a1a", "#555555", "#aaaaaa"
GUT = 21          # label gutter: nothing but tier labels lives left of this

def txt(x, y, s, size=6.2, w="normal", c=INK, ha="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va="center",
            style=style, linespacing=1.25)

# ================= upper half: the three tiers =================
txt(2, 109, "WHAT IS STORED", 6.2, "bold", MID, ha="left")

TOP_Y, TURN_Y, ART_Y = 97, 76, 53
tops = [36, 62, 88]
for x, lab in zip(tops, ["T1", "T2", "T3"]):
    ax.add_patch(Circle((x, TOP_Y), 5.0, facecolor="white", edgecolor=INK, lw=1.2))
    txt(x, TOP_Y, lab, 5.6, "bold")
txt(2, TOP_Y, "Tier 1\nTopics", 5.8, "bold", ha="left")

# Turns, spaced so boxes never touch (box half-width 4.2, min gap 2).
turns = {0: [(26, "t2"), (36, "t5"), (46, "t9")], 1: [(58, "t3"), (70, "t7")],
         2: [(88, "t11")]}
for ti, items in turns.items():
    for x, lab in items:
        ax.add_patch(FancyArrowPatch((tops[ti], TOP_Y - 5.2), (x, TURN_Y + 4.4),
                     arrowstyle="-", lw=0.7, color=MID))
        ax.add_patch(FancyBboxPatch((x - 4.2, TURN_Y - 3.4), 8.4, 6.8,
                     boxstyle="round,pad=0.25", facecolor="white",
                     edgecolor=INK, lw=1.0))
        txt(x, TURN_Y, lab, 5.2)
txt(2, TURN_Y, "Tier 2\nTurns", 5.8, "bold", ha="left")

# The cross-topic link: the mechanism behind reaching back past the window.
ax.add_patch(FancyArrowPatch((46, TURN_Y - 4.0), (58, TURN_Y - 4.0),
             connectionstyle="arc3,rad=0.6", arrowstyle="<->", lw=1.1,
             color=INK, linestyle=(0, (2.2, 1.3)), mutation_scale=7))
txt(52, TURN_Y - 12.5, "cross-topic link", 5.2, "bold", INK, style="italic")

# Artifacts
for tx, x, lab in [(26, 30, "SQL"), (70, 64, "JSON"), (88, 88, "rows")]:
    ax.add_patch(FancyArrowPatch((tx, TURN_Y - 3.6), (x, ART_Y + 4.6),
                 arrowstyle="-", lw=0.7, color=MID))
    ax.add_patch(RegularPolygon((x, ART_Y), 4, radius=5.0,
                 orientation=0, facecolor="white", edgecolor=INK, lw=1.0))
    txt(x, ART_Y - 7.8, lab, 5.2, "normal", MID)
txt(2, ART_Y, "Tier 3\nArtifacts", 5.8, "bold", ha="left")
txt(58, ART_Y - 13.5, "tool output, stored verbatim", 5.2, "normal", MID,
    style="italic")

ax.plot([2, 98], [35, 35], lw=0.6, color=LIGHT, linestyle=(0, (3, 3)))

# ================= lower half: the two operations =================
txt(2, 31, "WHAT IS DONE", 6.2, "bold", MID, ha="left")

BH = 7.0                # stage box height; width scales to count
def stages(y, name, labels, last_filled=False):
    n = len(labels)
    span = 100 - GUT - 2
    step = span / n
    BW = step - 4.5          # leave a real gap for the arrow between boxes
    xs = [GUT + step * (i + 0.5) for i in range(n)]
    txt(2, y, name, 5.8, "bold", ha="left")
    for i, (x, s) in enumerate(zip(xs, labels)):
        filled = last_filled and i == n - 1
        ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH,
                     boxstyle="round,pad=0.2",
                     facecolor="#e8e8e8" if filled else "white",
                     edgecolor=INK, lw=1.3 if filled else 0.9))
        txt(x, y, s, 5.0, "bold" if filled else "normal")
    for a, b in zip(xs, xs[1:]):
        ax.add_patch(FancyArrowPatch((a + BW / 2, y), (b - BW / 2, y),
                     arrowstyle="->", lw=0.8, color=INK, mutation_scale=6))
    return xs

xi = stages(23, "INJECT", ["assign\ntopic", "rewrite\nturn", "store\nartifact"])
xd = stages(10, "DRAW", ["route\ntopics", "rank\nturns", "follow\nlinks", "DOSE"],
            last_filled=True)

# The differentiator: the intermediate decisions that are kept.
for x in xi[:2]:
    ax.add_patch(FancyArrowPatch((x, 23 - BH / 2), (x, 18.0), arrowstyle="-",
                 lw=0.9, color=INK, linestyle=(0, (1.5, 1.3))))
for x in xd[:3]:
    ax.add_patch(FancyArrowPatch((x, 10 - BH / 2), (x, 4.6), arrowstyle="-",
                 lw=0.9, color=INK, linestyle=(0, (1.5, 1.3))))
txt(50, 2.2, "retained by the console; discarded by a conventional trace",
    5.0, "bold", INK)

plt.tight_layout(pad=0.1)
plt.savefig("AAAI-demo-kit/Figures/syringe_arch.pdf", bbox_inches="tight", pad_inches=0.02)
plt.savefig("/tmp/syringe_arch_preview.png", dpi=230, bbox_inches="tight", pad_inches=0.02)
print("also wrote /tmp/syringe_arch_preview.png for eyeballing")
print("ok")
