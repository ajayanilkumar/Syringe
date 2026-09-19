#!/usr/bin/env python3
"""Add a turn-array slide to the demo deck.

The live walkthrough needs a single frame showing the whole session at once, so
the audience can see subjects interleaving before we open any one turn. This
draws all 24 turns as a grid, coloured by topic, with the tools each one called
and the callbacks marked, read straight from the shipped capture.

    python scripts/make_turn_array_slide.py              # appends slide
    python scripts/make_turn_array_slide.py --index 3    # insert after slide 3
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

DB = Path("demo/observability.db")
DECK = Path("AAAI-demo-kit/Syringe_PPT.pptx")

# One colour per topic, matching the console's hue wheel so the slide and the
# live UI read as the same object.
TOPIC_RGB = [
    (0x14, 0xB8, 0xA6), (0x8B, 0x5C, 0xF6), (0xF5, 0x9E, 0x0B),
    (0x3B, 0x82, 0xF6), (0xEC, 0x48, 0x99), (0x84, 0xCC, 0x16),
]
TOOL_MARK = {"sql_executor": "DB", "calendar_api": "CAL",
             "doc_search": "DOC", "web_fetch": "WEB"}


def load():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    sid = con.execute(
        "SELECT session_id FROM sessions WHERE label LIKE '%campus%'").fetchone()[0]
    labels = {c["cluster_id"]: c["label"] for c in json.loads(con.execute(
        "SELECT clusters FROM snapshots WHERE session_id=? ORDER BY turn_count DESC LIMIT 1",
        (sid,)).fetchone()[0])}
    order = list(labels)
    turns = []
    for t in con.execute(
            "SELECT turn_id, user_query, cluster_id FROM turns WHERE session_id=? "
            "ORDER BY turn_id", (sid,)):
        tools = [r[0] for r in con.execute(
            "SELECT DISTINCT tool_name FROM artifacts WHERE session_id=? AND turn_id=?",
            (sid, t["turn_id"]))]
        turns.append({"id": t["turn_id"], "q": t["user_query"] or "",
                      "cid": t["cluster_id"], "tools": tools})
    # A callback is a retrieval that reached back ten or more turns.
    callbacks = {}
    for d in con.execute(
            "SELECT at_turn_count, referenced_turn_ids FROM draws WHERE session_id=?", (sid,)):
        ids = json.loads(d["referenced_turn_ids"] or "[]")
        if ids and d["at_turn_count"] - min(ids) >= 10:
            callbacks[d["at_turn_count"]] = min(ids)
    con.close()
    return turns, labels, order, callbacks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None,
                    help="insert after this 1-based slide number (default: append)")
    ap.add_argument("--out", type=Path, default=DECK)
    args = ap.parse_args()

    turns, labels, order, callbacks = load()
    prs = Presentation(str(DECK))
    W, H = prs.slide_width, prs.slide_height
    slide = prs.slides.add_slide(prs.slide_layouts[6])   # blank

    def box(l, t, w, h, text, size=14, bold=False, rgb=(0x1a, 0x1a, 0x1a),
            align=PP_ALIGN.LEFT):
        tb = slide.shapes.add_textbox(l, t, w, h)
        tf = tb.text_frame; tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = align
        r = p.add_run(); r.text = text
        r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = RGBColor(*rgb)
        return tb

    box(Inches(0.9), Inches(0.5), W - Inches(1.8), Inches(0.9),
        "One session, 24 turns, four tools", 40, True)
    box(Inches(0.9), Inches(1.35), W - Inches(1.8), Inches(0.6),
        "Colour = topic assigned at write time.  Subjects interleave; "
        "the user never announces a switch.", 18, False, (0x60, 0x6e, 0x78))

    # Grid: 6 columns x 4 rows across the 26.67in stage.
    cols, rows = 6, 4
    left0, top0 = Inches(0.9), Inches(2.3)
    gw = (W - Inches(1.8) - Inches(0.25) * (cols - 1)) / cols
    gh = Inches(2.15)
    for i, t in enumerate(turns):
        c, r = i % cols, i // cols
        x = left0 + c * (gw + Inches(0.25))
        y = top0 + r * (gh + Inches(0.32))
        slot = order.index(t["cid"]) if t["cid"] in order else 0
        rgb = TOPIC_RGB[slot % len(TOPIC_RGB)]

        card = slide.shapes.add_shape(5, x, y, gw, gh)   # rounded rectangle
        card.fill.solid(); card.fill.fore_color.rgb = RGBColor(*rgb)
        card.fill.transparency = 0.86
        card.line.color.rgb = RGBColor(*rgb); card.line.width = Pt(1.5)
        card.shadow.inherit = False
        card.text_frame.text = ""

        head = f"t{t['id']}"
        if t["id"] in callbacks:
            head += f"   ↩ t{callbacks[t['id']]}"
        box(x + Inches(0.18), y + Inches(0.08), gw - Inches(0.36), Inches(0.42),
            head, 15, True, rgb)
        box(x + Inches(0.18), y + Inches(0.52), gw - Inches(0.36), Inches(1.15),
            t["q"][:88], 14)
        if t["tools"]:
            box(x + Inches(0.18), y + gh - Inches(0.52), gw - Inches(0.36), Inches(0.4),
                "  ".join(TOOL_MARK.get(x_, x_) for x_ in t["tools"]),
                12, True, (0x60, 0x6e, 0x78))

    # Legend along the bottom.
    lx = Inches(0.9); ly = H - Inches(1.05)
    for slot, cid in enumerate(order):
        rgb = TOPIC_RGB[slot % len(TOPIC_RGB)]
        dot = slide.shapes.add_shape(9, lx, ly + Inches(0.1), Inches(0.22), Inches(0.22))
        dot.fill.solid(); dot.fill.fore_color.rgb = RGBColor(*rgb)
        dot.line.fill.background(); dot.shadow.inherit = False
        lbl = labels[cid]
        box(lx + Inches(0.32), ly, Inches(3.6), Inches(0.42), lbl, 15)
        lx += Inches(4.2)
    box(W - Inches(5.2), ly, Inches(4.3), Inches(0.42),
        "↩  retrieval reaching back ≥10 turns", 15, True,
        (0x60, 0x6e, 0x78), PP_ALIGN.RIGHT)

    if args.index is not None:
        xml = prs.slides._sldIdLst
        ids = list(xml)
        xml.remove(ids[-1])
        xml.insert(args.index, ids[-1])

    prs.save(str(args.out))
    print(f"wrote {args.out}  ({len(prs.slides)} slides; array has {len(turns)} turns, "
          f"{len(callbacks)} callbacks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
