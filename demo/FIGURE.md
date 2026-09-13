# The paper's figure — what it should be, and why

## The recommendation

**Figure 1 should be an architecture schematic, not a UI screenshot.**

The paper now explains the three tiers and the two operations in prose. A reader
who has never heard of Syringe needs to *see* that structure once, and a
screenshot of a console does not teach it — it shows an interface to something
the reader does not yet understand. The screenshots belong in the video, where
they are motion and can be narrated.

This also removes a weakness. A demo paper whose only figure is a screenshot
invites the thought "this is a UI"; a schematic that shows a real mechanism
invites "this is a system". The three AAAI-26 neighbours (AgentGraph, AgentSeer)
both lead with a *composite* figure — but their contribution *is* the interface.
Ours is a memory framework whose contribution here is that it is inspectable, so
the mechanism is the thing to draw.

Fits `\columnwidth` (single column), roughly 3.2 in wide × 3.0 in tall.

---

## What it must contain

Two halves, stacked or side by side.

### Left / top — the three tiers (what is stored)

```
 TIER 1   ( Topic A )        ( Topic B )        ( Topic C )
   │           │  │  │           │  │              │
   │           ▼  ▼  ▼           ▼  ▼              ▼
 TIER 2     [t2][t5][t9]      [t3][t7]          [t11]
   │           │      └─────────────┐              │
   │           ▼         cross-topic ▼             ▼
 TIER 3      ◆ SQL              ◆ JSON          ◆ rows
             (stored verbatim)
```

Label the tiers exactly as the paper does:

- **Tier 1 · Topics** — routing summary + membership
- **Tier 2 · Turns** — exact exchange + rewritten form
- **Tier 3 · Artifacts** — tool output, stored verbatim

Show **one cross-topic link** between two Tier-2 turns. That single edge is the
mechanism behind the whole "reach back 32 turns" story, and it is invisible in
any screenshot.

### Right / bottom — the two operations (what is done)

```
  INJECT  (after the agent replies, off the critical path)
     turn ──▶ assign topic ──▶ rewrite ──▶ store artifact
                   ╎              ╎             ╎
                   ╎ these intermediate decisions are kept
                   ▼              ▼             ▼

  DRAW    (before the agent runs)
     query ──▶ route topics ──▶ rank turns ──▶ follow links ──▶ DOSE
                   ╎               ╎                              │
                   ╎ candidates ranked and rejected, kept          │
                   ▼                                              ▼
                                                    ┌──────────────────────┐
                                                    │ summary              │
                                                    │ selected turns       │
                                                    │ artifacts (verbatim) │
                                                    │ ≤ token budget       │
                                                    └──────────────────────┘
```

**The single most important visual detail:** the dashed/shaded stubs hanging off
each stage, marked once as *"retained by the console; discarded by a
conventional trace."* That is the paper's entire differentiator, and it is the
one thing a reviewer should take away from the figure. Do not let it be
decorative — label it.

---

## Practical notes

- **Draw it in a vector tool** (draw.io, Figma, Excalidraw, or TikZ) and export
  **PDF**, not PNG. `\includegraphics` handles PDF natively and it stays sharp
  at any zoom. Save as `Figures/syringe_arch.pdf` and drop the `.png` extension
  from the `\includegraphics` line.
- **Keep it monochrome or two-tone.** Proceedings are often read greyscale; the
  console's teal will not survive it. Use shape and dash pattern to carry
  meaning, not colour.
- **Font size ≥ 7pt at final scale.** Anything smaller is unreadable in print,
  which is the most common reason a demo figure fails review.
- **No screenshot chrome.** No tab bars, no session rail, no window borders.

## If time runs short

The console's own three-tier view (the sandwich, panel B of the current
composite) is an acceptable fallback: it already shows Tier 1 → Tier 2 → Tier 3
with the real stored edges, and it is legible. Crop out the tab bar and session
rail so it reads as a diagram rather than a screenshot.

The current composite `Figures/syringe_ui.png` remains in the repository; if you
prefer to keep a UI figure as a *second* figure, the paper has no room for it at
two pages, so it should go in the video instead.
