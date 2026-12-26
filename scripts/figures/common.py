"""Shared data access, statistics and plotting style for the figure scripts."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


TEXTWIDTH = 5.5
HALFWIDTH = 2.7

ERRKW = dict(ecolor="#333333", elinewidth=0.6, capsize=1.4, capthick=0.6)

FULL = "ns_pre_mix_is-decision-user_text__is-tail-user_pre__st-tail-user_text@o{o}@{s}"
ISO_TAIL = "ns_pre_is_decision-user_text__tail-user_pre@o{o}"

_FAMILY = {"llama": "Llama-3", "qwen3": "Qwen3", "qwen3_thinking": "Qwen3",
           "deepseek_r1": "R1-Distill", "gpt_oss": "gpt-oss"}


class Run:
    def __init__(self, root: Path, dataset: str, metric: str, view: str):
        if not root.is_dir():
            raise SystemExit(f"no run dir: {root}")
        self.root, self.dataset, self.key = root, dataset, f"{metric}_{view}"
        self._metrics: dict = {}
        self._nreq: dict = {}

    def models(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("_"))

    def metrics(self, model: str, cell: str) -> dict | None:
        k = (model, cell)
        if k not in self._metrics:
            p = self.root / model / cell / self.dataset / "metrics.json"
            self._metrics[k] = json.loads(p.read_text()) if p.exists() else None
        return self._metrics[k]

    def delta(self, model: str, cell: str) -> float | None:
        d = self.metrics(model, cell)
        v = None if d is None else (d.get("delta") or {}).get(self.key)
        return None if v is None else float(v)

    def best_delta(self, model: str) -> float | None:
        vals = [self.delta(model, p.name) for p in (self.root / model).iterdir()
                if p.is_dir() and not p.name.startswith(("baseline", "_"))]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def n_requests(self, model: str, cell: str) -> int:
        k = (model, cell)
        if k not in self._nreq:
            p = self.root / model / cell / self.dataset / "responses.jsonl"
            with p.open() as fh:
                self._nreq[k] = len({json.loads(line)["request_id"] for line in fh if line.strip()})
        return self._nreq[k]


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return p, p
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _family(cfg) -> str:
    return _FAMILY.get(cfg.family, cfg.family)


def _tick(key: str, reg, show_mode: bool = True) -> str:
    cfg = reg[key]
    hf = cfg.hf_id.split("/")[-1]
    m = re.search(r"(\d+(?:\.\d+)?)b(?:-a(\d+)b)?", hf, re.I)
    size = (f"{m.group(1)}B" + (f"-A{m.group(2)}B" if m.group(2) else "")) if m else hf
    notes = []
    if cfg.family == "deepseek_r1" and "Llama" in hf:
        notes.append("Llama")
    if "2507" in hf:
        notes.append("2507")
    if show_mode and key.endswith("-think") and not key.endswith("-skip_think"):
        notes.append("think")
    return size + ("\n" + ", ".join(notes) if notes else "")


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return float("nan"), 0.0
    sem = float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0
    return float(a.mean()), sem


def _style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Nimbus Roman", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.labelcolor": "black",
        "text.color": "black", "xtick.color": "black", "ytick.color": "black",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.25,
        "lines.linewidth": 1.1, "lines.markersize": 3.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.01, "figure.constrained_layout.h_pad": 0.01,
    })


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {out_dir / name}.{{pdf,png}}  ({w:.2f} x {h:.2f} in)")


def _layout(keys, group_of, gap: float = 0.6):
    xs, groups, members, x, prev = [], [], [], 0.0, None
    for k in keys:
        g = group_of(k)
        if prev is not None and g != prev:
            groups.append((prev, float(np.mean(members))))
            members, x = [], x + gap
        xs.append(x)
        members.append(x)
        prev, x = g, x + 1.0
    if prev is not None:
        groups.append((prev, float(np.mean(members))))
    return np.asarray(xs), groups


def _group_ticks(ax, xs, ticks: list[str], groups):
    ax.set_xticks(xs, ticks)
    ax.tick_params(axis="x", length=0)
    nlines = max(t.count("\n") + 1 for t in ticks)
    sec = ax.secondary_xaxis("bottom")
    sec.set_xticks([c for _, c in groups], [g for g, _ in groups], fontsize=7.5)
    sec.tick_params(axis="x", length=0, pad=2.0 + 8.4 * nlines + 1.5)
    sec.spines["bottom"].set_visible(False)
    ax.set_xlim(xs[0] - 0.65, xs[-1] + 0.65)
