"""Render the README figures from the raw PlasmaSim output in Data/.

    python visuals/plasma_visuals.py                 # all figures
    python visuals/plasma_visuals.py --only fields   # animation | fields | phase

Needs numpy, matplotlib and pillow. Figures are written to docs/figures/.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
OUT = ROOT / "docs" / "figures"

LENGTH_MM = 50.0        # domain length
MAGNET_MM = (16.8, 33.2)  # region where By = 10 mT (from By.txt)

SURFACE, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#303030"
BLUE, ORANGE = "#338ced", "#e76624"
SEQ = LinearSegmentedColormap.from_list(
    "seq", [SURFACE, "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e6f1fe"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#a9d0fb", "#338ced", "#383838", "#e76624", "#fbc3a3"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#474747",
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 11, "font.size": 10,
})


def load_field(name, step=8):
    """Return (time in us, field[time, x]) keeping every `step`-th snapshot."""
    with open(DATA / f"{name}.txt") as f:
        rows = [np.array(line.split(), float) for i, line in enumerate(f) if i % step == 0]
    a = np.array(rows)
    return a[:, 0] * 1e6, a[:, 1:]


def mark_magnet(ax, vertical=True):
    for edge in MAGNET_MM:
        (ax.axvline if vertical else ax.axhline)(edge, color=MUTED, lw=0.8, ls=(0, (4, 4)))


def animation(step=180, fps=15):
    """Densities and potential along the channel, evolving over the whole run."""
    t, ne = load_field("ne", step)
    _, ni = load_field("ni", step)
    _, phi = load_field("potential", step)
    ne, ni = ne / 1e14, ni / 1e14
    x = np.linspace(0, LENGTH_MM, ne.shape[1])
    top = 5.2

    fig, axes = plt.subplots(4, 1, figsize=(9, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [0.6, 0.6, 2, 1.6], "hspace": 0.42})
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.08)
    fig.text(0.09, 0.95, "1D xenon plasma discharge (PIC simulation)", fontsize=14, weight="bold")
    clock = fig.text(0.97, 0.95, "", ha="right", fontsize=13, family="monospace")

    strips = []
    for ax, d, label in zip(axes, (ne, ni), ("Electron density", "Ion density")):
        strips.append(ax.imshow(d[:1], aspect="auto", cmap=SEQ, vmin=0, vmax=3,
                                extent=[0, LENGTH_MM, 0, 1], interpolation="bilinear"))
        ax.set_yticks([])
        ax.set_title(label)
        ax.tick_params(bottom=False)

    dens, pot = axes[2:]
    li, = dens.plot(x, ni[0], color=ORANGE, lw=2, label="ions")
    le, = dens.plot(x, ne[0], color=BLUE, lw=2, label="electrons")
    dens.set(ylim=(0, top), ylabel="10¹⁴ m⁻³", title="Number density")
    dens.legend(loc="upper right", frameon=False, ncols=2)
    dens.text(25, top * 0.93, "magnetised, By = 10 mT", ha="center", va="top", color=MUTED, fontsize=9)
    lp, = pot.plot(x, phi[0], color=INK, lw=2)
    pot.set(ylim=(-15, 130), xlim=(0, LENGTH_MM), ylabel="V", xlabel="x (mm)", title="Plasma potential")
    for ax in (dens, pot):
        ax.grid(axis="y", lw=0.6)
        ax.axvspan(*MAGNET_MM, color="#ffffff", alpha=0.05, lw=0)

    def draw(k):
        strips[0].set_data(ne[k:k + 1])
        strips[1].set_data(ni[k:k + 1])
        le.set_ydata(ne[k])
        li.set_ydata(ni[k])
        lp.set_ydata(phi[k])
        clock.set_text(f"t = {t[k]:4.1f} µs")

    FuncAnimation(fig, draw, frames=len(t)).save(
        OUT / "plasma_discharge.gif", writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)


def fields():
    """Space-time maps of the fields that feed the candidate library."""
    panels = [
        ("ne", 1e14, "Electron density", "10¹⁴ m⁻³", SEQ, (0, 3)),
        ("potential", 1, "Plasma potential", "V", SEQ, (0, 110)),
        ("uix", 1e3, "Ion axial velocity", "km/s", DIV, (-8, 8)),
        ("uez", 1e6, "Electron drift velocity (z)", "10⁶ m/s", DIV, (-1.5, 1.5)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, scale, title, unit, cmap, lim) in zip(axes.flat, panels):
        t, d = load_field(name)
        im = ax.imshow(d.T / scale, aspect="auto", origin="lower", cmap=cmap,
                       vmin=lim[0], vmax=lim[1], extent=[t[0], t[-1], 0, LENGTH_MM])
        mark_magnet(ax, vertical=False)
        ax.set_title(title)
        bar = fig.colorbar(im, ax=ax, pad=0.02, extend="both")
        bar.set_label(unit)
        bar.outline.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("time (µs)")
    for ax in axes[:, 0]:
        ax.set_ylabel("x (mm)")
    fig.savefig(OUT / "plasma_fields.png", dpi=130)
    plt.close(fig)


def phase():
    """Phase space of the simulation particles in the final snapshot."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    specs = [("ions", 3, 1e3, "Ions: axial velocity", "vx (km/s)", (-13, 5)),
             ("electrons", 5, 1e6, "Electrons: drift velocity", "vz (10⁶ m/s)", (-4, 4))]
    for ax, (name, col, scale, title, label, ylim) in zip(axes, specs):
        p = np.loadtxt(DATA / f"{name}.txt")
        *_, im = ax.hist2d(p[:, 0] * 1e3, p[:, col] / scale, bins=(200, 140),
                           range=[(0, LENGTH_MM), ylim], cmap=SEQ, norm=LogNorm(1, 60))
        mark_magnet(ax)
        ax.set(title=title, xlabel="x (mm)", ylabel=label)
        bar = fig.colorbar(im, ax=ax, pad=0.02)
        bar.set_label("macro-particles per bin")
        bar.outline.set_visible(False)
    fig.savefig(OUT / "phase_space.png", dpi=130)
    plt.close(fig)


FIGURES = {"animation": animation, "fields": fields, "phase": phase}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=FIGURES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in FIGURES.items():
        if args.only in (None, name):
            make()
            print("wrote", name)
