#!/usr/bin/env python3
"""Figures de la version française du compagnon méthodologique (docs/fr/).

Génère, dans docs/fr/figures/ :
  - fr_agent_et_essaim.png       : boucle d'un agent + organisation en essaim
  - fr_architecture.png          : les quatre briques livrées, en langage courant
  - fr_chronologie_vagues.png    : temps agent / calcul machine / volume livré par vague
  - fr_volume_par_domaine.png    : volume de code livré par grand domaine

Le visuel d'accroche (fr_accroche_sillage.png) est calculé à partir du
simulateur du dépôt par scripts/make_wake_snapshot.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "fr" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 9,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    }
)

INK = "#0f172a"
MUTED = "#64748b"
BLUE = "#2563eb"
ORANGE = "#ea580c"
GREEN = "#059669"
VIOLET = "#7c3aed"
AMBER = "#d97706"

virgule = FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", ","))


def _fr(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Outils de dessin de schémas
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, title, body="", color=BLUE, fill="#eff6ff", tsize=9.5, bsize=7.8, mono=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.4,
            edgecolor=color,
            facecolor=fill,
        )
    )
    if body:
        ax.text(x + w / 2, y + h - 0.028, title, ha="center", va="top", fontsize=tsize, weight="bold", color=color)
        ax.text(
            x + w / 2,
            y + h - 0.075,
            body,
            ha="center",
            va="top",
            fontsize=bsize,
            color=INK,
            linespacing=1.35,
            family="DejaVu Sans Mono" if mono else None,
        )
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, weight="bold", color=color)


def _arrow(ax, p0, p1, color="#475569", style="-|>", lw=1.3, ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=11,
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


# ---------------------------------------------------------------------------
# 2. Boucle d'un agent + essaim
# ---------------------------------------------------------------------------
def make_agent_swarm() -> None:
    fig = plt.figure(figsize=(11.2, 4.6), dpi=200, facecolor="white")

    # --- Panneau gauche : la boucle d'un agent
    ax = fig.add_axes((0.0, 0.0, 0.40, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "① Un agent : un modèle de langage dans une boucle", ha="center", va="top",
            fontsize=10.5, weight="bold", color=INK)
    w, h = 0.38, 0.13
    pos = {
        "plan": (0.31, 0.70),
        "ecrire": (0.60, 0.44),
        "lancer": (0.31, 0.18),
        "lire": (0.02, 0.44),
    }
    _box(ax, *pos["plan"], w, h, "Réfléchir, planifier", color=BLUE, fill="#eff6ff")
    _box(ax, *pos["ecrire"], w, h, "Écrire / modifier\nles fichiers", color=VIOLET, fill="#f5f3ff")
    _box(ax, *pos["lancer"], w, h, "Exécuter : tests,\ncalculs, contrôles", color=AMBER, fill="#fffbeb")
    _box(ax, *pos["lire"], w, h, "Lire les résultats,\ncorriger", color=GREEN, fill="#ecfdf5")
    _arrow(ax, (0.69, 0.70), (0.80, 0.575), rad=-0.25)
    _arrow(ax, (0.80, 0.44), (0.69, 0.31), rad=-0.25)
    _arrow(ax, (0.31, 0.245), (0.21, 0.44), rad=-0.25)
    _arrow(ax, (0.21, 0.575), (0.31, 0.765), rad=-0.25)
    ax.text(0.5, 0.505, "jusqu'à ce que\nles critères\nsoient satisfaits", ha="center", va="center",
            fontsize=8, color=MUTED, style="italic")
    ax.text(0.5, 0.06,
            "Le modèle ne se contente pas de proposer du texte :\nil agit sur une vraie machine et observe le résultat.",
            ha="center", va="center", fontsize=8, color=MUTED)

    # --- Panneau droit : l'essaim
    ax = fig.add_axes((0.42, 0.0, 0.58, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "② Un essaim : un coordinateur, des agents spécialisés, un humain qui arbitre",
            ha="center", va="top", fontsize=10.5, weight="bold", color=INK)

    _box(ax, 0.02, 0.70, 0.24, 0.17, "Superviseur\nhumain", color="#be123c", fill="#fff1f2", tsize=9.5)
    _box(ax, 0.36, 0.66, 0.30, 0.25, "Coordinateur (IA)",
         "découpe le travail,\nfixe les interfaces,\nvérifie, assemble,\nmesure, publie",
         color=BLUE, fill="#eff6ff", bsize=7.6)
    _arrow(ax, (0.26, 0.815), (0.36, 0.815), color="#be123c", style="<|-|>")
    ax.text(0.31, 0.79, "feu vert\nà chaque\nvague", ha="center", va="top", fontsize=7, color="#be123c")

    # Machine virtuelle
    ax.add_patch(FancyBboxPatch((0.30, 0.04), 0.68, 0.55, boxstyle="round,pad=0.006,rounding_size=0.02",
                                lw=1.1, ls="--", edgecolor="#94a3b8", facecolor="#f8fafc"))
    ax.text(0.965, 0.565, "machine virtuelle distante (2 processeurs, Linux)", ha="right", va="top",
            fontsize=7.4, color=MUTED, style="italic")
    noms = [("maillage", BLUE), ("éléments\nfinis", BLUE), ("statistiques\nUQ", GREEN),
            ("étude\nstationnaire", AMBER), ("interface\ngraphique", VIOLET)]
    xs = np.linspace(0.325, 0.855, len(noms))
    for x, (nom, c) in zip(xs, noms, strict=True):
        _box(ax, x, 0.30, 0.115, 0.13, nom, color=c, fill="white", tsize=7.2)
        _arrow(ax, (0.51, 0.66), (x + 0.0575, 0.43), color="#94a3b8", lw=0.9)
    ax.text(0.64, 0.235, "15 agents « éphémères », 2 à 3 en parallèle par vague,\n"
            "chacun propriétaire exclusif de ses fichiers",
            ha="center", va="top", fontsize=7.6, color=INK)
    _box(ax, 0.40, 0.065, 0.48, 0.075, "dépôt Git partagé : historique, tests, documents", color="#475569",
         fill="white", tsize=7.6)
    fig.savefig(OUT_DIR / "fr_agent_et_essaim.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Architecture livrée
# ---------------------------------------------------------------------------
def make_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=200, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.18, 0.75, 0.64, 0.22, "④ Atelier graphique  (uqfe_gui)",
         "application de bureau à 6 onglets : définir un cas, visualiser l'écoulement,\n"
         "lancer une campagne, explorer les métamodèles, caler, optimiser",
         color=VIOLET, fill="#f5f3ff", bsize=8)
    _box(ax, 0.28, 0.43, 0.44, 0.22, "③ Passerelle  (uqfe_adapter)",
         "seul point de contact entre les deux mondes :\n« paramètres en entrée → résultats en sortie »",
         color=AMBER, fill="#fffbeb", bsize=8)
    _box(ax, 0.02, 0.04, 0.42, 0.30, "① Simulateur d'écoulement  (ufe)",
         "maillage du canal et de l'obstacle\n"
         "résolution des équations de Navier-Stokes\n"
         "par éléments finis (régimes stationnaire et oscillant)\n"
         "calcul des efforts, de la pression, du sillage",
         color=BLUE, fill="#eff6ff", bsize=8)
    _box(ax, 0.56, 0.04, 0.42, 0.30, "② Boîte à outils incertitudes  (uqkit)",
         "plans d'expériences, métamodèles,\n"
         "analyse de sensibilité, calage bayésien,\n"
         "optimisation sous incertitude —\n"
         "utilisable avec n'importe quel simulateur",
         color=GREEN, fill="#ecfdf5", bsize=8)
    _arrow(ax, (0.5, 0.75), (0.5, 0.65))
    _arrow(ax, (0.40, 0.43), (0.26, 0.34))
    _arrow(ax, (0.60, 0.43), (0.74, 0.34))
    _arrow(ax, (0.80, 0.75), (0.86, 0.34), color=VIOLET, ls=":", lw=1.1)
    ax.plot([0.5, 0.5], [0.04, 0.33], color="#dc2626", lw=1.8, ls="--")
    ax.text(0.5, 0.19, "aucune\ndépendance\ndirecte\n(vérifié par\nun test)", ha="center", va="center",
            fontsize=7.2, color="#b91c1c", weight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=1))
    fig.savefig(OUT_DIR / "fr_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Chronologie par vague
# ---------------------------------------------------------------------------
def make_waves() -> None:
    vagues = ["V0\nInstall.", "V1\nMaillage,\nÉF, UQ", "V2\nSolveurs,\nsensib., calage",
              "V3\nGéométrie,\nétude stat.", "V4\nÉtude\ninstat., docs", "V5\nOptim.,\nstabilité",
              "V6\nInterface\ngraphique"]
    agents = [0, 3, 3, 2, 2, 2, 3]
    agent_min = [0.0, 9.0, 16.5, 11.8, 70.0, 6.8, 7.8]
    cpu_min = [0.0, 0.1, 13.5, 3.4, 83.0, 1.7, 0.8]
    klignes = [1.4, 4.8, 3.8, 2.2, 2.1, 1.2, 5.9]
    x = np.arange(len(vagues))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=200, facecolor="white")
    w = 0.36
    b1 = a1.bar(x - w / 2, agent_min, w, color=BLUE, label="durée d'activité des agents (min)")
    b2 = a1.bar(x + w / 2, cpu_min, w, color="#f59e0b", label="temps de calcul machine (min CPU)")
    for bars, col in ((b1, "#1e3a8a"), (b2, "#92400e")):
        for b in bars:
            hgt = b.get_height()
            if hgt > 0.5:
                a1.text(b.get_x() + b.get_width() / 2, hgt + 1.2, f"{hgt:.0f}", ha="center", fontsize=7.4, color=col)
    a1.set_xticks(x, vagues, fontsize=7.6)
    a1.set_ylabel("minutes")
    a1.yaxis.set_major_formatter(virgule)
    a1.set_title("Temps des agents et temps de calcul, par vague", fontsize=10, color=INK)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.annotate("la vague 4 est dominée par\nle calcul des écoulements :\nl'agent attend, sans consommer\nde tokens",
                xy=(4.2, 78), xytext=(5.0, 52), fontsize=7.4, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))

    bars = a2.bar(x, klignes, 0.55, color="#10b981")
    for b, n in zip(bars, agents, strict=True):
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12,
                f"{_fr(b.get_height())} k\n({n} agent{'s' if n > 1 else ''})", ha="center", fontsize=7.4,
                weight="bold", color=INK)
    a2.set_xticks(x, vagues, fontsize=7.6)
    a2.set_ylim(0, 7.4)
    a2.set_ylabel("milliers de lignes ajoutées (code, tests, documents)")
    a2.yaxis.set_major_formatter(virgule)
    a2.set_title("Volume livré et nombre d'agents, par vague", fontsize=10, color=INK)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", ls="--", color="#e2e8f0")
        a.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fr_chronologie_vagues.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Volume par domaine
# ---------------------------------------------------------------------------
def make_footprint() -> None:
    domaines = [
        "Interface graphique et empaquetage\n(6 onglets, thèmes clair/sombre)",
        "Calage et optimisation sous incertitude\n(Laplace, MCMC, CVaR, optimisation bayésienne)",
        "Métamodèles et sensibilité\n(POD, krigeage, chaos polynomial, Sobol, Morris)",
        "Solveurs d'écoulement et stabilité\n(stationnaire, instationnaire, bifurcation)",
        "Maillage et éléments finis courbes\n(grille en « O », vérification par solutions manufacturées)",
        "Socle technique\n(environnement, isolation, 64 tests, télémétrie)",
    ]
    kloc = [5.3, 2.3, 3.2, 3.1, 2.3, 1.8]
    cols = [VIOLET, "#8b5cf6", GREEN, BLUE, "#0284c7", "#475569"]
    fig, ax = plt.subplots(figsize=(9.0, 3.9), dpi=200, facecolor="white")
    y = np.arange(len(domaines))
    ax.barh(y, kloc, 0.58, color=cols)
    for yi, v in zip(y, kloc, strict=True):
        ax.text(v + 0.08, yi, f"{_fr(v)} k", va="center", fontsize=8.2, weight="bold", color=INK)
    ax.set_yticks(y, domaines, fontsize=8)
    ax.set_xlim(0, 6.2)
    ax.xaxis.set_major_formatter(virgule)
    ax.set_xlabel("milliers de lignes (code et tests, ordre de grandeur)")
    ax.set_title("Où est allé l'effort de programmation ?", fontsize=10, color=INK, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", ls="--", color="#e2e8f0")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fr_volume_par_domaine.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_agent_swarm()
    make_architecture()
    make_waves()
    make_footprint()
    print("Figures générées dans", OUT_DIR)
