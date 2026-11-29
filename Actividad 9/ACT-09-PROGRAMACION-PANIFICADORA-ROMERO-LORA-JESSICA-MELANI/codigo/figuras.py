#!/usr/bin/env python3
"""
figuras.py — Figuras del reporte de la Actividad 9 (programación de producción en panificadora).

Uso: python3 figuras.py --resultados ../resultados --figuras ../figuras
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import planta as P

PURPURA = "#8400E0"
PURPURA_OSC = "#3B0A66"
LILA = "#C9A6F0"
GRIS = "#52514E"
GRIS_CLARO = "#D9D6D2"
COL_FAM = [PURPURA, LILA, PURPURA_OSC]


def estilo_grafico():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
        "axes.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRIS, "axes.labelcolor": GRIS, "xtick.color": GRIS,
        "ytick.color": GRIS, "axes.grid": True, "grid.color": GRIS_CLARO, "grid.linewidth": 0.6,
        "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 100,
    })


def figura_gantt(inst, perm, ruta):
    estilo_grafico()
    r = P.programar(np.array(perm), inst)
    filas = [("Amasado 1", "a", 0), ("Amasado 2", "a", 1)]
    filas += [(f"Horno {k+1}", "h", k) for k in range(P.N_HORNOS)]
    filas += [(f"Empaque {k+1}", "e", k) for k in range(P.N_EMPAQUE)]
    fig, ax = plt.subplots(figsize=(7.1, 3.1), layout="constrained")
    for y, (_, etapa, k) in enumerate(filas):
        for j in range(inst.n):
            if etapa == "a" and r["a_maq"][j] == k:
                ini, fin = r["a_ini"][j], r["a_fin"][j]
            elif etapa == "h" and r["h_maq"][j] == k:
                ini, fin = r["h_ini"][j], r["h_fin"][j]
            elif etapa == "e" and r["e_maq"][j] == k:
                ini, fin = r["e_ini"][j], r["e_fin"][j]
            else:
                continue
            ax.barh(y, fin - ini, left=ini, height=0.6, color=COL_FAM[inst.fam[j]],
                    edgecolor="white", linewidth=0.5)
            if fin - ini >= 16:
                ax.text(ini + (fin - ini) / 2, y, f"O{j+1}", ha="center", va="center",
                        fontsize=5.5, color="white" if inst.fam[j] != 1 else PURPURA_OSC)
    ax.set_yticks(range(len(filas)), [f[0] for f in filas])
    ax.invert_yaxis()
    ax.set(xlabel="Minutos desde las 06:00", xlim=(0, P.H_MIN))
    for j in range(inst.n):
        if r["e_fin"][j] > inst.d[j]:
            ax.axvline(inst.d[j], color=GRIS, lw=0.4, ls=":")
    parches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL_FAM]
    ax.legend(parches, P.FAMILIAS, fontsize=7, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    fig.savefig(ruta)
    plt.close(fig)


def figura_convergencia(H, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    gen = np.array(H["gen"])
    evals_ga = 60 + 58 * gen
    media = np.array(H["ga_media"])
    sd = np.array(H["ga_sd"])
    ax[0].plot(evals_ga, media, color=PURPURA, lw=1.6, label="AG (media de 30 semillas)")
    ax[0].fill_between(evals_ga, media - sd, media + sd, color=LILA, alpha=0.45, lw=0)
    rs = np.array(H["rs_media"])
    evals_rs = 60 * np.arange(1, len(rs) + 1)
    ax[0].plot(evals_rs, rs, color=GRIS, lw=1.2, ls="--", label="Aleatoria (media)")
    ax[0].set(xlabel="Evaluaciones de la función de costo", ylabel="Costo mínimo (MXN)",
              title="(a) Convergencia")
    ax[0].legend(fontsize=6.5)
    ax[1].plot(evals_ga, media, color=PURPURA, lw=1.6)
    ax[1].set_ylim(4300, 5600)
    ax[1].set(xlabel="Evaluaciones de la función de costo", ylabel="Costo mínimo (MXN)",
              title="(b) Detalle del AG")
    fig.savefig(ruta)
    plt.close(fig)


def figura_corridas(exp, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained",
                           gridspec_kw={"width_ratios": [1.0, 1.0]})
    ga = np.array(exp["corridas_ga"]["costos"])
    rs = np.array(exp["corridas_aleatoria"]["costos"])
    bp = ax[0].boxplot([ga, rs], widths=0.5, patch_artist=True, medianprops={"color": PURPURA_OSC})
    for patch, c in zip(bp["boxes"], [LILA, "#D9D6D2"]):
        patch.set_facecolor(c)
    ax[0].axhline(exp["edd"]["costo"], color=PURPURA_OSC, lw=1.0, ls="--")
    ax[0].text(2.3, exp["edd"]["costo"], "EDD", fontsize=7, va="bottom", color=PURPURA_OSC)
    ax[0].set_xticks([1, 2], ["AG", "Aleatoria"])
    ax[0].set(ylabel="Costo total (MXN)", title="(a) Costo final en 30 semillas")

    esc = exp["escenarios"]
    nombres = list(esc.keys())
    etiq = {"AG (mejor corrida)": "AG", "EDD": "EDD", "Aleatoria (mejor corrida)": "Aleatoria"}
    datos = [esc[n]["costos"] for n in nombres]
    bp2 = ax[1].boxplot(datos, widths=0.5, patch_artist=True, medianprops={"color": PURPURA_OSC},
                        showfliers=False)
    for patch, c in zip(bp2["boxes"], [PURPURA, LILA, "#D9D6D2"]):
        patch.set_facecolor(c)
    ax[1].set_xticks(range(1, len(nombres) + 1), [etiq[n] for n in nombres])
    ax[1].set(ylabel="Costo total (MXN)", title="(b) Costo bajo 200 escenarios")
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default="../resultados")
    ap.add_argument("--figuras", default="../figuras")
    a = ap.parse_args()
    fig_dir = Path(a.figuras)
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(Path(a.resultados) / "experimento.json", encoding="utf-8") as fh:
        exp = json.load(fh)
    inst = P.generar_instancia(exp["instancia"]["semilla"])
    figura_gantt(inst, exp["mejor_ga"]["perm"], fig_dir / "fig1_gantt.png")
    figura_convergencia(exp["historia"], fig_dir / "fig2_convergencia.png")
    figura_corridas(exp, fig_dir / "fig3_corridas_escenarios.png")
    print("Figuras generadas en", fig_dir)


if __name__ == "__main__":
    main()
