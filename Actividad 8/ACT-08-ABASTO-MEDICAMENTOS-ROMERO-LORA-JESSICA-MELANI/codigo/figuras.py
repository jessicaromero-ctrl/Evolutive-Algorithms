#!/usr/bin/env python3
"""
figuras.py — Figuras del reporte de la Actividad 8 (abasto de medicamentos en la ZMVM).

Uso: python3 figuras.py --resultados ../resultados --figuras ../figuras
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import abasto_med as am
from ga_comun import estilo_grafico, PURPURA, LILA, GRIS, PURPURA_OSC

ETIQ = {"moead": "MOEA/D", "nsga2": "NSGA-II", "aleatoria": "Aleatoria"}
COL = {"moead": PURPURA, "nsga2": PURPURA_OSC, "aleatoria": GRIS}
MARCA = {"moead": "o", "nsga2": "D", "aleatoria": "s"}


def figura_instancia(inst, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained",
                           gridspec_kw={"width_ratios": [1.0, 1.2]})
    lat = np.array([c[2] for c in am.CLINICAS])
    lon = np.array([c[3] for c in am.CLINICAS])
    demanda = inst.lam.sum(1)
    sc = ax[0].scatter(lon, lat, s=20 + 120 * (inst.V - inst.V.min()) / np.ptp(inst.V),
                       c=demanda, cmap="Purples", edgecolor=PURPURA_OSC, linewidth=0.6, zorder=3)
    ax[0].scatter([am.CEDIS[1]], [am.CEDIS[0]], marker="*", s=120, color=PURPURA_OSC, zorder=4,
                  label="CEDIS (hipotético)")
    for i, c in enumerate(am.CLINICAS):
        ax[0].annotate(c[0][-2:], (lon[i], lat[i]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax[0].set(xlabel="Longitud", ylabel="Latitud", title="(a) Clínicas (tamaño: capacidad)")
    ax[0].legend(fontsize=6, loc="upper left")
    cb = fig.colorbar(sc, ax=ax[0], shrink=0.8)
    cb.set_label("Demanda total (paq./día)", fontsize=7)
    im = ax[1].imshow(inst.lam, cmap="Purples", aspect="auto")
    ax[1].set_yticks(range(inst.C), [c[0] for c in am.CLINICAS], fontsize=6)
    ax[1].set_xticks(range(inst.M), [f"M{k+1}" for k in range(inst.M)], fontsize=7)
    ax[1].set(xlabel="Medicamento (ver tabla 1)", title="(b) Demanda media λ por clínica y medicamento")
    cb2 = fig.colorbar(im, ax=ax[1], shrink=0.8)
    cb2.set_label("λ (paq./día)", fontsize=7)
    fig.savefig(ruta)
    plt.close(fig)


def figura_frentes(exp, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.9), layout="constrained")
    ref = np.array(exp["frente_referencia"])
    pares = [(0, 1, "Desabasto $f_1$", "Costo operativo $f_2$ (MXN)"),
             (0, 2, "Desabasto $f_1$", "Merma $f_3$ (MXN)"),
             (1, 2, "Costo operativo $f_2$ (MXN)", "Merma $f_3$ (MXN)")]
    for k, (i, j, xl, yl) in enumerate(pares):
        ax[k].scatter(ref[:, i], ref[:, j], s=6, color="#BDBDBD", label="Referencia", zorder=1)
        for m in ["moead", "nsga2", "aleatoria"]:
            F = np.array(exp["corridas"][m][0]["frente"])
            ax[k].scatter(F[:, i], F[:, j], s=8, marker=MARCA[m], color=COL[m], alpha=0.85,
                          label=ETIQ[m], zorder=3)
        ax[k].set(xlabel=xl, ylabel=yl, title=f"({'abc'[k]})")
    ax[0].legend(fontsize=6, loc="upper right")
    fig.savefig(ruta)
    plt.close(fig)


def igd_hv_trayectoria(exp):
    """IGD y HV por generación (media sobre semillas) con normalización de la referencia."""
    rmin = np.array(exp["normalizacion"]["min"])
    rango = np.array(exp["normalizacion"]["rango"])
    R = (np.array(exp["frente_referencia"]) - rmin) / rango
    rng = np.random.default_rng(0)
    muestras = rng.random((100_000, 3)) * 1.1
    tray = {}
    for m, corridas in exp["corridas"].items():
        gens, igds, hvs = [], [], []
        for k in range(len(corridas[0]["trayectoria"])):
            gen = corridas[0]["trayectoria"][k]["gen"]
            vals_i, vals_h = [], []
            for c in corridas:
                P = (np.array(c["trayectoria"][k]["F"]) - rmin) / rango
                if len(P) == 0:
                    vals_i.append(np.nan)
                    vals_h.append(0.0)
                    continue
                vals_i.append(float(np.sqrt(((R[:, None] - P[None]) ** 2).sum(-1)).min(1).mean()))
                dom = np.zeros(len(muestras), dtype=bool)
                for p in P:
                    dom |= np.all(muestras >= p, axis=1)
                vals_h.append(float(dom.mean() * 1.1 ** 3))
            gens.append(gen)
            igds.append(np.nanmean(vals_i))
            hvs.append(np.mean(vals_h))
        tray[m] = {"gen": gens, "igd": igds, "hv": hvs}
    return tray


def figura_convergencia(tray, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    for m in ["moead", "nsga2", "aleatoria"]:
        ax[0].plot(tray[m]["gen"], tray[m]["igd"], color=COL[m], lw=1.6, label=ETIQ[m])
        ax[1].plot(tray[m]["gen"], tray[m]["hv"], color=COL[m], lw=1.6, label=ETIQ[m])
    ax[0].set_yscale("log")
    ax[0].set(xlabel="Generación", ylabel="IGD medio (log.)", title="(a) Convergencia de IGD")
    ax[1].set(xlabel="Generación", ylabel="HV medio", title="(b) Convergencia de HV")
    ax[0].legend(fontsize=7)
    fig.savefig(ruta)
    plt.close(fig)


def figura_estadistica(exp, ruta):
    estilo_grafico()
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    ms = ["moead", "nsga2", "aleatoria"]
    for k, (clave, titulo, yl, escala) in enumerate([("igd", "(a) IGD final", "IGD (escala log.)", "log"),
                                                    ("hv", "(b) HV final", "HV aproximado", "lin")]):
        datos = [exp["indicadores"][m][clave] for m in ms]
        bp = ax[k].boxplot(datos, widths=0.55, patch_artist=True, medianprops={"color": PURPURA_OSC})
        for patch, m in zip(bp["boxes"], ms):
            patch.set_facecolor({"moead": LILA, "nsga2": "#9B6BD6", "aleatoria": "#D9D6D2"}[m])
        ax[k].set_xticks(range(1, 4), [ETIQ[m] for m in ms], fontsize=7)
        if escala == "log":
            ax[k].set_yscale("log")
        ax[k].set(ylabel=yl, title=titulo)
    fig.savefig(ruta)
    plt.close(fig)


def figura_politicas(val, ruta):
    estilo_grafico()
    nombres = list(val.keys())
    etiquetas = {"minimo_desabasto": "Mín. desabasto", "minimo_costo": "Mín. costo",
                 "compromiso": "Compromiso", "referencia_cobertura_14": "Referencia"}
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.8), layout="constrained")
    cols = [PURPURA, "#9B6BD6", LILA, GRIS]
    for k, (f, titulo, escala) in enumerate([("f1", "(a) Desabasto medio (%)", 0.01),
                                             ("f2", "(b) Costo operativo (miles MXN)", 1000),
                                             ("f3", "(c) Merma (miles MXN)", 1000)]):
        medias = [val[n][f + "_media"] / escala for n in nombres]
        sds = [val[n][f + "_sd"] / escala for n in nombres]
        ax[k].bar(range(len(nombres)), medias, yerr=sds, color=cols[:len(nombres)], capsize=3, width=0.6)
        ax[k].set_xticks(range(len(nombres)), [etiquetas[n] for n in nombres], fontsize=6, rotation=20)
        ax[k].set(title=titulo)
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default="../resultados")
    ap.add_argument("--figuras", default="../figuras")
    a = ap.parse_args()
    fig_dir = Path(a.figuras)
    fig_dir.mkdir(parents=True, exist_ok=True)
    inst = am.Instancia()
    with open(Path(a.resultados) / "experimento.json", encoding="utf-8") as fh:
        exp = json.load(fh)
    figura_instancia(inst, fig_dir / "fig1_instancia.png")
    figura_frentes(exp, fig_dir / "fig2_frentes.png")
    tray = igd_hv_trayectoria(exp)
    figura_convergencia(tray, fig_dir / "fig3_convergencia.png")
    figura_estadistica(exp, fig_dir / "fig4_estadistica.png")
    figura_politicas(exp["validacion_fuera_de_muestra"], fig_dir / "fig5_politicas.png")
    print("Figuras generadas en", fig_dir)


if __name__ == "__main__":
    main()
