#!/usr/bin/env python3
"""
experimento.py — Ejecuta el AG y la búsqueda aleatoria en 30 semillas sobre la instancia
sintética, compara con la regla EDD, evalúa las secuencias bajo 200 escenarios de variabilidad
de tiempos de proceso y guarda todo en resultados/experimento.json.

Uso: python3 experimento.py --salida ../resultados
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

import planta as P
from ga_secuencia import ga_permutacion, busqueda_aleatoria, POBLACION, GENERACIONES, ELITE

ETAPAS_CLAVES = ["ocup_amasado", "ocup_horno", "ocup_empaque", "cmax", "reposo_masa_media",
                 "cola_horno_media", "cola_empaque_media", "cambios_horno", "cambios_empaque",
                 "flujo_medio", "minutos_cambio", "ordenes_tardias"]
SEMILLAS = list(range(101, 131))
SEMILLA_INSTANCIA = 2026
N_ESCENARIOS = 200
SEMILLA_ESCENARIOS = 7
RANGO_VARIABILIDAD = (0.9, 1.2)


def holm(pvals):
    """Corrección de Holm para una familia de p-valores (devuelve valores ajustados)."""
    p = np.asarray(pvals, dtype=float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    previo = 0.0
    for r, i in enumerate(orden):
        previo = max(previo, (m - r) * p[i])
        ajust[i] = min(1.0, previo)
    return ajust


def evaluar_escenarios(perm, inst, fac_all):
    return np.array([P.costo(perm, inst, fac_all[e]) for e in range(len(fac_all))])


def resumen(v):
    v = np.asarray(v, dtype=float)
    return {"media": float(v.mean()), "sd": float(v.std(ddof=1)), "mediana": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="../resultados")
    a = ap.parse_args()
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)

    inst = P.generar_instancia(SEMILLA_INSTANCIA)
    evalf = lambda perm: P.costo(perm, inst)
    edd = P.edd(inst)
    det_edd = P.programar(edd, inst)
    evals = POBLACION + GENERACIONES * (POBLACION - ELITE)

    ga_runs, rs_runs = [], []
    t0 = time.time()
    for s in SEMILLAS:
        r = ga_permutacion(evalf, inst.n, seed=s)
        ga_runs.append(r)
        q = busqueda_aleatoria(evalf, inst.n, evals=r["evals"], seed=s)
        rs_runs.append(q)
        print(f"semilla {s}: AG={r['costo']:.1f}  aleatoria={q['costo']:.1f}", flush=True)
    print(f"Tiempo total de corridas: {time.time() - t0:.1f} s")

    ga_c = np.array([r["costo"] for r in ga_runs])
    rs_c = np.array([r["costo"] for r in rs_runs])
    edd_c = np.full(len(SEMILLAS), det_edd["costo"])
    w_rs = stats.wilcoxon(ga_c, rs_c)
    w_edd = stats.wilcoxon(ga_c, edd_c)
    p_holm = holm([w_rs.pvalue, w_edd.pvalue])

    mejor_idx = int(np.argmin(ga_c))
    mejor_perm = np.array(ga_runs[mejor_idx]["perm"])
    det_ga = P.programar(mejor_perm, inst)

    # escenarios de variabilidad (números aleatorios comunes para las tres secuencias)
    rng = np.random.default_rng(SEMILLA_ESCENARIOS)
    fac_all = rng.uniform(*RANGO_VARIABILIDAD, size=(N_ESCENARIOS, inst.n, 3))
    sec = {
        "AG (mejor corrida)": mejor_perm,
        "EDD": edd,
        "Aleatoria (mejor corrida)": np.array(rs_runs[int(np.argmin(rs_c))]["perm"]),
    }
    escenarios = {}
    for nombre, perm in sec.items():
        c = evaluar_escenarios(perm, inst, fac_all)
        tard = np.array([P.programar(perm, inst, fac_all[e])["ordenes_tardias"] for e in range(N_ESCENARIOS)])
        escenarios[nombre] = {"costo": resumen(c), "p90": float(np.percentile(c, 90)),
                              "prob_tardia": float(np.mean(tard > 0)),
                              "tardias_media": float(tard.mean()), "costos": c.tolist()}

    historia = {
        "gen": list(range(GENERACIONES + 1)),
        "ga_media": np.mean([r["hist"] for r in ga_runs], axis=0).tolist(),
        "ga_sd": np.std([r["hist"] for r in ga_runs], axis=0, ddof=1).tolist(),
        "rs_media": np.mean([r["hist"] for r in rs_runs], axis=0).tolist(),
    }

    res = {
        "instancia": {"semilla": SEMILLA_INSTANCIA, "n": inst.n,
                      "productos": [p[0] for p in P.PRODUCTOS], "familia": inst.fam.tolist(),
                      "prod": inst.prod.tolist(), "charolas": inst.charolas.tolist(),
                      "t_am": inst.t_am.tolist(), "t_ho": inst.t_ho.tolist(),
                      "t_em": inst.t_em.tolist(), "w": inst.w.tolist(), "d": inst.d.tolist()},
        "parametros": {"poblacion": POBLACION, "generaciones": GENERACIONES, "elite": ELITE,
                       "evaluaciones": evals, "semillas": SEMILLAS,
                       "escenarios": N_ESCENARIOS, "rango_variabilidad": list(RANGO_VARIABILIDAD)},
        "corridas_ga": {"costos": ga_c.tolist(), "resumen": resumen(ga_c)},
        "corridas_aleatoria": {"costos": rs_c.tolist(), "resumen": resumen(rs_c)},
        "edd": {"costo": det_edd["costo"], "detalle": {k: det_edd[k] for k in
                ["costo_tardanza", "costo_cambios", "costo_horno", "costo_ventana",
                 "tardanza_ponderada", "tardanza_min", "ordenes_tardias", "minutos_cambio",
                 "minutos_horno", "exceso_ventana_min"]}, "perm": edd.tolist()},
        "mejor_ga": {"perm": mejor_perm.tolist(), "costo": float(ga_c[mejor_idx]), "semilla": SEMILLAS[mejor_idx],
                     "detalle": {k: det_ga[k] for k in
                                 ["costo_tardanza", "costo_cambios", "costo_horno", "costo_ventana",
                                  "tardanza_ponderada", "tardanza_min", "ordenes_tardias",
                                  "minutos_cambio", "minutos_horno", "exceso_ventana_min"]}},
        "pruebas": {
            "wilcoxon_ga_vs_aleatoria": {"estadistico": float(w_rs.statistic), "p": float(w_rs.pvalue),
                                         "p_holm": float(p_holm[0])},
            "wilcoxon_ga_vs_edd": {"estadistico": float(w_edd.statistic), "p": float(w_edd.pvalue),
                                   "p_holm": float(p_holm[1])},
            "reduccion_costo_vs_edd_pct": float((1 - ga_c.mean() / det_edd["costo"]) * 100),
        },
        "etapas": {
            "EDD": {k: det_edd[k] for k in ETAPAS_CLAVES},
            "AG (mejor)": {k: det_ga[k] for k in ETAPAS_CLAVES},
        },
        "escenarios": escenarios,
        "historia": historia,
    }
    with open(out / "experimento.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("Resultados guardados en", out / "experimento.json")


if __name__ == "__main__":
    main()
