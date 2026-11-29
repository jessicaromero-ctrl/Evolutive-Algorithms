#!/usr/bin/env python3
"""
experimento.py — Comparación de MOEA/D, NSGA-II y búsqueda aleatoria en el abasto de medicamentos.

Protocolo:
  - Escenario de entrenamiento (demanda, semilla 7) para optimizar.
  - 10 semillas independientes por método, mismo presupuesto de evaluaciones.
  - Indicadores sobre un frente de referencia combinado: IGD y HV aproximado (Monte Carlo).
  - Friedman sobre los indicadores; Wilcoxon contra la búsqueda aleatoria con corrección de Holm;
    Wilcoxon emparejado MOEA/D vs NSGA-II.
  - Validación fuera de muestra: 30 escenarios nuevos para las soluciones representativas.

Uso: python3 experimento.py --salida ../resultados
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

import abasto_med as am
import algoritmos as alg

SEMILLAS = [11, 23, 37, 53, 71, 89, 101, 113, 127, 139]
METODOS = ["moead", "nsga2", "aleatoria"]
ETIQ = {"moead": "MOEA/D", "nsga2": "NSGA-II", "aleatoria": "Aleatoria"}
H_PESOS = 9                   # 55 vectores de peso; tamaño de población N = 55
N_POP = 55
GENS = 120
EVALS = N_POP * (GENS + 1)    # 6655 evaluaciones por ejecución
SEMILLA_ENTRENA = 7
SEMILLAS_PRUEBA = list(range(1000, 1030))

_INST = None
_DEM = None


def _contexto():
    global _INST, _DEM
    if _INST is None:
        _INST = am.Instancia()
        _DEM = am.generar_demanda(_INST, seed=SEMILLA_ENTRENA)
    return _INST, _DEM


def limites(inst):
    lo = np.concatenate([np.zeros(inst.C, dtype=int), np.full(inst.C * inst.M, am.COB_MIN, dtype=int)])
    hi = np.concatenate([np.full(inst.C, len(am.T_OPCIONES) - 1, dtype=int),
                         np.full(inst.C * inst.M, am.COB_MAX, dtype=int)])
    return lo, hi


def correr(args):
    metodo, semilla = args
    inst, Dem = _contexto()
    lo, hi = limites(inst)
    evaluar = lambda X: am.evaluar(X, inst, Dem)
    snaps = []

    def registrar(g, arch):
        if g % 10 == 0:
            F, _ = arch.frente()
            snaps.append({"gen": g, "F": F.tolist()})

    t0 = time.time()
    if metodo == "moead":
        arch = alg.moead(evaluar, lo, hi, H_PESOS, GENS, semilla, registrar)
    elif metodo == "nsga2":
        arch = alg.nsga2(evaluar, lo, hi, N_POP, GENS, semilla, registrar)
    else:
        arch = alg.busqueda_aleatoria(evaluar, lo, hi, N_POP, GENS, semilla, registrar)
    F, X = arch.frente()
    return {"metodo": metodo, "semilla": semilla, "evals": arch.evals,
            "segundos": round(time.time() - t0, 2),
            "frente": F.tolist(), "X": X.tolist(), "trayectoria": snaps}


def normalizador(R):
    rmin, rmax = R.min(0), R.max(0)
    rango = np.maximum(rmax - rmin, 1e-12)
    return lambda F: (F - rmin) / rango, rmin, rango


def igd(P, R):
    if len(P) == 0:
        return np.inf
    d = np.sqrt(((R[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    return float(d.min(1).mean())


def hv_mc(P, muestras, ref=1.1):
    """HV aproximado: fracción del cubo [0, ref]^3 dominada por P (ambos normalizados, minimización)."""
    if len(P) == 0:
        return 0.0
    dom = np.zeros(len(muestras), dtype=bool)
    for p in P:
        dom |= np.all(muestras >= p, axis=1)
    return float(dom.mean() * ref ** 3)


def ejecutar_todo(semillas, procesos):
    tareas = [(m, s) for m in METODOS for s in semillas]
    with ProcessPoolExecutor(max_workers=procesos) as pool:
        resultados = list(pool.map(correr, tareas))
    return resultados


def analisis(resultados):
    por_metodo = {m: sorted([r for r in resultados if r["metodo"] == m], key=lambda r: r["semilla"])
                  for m in METODOS}
    union = np.vstack([np.array(r["frente"]) for r in resultados if len(r["frente"])])
    ref_F, ref_X = alg.nd_factibles(union, np.vstack([np.array(r["X"]) for r in resultados
                                                       if len(r["X"])]))
    norm, rmin, rango = normalizador(ref_F)
    R = norm(ref_F)
    rng_hv = np.random.default_rng(0)
    muestras = rng_hv.random((200_000, 3)) * 1.1
    indicadores = {}
    for m in METODOS:
        ig, hv = [], []
        for r in por_metodo[m]:
            P = norm(np.array(r["frente"])) if len(r["frente"]) else np.zeros((0, 3))
            ig.append(igd(P, R))
            hv.append(hv_mc(P, muestras))
            r["igd"], r["hv"] = ig[-1], hv[-1]
            r["n_frente"] = len(r["frente"])
        indicadores[m] = {"igd": np.array(ig), "hv": np.array(hv)}
    # Friedman sobre bloques = semillas
    M_hv = np.column_stack([indicadores[m]["hv"] for m in METODOS])
    M_ig = np.column_stack([indicadores[m]["igd"] for m in METODOS])
    chi_h, p_h = stats.friedmanchisquare(*[M_hv[:, j] for j in range(3)])
    chi_i, p_i = stats.friedmanchisquare(*[M_ig[:, j] for j in range(3)])
    # Wilcoxon contra búsqueda aleatoria, con Holm
    comparaciones = []
    for m in ["moead", "nsga2"]:
        p_hv = stats.wilcoxon(indicadores[m]["hv"], indicadores["aleatoria"]["hv"]).pvalue
        p_ig = stats.wilcoxon(indicadores["aleatoria"]["igd"], indicadores[m]["igd"]).pvalue
        comparaciones.append((m, p_hv, p_ig))
    p_hv_holm = _holm([c[1] for c in comparaciones])
    p_ig_holm = _holm([c[2] for c in comparaciones])
    p_emp_hv = stats.wilcoxon(indicadores["moead"]["hv"], indicadores["nsga2"]["hv"]).pvalue
    p_emp_ig = stats.wilcoxon(indicadores["moead"]["igd"], indicadores["nsga2"]["igd"]).pvalue
    return {
        "ref_F": ref_F, "ref_X": ref_X, "ref_n": len(ref_F),
        "normalizacion": {"min": rmin.tolist(), "rango": rango.tolist()},
        "indicadores": {m: {"igd": indicadores[m]["igd"].tolist(), "hv": indicadores[m]["hv"].tolist()}
                        for m in METODOS},
        "friedman_hv": [float(chi_h), float(p_h)], "friedman_igd": [float(chi_i), float(p_i)],
        "wilcoxon_vs_aleatoria": {
            m: {"p_hv": float(comparaciones[k][1]), "p_hv_holm": float(p_hv_holm[k]),
                "p_igd": float(comparaciones[k][2]), "p_igd_holm": float(p_ig_holm[k])}
            for k, m in enumerate(["moead", "nsga2"])},
        "wilcoxon_moead_vs_nsga2": {"p_hv": float(p_emp_hv), "p_igd": float(p_emp_ig)},
        "por_metodo": por_metodo,
    }


def _holm(pvals):
    m = len(pvals)
    orden = np.argsort(pvals)
    ajust = np.zeros(m)
    previo = 0.0
    for rank, idx in enumerate(orden):
        val = min(1.0, (m - rank) * pvals[idx])
        previo = max(previo, val)
        ajust[idx] = previo
    return ajust


def validacion_fuera_de_muestra(ref_X, ref_F, n_escenarios=30):
    """Elige tres soluciones representativas del frente de referencia y las evalúa en escenarios nuevos."""
    inst, _ = _contexto()
    # 1) mínimo desabasto, 2) mínimo costo, 3) compromiso (distancia normalizada al punto ideal)
    i_f1 = int(np.argmin(ref_F[:, 0]))
    i_f2 = int(np.argmin(ref_F[:, 1]))
    norm = (ref_F - ref_F.min(0)) / np.maximum(ref_F.max(0) - ref_F.min(0), 1e-12)
    i_comp = int(np.argmin(np.linalg.norm(norm, axis=1)))
    seleccion = {"minimo_desabasto": i_f1, "minimo_costo": i_f2, "compromiso": i_comp}
    politica = am.politica_referencia(inst)
    Xs = {k: ref_X[i:i + 1] for k, i in seleccion.items()}
    Xs["referencia_cobertura_14"] = politica
    salida = {}
    for nombre, X in Xs.items():
        vals = []
        for s in SEMILLAS_PRUEBA[:n_escenarios]:
            Dem = am.generar_demanda(inst, seed=s)
            F, cv = am.evaluar(X, inst, Dem)
            vals.append(np.concatenate([F[0], [cv[0]]]))
        vals = np.array(vals)
        salida[nombre] = {
            "f1_media": float(vals[:, 0].mean()), "f1_sd": float(vals[:, 0].std(ddof=1)),
            "f2_media": float(vals[:, 1].mean()), "f2_sd": float(vals[:, 1].std(ddof=1)),
            "f3_media": float(vals[:, 2].mean()), "f3_sd": float(vals[:, 2].std(ddof=1)),
            "factible_fraccion": float((vals[:, 3] == 0).mean()),
            "X": X[0].tolist(),
        }
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="../resultados")
    ap.add_argument("--procesos", type=int, default=8)
    ap.add_argument("--semillas", type=int, default=len(SEMILLAS))
    a = ap.parse_args()
    semillas = SEMILLAS[: a.semillas]
    inicio = time.time()
    resultados = ejecutar_todo(semillas, a.procesos)
    print("Ejecuciones:", len(resultados), "tiempo total (s):", round(time.time() - inicio, 1))
    res = analisis(resultados)
    val = validacion_fuera_de_muestra(res["ref_X"], res["ref_F"])
    out = {
        "problema": "abasto_medicamentos_zmvm", "semillas": semillas, "metodos": METODOS,
        "n_pop": N_POP, "generaciones": GENS, "evaluaciones": EVALS, "H_pesos": H_PESOS,
        "escenario_entrenamiento": SEMILLA_ENTRENA,
        "frente_referencia": res["ref_F"].tolist(), "referencia_X": res["ref_X"].tolist(),
        "referencia_n": res["ref_n"], "normalizacion": res["normalizacion"],
        "indicadores": res["indicadores"],
        "friedman_hv": res["friedman_hv"], "friedman_igd": res["friedman_igd"],
        "wilcoxon_vs_aleatoria": res["wilcoxon_vs_aleatoria"],
        "wilcoxon_moead_vs_nsga2": res["wilcoxon_moead_vs_nsga2"],
        "validacion_fuera_de_muestra": val,
        "corridas": {m: [{k: r[k] for k in ["semilla", "evals", "segundos", "n_frente", "igd", "hv",
                                             "frente", "X", "trayectoria"]} for r in res["por_metodo"][m]]
                     for m in METODOS},
    }
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    with open(Path(a.salida) / "experimento.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    for m in METODOS:
        ig = np.array(res["indicadores"][m]["igd"])
        hv = np.array(res["indicadores"][m]["hv"])
        print(f"{ETIQ[m]:10s} IGD={ig.mean():.4f}±{ig.std(ddof=1):.4f}  HV={hv.mean():.4f}±{hv.std(ddof=1):.4f}")
    print("Friedman HV", res["friedman_hv"], "Friedman IGD", res["friedman_igd"])
    print("Wilcoxon vs aleatoria:", res["wilcoxon_vs_aleatoria"])
    print("MOEA/D vs NSGA-II:", res["wilcoxon_moead_vs_nsga2"])
    print("Referencia n =", res["ref_n"])
    for k, v in val.items():
        print(f"{k:24s} f1={v['f1_media']:.4f} f2={v['f2_media']:.0f} f3={v['f3_media']:.0f} factible={v['factible_fraccion']:.2f}")


if __name__ == "__main__":
    main()
