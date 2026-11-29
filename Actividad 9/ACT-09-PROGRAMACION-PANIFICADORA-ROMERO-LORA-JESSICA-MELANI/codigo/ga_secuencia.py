#!/usr/bin/env python3
"""
ga_secuencia.py — Algoritmo genético con codificación por permutación para la secuenciación
de órdenes en la panificadora, y búsqueda aleatoria de control con el mismo número de
evaluaciones.

Operadores: selección por torneo binario, cruza de orden OX (Davis, 1985), mutación por
intercambio de dos posiciones y reemplazo generacional con elitismo de dos individuos.
Se minimiza el costo devuelto por la función de aptitud evalf(perm).
"""
import numpy as np

POBLACION = 60
GENERACIONES = 150
ELITE = 2
K_TORNEO = 2
P_CRUZA = 0.9
P_MUTA = 0.3


def ox(p1, p2, rng):
    """Cruza de orden: copia un segmento de p1 y completa con el orden relativo de p2."""
    n = len(p1)
    a, b = np.sort(rng.choice(n, size=2, replace=False))
    hijo = -np.ones(n, dtype=int)
    hijo[a:b + 1] = p1[a:b + 1]
    usados = set(hijo[a:b + 1].tolist())
    resto = [p2[(b + 1 + i) % n] for i in range(n) if p2[(b + 1 + i) % n] not in usados]
    pos = [(b + 1 + i) % n for i in range(n) if hijo[(b + 1 + i) % n] == -1]
    for q, g in zip(pos, resto):
        hijo[q] = g
    return hijo


def _torneo(costos, rng):
    idx = rng.integers(0, len(costos), size=K_TORNEO)
    return idx[np.argmin(costos[idx])]


def ga_permutacion(evalf, n, seed, pob=POBLACION, gens=GENERACIONES):
    """Devuelve la mejor permutación, su costo, la historia del mejor por generación y evaluaciones."""
    rng = np.random.default_rng(seed)
    P = np.array([rng.permutation(n) for _ in range(pob)])
    costos = np.array([evalf(p) for p in P], dtype=float)
    evals = pob
    hist = [costos.min()]
    for _ in range(gens):
        orden = np.argsort(costos)
        hijos = []
        while len(hijos) < pob - ELITE:
            a, b = P[_torneo(costos, rng)], P[_torneo(costos, rng)]
            h = ox(a, b, rng) if rng.random() < P_CRUZA else a.copy()
            if rng.random() < P_MUTA:
                i, j = rng.choice(n, size=2, replace=False)
                h[i], h[j] = h[j], h[i]
            hijos.append(h)
        Hc = np.array(hijos)
        Cc = np.array([evalf(h) for h in Hc], dtype=float)
        evals += len(Hc)
        P = np.vstack([P[orden[:ELITE]], Hc])
        costos = np.concatenate([costos[orden[:ELITE]], Cc])
        hist.append(costos.min())
    i = int(np.argmin(costos))
    return {"perm": P[i].tolist(), "costo": float(costos[i]),
            "hist": [float(h) for h in hist], "evals": evals}


def busqueda_aleatoria(evalf, n, evals, seed, pob=POBLACION):
    """Muestrea permutaciones al azar con el mismo número de evaluaciones que el AG."""
    rng = np.random.default_rng(seed)
    mejor, mejor_p, hist = np.inf, None, []
    for e in range(1, evals + 1):
        p = rng.permutation(n)
        c = evalf(p)
        if c < mejor:
            mejor, mejor_p = c, p
        if e % pob == 0:
            hist.append(float(mejor))
    return {"perm": mejor_p.tolist(), "costo": float(mejor), "hist": hist, "evals": evals}
