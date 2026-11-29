#!/usr/bin/env python3
"""
algoritmos.py — Algoritmos multiobjetivo con codificación entera para el abasto de medicamentos.

Métodos (mismo presupuesto de evaluaciones y mismo operador de cruza/mutación):
  - MOEA/D con descomposición de Tchebycheff (Zhang y Li, 2007), versión síncrona por generación.
  - NSGA-II con dominancia restringida (Deb et al., 2002; Deb, 2000).
  - Búsqueda aleatoria (línea base sin selección).

Todos reportan un archivo externo: el conjunto de soluciones factibles no dominadas entre todas las
evaluaciones de la ejecución.
"""
import math

import numpy as np


# ── Dominancia, ordenación y selección ───────────────────────────────────────

def domina(Fa, cva, Fb, cvb):
    """Dominancia restringida: a domina a b."""
    if cva == 0 and cvb > 0:
        return True
    if cva > 0 and cvb == 0:
        return False
    if cva > 0 and cvb > 0:
        return cva < cvb
    return bool(np.all(Fa <= Fb) and np.any(Fa < Fb))


def ordenar_frentes(F, cv):
    """Frentes no dominados (lista de arreglos de índices) con dominancia restringida."""
    n = len(F)
    dom_por = [[] for _ in range(n)]
    cuenta = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if domina(F[i], cv[i], F[j], cv[j]):
                dom_por[i].append(j)
                cuenta[j] += 1
            elif domina(F[j], cv[j], F[i], cv[i]):
                dom_por[j].append(i)
                cuenta[i] += 1
    frentes, actual = [], list(np.where(cuenta == 0)[0])
    while actual:
        frentes.append(np.array(actual))
        siguiente = []
        for i in actual:
            for j in dom_por[i]:
                cuenta[j] -= 1
                if cuenta[j] == 0:
                    siguiente.append(j)
        actual = siguiente
    return frentes


def distancia_multitud(F):
    """Distancia de multitud de NSGA-II para un frente."""
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for k in range(m):
        orden = np.argsort(F[:, k])
        d[orden[0]] = d[orden[-1]] = np.inf
        rango = F[orden[-1], k] - F[orden[0], k]
        if rango <= 0:
            continue
        d[orden[1:-1]] += (F[orden[2:], k] - F[orden[:-2], k]) / rango
    return d


def nd_factibles(F, X):
    """Conjunto no dominado de puntos factibles (sin duplicados)."""
    if len(F) == 0:
        return F, X
    orden = np.lexsort(F.T[::-1])
    F, X = F[orden], X[orden]
    mantener = []
    for i in range(len(F)):
        if any(np.all(F[j] <= F[i]) and np.any(F[j] < F[i]) for j in mantener):
            continue
        if any(np.all(F[j] == F[i]) for j in mantener):
            continue
        # elimina los ya guardados que domina el nuevo punto
        mantener = [j for j in mantener if not (np.all(F[i] <= F[j]) and np.any(F[i] < F[j]))]
        mantener.append(i)
    idx = np.array(sorted(mantener), dtype=int)
    return F[idx], X[idx]


# ── Operadores sobre codificación entera ─────────────────────────────────────

class Operadores:
    def __init__(self, lo, hi, rng, p_mut=None):
        self.lo, self.hi, self.rng = lo, hi, rng
        self.p_mut = 1.0 / len(lo) if p_mut is None else p_mut

    def cruza(self, P1, P2):
        mascara = self.rng.random(P1.shape) < 0.5
        return np.where(mascara, P1, P2)

    def mutar(self, X):
        mascara = self.rng.random(X.shape) < self.p_mut
        nuevos = self.rng.integers(self.lo, self.hi + 1, size=X.shape)
        return np.where(mascara, nuevos, X)


# ── Métodos ──────────────────────────────────────────────────────────────────

class Archivo:
    """Acumula todas las evaluaciones factibles y calcula el archivo externo."""

    def __init__(self):
        self.F, self.X = [], []
        self.evals = 0

    def agregar(self, F, cv, X):
        self.evals += len(X)
        ok = cv == 0
        if ok.any():
            self.F.append(F[ok])
            self.X.append(X[ok])

    def frente(self):
        if not self.F:
            return np.zeros((0, 3)), np.zeros((0, self.X_dim()), dtype=int)
        F = np.vstack(self.F)
        X = np.vstack(self.X)
        return nd_factibles(F, X)

    def X_dim(self):
        return 0 if not self.X else self.X[0].shape[1]


def mezcla_rango(F, rmin, rmax):
    return (F - rmin) / np.maximum(rmax - rmin, 1e-12)


def busqueda_aleatoria(evaluar, lo, hi, N, gens, seed, registrar):
    rng = np.random.default_rng(seed)
    arch = Archivo()
    for g in range(gens + 1):
        X = rng.integers(lo, hi + 1, size=(N, len(lo)))
        F, cv = evaluar(X)
        arch.agregar(F, cv, X)
        registrar(g, arch)
    return arch


def nsga2(evaluar, lo, hi, N, gens, seed, registrar, p_cruza=0.9):
    rng = np.random.default_rng(seed)
    ops = Operadores(lo, hi, rng)
    arch = Archivo()
    X = rng.integers(lo, hi + 1, size=(N, len(lo)))
    F, cv = evaluar(X)
    arch.agregar(F, cv, X)
    registrar(0, arch)
    for g in range(1, gens + 1):
        # selección por torneo binario con dominancia restringida y distancia de multitud
        rango, dist = _rango_y_distancia(F, cv)
        padres = np.empty(2 * ((N + 1) // 2), dtype=int)
        for k in range(len(padres)):
            a, b = rng.integers(0, N, 2)
            padres[k] = _mejor(a, b, rango, dist, F, cv)
        Pa = X[padres[0::2]]
        Pb = X[padres[1::2]]
        hijos = []
        for a, b in zip(Pa, Pb):
            if rng.random() < p_cruza:
                h1, h2 = ops.cruza(a[None], b[None])[0], ops.cruza(b[None], a[None])[0]
            else:
                h1, h2 = a.copy(), b.copy()
            hijos += [h1, h2]
        Y = ops.mutar(np.array(hijos[:N]))
        FY, cvY = evaluar(Y)
        arch.agregar(FY, cvY, Y)
        # supervivencia: frentes y distancia de multitud sobre padres + hijos
        XU = np.vstack([X, Y])
        FU = np.vstack([F, FY])
        cvU = np.concatenate([cv, cvY])
        nuevos = []
        for frente in ordenar_frentes(FU, cvU):
            if len(nuevos) + len(frente) <= N:
                nuevos.extend(frente.tolist())
            else:
                d = distancia_multitud(FU[frente])
                faltan = N - len(nuevos)
                elegidos = frente[np.argsort(-d)[:faltan]]
                nuevos.extend(elegidos.tolist())
                break
        nuevos = np.array(nuevos)
        X, F, cv = XU[nuevos], FU[nuevos], cvU[nuevos]
        registrar(g, arch)
    return arch


def _rango_y_distancia(F, cv):
    n = len(F)
    rango = np.zeros(n, dtype=int)
    dist = np.zeros(n)
    for r, frente in enumerate(ordenar_frentes(F, cv)):
        rango[frente] = r
        dist[frente] = distancia_multitud(F[frente])
    return rango, dist


def _mejor(a, b, rango, dist, F, cv):
    if a == b:
        return a
    if cv[a] < cv[b]:
        return a
    if cv[b] < cv[a]:
        return b
    if rango[a] != rango[b]:
        return a if rango[a] < rango[b] else b
    return a if dist[a] >= dist[b] else b


def pesos_simplex(H, m=3):
    """Vectores de peso uniformes del simplex (retícula de Das-Dennis)."""
    pesos = []

    def gen(prefijo, restante, k):
        if k == m - 1:
            pesos.append(prefijo + [restante])
            return
        for i in range(restante + 1):
            gen(prefijo + [i], restante - i, k + 1)

    gen([], H, 0)
    return np.array(pesos, dtype=float) / H


def moead(evaluar, lo, hi, H, gens, seed, registrar, T=10, delta=0.9, nr=2, rho=5.0):
    """MOEA/D con Tchebycheff. N = número de vectores de peso = tamaño de población."""
    rng = np.random.default_rng(seed)
    W = pesos_simplex(H)
    N = len(W)
    vecinos = np.argsort(np.linalg.norm(W[:, None] - W[None], axis=2), axis=1)[:, :T]
    ops = Operadores(lo, hi, rng)
    arch = Archivo()
    X = rng.integers(lo, hi + 1, size=(N, len(lo)))
    F, cv = evaluar(X)
    arch.agregar(F, cv, X)
    fmin, fmax = F.min(0), F.max(0)
    Fp = mezcla_rango(F, fmin, fmax) + rho * cv[:, None]
    z = Fp.min(0)
    registrar(0, arch)
    for g in range(1, gens + 1):
        # reproducción dentro del vecindario (prob. delta) o en toda la población
        Y = np.empty_like(X)
        for i in range(N):
            pool = vecinos[i] if rng.random() < delta else np.arange(N)
            p1, p2 = rng.choice(pool, 2, replace=False)
            Y[i] = ops.cruza(X[p1][None], X[p2][None])[0]
        Y = ops.mutar(Y)
        FY, cvY = evaluar(Y)
        arch.agregar(FY, cvY, Y)
        fmin = np.minimum(fmin, FY.min(0))
        fmax = np.maximum(fmax, FY.max(0))
        FpY = mezcla_rango(FY, fmin, fmax) + rho * cvY[:, None]
        z = np.minimum(z, FpY.min(0))
        # actualización: el hijo sustituye hasta nr soluciones de su vecindario
        for i in range(N):
            reemplazos = 0
            for j in rng.permutation(vecinos[i]):
                gy = np.max(W[j] * np.abs(FpY[i] - z))
                gx = np.max(W[j] * np.abs(Fp[j] - z))
                if gy <= gx:
                    X[j] = Y[i]
                    Fp[j] = FpY[i]
                    reemplazos += 1
                    if reemplazos >= nr:
                        break
        registrar(g, arch)
    return arch
