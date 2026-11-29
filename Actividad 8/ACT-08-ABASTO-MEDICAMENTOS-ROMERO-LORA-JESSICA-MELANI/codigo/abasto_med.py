#!/usr/bin/env python3
"""
abasto_med.py — Modelo de abasto de medicamentos básicos a clínicas de primer nivel en la ZMVM.

Instancia SINTÉTICA con supuestos realistas (no son datos oficiales):
  - 12 clínicas de primer nivel distribuidas en la Zona Metropolitana del Valle de México (coordenadas
    ilustrativas dentro del área metropolitana) y un centro de distribución hipotético (CEDIS).
  - 8 medicamentos básicos con precio por paquete, volumen por paquete y demanda base.
  - Revisión periódica con período T_i ∈ {7, 14, 21, 28} días por clínica, nivel de reabasto
    S_im = ceil(c_im · λ_im) con cobertura c_im ∈ {1, ..., 60} días, tiempo de entrega de 1 día.
  - Vida útil remanente al recibir de 60 días (supuesto contractual de distribución). El stock
    se consume primero del lote más antiguo (FIFO).

Objetivos a minimizar (por escenario de demanda):
  f1 = fracción de demanda no atendida (desabasto).
  f2 = costo de operación en MXN: costo fijo por visita de reabasto + costo de mantenimiento.
  f3 = valor en MXN de los paquetes caducados (merma).
Restricción: volumen pico de cada clínica no excede su capacidad de almacenamiento V_i.

La simulación evalúa toda la población a la vez con arreglos de NumPy.
"""
import json
import math
from pathlib import Path

import numpy as np

# ── Parámetros generales del modelo ──────────────────────────────────────────
H_DIAS = 120                     # horizonte de planeación (4 meses)
A_VIDA = 60                      # vida útil remanente al recibir (días)
T_OPCIONES = np.array([7, 14, 21, 28])
COB_MIN, COB_MAX = 1, 60         # cobertura en días (variable entera)
CEDIS = (19.36, -99.13)          # centro de distribución hipotético (lat, lon)
TASA_MANTENIMIENTO_DIARIA = 0.18 / 365   # 18 % anual sobre el valor del inventario

# Medicamentos básicos: nombre, precio por paquete (MXN), volumen por paquete (m³),
# demanda base por clínica (paquetes/día).
MEDICAMENTOS = [
    ("Paracetamol 500 mg (20 tab.)",        28.0, 0.0008, 1.8),
    ("Amoxicilina 500 mg (21 cáps.)",       95.0, 0.0010, 0.9),
    ("Metformina 850 mg (30 tab.)",         42.0, 0.0008, 1.2),
    ("Losartán 50 mg (30 tab.)",            55.0, 0.0008, 1.1),
    ("Salbutamol inhalador (1 pieza)",     120.0, 0.0012, 0.4),
    ("Sales de rehidratación oral (20 s.)", 18.0, 0.0006, 1.5),
    ("Omeprazol 20 mg (14 cáps.)",          48.0, 0.0007, 0.8),
    ("Ibuprofeno 400 mg (10 tab.)",         24.0, 0.0006, 1.3),
]

# Clínicas de primer nivel (zona de referencia, coordenadas ilustrativas dentro de la ZMVM)
CLINICAS = [
    ("CPN-01", "Iztapalapa", 19.355, -99.060),
    ("CPN-02", "Ecatepec", 19.602, -99.050),
    ("CPN-03", "Gustavo A. Madero", 19.485, -99.110),
    ("CPN-04", "Tlalpan", 19.290, -99.165),
    ("CPN-05", "Naucalpan", 19.475, -99.240),
    ("CPN-06", "Tlalnepantla", 19.540, -99.200),
    ("CPN-07", "Coyoacán", 19.345, -99.160),
    ("CPN-08", "Azcapotzalco", 19.485, -99.185),
    ("CPN-09", "Nezahualcóyotl", 19.400, -99.015),
    ("CPN-10", "Chimalhuacán", 19.420, -98.950),
    ("CPN-11", "Tláhuac", 19.280, -99.000),
    ("CPN-12", "Xochimilco", 19.262, -99.100),
]


def distancia_km(lat1, lon1, lat2, lon2):
    """Distancia aproximada en km (equirectangular) adecuada para la escala de la ZMVM."""
    dy = (lat2 - lat1) * 111.0
    dx = (lon2 - lon1) * 111.0 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


class Instancia:
    """Datos fijos de la instancia sintética (semilla 2026)."""

    def __init__(self, seed=2026):
        rng = np.random.default_rng(seed)
        self.C = len(CLINICAS)
        self.M = len(MEDICAMENTOS)
        self.nombres_clinicas = [c[0] + " " + c[1] for c in CLINICAS]
        self.nombres_med = [m[0] for m in MEDICAMENTOS]
        self.precio = np.array([m[1] for m in MEDICAMENTOS])
        self.vol = np.array([m[2] for m in MEDICAMENTOS])
        base = np.array([m[3] for m in MEDICAMENTOS])
        # Tamaño relativo de cada clínica (lognormal) y ruido por par clínica-medicamento
        tam = np.exp(rng.normal(0.0, 0.30, self.C))
        ruido = np.exp(rng.normal(0.0, 0.15, (self.C, self.M)))
        self.lam = tam[:, None] * base[None, :] * ruido           # paquetes/día (C, M)
        # Distancia al CEDIS y costo fijo por visita de reabasto (MXN)
        self.dist = np.array([distancia_km(CEDIS[0], CEDIS[1], c[2], c[3]) for c in CLINICAS])
        self.K_visita = 120.0 + 9.0 * self.dist                  # MXN por visita
        # Capacidad de almacenamiento útil de cada clínica (m³), independiente del tamaño de la demanda
        self.V = np.round(rng.uniform(0.25, 0.45, self.C), 3)
        self.h = TASA_MANTENIMIENTO_DIARIA * self.precio          # MXN por paquete-día
        self.H = H_DIAS
        self.A = A_VIDA

    def resumen(self):
        return {
            "clinicas": [{"id": c[0], "zona": c[1], "lat": c[2], "lon": c[3],
                          "distancia_cedis_km": round(float(self.dist[i]), 2),
                          "costo_visita_mxn": round(float(self.K_visita[i]), 2),
                          "capacidad_m3": float(self.V[i])} for i, c in enumerate(CLINICAS)],
            "medicamentos": [{"nombre": m[0], "precio_mxn": m[1], "volumen_m3": m[2],
                              "demanda_base_paq_dia": m[3]} for m in MEDICAMENTOS],
            "demanda_lambda_paq_dia": np.round(self.lam, 3).tolist(),
            "horizonte_dias": self.H, "vida_util_dias": self.A,
            "tasa_mantenimiento_diaria": TASA_MANTENIMIENTO_DIARIA,
        }


def generar_demanda(inst, seed, H=None):
    """Escenario de demanda diaria (H, C, M) ~ Poisson(λ). Mismo escenario para todas las soluciones."""
    H = inst.H if H is None else H
    rng = np.random.default_rng(seed)
    return rng.poisson(inst.lam[None], size=(H, inst.C, inst.M)).astype(float)


def decodificar(X, inst):
    """X: (P, C + C·M) enteros. Devuelve periodos T (P, C) y coberturas (P, C, M)."""
    C, M = inst.C, inst.M
    T = T_OPCIONES[X[:, :C]]
    cob = X[:, C:].reshape(-1, C, M).astype(float)
    return T, cob


def evaluar(X, inst, Dem):
    """Simula el abasto para P soluciones. Devuelve F (P, 3) y cv (P,) (0 = factible)."""
    C, M, A = inst.C, inst.M, inst.A
    T, cob = decodificar(X, inst)
    P = X.shape[0]
    S = np.ceil(cob * inst.lam[None])                             # nivel de reabasto (P, C, M)
    B = np.zeros((P, C, M, A))                                    # inventario por edad (0 = recién recibido)
    pend = np.zeros((P, C, M))
    unmet = np.zeros((P, C, M))
    fijo = np.zeros((P, C))
    mant = np.zeros((P, C, M))
    expirado = np.zeros((P, C, M))
    pico = np.zeros((P, C))
    v = inst.vol[None, None, :]
    for t in range(inst.H):
        B[..., 0] += pend                                          # recepción de pedidos del día anterior
        onhand = B.sum(-1)
        revisa = (t % T == 0)                                      # (P, C)
        pedido = np.where(revisa[..., None], np.maximum(0.0, S - onhand), 0.0)
        pend = pedido
        fijo += np.where(pedido.sum(-1) > 0, inst.K_visita[None], 0.0)
        D = Dem[t][None, :, :, None]                               # (1, C, M, 1)
        R = B[..., ::-1]                                           # orden: más antiguo primero
        acum_antes = np.cumsum(R, axis=-1) - R
        tomado = np.minimum(R, np.maximum(0.0, D - acum_antes))
        unmet += np.maximum(0.0, Dem[t][None] - tomado.sum(-1))
        B = np.ascontiguousarray((R - tomado)[..., ::-1])
        expirado += B[..., -1]                                     # alcanzan la vida útil
        B = np.concatenate([np.zeros((P, C, M, 1)), B[..., :-1]], axis=-1)
        mant += B.sum(-1)
        pico = np.maximum(pico, (B.sum(-1) * v).sum(-1))
    demanda_total = Dem.sum()
    f1 = unmet.sum((1, 2)) / demanda_total
    f2 = fijo.sum(1) + (mant * inst.h[None, None, :]).sum((1, 2))
    f3 = (expirado * inst.precio[None, None, :]).sum((1, 2))
    cv = np.maximum(0.0, pico / inst.V[None] - 1.0).sum(1)
    return np.column_stack([f1, f2, f3]), cv


def politica_referencia(inst):
    """Política de referencia: revisión cada 14 días y cobertura de 14 días en todos los productos."""
    X = np.zeros((1, inst.C + inst.C * inst.M), dtype=int)
    X[0, :inst.C] = 1                                              # índice 1 -> 14 días
    X[0, inst.C:] = 14
    return X


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--salida", default="../resultados")
    a = ap.parse_args()
    inst = Instancia()
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    with open(Path(a.salida) / "instancia.json", "w", encoding="utf-8") as fh:
        json.dump(inst.resumen(), fh, ensure_ascii=False, indent=1)
    Dem = generar_demanda(inst, seed=7)
    Xref = politica_referencia(inst)
    F, cv = evaluar(Xref, inst, Dem)
    print("Referencia (f1, f2, f3):", np.round(F, 4), "cv:", cv)
    rng = np.random.default_rng(1)
    Xr = np.column_stack([rng.integers(0, len(T_OPCIONES), (200, inst.C)),
                          rng.integers(COB_MIN, COB_MAX + 1, (200, inst.C * inst.M))])
    Fr, cvr = evaluar(Xr, inst, Dem)
    print("Aleatorias: factibles", int((cvr == 0).sum()), "de 200")
    print("f1 rango", Fr[:, 0].min().round(4), Fr[:, 0].max().round(4))
    print("f2 rango", Fr[:, 1].min().round(1), Fr[:, 1].max().round(1))
    print("f3 rango", Fr[:, 2].min().round(1), Fr[:, 2].max().round(1))


if __name__ == "__main__":
    main()
