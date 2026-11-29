#!/usr/bin/env python3
"""
planta.py — Instancia sintética y decodificador de la programación de producción en una
panificadora industrial.

Flujo de cuatro etapas con máquinas paralelas:
  amasado (2 amasadoras) -> fermentación con ventana máxima -> horneado (3 hornos, con
  tiempo de cambio entre familias de producto) -> enfriado (20 min) -> empaque (2 líneas,
  con tiempo de cambio entre productos).

Una solución es una permutación de las órdenes. Se decodifica con planificación serial: cada
orden, en el orden de la secuencia, se asigna a la máquina que permite iniciar antes la etapa.
La aptitud es el costo total en MXN (tardanza ponderada, cambios, uso de horno y masa fuera
de ventana). Se minimiza.

Todos los datos son sintéticos y se generan con una semilla fija. Las tasas y tiempos se
fijaron a partir de rangos operativos supuestos y se documentan en el reporte.
"""
from dataclasses import dataclass

import numpy as np

H_MIN = 960           # horizonte de un turno de 16 h (06:00-22:00), en minutos desde las 06:00
N_ORDENES = 16
N_AMASADORAS, N_HORNOS, N_EMPAQUE = 2, 3, 2
FERM_MIN = 60         # fermentación mínima entre fin de amasado e inicio de horneado (min)
VENTANA_MAX = 120     # máximo tiempo de masa en espera antes de horneado (min)
ENFRIADO = 20         # enfriado entre horneado y empaque (min)
CAP_CHAROLAS = 2      # charolas por ciclo de horno

C_TARDANZA = 15.0     # MXN por minuto de retraso y por unidad de peso de la orden
C_SETUP = 6.0         # MXN por minuto de cambio de producto (horno y empaque)
C_HORNO = 4.5         # MXN por minuto de horno en operación (energía y mano de obra)
C_VENTANA = 40.0      # MXN por minuto de masa fuera de la ventana de fermentación

# Productos: (nombre, familia 0=salado 1=dulce 2=integral, minutos por ciclo de horno)
PRODUCTOS = [
    ("Bolillo", 0, 18.0),
    ("Telera", 0, 20.0),
    ("Pan blanco de caja", 0, 35.0),
    ("Pan integral de caja", 2, 38.0),
    ("Concha", 1, 16.0),
    ("Cuerno de mantequilla", 1, 22.0),
]
FAMILIAS = ["Salado", "Dulce", "Integral"]
# Minutos de cambio en horno entre familias distintas (simétrica, diagonal no usada)
SETUP_HORNO_FAM = np.array([[0, 30, 25],
                            [30, 0, 35],
                            [25, 35, 0]], dtype=float)
SETUP_HORNO_MISMA_FAM = 5.0
SETUP_EMP_MISMA_FAM = 6.0
SETUP_EMP_DISTINTA_FAM = 12.0


@dataclass
class Instancia:
    n: int
    prod: np.ndarray      # índice de producto por orden
    fam: np.ndarray       # familia por orden
    charolas: np.ndarray  # número de charolas por orden (1 a 4)
    t_am: np.ndarray      # minutos de amasado
    t_ho: np.ndarray      # minutos de horneado (con ciclos)
    t_em: np.ndarray      # minutos de empaque
    w: np.ndarray         # peso de prioridad del cliente (1 a 3)
    d: np.ndarray         # fecha de entrega (minutos desde las 06:00)


def generar_instancia(seed=2026, n=N_ORDENES):
    rng = np.random.default_rng(seed)
    prod = rng.integers(0, len(PRODUCTOS), size=n)
    fam = np.array([PRODUCTOS[p][1] for p in prod])
    charolas = rng.integers(1, CAP_CHAROLAS * 2 + 1, size=n)
    t_hor_ciclo = np.array([PRODUCTOS[p][2] for p in prod])
    t_am = 20.0 + 5.0 * charolas
    t_ho = t_hor_ciclo * np.ceil(charolas / CAP_CHAROLAS)
    t_em = 10.0 + 3.0 * charolas
    w = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2]).astype(float)
    d = rng.integers(120, 561, size=n).astype(float)
    return Instancia(n, prod, fam, charolas.astype(float), t_am, t_ho, t_em, w, d)


def setup_horno(prev, p, inst):
    if prev < 0 or prev == p:
        return 0.0
    fa, fb = inst.fam[prev], inst.fam[p]
    return SETUP_HORNO_MISMA_FAM if fa == fb else float(SETUP_HORNO_FAM[fa, fb])


def setup_empaque(prev, p, inst):
    if prev < 0 or prev == p:
        return 0.0
    return SETUP_EMP_MISMA_FAM if inst.fam[prev] == inst.fam[p] else SETUP_EMP_DISTINTA_FAM


def programar(perm, inst, fac=None):
    """Decodifica una secuencia. fac (n x 3) multiplica los tiempos de amasado, horneado y
    empaque en un escenario de variabilidad. Devuelve costo y detalle del programa."""
    n = inst.n
    fac = np.ones((n, 3)) if fac is None else fac
    lib_am = np.zeros(N_AMASADORAS)
    lib_ho = np.zeros(N_HORNOS)
    prod_ho = -np.ones(N_HORNOS, dtype=int)
    lib_em = np.zeros(N_EMPAQUE)
    prod_em = -np.ones(N_EMPAQUE, dtype=int)
    a_ini, a_fin = np.zeros(n), np.zeros(n)
    a_maq = np.zeros(n, dtype=int)
    h_maq, h_ini, h_fin = np.zeros(n, dtype=int), np.zeros(n), np.zeros(n)
    e_maq, e_ini, e_fin = np.zeros(n, dtype=int), np.zeros(n), np.zeros(n)
    setup_h = setup_e = horno_min = exceso = tard_pond = tard_tot = 0.0
    tard_ord = 0
    ocup_am = ocup_emp = reposo = cola_h = cola_e = 0.0
    cambios_h = cambios_e = 0
    e_fin_todas = []

    for j in perm:
        p = inst.prod[j]
        m = int(np.argmin(lib_am))
        a0 = lib_am[m]
        a1 = a0 + inst.t_am[j] * fac[j, 0]
        lib_am[m] = a1
        a_ini[j], a_fin[j], a_maq[j] = a0, a1, m
        ocup_am += inst.t_am[j] * fac[j, 0]

        listo = a1 + FERM_MIN
        cand = [(max(listo, lib_ho[k] + setup_horno(prod_ho[k], p, inst)),
                 k, setup_horno(prod_ho[k], p, inst)) for k in range(N_HORNOS)]
        h0, k, s = min(cand, key=lambda c: (c[0], c[1]))
        dur_h = inst.t_ho[j] * fac[j, 1]
        h1 = h0 + dur_h
        setup_h += s
        horno_min += dur_h
        cambios_h += int(s > 0)
        reposo += h0 - a1
        cola_h += h0 - (a1 + FERM_MIN)
        lib_ho[k], prod_ho[k] = h1, p
        h_maq[j], h_ini[j], h_fin[j] = k, h0, h1
        exceso += max(0.0, (h0 - a1) - VENTANA_MAX)

        listo_e = h1 + ENFRIADO
        cand = [(max(listo_e, lib_em[l] + setup_empaque(prod_em[l], p, inst)),
                 l, setup_empaque(prod_em[l], p, inst)) for l in range(N_EMPAQUE)]
        e0, l, se = min(cand, key=lambda c: (c[0], c[1]))
        e1 = e0 + inst.t_em[j] * fac[j, 2]
        setup_e += se
        cambios_e += int(se > 0)
        ocup_emp += inst.t_em[j] * fac[j, 2]
        cola_e += e0 - listo_e
        e_fin_todas.append(e1)
        lib_em[l], prod_em[l] = e1, p
        e_maq[j], e_ini[j], e_fin[j] = l, e0, e1

        T = max(0.0, e1 - inst.d[j])
        tard_pond += inst.w[j] * T
        tard_tot += T
        tard_ord += int(T > 0)

    cmax = max(e_fin_todas)
    c_tard = C_TARDANZA * tard_pond
    c_setup = C_SETUP * (setup_h + setup_e)
    c_horno = C_HORNO * horno_min
    c_vent = C_VENTANA * exceso
    return {
        "costo": float(c_tard + c_setup + c_horno + c_vent),
        "costo_tardanza": float(c_tard), "costo_cambios": float(c_setup),
        "costo_horno": float(c_horno), "costo_ventana": float(c_vent),
        "tardanza_ponderada": float(tard_pond), "tardanza_min": float(tard_tot),
        "ordenes_tardias": int(tard_ord), "minutos_cambio": float(setup_h + setup_e),
        "minutos_horno": float(horno_min), "exceso_ventana_min": float(exceso),
        "a_ini": a_ini, "a_fin": a_fin, "a_maq": a_maq, "h_maq": h_maq, "h_ini": h_ini, "h_fin": h_fin,
        "e_maq": e_maq, "e_ini": e_ini, "e_fin": e_fin,
        "ocup_amasado": float(ocup_am), "ocup_horno": float(horno_min),
        "ocup_empaque": float(ocup_emp), "cmax": float(cmax),
        "reposo_masa_media": float(reposo / n), "cola_horno_media": float(cola_h / n),
        "cola_empaque_media": float(cola_e / n), "cambios_horno": cambios_h,
        "cambios_empaque": cambios_e, "flujo_medio": float(np.mean(e_fin_todas)),
    }


def costo(perm, inst, fac=None):
    return programar(perm, inst, fac)["costo"]


def edd(inst):
    """Regla de fecha de entrega más cercana (heurística de referencia)."""
    return np.lexsort((np.arange(inst.n), inst.d))


if __name__ == "__main__":
    inst = generar_instancia()
    for nombre, perm in [("EDD", edd(inst)), ("FIFO", np.arange(inst.n))]:
        r = programar(perm, inst)
        print(f"{nombre}: costo={r['costo']:.2f} tardías={r['ordenes_tardias']} "
              f"tardanza_pond={r['tardanza_ponderada']:.1f}")
