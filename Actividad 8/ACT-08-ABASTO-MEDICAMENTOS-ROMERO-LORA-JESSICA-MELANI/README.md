# Optimización multiobjetivo del abasto de medicamentos básicos en clínicas de primer nivel de la ZMVM

| Dato | Valor |
|---|---|
| Alumna | Jessica Melani Romero Lora |
| Matrícula | 25322116 |
| Catedrático | Dr. Jaime Aguilar Ortiz |
| Institución | Universidad Politécnica Metropolitana de Hidalgo |
| Maestría | Maestría en Inteligencia Artificial |
| Materia | Algoritmos Evolutivos |
| Actividad | 08 |
| Fecha de entrega | 28 de noviembre de 2026 |

Reporte completo: [`Reporte_Actividad08_Abasto_Medicamentos_Romero_Lora.pdf`](Reporte_Actividad08_Abasto_Medicamentos_Romero_Lora.pdf)

---

## Resumen

Este proyecto formula el abasto de medicamentos básicos a clínicas de primer nivel de la Zona Metropolitana del Valle de México como un problema de **optimización multiobjetivo**. Se minimizan tres objetivos en conflicto:

- el **desabasto** (fracción de demanda no atendida),
- el **costo operativo** (visitas de reabasto y mantenimiento de inventario),
- la **merma** por caducidad.

Las decisiones son el periodo de revisión de cada clínica y la cobertura de cada par clínica-medicamento. La instancia es **sintética**, con supuestos realistas. Se resuelve con **MOEA/D**, **NSGA-II** y **búsqueda aleatoria**, con el mismo presupuesto de 6 655 evaluaciones y 10 semillas.

**Resultados principales:**

- MOEA/D y NSGA-II superan de forma significativa a la búsqueda aleatoria (Holm $p = 0.0039$).
- MOEA/D y NSGA-II no difieren significativamente entre sí ($p = 0.8457$ en IGD).
- Una solución de compromiso reduce el desabasto de 10.3 % a 4.6 % y el costo operativo en 26 %, con una merma media de 1 254 MXN.

---

## Índice

1. [Descripción del problema](#1-descripción-del-problema)
2. [Objetivo del estudio](#2-objetivo-del-estudio)
3. [Etapas del método](#3-etapas-del-método)
4. [Modelo matemático](#4-modelo-matemático)
5. [Resultados](#5-resultados)
6. [Viabilidad y limitaciones](#6-viabilidad-y-limitaciones)
7. [Estructura del repositorio](#7-estructura-del-repositorio)
8. [Reproducción](#8-reproducción)
9. [Referencias](#9-referencias)

---

## 1. Descripción del problema

Las clínicas de primer nivel de la ZMVM dependen del abasto oportuno de medicamentos básicos. Cada clínica tiene poco espacio de almacenamiento y un consumo que varía según su población. Si el reabasto es insuficiente, hay faltantes. Si es excesivo, aumentan los costos de visita y de mantenimiento, y crece el riesgo de caducidad.

La instancia incluye 12 clínicas, un centro de distribución hipotético (CEDIS) y 8 medicamentos básicos. Los precios, volúmenes y demandas base son supuestos de orden de magnitud, no datos oficiales.

![Instancia sintética: clínicas y demanda](figuras/fig1_instancia.png)

*Figura 1.* (a) Ubicación de las clínicas y del CEDIS. (b) Demanda media por clínica y medicamento.

## 2. Objetivo del estudio

Determinar, mediante optimización multiobjetivo con algoritmos bioinspirados, políticas de reabasto que equilibren desabasto, costo operativo y merma. Comparar MOEA/D con NSGA-II y con búsqueda aleatoria.

## 3. Etapas del método

1. **Modelado:** variables enteras (periodo de revisión y cobertura), simulación del inventario con vida útil de 60 días y FIFO, y tres objetivos.
2. **Validación del modelo:** factibilidad de la política de referencia y distribución de soluciones aleatorias.
3. **Optimización:** MOEA/D con descomposición de Tchebycheff, NSGA-II con dominancia restringida y búsqueda aleatoria, con 6 655 evaluaciones y 10 semillas.
4. **Indicadores:** IGD y HV aproximado sobre un frente de referencia combinado.
5. **Pruebas estadísticas:** Friedman, Wilcoxon contra la búsqueda aleatoria con corrección de Holm, y Wilcoxon emparejado entre MOEA/D y NSGA-II.
6. **Validación fuera de muestra:** 30 escenarios de demanda nuevos para tres soluciones representativas y la política de referencia.

## 4. Modelo matemático

Las decisiones son $t_i \in \{7, 14, 21, 28\}$ días (periodo de revisión) y $c_{im} \in \{1, \dots, 60\}$ días (cobertura). El nivel de reabasto es $S_{im} = \lceil c_{im}\,\lambda_{im} \rceil$ paquetes, y el pedido llega un día después de la revisión.

$$
\min_{x}\ F(x) = \big[f_1(x),\ f_2(x),\ f_3(x)\big]^\top
\qquad \text{sujeto a} \qquad cv(x) = 0
$$

$$
f_1 = \frac{\sum \text{desabasto}}{\sum \text{demanda}},
\qquad
f_2 = \sum_{\text{visitas}} K_i + \sum_{m,t} h_m\, I_{m,t},
\qquad
f_3 = \sum \text{caducados}\cdot p_m
$$

$$
cv(x) = \sum_i \max\!\left(0,\ \frac{V_{\text{pico},i}}{V_i} - 1\right)
$$

donde $\lambda_{im}$ es la demanda media diaria, $K_i$ el costo fijo por visita, $h_m$ el costo diario de mantenimiento (18 % anual sobre el precio), $p_m$ el precio por paquete e $I_{m,t}$ el inventario del medicamento $m$ en el día $t$. $V_i$ es la capacidad de almacenamiento de la clínica $i$.

MOEA/D minimiza la función de Tchebycheff sobre objetivos normalizados con penalización de la restricción:

$$
g^{te}(x \mid w) = \max_j\ w_j\,\big|\tilde f_j(x) - z^*_j\big|,
\qquad
\tilde f(x) = f_{\text{norm}}(x) + \rho\, cv(x),\quad \rho = 5
$$

## 5. Resultados

| Método | HV aproximado | IGD | p Holm (HV vs aleatoria) | p Holm (IGD vs aleatoria) |
|---|---|---|---|---|
| MOEA/D | 1.1973 ± 0.0292 | 0.0824 ± 0.0151 | 0.0039 | 0.0039 |
| NSGA-II | 1.2158 ± 0.0309 | 0.0787 ± 0.0190 | 0.0039 | 0.0039 |
| Aleatoria | 0.5732 ± 0.0222 | 0.4839 ± 0.0447 | — | — |

Friedman sobre HV: $\chi^2 = 15.0$, $p < 0.001$. Friedman sobre IGD: $\chi^2 = 15.2$, $p < 0.001$. MOEA/D frente a NSGA-II: $p(\text{HV}) = 0.2324$, $p(\text{IGD}) = 0.8457$.

![Frentes de la semilla 11](figuras/fig2_frentes.png)

*Figura 2.* Frentes de la semilla 11 en pares de objetivos, frente al frente de referencia de 184 puntos.

![Convergencia](figuras/fig3_convergencia.png)

*Figura 3.* Convergencia media por generación: (a) IGD; (b) HV aproximado.

![Estadística](figuras/fig4_estadistica.png)

*Figura 4.* Distribución de los indicadores finales en 10 semillas.

### Políticas representativas fuera de muestra

Se evaluaron tres soluciones del frente de referencia en 30 escenarios nuevos, frente a la política de referencia de cobertura y revisión de 14 días:

| Política | Desabasto (%) | Costo operativo (MXN) | Merma (MXN) | Factible |
|---|---|---|---|---|
| Mínimo desabasto | 1.00 ± 0.10 | 46 034 ± 22 | 3 120 ± 885 | 100 % |
| Mínimo costo | 24.07 ± 0.47 | 18 873 ± 31 | 596 ± 383 | 100 % |
| Compromiso | 4.57 ± 0.30 | 21 706 ± 32 | 1 254 ± 526 | 100 % |
| Referencia (14 días) | 10.26 ± 0.42 | 29 183 ± 15 | 0 | 100 % |

![Políticas representativas](figuras/fig5_politicas.png)

*Figura 5.* Desabasto, costo operativo y merma de las políticas representativas (media ± desviación estándar, 30 escenarios).

**Interpretación.** MOEA/D y NSGA-II alcanzan la misma región del frente y superan con claridad a la búsqueda aleatoria. La política de compromiso reduce el desabasto a la mitad de la referencia y el costo operativo en 26 %, con una merma pequeña. La política de mínimo costo ahorra más, pero deja un desabasto de 24 %.

## 6. Viabilidad y limitaciones

- **Técnica:** cada ejecución de 6 655 evaluaciones tarda alrededor de un minuto en un equipo de escritorio.
- **Operativa:** el modelo requiere registros reales de consumo y caducidades. Sirve para comparar políticas, no como receta de compra.
- **Limitaciones:** instancia sintética; optimización con un solo escenario de demanda (aproximación de promedio muestral), validada con escenarios nuevos; HV aproximado por Monte Carlo; MOEA/D en versión síncrona por generación; tiempo de cómputo por método no medido.

## 7. Estructura del repositorio

```
ACT-08-ABASTO-MEDICAMENTOS-ROMERO-LORA-JESSICA-MELANI/
├── README.md
├── Reporte_Actividad08_Abasto_Medicamentos_Romero_Lora.pdf
├── .gitignore
├── codigo/
│   ├── abasto_med.py                 # Instancia sintética y simulación del inventario
│   ├── algoritmos.py                 # MOEA/D, NSGA-II y búsqueda aleatoria
│   ├── experimento.py                # Protocolo, indicadores y pruebas estadísticas
│   ├── figuras.py                    # Figuras del reporte
│   ├── construir_abasto.py           # Genera el reporte DOCX
│   ├── docx_utils.py                 # Utilidades de formato DOCX
│   └── ga_comun.py                   # Estilo gráfico y paleta
├── figuras/
│   ├── fig1_instancia.png
│   ├── fig2_frentes.png
│   ├── fig3_convergencia.png
│   ├── fig4_estadistica.png
│   └── fig5_politicas.png
└── resultados/
    ├── instancia.json
    └── experimento.json
```

## 8. Reproducción

Requisitos: Python 3.10 o superior, con `numpy`, `scipy`, `matplotlib` y `python-docx`.

```bash
cd codigo
python3 experimento.py --salida ../resultados --procesos 2
python3 figuras.py --resultados ../resultados --figuras ../figuras
python3 construir_abasto.py --salida ..
```

La semilla de la instancia es 2026, la de la demanda de entrenamiento es 7 y las 10 semillas de optimización están en `experimento.py`. Los resultados son reproducibles.

## 9. Referencias

- Coello Coello, C. A., y Cortés, N. C. (2005). Solving multiobjective optimization problems using an artificial immune system. *Genetic Programming and Evolvable Machines*, 6(2), 163–190.
- Das, I., y Dennis, J. E. (1998). Normal-boundary intersection: A new method for generating the Pareto surface in nonlinear multicriteria optimization problems. *SIAM Journal on Optimization*, 8(3), 631–657.
- Deb, K. (2000). An efficient constraint handling method for genetic algorithms. *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.
- Deb, K., Pratap, A., Agarwal, S., y Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197.
- Derrac, J., García, S., Molina, D., y Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. *Swarm and Evolutionary Computation*, 1(1), 3–18.
- Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association*, 32(200), 675–701.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Organización Mundial de la Salud. (2019). *Model list of essential medicines* (21st list). OMS.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
- Zhang, Q., y Li, H. (2007). MOEA/D: A multiobjective evolutionary algorithm based on decomposition. *IEEE Transactions on Evolutionary Computation*, 11(6), 712–731.
- Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M., y Grunert da Fonseca, V. (2003). Performance assessment of multiobjective optimizers: An analysis and review. *IEEE Transactions on Evolutionary Computation*, 7(2), 117–132.
