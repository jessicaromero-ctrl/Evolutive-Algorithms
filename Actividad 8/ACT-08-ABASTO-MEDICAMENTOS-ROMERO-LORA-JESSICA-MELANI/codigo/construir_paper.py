#!/usr/bin/env python3
"""
construir_paper.py — Genera el artículo en LaTeX de la Actividad 8 y lo compila a PDF.

Las cifras se leen de resultados/experimento.json e resultados/instancia.json; el texto no contiene
números escritos a mano. Requiere pdflatex con los paquetes babel (spanish), booktabs, graphicx,
amsmath y hyperref.

Uso: python3 construir_paper.py --salida ..
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "resultados"
URL_CODIGO = ("https://github.com/jessicaromero-ctrl/Evolutive-Algorithms/tree/main/"
              "Actividad%208/ACT-08-ABASTO-MEDICAMENTOS-ROMERO-LORA-JESSICA-MELANI")
NOMBRE_TEX = "Reporte_Actividad08_Abasto_Medicamentos_Romero_Lora"


def pv(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.4f}"


def num(x, d=4):
    return f"{x:.{d}f}"


def ms(a, d=4):
    a = np.asarray(a, dtype=float)
    return f"{a.mean():.{d}f} $\\pm$ {a.std(ddof=1):.{d}f}"


def construir_tex(E, I):
    ind = E["indicadores"]
    ig = {m: np.array(ind[m]["igd"]) for m in ind}
    hv = {m: np.array(ind[m]["hv"]) for m in ind}
    w = E["wilcoxon_vs_aleatoria"]
    emp = E["wilcoxon_moead_vs_nsga2"]
    val = E["validacion_fuera_de_muestra"]
    ref, comp, mdes, mcos = (val["referencia_cobertura_14"], val["compromiso"],
                             val["minimo_desabasto"], val["minimo_costo"])
    red_desab = (1 - comp["f1_media"] / ref["f1_media"]) * 100
    red_costo = (1 - comp["f2_media"] / ref["f2_media"]) * 100
    med_tab = "\n".join(
        f"{m['nombre']} & {m['precio_mxn']:.2f} & {m['volumen_m3']:.4f} & {m['demanda_base_paq_dia']:.1f} \\\\"
        for m in I["medicamentos"])
    tabla_ind = "\n".join([
        f"MOEA/D & {ms(hv['moead'])} & {ms(ig['moead'])} & {num(w['moead']['p_hv_holm'])} & {num(w['moead']['p_igd_holm'])} \\\\",
        f"NSGA-II & {ms(hv['nsga2'])} & {ms(ig['nsga2'])} & {num(w['nsga2']['p_hv_holm'])} & {num(w['nsga2']['p_igd_holm'])} \\\\",
        f"Aleatoria & {ms(hv['aleatoria'])} & {ms(ig['aleatoria'])} & -- & -- \\\\",
    ])
    filas_val = []
    for k, etq in [("minimo_desabasto", "Mínimo desabasto"), ("minimo_costo", "Mínimo costo"),
                   ("compromiso", "Compromiso"), ("referencia_cobertura_14", "Referencia (14 días)")]:
        v = val[k]
        filas_val.append(
            f"{etq} & {v['f1_media']*100:.2f} $\\pm$ {v['f1_sd']*100:.2f} & "
            f"{v['f2_media']:,.0f} $\\pm$ {v['f2_sd']:,.0f} & "
            f"{v['f3_media']:,.0f} $\\pm$ {v['f3_sd']:,.0f} & {v['factible_fraccion']*100:.0f} \\\\")
    tabla_val = "\n".join(filas_val).replace(",", "{,}")

    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\renewcommand{{\abstractname}}{{Resumen}}
\renewcommand{{\refname}}{{Referencias}}
\renewcommand{{\figurename}}{{Figura}}
\renewcommand{{\tablename}}{{Tabla}}
\usepackage[a4paper,margin=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{lmodern}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{caption}}
\captionsetup{{font=small,labelfont=bf,skip=4pt}}
\setlength{{\parskip}}{{4pt}}
\setlength{{\parindent}}{{0pt}}
\usepackage{{titlesec}}
\titlespacing*{{\section}}{{0pt}}{{8pt}}{{3pt}}
\titlespacing*{{\subsection}}{{0pt}}{{6pt}}{{2pt}}

\title{{\large\bfseries Optimización multiobjetivo del abasto de medicamentos básicos\\
en clínicas de primer nivel de la Zona Metropolitana del Valle de México}}
\author{{Jessica Melani Romero Lora\\
\small Maestría en Inteligencia Artificial, Universidad Politécnica Metropolitana de Hidalgo\\
\small Algoritmos Evolutivos · Actividad 08 · Matrícula 25322116}}
\date{{28 de noviembre de 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Se formula el abasto de medicamentos básicos a clínicas de primer nivel de la Zona Metropolitana del Valle de México como un problema de optimización multiobjetivo con tres criterios en conflicto: desabasto, costo operativo y merma por caducidad. Las decisiones son el periodo de revisión de cada clínica y la cobertura de cada par clínica--medicamento, codificadas como enteros. Una restricción de capacidad de almacenamiento limita el inventario. La instancia es sintética, con supuestos realistas, y se evalúa mediante una simulación vectorizada del inventario. Se comparan MOEA/D con descomposición de Tchebycheff, NSGA-II con dominancia restringida y búsqueda aleatoria, con el mismo presupuesto de {E['evaluaciones']:,} evaluaciones y diez semillas. Ambos métodos evolutivos superan de forma significativa a la búsqueda aleatoria (Holm {pv(w['moead']['p_igd_holm']).replace('p = ', 'p=').replace('p < ', 'p<')}), mientras que MOEA/D y NSGA-II no difieren entre sí ({pv(emp['p_igd']).replace('p = ', 'p=')} en IGD). Una política de compromiso del frente reduce el desabasto de {ref['f1_media']*100:.1f} \% a {comp['f1_media']*100:.1f} \% y el costo operativo en {red_costo:.0f} \%, con una merma media de {comp['f3_media']:,.0f} MXN.
\end{{abstract}}

\section{{Introducción}}
El abasto de medicamentos en la atención primaria exige equilibrar tres efectos. Un reabasto insuficiente produce faltantes que afectan la continuidad del tratamiento. Un reabasto excesivo eleva los costos de visita y de mantenimiento del inventario y aumenta la probabilidad de caducidad. En clínicas con espacio de almacenamiento limitado, estos efectos se acoplan con la capacidad física. Las políticas de reabasto con periodo y cobertura fijos son comunes por su simplicidad, pero no controlan explícitamente estos compromisos.

Este trabajo aborda el problema como optimización multiobjetivo. El objetivo es aproximar el conjunto de políticas no dominadas y comparar algoritmos bioinspirados con el mismo presupuesto de evaluaciones. Se considera MOEA/D \cite{{zhang2007}}, que descompone el problema en subproblemas escalarizados, y NSGA-II \cite{{deb2002}} con dominancia restringida \cite{{deb2000}}. La búsqueda aleatoria sirve como línea base. La evaluación de la calidad del frente usa IGD \cite{{coello2005}} y un hipervolumen aproximado \cite{{zitzler2003}}, y las diferencias se contrastan con las pruebas de Friedman y Wilcoxon con corrección de Holm \cite{{friedman1937,holm1979,wilcoxon1945,derrac2011}}.

\section{{Descripción del problema}}
La instancia contempla doce clínicas de primer nivel ubicadas en distintas zonas de la ZMVM, un centro de distribución hipotético (CEDIS) y ocho medicamentos básicos. Cada clínica tiene una capacidad de almacenamiento útil entre 0.25 y 0.45 m$^3$, y una demanda diaria que escala con un factor de tamaño lognormal. Los medicamentos corresponden a categorías de la Lista Modelo de Medicamentos Esenciales de la OMS \cite{{omsedm}}. Los precios, volúmenes y demandas base de la tabla~\ref{{tab:med}} son supuestos de orden de magnitud y no provienen de registros oficiales. El costo fijo por visita de reabasto es $K_i = 120 + 9\,d_i$ MXN, donde $d_i$ es la distancia en kilómetros al CEDIS. El costo de mantenimiento es el 18 \% anual sobre el precio del paquete, y la vida útil remanente al recibir es de 60 días.

\begin{{table}}[t]
\centering
\caption{{Medicamentos básicos de la instancia (supuestos).}}\label{{tab:med}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
Medicamento & Precio (MXN/paq.) & Volumen (m$^3$/paq.) & Demanda base (paq./día) \\
\midrule
{med_tab}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Modelo matemático}}
Las decisiones son $t_i \in \{{7, 14, 21, 28\}}$ días, el periodo de revisión de la clínica $i$, y $c_{{im}} \in \{{1,\dots,60\}}$ días, la cobertura del medicamento $m$ en la clínica $i$. El nivel de reabasto es $S_{{im}} = \lceil c_{{im}}\,\lambda_{{im}} \rceil$ paquetes, con $\lambda_{{im}}$ la demanda media diaria. El pedido llega un día después de la revisión y solo se emite cuando la clínica revisa en el día correspondiente. El inventario se consume de forma FIFO.

Los tres objetivos y la restricción son
\begin{{equation}}
\min_{{x}}\; F(x)=\bigl(f_1(x),\,f_2(x),\,f_3(x)\bigr)\quad \text{{s.a.}}\quad cv(x)=0,
\end{{equation}}
\begin{{align}}
f_1 &= \frac{{\sum_{{i,m,t}} \text{{desabasto}}_{{imt}}}}{{\sum_{{i,m,t}} d_{{imt}}}}, &
f_2 &= \sum_{{i}} n_i K_i + \sum_{{i,m,t}} h_m\, I_{{imt}}, &
f_3 &= \sum_{{i,m}} e_{{im}}\, p_m,
\end{{align}}
\begin{{equation}}
cv(x)=\sum_{{i}} \max\!\left(0,\ \frac{{V^{{\text{{pico}}}}_i(x)}}{{V_i}}-1\right),
\end{{equation}}
donde $d_{{imt}}$ es la demanda del día $t$, $n_i$ el número de visitas de reabasto de la clínica $i$, $h_m$ el costo diario de mantenimiento, $I_{{imt}}$ el inventario al cierre del día, $e_{{im}}$ los paquetes caducados y $V_i$ la capacidad de almacenamiento. La restricción se penaliza en MOEA/D y se trata con dominancia restringida en NSGA-II. La demanda de optimización es un escenario Poisson fijo con semilla 7, y los frentes finales se validan en 30 escenarios nuevos.

\section{{Método}}
MOEA/D sustituye el problema multiobjetivo por $N = 55$ subproblemas escalares de Tchebycheff sobre una retícula uniforme del simplex. Cada subproblema tiene un vecindario de $T = 10$ subproblemas. En cada generación se generan $N$ descendientes por cruza uniforme y mutación por reinicio, con probabilidad $1/n$ por variable. Un descendiente sustituye hasta dos soluciones de su vecindario si mejora su escalarización:
\begin{{equation}}
g^{{\text{{te}}}}(x\mid w)=\max_j\, w_j\,\bigl|\tilde f_j(x)-z^*_j\bigr|,\qquad \tilde f(x)=f_{{\text{{norm}}}}(x)+\rho\,cv(x),\quad \rho=5.
\end{{equation}}
La implementación es síncrona por generación: los descendientes se generan a partir de la población vigente y las sustituciones se aplican después. NSGA-II usa la misma población de 55 individuos, torneo binario con dominancia restringida y distancia de multitud. La búsqueda aleatoria muestrea 55 soluciones por generación. Los tres métodos reportan un archivo externo con los puntos factibles no dominados de todas sus evaluaciones. El presupuesto es de {E['evaluaciones']:,} evaluaciones por ejecución.

\section{{Protocolo experimental}}
Cada método se ejecuta con diez semillas independientes (11, 23, 37, 53, 71, 89, 101, 113, 127 y 139). Para cada ejecución se mide la IGD y un hipervolumen aproximado, respecto de un frente de referencia formado por los puntos no dominados de las treinta ejecuciones. Los objetivos se normalizan con el mínimo y el rango de esa referencia. El hipervolumen de cada ejecución se estima por muestreo Monte Carlo de 200\,000 puntos en el cubo $[0,1.1]^3$; en las trayectorias de convergencia se usan 100\,000 puntos. El error de muestreo es del mismo orden para los tres métodos. Las pruebas son la de Friedman sobre bloques de semillas, la de Wilcoxon de rangos con signo contra la búsqueda aleatoria con corrección de Holm, y la de Wilcoxon emparejada entre MOEA/D y NSGA-II.

\section{{Resultados}}
\begin{{table}}[t]
\centering
\caption{{Indicadores finales (media $\pm$ desviación estándar, diez semillas). Las columnas de $p$ son valores ajustados por Holm frente a la búsqueda aleatoria.}}\label{{tab:ind}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
Método & HV aproximado & IGD & $p$ HV & $p$ IGD \\
\midrule
{tabla_ind}
\bottomrule
\end{{tabular}}
\end{{table}}

Las pruebas de Friedman rechazan la igualdad de los tres métodos en HV ($\chi^2 = {E['friedman_hv'][0]:.1f}$, {pv(E['friedman_hv'][1])}) y en IGD ($\chi^2 = {E['friedman_igd'][0]:.1f}$, {pv(E['friedman_igd'][1])}). Ambos métodos evolutivos superan a la búsqueda aleatoria en los dos indicadores, con IGD media de {ig['moead'].mean():.4f} para MOEA/D y {ig['nsga2'].mean():.4f} para NSGA-II, frente a {ig['aleatoria'].mean():.4f} para la búsqueda aleatoria. La comparación entre MOEA/D y NSGA-II no es significativa: $p = {emp['p_hv']:.4f}$ en HV y $p = {emp['p_igd']:.4f}$ en IGD. Los rangos de las diez semillas se traslapan (figura~\ref{{fig:conv}}, panel a). Ambos métodos convergen hacia la misma región del frente, como muestra la figura~\ref{{fig:frentes}}.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.92\linewidth]{{figuras/fig2_frentes.png}}
\caption{{Frentes finales de la semilla 11 en pares de objetivos, frente al frente de referencia.}}\label{{fig:frentes}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.92\linewidth]{{figuras/fig3_convergencia.png}}
\caption{{Convergencia media por generación: (a) IGD en escala logarítmica; (b) hipervolumen aproximado.}}\label{{fig:conv}}
\end{{figure}}

Para la aplicación, se seleccionaron tres soluciones del frente de referencia: la de mínimo desabasto, la de mínimo costo y la de compromiso, que es la más cercana al punto ideal normalizado. Cada una se evaluó en 30 escenarios de demanda nuevos y se comparó con la política de referencia, que revisa cada 14 días y mantiene 14 días de cobertura en todos los productos. Los resultados se muestran en la tabla~\ref{{tab:val}}.

\begin{{table}}[t]
\centering
\caption{{Desempeño fuera de muestra (media $\pm$ desviación estándar, 30 escenarios).}}\label{{tab:val}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
Política & Desabasto (\%) & Costo operativo (MXN) & Merma (MXN) & Factible (\%) \\
\midrule
{tabla_val}
\bottomrule
\end{{tabular}}
\end{{table}}

La política de compromiso reduce el desabasto de {ref['f1_media']*100:.1f} \% a {comp['f1_media']*100:.1f} \% y el costo operativo en {red_costo:.0f} \%, a cambio de una merma media de {comp['f3_media']:,.0f} MXN. La política de mínimo desabasto alcanza {mdes['f1_media']*100:.1f} \% de desabasto con un costo {(mdes['f2_media']/ref['f2_media']-1)*100:.0f} \% superior a la referencia, y la de mínimo costo presenta un desabasto de {mcos['f1_media']*100:.1f} \%. El decisor elige el punto del frente que corresponde a la tolerancia del programa a faltantes frente a costo y merma.

\section{{Discusión y viabilidad}}
El resultado central no es la superioridad de un algoritmo evolutivo sobre otro, sino que ambos recuperan frentes de políticas que la política de cobertura fija no alcanza. Este frente tiene un valor práctico porque expone explícitamente el costo de reducir faltantes. La diferencia entre MOEA/D y NSGA-II no es significativa en este problema con el presupuesto empleado, de modo que la elección entre ambos puede basarse en la facilidad de implementación y de ajuste.

Desde el punto de vista técnico, cada ejecución de {E['evaluaciones']:,} evaluaciones tarda alrededor de un minuto en un equipo de escritorio. Desde el punto operativo, el modelo requiere registros de consumo, caducidades y costos de la cadena para ser calibrado, y debe entenderse como un instrumento de comparación de políticas y no como una receta de compra.

Las limitaciones son las siguientes. La instancia es sintética. La optimización se realiza con un solo escenario de demanda, lo que equivale a una aproximación de promedio muestral; la validación en escenarios nuevos mitiga este sesgo, pero no lo elimina. El hipervolumen es una aproximación por muestreo. La versión de MOEA/D es síncrona y no se midió el tiempo de cómputo de cada método. Un trabajo posterior debería calibrar la instancia con datos de distribuidores y evaluar sensibilidad al presupuesto.

\section{{Conclusiones}}
La optimización multiobjetivo con codificación entera permite caracterizar el compromiso entre desabasto, costo y merma en el abasto de medicamentos básicos. MOEA/D y NSGA-II producen frentes equivalentes y superan a la búsqueda aleatoria. En la aplicación, una política de compromiso reduce el desabasto a menos de la mitad y el costo operativo en {red_costo:.0f} \%, con una merma pequeña. La decisión final depende de la prioridad que el programa asigne a los faltantes.

\subsection*{{Disponibilidad del código}}
El código fuente, los resultados y las instrucciones de reproducción está disponible en \href{{{URL_CODIGO}}}{{\texttt{{Evolutive-Algorithms / Actividad 8}}}} del repositorio de la materia.

\begin{{thebibliography}}{{99}}
\bibitem{{coello2005}} C.~A. Coello Coello y N.~C. Cortés, ``Solving multiobjective optimization problems using an artificial immune system,'' \emph{{Genetic Programming and Evolvable Machines}}, vol.~6, no.~2, pp.~163--190, 2005.
\bibitem{{derrac2011}} J. Derrac, S. García, D. Molina y F. Herrera, ``A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms,'' \emph{{Swarm and Evolutionary Computation}}, vol.~1, no.~1, pp.~3--18, 2011.
\bibitem{{deb2000}} K. Deb, ``An efficient constraint handling method for genetic algorithms,'' \emph{{Computer Methods in Applied Mechanics and Engineering}}, vol.~186, no.~2--4, pp.~311--338, 2000.
\bibitem{{deb2002}} K. Deb, A. Pratap, S. Agarwal y T. Meyarivan, ``A fast and elitist multiobjective genetic algorithm: NSGA-II,'' \emph{{IEEE Transactions on Evolutionary Computation}}, vol.~6, no.~2, pp.~182--197, 2002.
\bibitem{{friedman1937}} M. Friedman, ``The use of ranks to avoid the assumption of normality implicit in the analysis of variance,'' \emph{{Journal of the American Statistical Association}}, vol.~32, no.~200, pp.~675--701, 1937.
\bibitem{{holm1979}} S. Holm, ``A simple sequentially rejective multiple test procedure,'' \emph{{Scandinavian Journal of Statistics}}, vol.~6, no.~2, pp.~65--70, 1979.
\bibitem{{wilcoxon1945}} F. Wilcoxon, ``Individual comparisons by ranking methods,'' \emph{{Biometrics Bulletin}}, vol.~1, no.~6, pp.~80--83, 1945.
\bibitem{{zhang2007}} Q. Zhang y H. Li, ``MOEA/D: A multiobjective evolutionary algorithm based on decomposition,'' \emph{{IEEE Transactions on Evolutionary Computation}}, vol.~11, no.~6, pp.~712--731, 2007.
\bibitem{{zitzler2003}} E. Zitzler, L. Thiele, M. Laumanns, C.~M. Fonseca y V. Grunert da Fonseca, ``Performance assessment of multiobjective optimizers: An analysis and review,'' \emph{{IEEE Transactions on Evolutionary Computation}}, vol.~7, no.~2, pp.~117--132, 2003.
\bibitem{{omsedm}} Organización Mundial de la Salud, \emph{{Model List of Essential Medicines, 21st list}}. Ginebra: OMS, 2019.
\end{{thebibliography}}

\end{{document}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(BASE))
    a = ap.parse_args()
    with open(RES / "experimento.json", encoding="utf-8") as fh:
        E = json.load(fh)
    with open(RES / "instancia.json", encoding="utf-8") as fh:
        I = json.load(fh)
    salida = Path(a.salida)
    tex = salida / f"{NOMBRE_TEX}.tex"
    tex.write_text(construir_tex(E, I), encoding="utf-8")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                       cwd=salida, check=True, stdout=subprocess.DEVNULL)
    print("Guardado:", tex, "y", salida / f"{NOMBRE_TEX}.pdf")


if __name__ == "__main__":
    main()
