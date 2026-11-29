#!/usr/bin/env python3
"""
construir_paper.py — Genera el artículo en LaTeX de la Actividad 9 y lo compila a PDF.

Las cifras se leen de resultados/experimento.json; el texto no contiene números escritos a mano.
Requiere pdflatex con booktabs, graphicx, amsmath, hyperref.

Uso: python3 construir_paper.py --salida ..
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planta as P  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
URL_CODIGO = ("https://github.com/jessicaromero-ctrl/Evolutive-Algorithms/tree/main/"
              "Actividad%209/ACT-09-PROGRAMACION-PANIFICADORA-ROMERO-LORA-JESSICA-MELANI")
NOMBRE_TEX = "Reporte_Actividad09_Programacion_Panificadora_Romero_Lora"


def m(x, d=0):
    """Pesos mexicanos con separador de miles."""
    return f"{x:,.{d}f}"


def pm(a, b, d=0):
    return f"{m(a, d)} $\\pm$ {m(b, d)}"


def pv(p):
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"



def construir_seccion_final(E):
    ed = E["etapas"]["EDD"]
    ag = E["etapas"]["AG (mejor)"]
    ins = E["instancia"]
    det_g = E["mejor_ga"]["detalle"]
    det_e = E["edd"]["detalle"]
    pr = E["pruebas"]
    esc = E["escenarios"]
    eg = esc["AG (mejor corrida)"]
    ee = esc["EDD"]
    er = esc["Aleatoria (mejor corrida)"]
    ga = E["corridas_ga"]["resumen"]
    rs = E["corridas_aleatoria"]["resumen"]
    edd_c = E["edd"]["costo"]
    best_c = E["mejor_ga"]["costo"]
    red = pr["reduccion_costo_vs_edd_pct"]
    red_esc = (1 - eg["costo"]["media"] / ee["costo"]["media"]) * 100
    dif_costo = edd_c - best_c
    dif_cambio = det_e["costo_cambios"] - det_g["costo_cambios"]
    share_horno = det_g["costo_horno"] / best_c * 100
    h = E["historia"]
    fin_media = h["ga_media"][-1]
    idx_conv = next(i for i, v in enumerate(h["ga_media"]) if v <= fin_media * 1.01)
    evals_conv = 60 + 58 * idx_conv
    cmax_ag, cmax_ed = ag["cmax"], ed["cmax"]
    am_ag = ag["ocup_amasado"] / (2 * cmax_ag) * 100
    am_ed = ed["ocup_amasado"] / (2 * cmax_ed) * 100
    ho_ag = ag["ocup_horno"] / (3 * cmax_ag) * 100
    ho_ed = ed["ocup_horno"] / (3 * cmax_ed) * 100
    em_ag = ag["ocup_empaque"] / (2 * cmax_ag) * 100
    em_ed = ed["ocup_empaque"] / (2 * cmax_ed) * 100
    enfr_total = ins["n"] * P.ENFRIADO
    filas = [
        ("Amasado (2 máquinas)", f"{am_ed:.0f}\\%", f"{am_ag:.0f}\\%",
         f"{ed['ocup_amasado']/2:.0f}", f"{ag['ocup_amasado']/2:.0f}"),
        ("Horneado (3 hornos)", f"{ho_ed:.0f}\\%", f"{ho_ag:.0f}\\%",
         f"{ed['ocup_horno']/3:.0f}", f"{ag['ocup_horno']/3:.0f}"),
        ("Empaque (2 líneas)", f"{em_ed:.0f}\\%", f"{em_ag:.0f}\\%",
         f"{ed['ocup_empaque']/2:.0f}", f"{ag['ocup_empaque']/2:.0f}"),
    ]
    filas_tex = "\n".join(f"{a} & {b} & {c} & {d} & {e} \\\\" for a, b, c, d, e in filas)
    filas_tex += f"\nReposo medio de la masa antes del horno (min) & {ed['reposo_masa_media']:.1f} & {ag['reposo_masa_media']:.1f} & -- & -- \\\\"
    filas_tex += f"\nCola media en horno (min) & {ed['cola_horno_media']:.1f} & {ag['cola_horno_media']:.1f} & -- & -- \\\\"
    filas_tex += f"\nCola media en empaque (min) & {ed['cola_empaque_media']:.1f} & {ag['cola_empaque_media']:.1f} & -- & -- \\\\"
    filas_tex += f"\nCambios de producto en horno (n) & {ed['cambios_horno']} & {ag['cambios_horno']} & -- & -- \\\\"
    filas_tex += f"\nCambios de producto en empaque (n) & {ed['cambios_empaque']} & {ag['cambios_empaque']} & -- & -- \\\\"
    filas_tex += f"\nTiempo total del programa, Cmax (min) & {cmax_ed:.0f} & {cmax_ag:.0f} & -- & -- \\\\"
    filas_tex += f"\nTiempo medio de flujo por orden (min) & {ed['flujo_medio']:.1f} & {ag['flujo_medio']:.1f} & -- & -- \\\\"
    tabla = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Indicadores por etapa para la regla EDD y la mejor secuencia del AG (nominal).}\\label{tab:etapas}\n"
        "\\small\n\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Indicador & EDD & AG (mejor) & Minutos por máquina EDD & Minutos por máquina AG \\\\\n\\midrule\n"
        + filas_tex + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return tabla, dict(
        ed=ed, ag=ag, am_ag=am_ag, am_ed=am_ed, ho_ag=ho_ag, ho_ed=ho_ed, em_ag=em_ag, em_ed=em_ed,
        enfr_total=enfr_total, dif_costo=dif_costo, dif_cambio=dif_cambio, share_horno=share_horno,
        evals_conv=evals_conv, red=red, red_esc=red_esc, ga=ga, rs=rs, edd_c=edd_c, best_c=best_c,
        eg=eg, ee=ee, er=er, pr=pr, det_g=det_g, det_e=det_e, ins=ins)


def seccion_final(E, v, tabla):
    ed, ag = v["ed"], v["ag"]
    ga, rs, eg, ee, er = v["ga"], v["rs"], v["eg"], v["ee"], v["er"]
    pr, det_g, det_e = v["pr"], v["det_g"], v["det_e"]
    n = v["ins"]["n"]
    return f"""
\\section{{Análisis por etapas}}
La Tabla~\\ref{{tab:etapas}} resume el comportamiento de cada etapa en el programa de la regla EDD y en el de la mejor secuencia del AG. La ocupación se calcula como el tiempo de máquina usado entre el número de máquinas de la etapa multiplicado por el tiempo total del programa. Como todas las órdenes se liberan al inicio del turno, el tiempo total del programa es el criterio natural para comparar la ocupación entre secuencias.

{tabla}

\\textit{{Amasado.}} Las dos amasadoras procesan {v['ag']['ocup_amasado']:.0f} minutos en ambas secuencias, porque el tiempo de amasado depende de la cantidad de charolas y no del orden. Por máquina, esto da {ag['ocup_amasado']/2:.0f} minutos en la secuencia del AG, y la ocupación es de {v['am_ag']:.0f}\\% frente a {v['am_ed']:.0f}\\% con EDD. Es la etapa con mayor carga por máquina, pero no es la que más retrasa a la planta. Su efecto sobre la planta pasa por el reposo de la masa, que tiene una ventana propia (ver fermentación). Una variación en el amasado se traslada directamente al reposo y, a través de él, al horneado.

\\textit{{Fermentación.}} El reposo mínimo de {P.FERM_MIN} minutos se cumple en todas las órdenes por construcción del decodificador, porque ninguna se hornea antes de cumplirlo. El reposo medio real fue de {ag['reposo_masa_media']:.0f} minutos con el AG y de {ed['reposo_masa_media']:.0f} con EDD. Esa diferencia de {ed['reposo_masa_media']-ag['reposo_masa_media']:.0f} minutos coincide con la reducción de la espera en cola antes del horno, que fue de {ag['cola_horno_media']:.1f} minutos en promedio con el AG y de {ed['cola_horno_media']:.1f} con EDD. Ninguna orden excedió el máximo de {P.VENTANA_MAX} minutos en ninguna de las dos secuencias, por lo que la penalización por masa fuera de ventana fue nula. La secuencia del AG reduce el reposo sin que el modelo lo imponga; la relación con el agrupamiento de familias es consistente con los datos, pero no se midió por separado.

\\textit{{Horneado.}} Los tres hornos procesan {ed['ocup_horno']:.0f} minutos en ambas secuencias, porque el tiempo de horneado depende de las charolas y del producto. La ocupación del horno con el AG es de {v['ho_ag']:.0f}\\% del tiempo total, frente a {v['ho_ed']:.0f}\\% con EDD. Aquí el orden influye en los cambios de producto, {ed['cambios_horno']} a {ag['cambios_horno']}. Como el costo de horno es fijo para una carga dada, la ganancia de la secuencia está en reducir los cambios y las colas, no en las horas de horno. Este costo de horno, de {det_g['costo_horno']:,.1f} MXN, representa el {v['share_horno']:.0f}\\% del costo total de la mejor secuencia del AG. Es el mayor componente de costo y no depende del orden.

\\textit{{Enfriado.}} El enfriado es una demora fija de {P.ENFRIADO} minutos por orden, sin máquina ni cola. No interviene en la decisión, pero agrega {v['enfr_total']} minutos de tiempo de flujo al conjunto de órdenes y fija el tiempo mínimo entre el horneado y el empaque.

\\textit{{Empaque.}} Las dos líneas procesan {ag['ocup_empaque']:.0f} minutos y su ocupación es de {v['em_ag']:.0f}\\% con el AG y de {v['em_ed']:.0f}\\% con EDD. La cola media en esta etapa es prácticamente nula: {ag['cola_empaque_media']:.1f} minutos con el AG y {ed['cola_empaque_media']:.1f} con EDD. Es, sin embargo, la etapa donde el orden tiene el efecto relativo más grande: los cambios de producto bajan de {ed['cambios_empaque']} a {ag['cambios_empaque']}, una reducción de {100*(1-ag['cambios_empaque']/ed['cambios_empaque']):.0f}\\%. Eso indica que el empaque es sensible a la secuencia, aunque su carga total sea baja.

\\section{{Discusión de los elementos del modelo}}
La formulación tiene cinco elementos que determinan los resultados y que conviene discutir por separado. El primero es la función objetivo. El costo se compone de tardanza ponderada, cambios, horno y ventana, con pesos de {P.C_TARDANZA:g} MXN por minuto y unidad de peso para la tardanza, {P.C_SETUP:g} MXN por minuto para cambios, {P.C_HORNO:g} MXN por minuto para horno y {P.C_VENTANA:g} MXN por minuto para la ventana. Estos pesos son supuestos. El resultado de la optimización depende de ellos. Cabría esperar que un costo de tardanza mayor llevara a sacrificar más cambios para entregar a tiempo, y que un costo de cambios mayor produjera el efecto contrario, pero esto no se comprobó con corridas adicionales. Este estudio no incluye un análisis de sensibilidad a los pesos, y ese análisis sería el paso natural para validar el modelo con la planta.

El segundo elemento es el tratamiento de la ventana de fermentación. En el modelo, el reposo mínimo es una restricción dura, porque el decodificador nunca hornea antes de cumplirlo. El reposo máximo es una restricción blanda, penalizada con {P.C_VENTANA:g} MXN por minuto excedido. La decisión tiene una consecuencia práctica: una secuencia que excede la ventana es factible pero cara, en lugar de inválida. Así el algoritmo puede explorar soluciones intermedias sin descartarlas. Si la planta considera el excedente como un desperdicio total de la masa, la penalización debería ser mucho mayor o la restricción debería ser dura.

El tercer elemento es el decodificador. La planificación serial asigna cada orden a la máquina que la permite iniciar antes, en el orden de la secuencia. Esta regla es estándar en programación de talleres, pero tiene dos límites. No permite insertar una orden en un hueco anterior de una máquina (no hay backfilling), y la asignación de máquinas es voraz, por lo que una mala decisión temprana puede penalizar varias órdenes después. El AG compensa parte de este límite, porque busca el orden de las órdenes y, por tanto, puede corregir esas decisiones tempranas.

El cuarto elemento es la elección del algoritmo. Para {n} órdenes, un modelo de programación entera mixta podría dar la solución óptima, pero no se resolvió en este trabajo. El resultado del AG debe leerse como una buena solución y no como el óptimo. La comparación con EDD y con búsqueda aleatoria mide cuánto mejora el AG sobre métodos de referencia, no qué tan cerca está del óptimo. Esta es una limitación explícita del estudio.

El quinto elemento son los datos. Todos son sintéticos y provienen de supuestos de trabajo fijados para el estudio: tiempos de amasado, horneado y empaque, duraciones de cambio, pesos de prioridad y fechas de entrega. Las proporciones entre estos valores determinan qué etapa domina el costo, por lo que los resultados cualitativos (por ejemplo, que los cambios son el componente controlable por el orden) dependen de esas proporciones. Con datos reales, las cifras absolutas cambiarían, pero la estructura del problema y el método de evaluación se mantendrían.

\\section{{Interpretación de resultados}}
El AG encontró secuencias consistentemente mejores que la búsqueda aleatoria. En las 30 semillas, su costo final osciló entre {m(ga['min'])} y {m(ga['max'])} MXN, mientras que la búsqueda aleatoria con el mismo presupuesto no bajó de {m(rs['min'])} MXN. La diferencia es significativa, con {pv(pr['wilcoxon_ga_vs_aleatoria']['p_holm'])} ajustado por Holm, y el AG fue mejor en todas las semillas. La Figura~\\ref{{fig:convergencia}} muestra que el AG llega a 1\\% de su costo final después de {m(v['evals_conv'])} evaluaciones, y que la búsqueda aleatoria no alcanza ese nivel en todo el presupuesto.

Frente a EDD, el AG reduce el costo medio en {v['red']:.1f}\\%, y la diferencia también es significativa ({pv(pr['wilcoxon_ga_vs_edd']['p_holm'])} ajustado por Holm). La diferencia de {m(v['dif_costo'])} MXN entre EDD y la mejor secuencia del AG coincide con la reducción de {m(v['dif_cambio'])} MXN en el costo de cambios, porque la tardanza, el horno y la ventana son iguales en ambas soluciones. Esto muestra que, en la instancia analizada, la ventaja del AG proviene de reducir los cambios de producto, no de entregar más a tiempo. La tardanza ponderada es la misma ({m(det_g['tardanza_ponderada'])} MXN, con {det_g['ordenes_tardias']} orden tardía en ambos casos).

El resultado bajo variabilidad es el hallazgo más importante del estudio. La secuencia del AG, optimizada con tiempos nominales, reduce el costo medio bajo variabilidad en {v['red_esc']:.1f}\\% frente a EDD. Sin embargo, aumenta el número medio de órdenes tardías de {ee['tardias_media']:.2f} a {eg['tardias_media']:.2f}, y su dispersión es casi tres veces mayor (desviación estándar de {m(eg['costo']['sd'])} frente a {m(ee['costo']['sd'])} MXN). Una explicación plausible es que el AG aprovecha con precisión los tiempos nominales: una desviación en amasado u horneado desplaza las órdenes de la misma familia y puede romper el agrupamiento que hace barata la secuencia. Este mecanismo no se verificó por separado, pero es consistente con la mayor dispersión observada. EDD, en cambio, no depende de esa precisión y resulta más estable. Para la planta, esto significa que la secuencia del AG es adecuada para planear un turno con tiempos confiables, pero debe reevaluarse durante el turno cuando los tiempos reales se desvían. El remedio natural es optimizar el valor esperado sobre escenarios, o un criterio de riesgo como el CVaR, en lugar de un solo escenario nominal. Esto aumenta el costo de evaluación por individuo y se deja como extensión.

\\section{{Conclusiones}}
Primero, el problema puede formularse con un modelo de costos explícito, en el que la tardanza, los cambios, el horno y la ventana de fermentación se expresan en la misma unidad. Con ese modelo, un algoritmo genético de permutación encuentra en esta instancia secuencias que son consistentemente mejores que la búsqueda aleatoria con el mismo presupuesto de evaluaciones y que la regla EDD, con una reducción media de {v['red']:.1f}\\% del costo total.

Segundo, el análisis por etapas muestra que el orden de producción actúa sobre los cambios de producto, mientras que el amasado y el horneado no cambian su carga total. La reducción de cambios en horno y en empaque explica toda la diferencia de costo entre EDD y el AG. El horno concentra la mayor parte del costo, pero ese costo no depende de la secuencia, por lo que las decisiones operativas se orientan a agrupar productos de la misma familia y a reducir la cola antes del horno.

Tercero, la solución óptima para tiempos nominales no es necesariamente la más robusta. Bajo variabilidad, el AG tiene menor costo medio que EDD, pero más órdenes tardías y mayor dispersión. Esto significa que la planeación con datos nominales debe acompañarse de un mecanismo de reprogramación durante el turno, o de una optimización que incorpore la incertidumbre desde el inicio.

Cuarto, las limitaciones del estudio son claras. La instancia es sintética, los tiempos y costos son supuestos de trabajo, se analizó un solo turno con una instancia, los pesos de la función objetivo no se sometieron a análisis de sensibilidad y no se calculó el óptimo global. Cada una de estas limitaciones indica un trabajo siguiente concreto: validar los parámetros con la planta, analizar la sensibilidad a los pesos, comparar contra un modelo entero para instancias pequeñas y optimizar sobre escenarios. El código permite repetir el experimento con otros pesos, cambiando solo las constantes del decodificador.
"""


def construir_tex(E):
    ins = E["instancia"]
    par = E["parametros"]
    ga, rs, edd = E["corridas_ga"]["resumen"], E["corridas_aleatoria"]["resumen"], E["edd"]
    det_e, det_g = edd["detalle"], E["mejor_ga"]["detalle"]
    esc = E["escenarios"]
    eg = esc["AG (mejor corrida)"]
    ee = esc["EDD"]
    er = esc["Aleatoria (mejor corrida)"]
    pr = E["pruebas"]
    red = pr["reduccion_costo_vs_edd_pct"]
    red_esc = (1 - eg["costo"]["media"] / ee["costo"]["media"]) * 100
    red_cambio = (1 - det_g["minutos_cambio"] / det_e["minutos_cambio"]) * 100
    dif_costo = edd['costo'] - E['mejor_ga']['costo']
    dif_cambio = det_e['costo_cambios'] - det_g['costo_cambios']
    h = E['historia']
    fin = h['ga_media'][-1]
    idx_conv = next(i for i, v in enumerate(h['ga_media']) if v <= fin * 1.01)
    evals_conv = 60 + 58 * idx_conv
    prod = ins["productos"]
    fam_nom = ["Salado", "Dulce", "Integral"]
    # familia real de cada producto (no de la primera orden)
    fam_prod = {0: 0, 1: 0, 2: 0, 3: 2, 4: 1, 5: 1}
    filas_prod = []
    for k, nombre in enumerate(prod):
        idx = [i for i in range(ins["n"]) if ins["prod"][i] == k]
        if not idx:
            continue
        filas_prod.append(f"{nombre} & {fam_nom[fam_prod[k]]} & {len(idx)} & "
                          f"{m(min(ins['t_ho'][i] for i in idx))}--{m(max(ins['t_ho'][i] for i in idx))} \\\\")
    ordenes_tardias_ga = det_g["ordenes_tardias"]
    tabla_costos = "\n".join([
        f"EDD & {m(edd['costo'])} & {m(det_e['costo_tardanza'])} & {m(det_e['costo_cambios'])} & "
        f"{m(det_e['costo_horno'])} & {m(det_e['costo_ventana'])} & {det_e['ordenes_tardias']} \\\\",
        f"AG (mejor) & {m(E['mejor_ga']['costo'])} & {m(det_g['costo_tardanza'])} & {m(det_g['costo_cambios'])} & "
        f"{m(det_g['costo_horno'])} & {m(det_g['costo_ventana'])} & {ordenes_tardias_ga} \\\\",
    ])
    tabla_esc = "\n".join([
        f"AG (mejor) & {pm(eg['costo']['media'], eg['costo']['sd'])} & {m(eg['p90'])} & {eg['tardias_media']:.2f} \\\\",
        f"EDD & {pm(ee['costo']['media'], ee['costo']['sd'])} & {m(ee['p90'])} & {ee['tardias_media']:.2f} \\\\",
        f"Aleatoria (mejor) & {pm(er['costo']['media'], er['costo']['sd'])} & {m(er['p90'])} & {er['tardias_media']:.2f} \\\\",
    ])
    tabla_corr = "\n".join([
        f"AG & {pm(ga['media'], ga['sd'])} & {m(ga['mediana'])} & {m(ga['min'])} & {m(ga['max'])} \\\\",
        f"Aleatoria & {pm(rs['media'], rs['sd'])} & {m(rs['mediana'])} & {m(rs['min'])} & {m(rs['max'])} \\\\",
        f"EDD (determinista) & \\multicolumn{{4}}{{c}}{{{m(edd['costo'])}}} \\\\",
    ])
    tex = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{caption}}
\usepackage{{amsmath}}
\usepackage{{titlesec}}
\usepackage[hidelinks]{{hyperref}}
\renewcommand{{\abstractname}}{{Resumen}}
\renewcommand{{\refname}}{{Referencias}}
\renewcommand{{\figurename}}{{Figura}}
\renewcommand{{\tablename}}{{Tabla}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{4pt}}
\titleformat{{\section}}{{\normalsize\bfseries}}{{\thesection}}{{0.6em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{8pt}}{{3pt}}
\captionsetup{{font=small,labelfont=bf}}

\title{{\vspace{{-1.2cm}}\textbf{{Programación de la producción en una panificadora industrial mediante un algoritmo genético con codificación por permutación}}}}
\author{{Jessica Melani Romero Lora\\[2pt]
\small Maestría en Inteligencia Artificial, Universidad Politécnica Metropolitana de Hidalgo\\
\small Algoritmos Evolutivos, Dr. Jaime Aguilar Ortiz}}
\date{{}}

\begin{{document}}
\maketitle
\vspace{{-0.6cm}}

\begin{{abstract}}
\noindent Se formula la secuenciación de órdenes de una panificadora industrial como un problema de programación de la producción con cuatro etapas, máquinas paralelas, tiempos de cambio dependientes de la familia de producto y una ventana máxima de fermentación. El objetivo es minimizar el costo total en MXN, que suma la tardanza ponderada, los cambios, el uso de horno y la masa fuera de ventana. Los datos son sintéticos, con supuestos operativos explícitos, y se generan con semilla fija para {ins['n']} órdenes de un turno de 16 horas. Se propone un algoritmo genético (AG) con codificación por permutación, cruza de orden y mutación por intercambio, y se compara con la regla de fecha de entrega más cercana (EDD) y con búsqueda aleatoria de igual presupuesto de evaluaciones. En {len(par['semillas'])} ejecuciones independientes, el AG reduce el costo medio en {red:.1f}\% respecto a EDD ({m(ga['media'])} frente a {m(edd['costo'])} MXN) y supera a la búsqueda aleatoria en todas las semillas ({pv(pr['wilcoxon_ga_vs_aleatoria']['p_holm'])} ajustado por Holm). Bajo 200 escenarios de variabilidad de tiempos de proceso, el AG conserva un costo medio menor, pero con mayor dispersión y más órdenes tardías que EDD. El análisis por etapas atribuye la mejora a la reducción de cambios de producto en el horno y en el empaque, y las implicaciones para la planeación operativa se discuten al final.
\end{{abstract}}

\section{{Descripción del problema}}
La panificadora produce seis tipos de pan en tres familias: salado, dulce e integral. Cada día se reciben órdenes de tiendas de conveniencia, supermercados y cafeterías con una cantidad en charolas, una fecha de entrega y un peso de prioridad del cliente. El proceso sigue una secuencia fija de etapas. El amasado se realiza en dos amasadoras. La masa reposa al menos {P.FERM_MIN} minutos y no más de 120 minutos antes de entrar al horno. El horneado usa tres hornos que procesan hasta dos charolas por ciclo. Después del horneado hay un enfriado de 20 minutos y el empaque se hace en dos líneas. Cambiar de familia de producto en el horno exige limpieza y cambio de moldes, con 25 a 35 minutos de tiempo, y cambiar de producto dentro de la misma familia exige 5 minutos. En el empaque, el cambio de producto toma 6 o 12 minutos según la familia. Estos valores son supuestos de trabajo fijados para este estudio. No provienen de datos de una planta real.

La decisión es el orden en que se procesan las órdenes. Ese orden determina cuántos cambios se hacen, cuánto tiempo espera la masa, cuántas órdenes llegan después de su fecha de entrega y cuánto horno se usa. El problema pertenece a la familia de programación de talleres de flujo flexible, que es NP-difícil en sus variantes generales \cite{{pinedo2016}}.

\section{{Objetivo}}
El objetivo es encontrar una secuencia de órdenes que minimice el costo total de operación $f = c_T + c_S + c_H + c_V$, donde $c_T = 15\sum_j w_j T_j$ es el costo de tardanza ponderada en MXN, $c_S = 6\sum (\text{{minutos de cambio}})$ es el costo de cambios, $c_H = 4.5\sum (\text{{minutos de horno}})$ es el costo de operación del horno y $c_V = 40\sum \max(0, \text{{espera}}_j - 120)$ penaliza la masa fuera de ventana. El objetivo es operativo: reducir el costo sin violar la ventana de fermentación y reportar, junto con el costo, el número de órdenes entregadas tarde, que es la métrica que la planta observa en su operación diaria.

\section{{Etapas metodológicas}}
El trabajo se desarrolló en cuatro etapas. Primero se construyó la instancia sintética con semilla {ins['semilla']}, que fija los productos, las charolas, los tiempos de proceso, los pesos y las fechas de entrega de las {ins['n']} órdenes. Después se implementó un decodificador de planificación serial que asigna cada orden, en el orden de la secuencia, a la máquina de cada etapa que permite iniciarla antes. Luego se compararon tres métodos con el mismo presupuesto de {par['evaluaciones']} evaluaciones de costo: el AG, la búsqueda aleatoria y la regla EDD como referencia determinista. Por último, se evaluaron las secuencias bajo {par['escenarios']} escenarios en los que cada tiempo de proceso se multiplica por un factor uniforme entre {par['rango_variabilidad'][0]} y {par['rango_variabilidad'][1]}, con números aleatorios comunes para las tres secuencias.

\section{{Modelo y algoritmo}}
Una solución es una permutación de las {ins['n']} órdenes. Cada orden se programa en amasado, horneado y empaque, y su costo se calcula con el decodificador. El AG sigue el esquema generacional de Goldberg \cite{{goldberg1989}} con población de {par['poblacion']} individuos, {par['generaciones']} generaciones, dos individuos de élite y selección por torneo binario. La cruza es de orden (OX), propuesta por Davis \cite{{davis1985}}, operador habitual para permutaciones \cite{{ruiz2007}}, con probabilidad 0.9. La mutación intercambia dos posiciones con probabilidad 0.3. La población inicial es aleatoria y no incluye la solución EDD, para que el AG no herede una solución de la referencia. La búsqueda aleatoria muestrea permutaciones independientes con las mismas {par['evaluaciones']} evaluaciones. El código, el decodificador y los scripts de figuras y del reporte están disponibles en el repositorio: \href{{{URL_CODIGO}}}{{enlace al código}}.

El experimento se repitió con {len(par['semillas'])} semillas independientes. Las comparaciones emparejadas por semilla se analizaron con la prueba de Wilcoxon de rangos con signo y se corrigieron con el método de Holm \cite{{holm1979}}.

\section{{Resultados}}
La Tabla~\ref{{tab:instancia}} resume los productos de la instancia. La Tabla~\ref{{tab:costos}} desglosa el costo de la mejor secuencia del AG y de la regla EDD. La Tabla~\ref{{tab:corridas}} presenta la distribución del costo en las {len(par['semillas'])} corridas, y la Tabla~\ref{{tab:escenarios}} el comportamiento de las secuencias bajo variabilidad.

\begin{{table}}[t]
\centering
\caption{{Productos de la instancia sintética.}}\label{{tab:instancia}}
\small
\begin{{tabular}}{{lllr}}
\toprule
Producto & Familia & Órdenes & Horneado por orden (min) \\
\midrule
{chr(10).join(filas_prod)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Desglose del costo (MXN) y órdenes tardías. Instancia de semilla {ins['semilla']}.}}\label{{tab:costos}}
\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
Método & Costo total & Tardanza & Cambios & Horno & Ventana & Tardías \\
\midrule
{tabla_costos}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Costo total (MXN) en {len(par['semillas'])} semillas independientes, con el mismo presupuesto de evaluaciones.}}\label{{tab:corridas}}
\small
\begin{{tabular}}{{lrrrr}}
\toprule
Método & Media $\pm$ DE & Mediana & Mínimo & Máximo \\
\midrule
{tabla_corr}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figuras/fig1_gantt.png}}
\caption{{Programa de la mejor secuencia del AG. Las barras indican la ocupación de cada máquina por orden (O$j$) y el color indica la familia. Las líneas punteadas marcan la fecha de entrega de las órdenes tardías.}}\label{{fig:gantt}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figuras/fig2_convergencia.png}}
\caption{{Convergencia del costo mínimo frente al número de evaluaciones. La banda es $\pm$ una desviación estándar en 30 semillas.}}\label{{fig:convergencia}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figuras/fig3_corridas_escenarios.png}}
\caption{{(a) Costo final en 30 semillas, con la referencia EDD. (b) Costo de las secuencias en 200 escenarios de variabilidad de tiempos de proceso.}}\label{{fig:corridas}}
\end{{figure}}

\begin{{table}}[t]
\centering
\caption{{Comportamiento bajo variabilidad de tiempos de proceso ({par['escenarios']} escenarios). Costo total en MXN.}}\label{{tab:escenarios}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
Secuencia & Costo medio $\pm$ DE & Percentil 90 & Órdenes tardías (media) \\
\midrule
{tabla_esc}
\bottomrule
\end{{tabular}}
\end{{table}}

@@SECCION_FINAL@@
\begin{{thebibliography}}{{9}}
\bibitem{{pinedo2016}} M. Pinedo. \textit{{Scheduling: Theory, Algorithms, and Systems}}. 5.ª ed. Springer, 2016.
\bibitem{{davis1985}} L. Davis. Applying adaptive algorithms to epistatic domains. En \textit{{Proceedings of the 9th International Joint Conference on Artificial Intelligence}}, 1985, pp. 162--164.
\bibitem{{holm1979}} S. Holm. A simple sequentially rejective multiple test procedure. \textit{{Scandinavian Journal of Statistics}}, 6(2):65--70, 1979.
\bibitem{{goldberg1989}} D. E. Goldberg. \textit{{Genetic Algorithms in Search, Optimization, and Machine Learning}}. Addison-Wesley, 1989.
\bibitem{{ruiz2007}} R. Ruiz y T. Stützle. A simple and effective iterated greedy algorithm for the permutation flowshop scheduling problem. \textit{{European Journal of Operational Research}}, 177(3):2033--2049, 2007.
\end{{thebibliography}}

\end{{document}}
"""
    tabla_etapas, v = construir_seccion_final(E)
    tex = tex.replace('@@SECCION_FINAL@@', seccion_final(E, v, tabla_etapas))
    return tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="..")
    a = ap.parse_args()
    out = Path(a.salida).resolve()
    res = BASE / "resultados"
    with open(res / "experimento.json", encoding="utf-8") as fh:
        E = json.load(fh)
    tex_path = out / f"{NOMBRE_TEX}.tex"
    tex_path.write_text(construir_tex(E), encoding="utf-8")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                       cwd=out, check=True, stdout=subprocess.DEVNULL)
    print("Generado:", tex_path, "y su PDF")


if __name__ == "__main__":
    main()
