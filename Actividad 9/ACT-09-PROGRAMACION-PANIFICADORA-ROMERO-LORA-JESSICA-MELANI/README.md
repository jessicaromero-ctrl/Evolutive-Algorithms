# Programación de la producción en una panificadora industrial mediante un algoritmo genético con codificación por permutación

| Campo | Dato |
|---|---|
| Materia | Algoritmos Evolutivos |
| Programa | Maestría en Inteligencia Artificial, Universidad Politécnica Metropolitana de Hidalgo |
| Profesor | Dr. Jaime Aguilar Ortiz |
| Alumna | Jessica Melani Romero Lora |
| Matrícula | 25322116 |
| Actividad | 9. Aplicación industrial con algoritmo bioinspirado y datos sintéticos |
| Entregables | Reporte en LaTeX (PDF y `.tex`, máximo 8 páginas), código y resultados |

## Resumen

Se formula la secuenciación de órdenes de una panificadora como un problema de programación de la producción con cuatro etapas, máquinas paralelas, tiempos de cambio dependientes de la familia y una ventana máxima de fermentación. El objetivo es minimizar el costo total en MXN. Se propone un algoritmo genético con codificación por permutación, cruza de orden y mutación por intercambio, y se compara con la regla EDD y con búsqueda aleatoria de igual presupuesto. Los datos son sintéticos y se generan con semilla fija.

## 1. Descripción del problema

La planta produce seis tipos de pan en tres familias (salado, dulce e integral). Las órdenes de 16 clientes deben procesarse en un turno de 16 horas por amasado (2 amasadoras), fermentación con ventana de 60 a 120 minutos, horneado (3 hornos, hasta 2 charolas por ciclo), enfriado de 20 minutos y empaque (2 líneas). Los cambios de familia en el horno toman entre 25 y 35 minutos, y los cambios de producto en el empaque entre 6 y 12 minutos. La decisión es el orden de las órdenes.

## 2. Objetivo

Minimizar el costo total de operación en MXN, que suma la tardanza ponderada, el costo de cambios, el uso de horno y la masa fuera de ventana.

## 3. Etapas

1. Generación de la instancia sintética con semilla 2026.
2. Decodificador de planificación serial (`planta.py`).
3. Comparación del AG, la búsqueda aleatoria y EDD con 8 760 evaluaciones cada una, en 30 semillas (`experimento.py`).
4. Evaluación de las secuencias bajo 200 escenarios de variabilidad de tiempos de proceso (factor uniforme entre 0.9 y 1.2).
5. Figuras (`figuras.py`) y reporte (`construir_paper.py`).

## 4. Modelo y algoritmo

La solución es una permutación de las órdenes. El AG usa población de 60 individuos, 150 generaciones, dos individuos de élite, selección por torneo binario, cruza de orden (OX, probabilidad 0.9) y mutación por intercambio (probabilidad 0.3). La población inicial es aleatoria.

## 5. Resultados

| Método | Costo medio ± DE (MXN, 30 semillas) |
|---|---|
| AG | 4 597 ± 123 |
| Aleatoria | 6 269 ± 488 |
| EDD (determinista) | 5 368 |

El AG reduce el costo respecto a EDD en 14.4 %, y supera a la búsqueda aleatoria en todas las semillas (Wilcoxon, Holm, p < 0.001). La mejora proviene de reducir los minutos de cambio (de 291 a 133 en la mejor secuencia).

Bajo 200 escenarios de variabilidad, la secuencia del AG tiene menor costo medio (5 252 frente a 5 615 MXN de EDD), pero más órdenes tardías en promedio (3.15 frente a 1.02) y mayor dispersión. Esta limitación se discute en el reporte.

## 6. Limitaciones

Los datos son sintéticos y los tiempos y costos son supuestos de trabajo, no datos de una planta real. Se evaluó una sola instancia y un solo turno. La optimización es nominal; la robustez se evaluó después de optimizar.

## 7. Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `Reporte_Actividad09_Programacion_Panificadora_Romero_Lora.pdf` | Reporte final (LaTeX, 4 páginas) |
| `Reporte_Actividad09_Programacion_Panificadora_Romero_Lora.tex` | Fuente LaTeX del reporte |
| `codigo/planta.py` | Instancia sintética y decodificador de la programación |
| `codigo/ga_secuencia.py` | Algoritmo genético de permutación y búsqueda aleatoria |
| `codigo/experimento.py` | Experimento de 30 semillas, pruebas estadísticas y escenarios |
| `codigo/figuras.py` | Figuras del reporte |
| `codigo/construir_paper.py` | Genera el `.tex` y compila el PDF |
| `figuras/` | Figuras 1 a 3 (PNG) |
| `resultados/experimento.json` | Resultados completos del experimento |

## 8. Reproducción

```bash
cd codigo
python3 experimento.py --salida ../resultados
python3 figuras.py --resultados ../resultados --figuras ../figuras
python3 construir_paper.py --salida ..
```

Requiere Python 3 con NumPy, SciPy y Matplotlib, y `pdflatex` con booktabs, graphicx, caption, titlesec, lmodern y hyperref. El experimento tarda unos 90 segundos.

## 9. Referencias

[1] M. Pinedo. *Scheduling: Theory, Algorithms, and Systems*. 5.ª ed. Springer, 2016.
[2] L. Davis. Applying adaptive algorithms to epistatic domains. En *Proceedings of the 9th IJCAI*, 1985, pp. 162–164.
[3] S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2):65–70, 1979.
[4] D. E. Goldberg. *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley, 1989.
[5] R. Ruiz y T. Stützle. A simple and effective iterated greedy algorithm for the permutation flowshop scheduling problem. *European Journal of Operational Research*, 177(3):2033–2049, 2007.
