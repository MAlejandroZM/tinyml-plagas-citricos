#!/usr/bin/env python3
"""Exactitud, precisión, exhaustividad y F1 por categoría del modelo final.

Objetivo particular 5 de la tesina. Fuentes:
  - resultados/plagas/nb11/resultados_semillas.csv: matrices de
    prueba del modelo cuantizado con promedio de giros, 10 particiones.
  - resultados/plagas/placa/resultados_xiao_giros_modelo_orientacion_160_s42_*.csv: las
    45 imágenes de prueba de la semilla 42 clasificadas en la placa.

Uso: python -I herramientas/metricas_por_categoria.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent / 'resultados' / 'plagas'
CLASES = ['acaro_texas', 'minador', 'sana']


def metricas(m):
    vp = np.diag(m).astype(float)
    p = vp / m.sum(0)
    r = vp / m.sum(1)
    return vp.sum() / m.sum(), p, r, 2 * p * r / (p + r)


r = pd.read_csv(BASE / 'nb11' / 'resultados_semillas.csv')
for variante, columna in (('orientacion', 'matriz_test_limpia_tta'), ('base', 'matriz_test_limpia')):
    ms = [np.array(json.loads(x)) for x in r[r.variante == variante][columna]]
    res = [metricas(m) for m in ms]
    f = lambda k: np.array([x[k] for x in res])
    print(f'{variante} ({columna}), {len(ms)} particiones; suma de las matrices:\n{sum(ms)}')
    print(f'  exactitud {f(0).mean():.3f} ± {f(0).std(ddof=1):.3f}; F1 macro {f(3).mean(1).mean():.3f} ± {f(3).mean(1).std(ddof=1):.3f}')
    print(f'  precisión macro {f(1).mean(1).mean():.3f} ± {f(1).mean(1).std(ddof=1):.3f}; exhaustividad macro {f(2).mean(1).mean():.3f} ± {f(2).mean(1).std(ddof=1):.3f}')
    for i, c in enumerate(CLASES):
        print(f'  {c:12s} ' + '  '.join(f'{n} {f(k)[:, i].mean():.3f} ± {f(k)[:, i].std(ddof=1):.3f}'
                                        for n, k in (('precisión', 1), ('exhaustividad', 2), ('F1', 3))))
p = pd.read_csv(BASE / 'placa' / 'resultados_xiao_giros_modelo_orientacion_160_s42_int8_sin_reescalado.csv')
for giro in (0, 90, 180, 270):
    q = p[p.giro == giro]
    m = np.array([[((q.real == a) & (q.pred_xiao == b)).sum() for b in CLASES] for a in CLASES])
    ex, pr, re_, f1 = metricas(m)
    print(f'placa, giro {giro}: exactitud {ex:.3f}  precisión {pr.round(3)}  exhaustividad {re_.round(3)}  F1 {f1.round(3)}  macro {f1.mean():.3f}  matriz {m.tolist()}')
