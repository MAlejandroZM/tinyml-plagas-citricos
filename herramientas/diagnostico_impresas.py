"""Diagnóstico de las pruebas con hojas impresas: corre varios modelos (una vista y
promedio de 4 giros) sobre las entradas de 160x160 que guardó la página
(capturas_tesis/configuraciones/*.png), para separar el efecto del modelo del de
la sesión (luz, colocación). La entrada guardada no depende del modelo, así que una
sola sesión de capturas sirve para evaluar cualquier modelo en la PC.
Uso: python -I diagnostico_impresas.py. Escribe capturas_tesis/diagnostico_impresas.csv."""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.modules["jax"] = None
import tensorflow as tf  # noqa: E402
sys.modules.pop("jax", None)

RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
CLASES = ["acaro_texas", "minador", "sana"]
P = RAIZ / 'citrusuat_local' / 'citrusuat_plagas'

capturas = []
for f in sorted((RAIZ / 'capturas_tesis' / 'configuraciones').glob('*.png')):
    m = re.search(r'hoja(\d+)', f.name)
    ronda = 'R1' if f.name.startswith('20261126') else 'R2'
    aj = re.search(r'_aj(\d)', f.name).group(1)
    giro = int(re.search(r'giro(\d+)', f.name).group(1)) // 90 if 'giro' in f.name else 0
    capturas.append((ronda, aj, giro, int(m.group(1)), np.asarray(Image.open(f).convert('RGB'))))

reales = {}
for r in csv.DictReader(open(RAIZ / 'capturas_tesis' / 'prueba_configuraciones.csv', encoding='utf-8')):
    reales[int(r['hoja_id'])] = r['clase_real']

modelos = [('nb08_v2 s42 (ronda 1)', P / 'nb08_v2/modelo_citrusuat_160_s42_int8.tflite'),
           ('nb09 base s42', P / 'nb09/modelo_base_160_s42_int8.tflite'),
           ('nb09 camara s42', P / 'nb09/modelo_camara_160_s42_int8.tflite'),
           ('nb10 base s42', P / 'nb10/modelo_base_160_s42_int8.tflite'),
           ('nb10 orientacion s42', P / 'nb10/modelo_orientacion_160_s42_int8.tflite'),
           ('nb10 completa s42', P / 'nb10/modelo_completa_160_s42_int8.tflite')]
for v in ('base', 'orientacion'):
    for s in (42, 7, 123, 2024, 11, 77, 505, 1337, 88, 360):
        modelos.append((f'nb11 {v} s{s}' + (' (ronda 2)' if (v, s) == ('orientacion', 42) else ''),
                        P / f'nb11/modelos/modelo_{v}_160_s{s}_int8.tflite'))


def salidas(ruta, imgs):
    it = tf.lite.Interpreter(model_path=str(ruta))
    it.allocate_tensors()
    ent, sal = it.get_input_details()[0], it.get_output_details()[0]
    e, z = ent['quantization']
    out = np.zeros((4, len(imgs), 3), np.int32)
    for k in range(4):
        for j, x in enumerate(imgs):
            q = np.clip(np.round(np.rot90(x.astype(np.float32), k) / e + z), -128, 127).astype(np.int8)[None]
            it.set_tensor(ent['index'], q)
            it.invoke()
            out[k, j] = it.get_tensor(sal['index'])[0]
    return out, sal['quantization']


imgs = [c[4] for c in capturas]
y = np.array([CLASES.index(reales[c[3]]) for c in capturas])
detalle = []
print(f"{'modelo':34s} {'vistas':>6s} | R1 aj0 (12): aciertos ácaro err>=.7 sinclas | R2 giro0 (12): aciertos ácaro err>=.7 sinclas")
for nombre, ruta in modelos:
    v, (esc, cero) = salidas(ruta, imgs)
    for modo, suma, n in (('1', v[0], 1), ('4', v.sum(0), 4)):
        prob = (suma - n * cero) * esc / n
        pred, conf = suma.argmax(1), prob.max(1)
        txt = []
        for ronda in ('R1', 'R2'):
            sel = np.array([c[0] == ronda and c[1] == '0' and c[2] == 0 for c in capturas])
            ok = (pred == y) & sel
            ac = ok & (y == 0)
            errs = (pred != y) & (conf >= 0.7) & sel
            sc = (conf < 0.7) & sel
            txt.append(f"{ok.sum():2d}  {ac.sum()}/4  {errs.sum():2d}  {sc.sum():2d}")
        print(f"{nombre:34s} {modo:>6s} |        {txt[0]}           |         {txt[1]}")
        for j, c in enumerate(capturas):
            detalle.append({'modelo': nombre, 'vistas': n, 'ronda': c[0], 'ajuste': c[1], 'giro': c[2] * 90,
                            'hoja': c[3], 'real': reales[c[3]], 'pred': CLASES[pred[j]],
                            **{f'p_{k}': round(float(prob[j, i]), 4) for i, k in enumerate(CLASES)}})
with open(RAIZ / 'capturas_tesis' / 'diagnostico_impresas.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(detalle[0]))
    w.writeheader()
    w.writerows(detalle)
