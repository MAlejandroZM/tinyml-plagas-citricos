#!/usr/bin/env python3
"""
Umbral de confianza con y sin promedio de giros, con los 20 modelos del
notebook 11 (base y orientacion, 10 semillas).

La placa responde «sin clasificar» cuando la probabilidad de la clase más
probable es menor que 0.70. Al promediar cuatro vistas que no coinciden, esa
probabilidad baja, así que el promedio puede convertir aciertos en «sin
clasificar». El F1 del notebook 11 cuenta la clase más probable sin umbral;
este script informa, por variante y partición (imagen limpia):
  - aciertos, «sin clasificar» y errores con confianza >= 0.70 (los que la
    placa daría como respuesta equivocada), sin y con promedio,
  - media ± desviación entre semillas.

Uso: python -I confianza_tta_nb11.py [carpeta citrusuat_plagas]
Escribe nb11/confianza_tta.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.modules["jax"] = None          # TF 2.21 falla al importar la jax instalada
import tensorflow as tf            # noqa: E402
sys.modules.pop("jax", None)

CLASES = ["acaro_texas", "minador", "sana"]
TAM, UMBRAL = 160, 0.70
RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / 'citrusuat_local' / 'citrusuat_plagas'
RES = OUT / 'nb11'


def cargar(sub):
    return np.stack([tf.image.resize(tf.image.decode_image(tf.io.read_file(str(OUT / 'imagenes' / a)), channels=3,
                                                           expand_animations=False), [TAM, TAM]).numpy()
                     for a in sub.archivo])


def vistas(ruta, imgs):
    """(4, n, 3) salida int8 de cada imagen girada k·90°, y la cuantización de la salida."""
    it = tf.lite.Interpreter(model_path=str(ruta))
    it.allocate_tensors()
    ent, sal = it.get_input_details()[0], it.get_output_details()[0]
    e_esc, e_cero = ent['quantization']
    out = np.zeros((4, len(imgs), 3), np.int32)
    for k in range(4):
        for j, x in enumerate(imgs):
            q = np.clip(np.round(np.rot90(x, k) / e_esc + e_cero), -128, 127).astype(np.int8)[None]
            it.set_tensor(ent['index'], q)
            it.invoke()
            out[k, j] = it.get_tensor(sal['index'])[0]
    return out, sal['quantization']


def main():
    df = pd.read_csv(OUT / 'nb08_v2' / 'particion.csv')
    semillas = sorted({int(p.stem.split('_s')[1].split('_')[0]) for p in (RES / 'modelos').glob('*.tflite')})
    filas = []
    for semilla in semillas:
        for s in ('val', 'test'):
            sub = df[df[f'split_{semilla}'] == s]
            y = sub.clase.map(CLASES.index).values
            imgs = cargar(sub)
            for variante in ('base', 'orientacion'):
                ruta = RES / 'modelos' / f'modelo_{variante}_160_s{semilla}_int8.tflite'
                if not ruta.exists():
                    continue
                v, (escala, cero) = vistas(ruta, imgs)
                for modo, suma, n in (('una vista', v[0], 1), ('promedio de 4 giros', v.sum(0), 4)):
                    prob = (suma - n * cero) * escala / n
                    pred, conf = suma.argmax(1), prob.max(1)
                    seguro = conf >= UMBRAL
                    filas.append({'semilla': semilla, 'particion': s, 'variante': variante, 'modo': modo,
                                  'n': len(y), 'aciertos': int((pred == y).sum()),
                                  'aciertos_seguros': int(((pred == y) & seguro).sum()),
                                  'sin_clasificar': int((~seguro).sum()),
                                  'errores_seguros': int(((pred != y) & seguro).sum()),
                                  'conf_media_aciertos': float(conf[pred == y].mean()) if (pred == y).any() else np.nan})
        print(f'semilla {semilla} lista', flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(RES / 'confianza_tta.csv', index=False)
    pd.set_option('display.width', 200)
    cols = ['aciertos', 'aciertos_seguros', 'sin_clasificar', 'errores_seguros', 'conf_media_aciertos']
    print(t.groupby(['particion', 'variante', 'modo'])[cols].agg(['mean', 'std']).round(2).to_string())
    print(f"\nEscrito {RES / 'confianza_tta.csv'} (de 45 imágenes por partición y semilla)")


if __name__ == '__main__':
    main()
