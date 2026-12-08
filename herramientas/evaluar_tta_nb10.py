#!/usr/bin/env python3
"""
Promedio de los cuatro giros (TTA) con los modelos int8 de la semilla 42 del
notebook 10, en validación y prueba, con las mismas 14 condiciones.

Con TTA, la placa clasifica la imagen girada 0, 90, 180 y 270° y promedia las
cuatro probabilidades. El conjunto de las cuatro vistas es el mismo para una
hoja y para esa hoja girada 90°, así que la respuesta no depende de cómo se
gire la hoja en pasos de 90° (por construcción, no por entrenamiento).

Informa por modelo, partición y condición:
  - F1 macro sin TTA (debe coincidir con resultados_semillas.csv, semilla 42),
  - F1 macro con TTA,
  - y, sin TTA, cuántas hojas dan la misma clase en los cuatro giros.

Uso: python -I evaluar_tta_nb10.py [carpeta citrusuat_plagas]
Escribe nb10/tta_s42.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score

sys.modules["jax"] = None          # TF 2.21 falla al importar la jax instalada
import tensorflow as tf            # noqa: E402
sys.modules.pop("jax", None)

CLASES = ["acaro_texas", "minador", "sana"]
TAM = 160
RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / 'citrusuat_local' / 'citrusuat_plagas'
RES = OUT / 'nb10'


# ---- Condiciones: copia literal de nb10_fuente.py ----
def a_uint8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)

def color_borde(x):
    b = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    return tuple(int(v) for v in np.median(b, axis=0))

def girar(x, ang):
    return np.asarray(Image.fromarray(a_uint8(x)).rotate(ang, resample=Image.BILINEAR,
                                                          fillcolor=color_borde(x))).astype(np.float32)

def escalar(x, f):
    lado = int(round(TAM * f))
    chica = Image.fromarray(a_uint8(x)).resize((lado, lado), Image.BILINEAR)
    lienzo = Image.new("RGB", (TAM, TAM), color_borde(x))
    lienzo.paste(chica, ((TAM - lado) // 2, (TAM - lado) // 2))
    return np.asarray(lienzo).astype(np.float32)

def desenfocar(x, r):
    return np.asarray(Image.fromarray(a_uint8(x)).filter(ImageFilter.GaussianBlur(r))).astype(np.float32)

def con_fondo(x, m, color):
    return np.where(m[..., None] > 0, x, np.array(color, np.float32)).astype(np.float32)

CONDICIONES = {
    "limpia":       lambda x, m, i: x,
    "giro_90":      lambda x, m, i: np.rot90(x, 1).copy(),
    "giro_180":     lambda x, m, i: np.rot90(x, 2).copy(),
    "giro_270":     lambda x, m, i: np.rot90(x, 3).copy(),
    "giro_45":      lambda x, m, i: girar(x, 45),
    "desenfoque_1": lambda x, m, i: desenfocar(x, 1),
    "desenfoque_2": lambda x, m, i: desenfocar(x, 2),
    "aclarado_20":  lambda x, m, i: x + (255 - x) * 0.20,
    "ruido_8":      lambda x, m, i: np.clip(x + np.random.default_rng(i).normal(0, 8, x.shape), 0, 255).astype(np.float32),
    "calido":       lambda x, m, i: np.clip(x * np.array([1.12, 1.0, 0.88], np.float32), 0, 255),
    "frio":         lambda x, m, i: np.clip(x * np.array([0.88, 1.0, 1.12], np.float32), 0, 255),
    "escala_75":    lambda x, m, i: escalar(x, 0.75),
    "fondo_blanco": lambda x, m, i: con_fondo(x, m, (235, 235, 235)),
    "fondo_cafe":   lambda x, m, i: con_fondo(x, m, (150, 110, 70)),
}


class Modelo:
    def __init__(self, ruta):
        self.interp = tf.lite.Interpreter(model_path=str(ruta))
        self.interp.allocate_tensors()
        self.ent = self.interp.get_input_details()[0]
        self.sal = self.interp.get_output_details()[0]

    def probs(self, x):
        """Probabilidades descuantizadas, igual que predecir_int8 del notebook."""
        escala, cero = self.ent["quantization"]
        q = np.clip(np.round(x / escala + cero), -128, 127).astype(np.int8)[None]
        self.interp.set_tensor(self.ent["index"], q)
        self.interp.invoke()
        s, c = self.sal["quantization"]
        return (self.interp.get_tensor(self.sal["index"])[0].astype(np.float32) - c) * s


def cargar(sub):
    imgs = []
    for a in sub.archivo:
        img = tf.image.decode_image(tf.io.read_file(str(OUT / 'imagenes' / a)), channels=3, expand_animations=False)
        imgs.append(tf.image.resize(img, [TAM, TAM]).numpy())
    return np.stack(imgs)


def main():
    df = pd.read_csv(OUT / 'nb08_v2' / 'particion.csv')
    m = np.load(RES / 'mascaras_160.npz')
    masc = np.stack([m[a.replace('/', '__')] for a in df.archivo]).astype(np.float32)
    df['i'] = np.arange(len(df))
    ref = pd.read_csv(RES / 'resultados_semillas.csv')
    filas = []
    for variante in ['base', 'orientacion', 'completa']:
        ruta = RES / f'modelo_{variante}_160_s42_int8.tflite'
        if not ruta.exists():
            continue
        mod = Modelo(ruta)
        r42 = ref[(ref.variante == variante) & (ref.semilla == 42)].iloc[0]
        for s in ['val', 'test']:
            sub = df[df.split_42 == s]
            y = sub.clase.map(CLASES.index).values
            imgs = cargar(sub)
            mk = masc[sub.i.values]
            for nombre, fn in CONDICIONES.items():
                # vistas[k][j] = probabilidades de la imagen j girada k·90° (tras la condición)
                vistas = np.zeros((4, len(imgs), 3), np.float32)
                for j, x in enumerate(imgs):
                    xc = fn(x, mk[j], j)
                    for k in range(4):
                        vistas[k, j] = mod.probs(np.ascontiguousarray(np.rot90(xc, k)))
                sin = vistas[0].argmax(1)
                con = vistas.mean(0).argmax(1)
                clases_giros = vistas.argmax(2)                      # (4, n)
                iguales = int((clases_giros == clases_giros[0]).all(0).sum())
                f1_ref = r42[f'f1_{s}_{nombre}']
                filas.append({'variante': variante, 'particion': s, 'condicion': nombre,
                              'f1_sin_tta': f1_score(y, sin, average='macro'),
                              'f1_ref_nb10': f1_ref,
                              'f1_tta': f1_score(y, con, average='macro'),
                              'aciertos_sin_tta': int((sin == y).sum()), 'aciertos_tta': int((con == y).sum()),
                              'n': len(y), 'misma_clase_4_giros': iguales})
                f = filas[-1]
                print(f"{variante:11s} {s:4s} {nombre:13s} sin TTA {f['f1_sin_tta']:.3f} (nb10 {f1_ref:.3f}) "
                      f"| TTA {f['f1_tta']:.3f} | aciertos {f['aciertos_sin_tta']}->{f['aciertos_tta']}/{len(y)} "
                      f"| misma clase en 4 giros {iguales}/{len(y)}", flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(RES / 'tta_s42.csv', index=False)
    camara = [c for c in CONDICIONES if not c.startswith('giro') and c != 'limpia']
    for s in ['val', 'test']:
        print(f"\n== {s}: F1 medio (sin TTA -> con TTA) ==")
        for v, g in t[t.particion == s].groupby('variante', sort=False):
            g = g.set_index('condicion')
            o = ['limpia', 'giro_90', 'giro_180', 'giro_270', 'giro_45']
            print(f"{v:11s} orientación {g.loc[o, 'f1_sin_tta'].mean():.3f} -> {g.loc[o, 'f1_tta'].mean():.3f} | "
                  f"cámara {g.loc[camara, 'f1_sin_tta'].mean():.3f} -> {g.loc[camara, 'f1_tta'].mean():.3f} | "
                  f"limpia {g.loc['limpia', 'f1_sin_tta']:.3f} -> {g.loc['limpia', 'f1_tta']:.3f} | "
                  f"peor giro sin TTA {g.loc[o, 'f1_sin_tta'].min():.3f}")
    print(f"\nEscrito {RES / 'tta_s42.csv'}")


if __name__ == '__main__':
    main()
