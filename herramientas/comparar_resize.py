"""Evalúa los .tflite int8 sobre las 312 de prueba con dos redimensionados:
tf.image.resize (el de Colab) y PIL BILINEAR (el de validar_xiao.py).
Si PIL reproduce los errores de la placa, la brecha Colab-placa es del
redimensionado y no del firmware."""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.modules["jax"] = None          # jax instalado no es compatible con numpy 1.26
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

PROY = Path(__file__).resolve().parent.parent   # raíz del repositorio
BASE = PROY / "datos" / "lemon_dataset"
CLASES = ["bad_quality", "good_quality"]
MODELOS = {"baseline_cnn": Path(sys.argv[1]), "cnn_bnfus": Path(sys.argv[2])}
PLACA = {"baseline_cnn": PROY / "resultados" / "limon" / "resultados_xiao.csv",
         "cnn_bnfus": PROY / "resultados" / "limon" / "resultados_xiao_bnfus.csv"}

df = pd.read_csv(PROY / "datos" / "split_test.csv")
df["ruta"] = [str(BASE / Path(r).parent.name / Path(r).name) for r in df["ruta"]]

def img_tf(ruta):
    im = tf.image.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
    return tf.image.resize(im, [96, 96]).numpy() / 255.0

def img_pil(ruta):
    im = Image.open(ruta).convert("RGB").resize((96, 96), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0

for nombre, ruta in MODELOS.items():
    it = tf.lite.Interpreter(model_path=str(ruta)); it.allocate_tensors()
    ent, sal = it.get_input_details()[0], it.get_output_details()[0]
    esc, zp = ent["quantization"]
    placa = pd.read_csv(PLACA[nombre]).set_index("archivo")
    for metodo, cargar in [("tf.image.resize", img_tf), ("PIL BILINEAR", img_pil)]:
        pred = []
        for r in df["ruta"]:
            q = np.clip(np.round(cargar(r) / esc + zp), -128, 127).astype(np.int8)
            it.set_tensor(ent["index"], q[None]); it.invoke()
            pred.append(CLASES[int(it.get_tensor(sal["index"])[0].argmax())])
        d = df.assign(pred=pred, archivo=[Path(r).name for r in df["ruta"]])
        err = set(d.loc[d["pred"] != d["clase"], "archivo"])
        coincide = (d.set_index("archivo")["pred"] == placa["predicho"]).mean()
        print(f"{nombre:13s} {metodo:16s} errores={len(err):2d}  "
              f"coincide con la placa en {coincide*100:.1f} % de las predicciones")
