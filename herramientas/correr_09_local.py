"""Ejecuta 09_aumentacion_camara.ipynb en la PC, sin Colab ni GPU.

La carpeta de datos es la de citrusuat_plagas (ver correr_08_local.py): debe
contener imagenes/ y nb08_v2/particion.csv. Los resultados quedan en
<carpeta>/nb09/ y, si se interrumpe, retoma desde el último entrenamiento.

Uso: python -I correr_09_local.py <carpeta citrusuat_plagas> [rapida]
     (rapida: una semilla y una época por fase, en nb09_prueba/)
"""
import json
import os
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")

AQUI = pathlib.Path(__file__).resolve().parent
carpeta = pathlib.Path(sys.argv[1]).resolve()
assert (carpeta / "nb08_v2" / "particion.csv").exists(), f"No está {carpeta / 'nb08_v2' / 'particion.csv'}"
os.environ["NB09_DATOS"] = str(carpeta)
os.environ["NB09_COMPLETO"] = "0" if "rapida" in sys.argv[2:] else "1"

celdas = [c for c in json.loads((AQUI.parent / "notebooks" / "09_aumentacion_camara.ipynb").read_text(encoding="utf-8"))["cells"]
          if c["cell_type"] == "code"]
espacio = {"__name__": "__main__"}
sys.modules["jax"] = None  # TF 2.21 falla al importar la jax instalada
for i, celda in enumerate(celdas):
    t0 = time.time()
    exec(compile("".join(celda["source"]), f"celda_{i}", "exec"), espacio)
    if i == 0:
        sys.modules.pop("jax", None)  # scipy.stats.wilcoxon la necesita importable
    print(f"[celda {i}: {time.time() - t0:.0f} s]", flush=True)
