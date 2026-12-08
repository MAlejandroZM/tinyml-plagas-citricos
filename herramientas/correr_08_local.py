"""Ejecuta 08_plagas_citrusuat.ipynb en la PC, sin Colab ni GPU.

La carpeta de datos es la que se descarga de Drive (MyDrive/citrusuat_plagas):
debe contener imagenes/ y nb08/particion.csv (o inventario.csv), de modo que el
notebook reutiliza las imágenes ya preparadas y no descarga el zip de Zenodo.
Los resultados quedan en <carpeta>/nb08_v2/. Si se interrumpe, al volver a
ejecutarlo retoma desde el último entrenamiento guardado.

Uso: python -I correr_08_local.py <carpeta citrusuat_plagas> [rapida]
     (rapida: una semilla y una época por fase, solo para probar)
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
assert (carpeta / "imagenes").is_dir(), f"No está {carpeta / 'imagenes'}"
os.environ["NB08_SALIDA"] = str(carpeta)
os.environ["NB08_COMPLETO"] = "0" if "rapida" in sys.argv[2:] else "1"

celdas = [c for c in json.loads((AQUI.parent / "notebooks" / "08_plagas_citrusuat.ipynb").read_text(encoding="utf-8"))["cells"]
          if c["cell_type"] == "code"]
espacio = {"__name__": "__main__"}
sys.modules["jax"] = None  # TF 2.21 falla al importar la jax instalada
for i, celda in enumerate(celdas):
    t0 = time.time()
    exec(compile("".join(celda["source"]), f"celda_{i}", "exec"), espacio)
    if i == 0:
        sys.modules.pop("jax", None)  # scipy.stats.wilcoxon la necesita importable
    print(f"[celda {i}: {time.time() - t0:.0f} s]", flush=True)
print("Resultados en", carpeta / "nb08_v2")
