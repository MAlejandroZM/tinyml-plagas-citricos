"""Ejecuta 10_orientacion_robustez.ipynb en la PC, sin Colab ni GPU.

La carpeta de datos es la de citrusuat_plagas (ver correr_08_local.py): debe
contener imagenes/, nb08_v2/particion.csv y nb10/mascaras_160.npz (de
mascaras_hojas.py). Los resultados quedan en <carpeta>/nb10/ y, si se
interrumpe, retoma desde el último entrenamiento.

Uso: python -I correr_10_local.py <carpeta citrusuat_plagas> [rapida]
     (rapida: una semilla y una época por fase, en nb10_prueba/)

     python -I correr_10_local.py --crear     (solo genera el .ipynb desde nb10_fuente.py)
"""
import json
import os
import pathlib
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
NOTEBOOK = AQUI.parent / "notebooks" / "10_orientacion_robustez.ipynb"


def crear_notebook():
    """nb10_fuente.py (celdas separadas por «# %%») -> 10_orientacion_robustez.ipynb"""
    texto = (AQUI / "nb10_fuente.py").read_text(encoding="utf-8")
    celdas = []
    for bloque in texto.split("# %%")[1:]:
        cabecera, _, cuerpo = bloque.partition("\n")
        cuerpo = cuerpo.strip("\n")
        if "[markdown]" in cabecera:
            lineas = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in cuerpo.splitlines()]
            celdas.append({"cell_type": "markdown", "metadata": {},
                           "source": [l + "\n" for l in lineas[:-1]] + lineas[-1:]})
        else:
            lineas = cuerpo.splitlines()
            celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": [l + "\n" for l in lineas[:-1]] + lineas[-1:]})
    nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                       "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{NOTEBOOK.name}: {len(celdas)} celdas")


def main():
    if sys.argv[1:] == ["--crear"]:
        crear_notebook()
        return
    import matplotlib
    matplotlib.use("Agg")
    carpeta = pathlib.Path(sys.argv[1]).resolve()
    for f in ("nb08_v2/particion.csv", "nb10/mascaras_160.npz"):
        assert (carpeta / f).exists(), f"No está {carpeta / f}"
    os.environ["NB10_DATOS"] = str(carpeta)
    os.environ["NB10_COMPLETO"] = "0" if "rapida" in sys.argv[2:] else "1"
    crear_notebook()
    celdas = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    espacio = {"__name__": "__main__"}
    sys.modules["jax"] = None  # TF 2.21 falla al importar la jax instalada
    for i, celda in enumerate(celdas):
        t0 = time.time()
        exec(compile("".join(celda["source"]), f"celda_{i}", "exec"), espacio)
        if i == 0:
            sys.modules.pop("jax", None)  # scipy.stats.wilcoxon la necesita importable
        print(f"[celda {i}: {time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
