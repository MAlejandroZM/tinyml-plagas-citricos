"""Ejecuta 06_duplicados_plagas.ipynb en la PC, sin Colab.

Lee las celdas de código del notebook y sustituye solo lo propio de Colab:
rutas de /content, el montaje de Drive y la descarga con !wget. En Windows,
glob devuelve rutas con barra invertida, que cambian el orden de sorted() y,
con él, la partición; por eso las rutas se convierten a barras normales antes
de ordenarlas. La huella sha256 del notebook confirma que la partición de
prueba es idéntica a la de Colab.

Uso: python -I correr_06_local.py   (escribe en naranjo_local/, ignorado por git)
"""
import json
import pathlib
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import scipy.fft  # noqa: F401  se importa antes de bloquear jax
sys.modules["jax"] = None  # TF 2.21 falla al importar la jax instalada

AQUI = pathlib.Path(__file__).resolve().parent
BASE = (AQUI.parent / "naranjo_local").as_posix()
pathlib.Path(BASE).mkdir(exist_ok=True)


def descargar(url, destino):
    def progreso(bloques, tam_bloque, total):
        hecho = bloques * tam_bloque
        if bloques % 4000 == 0:
            print(f"  descargados {hecho / 1e9:.2f} GB"
                  + (f" de {total / 1e9:.2f}" if total > 0 else ""), flush=True)
    t0 = time.time()
    urllib.request.urlretrieve(url, destino + ".parcial", progreso)
    pathlib.Path(destino + ".parcial").rename(destino)
    print(f"Descarga terminada en {(time.time() - t0) / 60:.1f} min", flush=True)


SUSTITUCIONES = {
    2: [('RAW_DIR = "/content/raw"', f'RAW_DIR = "{BASE}/raw"')],
    5: [('ZIP_PATH = "/content/dataset.zip"', f'ZIP_PATH = "{BASE}/dataset.zip"'),
        ('!wget -q --show-progress -O {ZIP_PATH} "{URL}"', 'descargar(URL, ZIP_PATH)')],
    6: [('"/content/_zips"', f'"{BASE}/_zips"'),
        ('for ruta in glob.glob(f"{RAW_DIR}/**/*", recursive=True):',
         'for ruta in glob.glob(f"{RAW_DIR}/**/*", recursive=True):\n'
         '    ruta = ruta.replace(chr(92), "/")'),
        ('c = clase_de(os.path.relpath(ruta, RAW_DIR))',
         'c = clase_de(os.path.relpath(ruta, RAW_DIR).replace(chr(92), "/"))')],
}
# La celda 3 monta Drive; aquí los resultados van a una carpeta local
REEMPLAZO_CELDA = {
    3: f'OUT = pathlib.Path("{BASE}/resultados")\nOUT.mkdir(exist_ok=True)\n'
       'print("Resultados en", OUT)',
}

nb = json.loads((AQUI.parent / "notebooks" / "06_duplicados_plagas.ipynb").read_text(encoding="utf-8"))
espacio = {"descargar": descargar, "__name__": "__main__"}
for i, celda in enumerate(nb["cells"]):
    if celda["cell_type"] != "code":
        continue
    codigo = REEMPLAZO_CELDA.get(i, "".join(celda["source"]))
    for viejo, nuevo in SUSTITUCIONES.get(i, []):
        assert codigo.count(viejo) == 1, f"celda {i}: no se encontró {viejo!r}"
        codigo = codigo.replace(viejo, nuevo)
    assert "!" not in [l.strip()[:1] for l in codigo.splitlines()], f"celda {i}: comando de Colab"
    print(f"\n===== celda {i} =====", flush=True)
    t0 = time.time()
    exec(compile(codigo, f"celda_{i}", "exec"), espacio)
    print(f"[celda {i}: {time.time() - t0:.0f} s]", flush=True)
