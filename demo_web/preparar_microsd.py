#!/usr/bin/env python3
"""
Escribe las 45 imágenes de prueba en el formato que lee la XIAO desde la
microSD: /plagas/<clase>/<nombre>.rgb, 160x160 RGB crudo (76,800 bytes),
redimensionadas como en validar_plagas_xiao.py.

Es la alternativa al botón «Copiar a la microSD» de la página de la
computadora, para cuando la tarjeta se puede leer con un lector.

USO
    python -I demo_web/preparar_microsd.py E:\\        (la letra de la microSD)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import servidor_demo as sd  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    raiz = Path(sys.argv[1]) / 'plagas'
    ejemplos = sd.lista_ejemplos()
    if not ejemplos:
        sys.exit(f'No se encontraron las imágenes de prueba en {sd.EJEMPLOS}')
    for e in ejemplos:
        destino = raiz / e['clase'] / (Path(e['nombre']).stem + '.rgb')
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(sd.preparar_ejemplo(sd.EJEMPLOS / e['clase'] / e['nombre']).tobytes())
    print(f'{len(ejemplos)} imágenes en {raiz}')


if __name__ == '__main__':
    main()
