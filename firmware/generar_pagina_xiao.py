#!/usr/bin/env python3
"""
Genera pagina.h para clasificador_plagas_xiao.ino a partir de
firmware/pagina_xiao.html.

Le inserta los estilos de demo_web/index.html (donde dice /*ESTILO_COMUN*/),
para que la página de la placa y la de la computadora se vean igual, la
comprime con gzip y la escribe como un arreglo de bytes.

USO
    python -I firmware/generar_pagina_xiao.py [destino/pagina.h]

Por omisión escribe en firmware/clasificador_plagas_xiao/pagina.h.
"""
import gzip
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
FUENTE = RAIZ / 'firmware' / 'pagina_xiao.html'
ESTILOS = RAIZ / 'demo_web' / 'index.html'
DESTINO = RAIZ / 'firmware' / 'clasificador_plagas_xiao' / 'pagina.h'


def main():
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else DESTINO
    html = FUENTE.read_text(encoding='utf-8')
    estilo = re.search(r'<style>(.*?)</style>', ESTILOS.read_text(encoding='utf-8'), re.S).group(1)
    if '/*ESTILO_COMUN*/' not in html:
        sys.exit('pagina_xiao.html no tiene /*ESTILO_COMUN*/')
    html = html.replace('/*ESTILO_COMUN*/', estilo.strip('\n'))
    html = re.sub(r'<!--.*?-->', '', html, flags=re.S)          # comentarios fuera
    datos = gzip.compress(html.encode('utf-8'), compresslevel=9, mtime=0)

    filas = [', '.join(f'0x{b:02x}' for b in datos[i:i + 16]) for i in range(0, len(datos), 16)]
    texto = (
        '/* Generado por firmware/generar_pagina_xiao.py a partir de pagina_xiao.html.\n'
        ' * No editar a mano. */\n'
        '#pragma once\n'
        '#include <stdint.h>\n'
        '#include <stddef.h>\n\n'
        f'static const size_t PAGINA_GZ_LEN = {len(datos)};\n'
        'static const uint8_t PAGINA_GZ[] = {\n    ' + ',\n    '.join(filas) + '\n};\n')
    destino.write_text(texto, encoding='utf-8', newline='\n')
    print(f'{destino}: {len(html.encode("utf-8"))} bytes de HTML, {len(datos)} comprimidos')


if __name__ == '__main__':
    main()
