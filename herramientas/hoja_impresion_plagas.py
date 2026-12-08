#!/usr/bin/env python3
"""
================================================================================
 Hoja imprimible para comparar las configuraciones de la cámara (plagas)
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos

 QUÉ HACE
 Igual que hoja_impresion.py para los limones: toma imágenes del conjunto de
 PRUEBA de CitrusUAT (las 45 del notebook 08, que el modelo nunca vio), las
 coloca a tamaño físico controlado en hojas tamaño carta y genera un PDF
 listo para imprimir y la clave de respuestas.

 POR QUÉ ASÍ
   - Pocas imágenes (4 por clase, 12 en 6 hojas), elegidas al azar con
     semilla fija dentro de cada clase: elegirlas a mano, o por cómo las
     clasifica la placa, sería seleccionar sobre el resultado.
   - Cada imagen se imprime COMPLETA, con su fondo gris: es la composición
     que el modelo aprendió (hoja centrada en un cuadro de 640x640).
   - Solo llevan un número; la clase está en la clave. La página de la
     computadora la usa para calificar (demo_web, «Comparar ajustes»).
   - Tira de referencia de color con verdes, para notar si la impresora
     desvía los tonos de la hoja.

 USO
     python -I hoja_impresion_plagas.py            (12 imágenes de 11 cm)
     python -I hoja_impresion_plagas.py --por-clase 3 --semilla 8

 SALIDA (carpeta datos/pruebas_impresas/)
     hoja_plagas.pdf          imprimir SIN ajuste de escala (100 %), papel mate
     clave_hoja_plagas.csv    número, clase real y archivo de cada imagen
================================================================================
"""

import argparse
import csv
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
EJEMPLOS = RAIZ / 'datos' / 'imagenes_prueba'
SALIDA = RAIZ / 'datos' / 'pruebas_impresas'
CLASES = ['acaro_texas', 'minador', 'sana']

ANCHO_CM, ALTO_CM = 21.59, 27.94      # carta
MARGEN_CM = 1.4


def cm(v, dpi):
    return int(round(v / 2.54 * dpi))


def fuente(px):
    for nombre in ('arial.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(nombre, px)
        except OSError:
            continue
    return ImageFont.load_default()


def marcas_corte(d, x, y, lado, largo, color=(150, 150, 150)):
    """Marcas en las esquinas, fuera del área de imagen, para cortar recto."""
    for dx, dy in ((0, 0), (lado, 0), (0, lado), (lado, lado)):
        px, py = x + dx, y + dy
        sx = -1 if dx == 0 else 1
        sy = -1 if dy == 0 else 1
        d.line([px, py, px + sx * largo, py], fill=color, width=2)
        d.line([px, py, px, py + sy * largo], fill=color, width=2)


def tira_referencia(d, x, y, ancho, alto, dpi):
    """Parches para verificar que la impresora reproduce los tonos de la hoja."""
    parches = [((255, 255, 255), 'blanco'), ((128, 128, 128), 'gris medio'),
               ((60, 60, 60), 'gris oscuro'), ((70, 120, 40), 'verde hoja'),
               ((150, 185, 80), 'verde claro'), ((215, 200, 90), 'amarillo'),
               ((150, 110, 60), 'bronceado')]
    f = fuente(max(11, int(dpi / 28)))
    ancho_p = ancho // len(parches)
    for i, (color, nombre) in enumerate(parches):
        px = x + i * ancho_p
        d.rectangle([px, y, px + ancho_p - 2, y + alto], fill=color, outline=(120, 120, 120))
        d.text((px + 4, y + alto + 4), nombre, fill=(60, 60, 60), font=f)
    d.text((x, y - int(dpi / 18)), 'Referencia de color: los verdes y el gris deben verse como en la pantalla',
           fill=(90, 90, 90), font=f)


def construir(seleccion, lado_cm, dpi):
    W, H = cm(ANCHO_CM, dpi), cm(ALTO_CM, dpi)
    M, L = cm(MARGEN_CM, dpi), cm(lado_cm, dpi)
    util_w = W - 2 * M
    util_h = H - 2 * M - cm(2.2, dpi)          # sitio para el pie de página
    sep_y = util_h - 2 * L
    if sep_y < cm(0.8, dpi):
        sys.exit(f'Con {lado_cm} cm no caben dos imágenes por hoja; usa --lado 11 o menos.')
    f_id = fuente(max(16, int(dpi / 14)))
    f_pie = fuente(max(11, int(dpi / 26)))
    paginas = []
    for inicio in range(0, len(seleccion), 2):
        pag = Image.new('RGB', (W, H), (255, 255, 255))
        d = ImageDraw.Draw(pag)
        for k, item in enumerate(seleccion[inicio:inicio + 2]):
            x = (W - L) // 2
            y = M + k * (L + sep_y)
            img = Image.open(item['ruta']).convert('RGB')
            pag.paste(img.resize((L, L), Image.LANCZOS), (x, y))
            marcas_corte(d, x, y, L, cm(0.4, dpi))
            d.text((x - cm(2.6, dpi), y + L // 2 - int(dpi / 14)), f"#{item['id']:02d}",
                   fill=(40, 40, 40), font=f_id)
        n_pag = len(paginas) + 1
        pie_y = H - M - cm(1.6, dpi)
        if n_pag == 1:
            tira_referencia(d, M, pie_y, util_w, cm(0.9, dpi), dpi)
        else:
            d.text((M, pie_y), 'Imprimir sin ajuste de escala (100 %), en papel mate. '
                               f'Cada imagen mide {lado_cm:g} cm por lado.', fill=(90, 90, 90), font=f_pie)
        d.text((W - M - cm(3.2, dpi), H - M - cm(0.3, dpi)), f'hoja {n_pag}', fill=(150, 150, 150), font=f_pie)
        paginas.append(pag)
    return paginas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--por-clase', type=int, default=4)
    ap.add_argument('--lado', type=float, default=11.0, help='lado de cada imagen impresa, en cm')
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--semilla', type=int, default=7, help='otra semilla da otro juego de imágenes')
    args = ap.parse_args()

    rng = random.Random(args.semilla)
    sel = []
    for c in CLASES:
        fotos = sorted((EJEMPLOS / c).glob('*.jpg'))
        if len(fotos) < args.por_clase:
            sys.exit(f'Faltan imágenes de prueba en {EJEMPLOS / c}')
        sel += [(c, p) for p in rng.sample(fotos, args.por_clase)]
    rng.shuffle(sel)                                  # a ciegas: el número no delata la clase
    seleccion = [{'id': i + 1, 'clase': c, 'ruta': p, 'archivo': p.name} for i, (c, p) in enumerate(sel)]

    SALIDA.mkdir(exist_ok=True)
    paginas = construir(seleccion, args.lado, args.dpi)
    pdf = SALIDA / 'hoja_plagas.pdf'
    paginas[0].save(pdf, save_all=True, append_images=paginas[1:], resolution=args.dpi, quality=95)
    with open(SALIDA / 'clave_hoja_plagas.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'clase_real', 'archivo'])
        for s in seleccion:
            w.writerow([s['id'], s['clase'], s['archivo']])

    print(f'{len(seleccion)} imágenes en {len(paginas)} hojas: {pdf}')
    print(f'Clave: {SALIDA / "clave_hoja_plagas.csv"}')


if __name__ == '__main__':
    main()
