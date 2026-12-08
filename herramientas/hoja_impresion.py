#!/usr/bin/env python3
"""
================================================================================
 Generador de hoja imprimible para pruebas con cámara
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos

 QUÉ HACE
 Selecciona imágenes del conjunto de PRUEBA (las que el modelo nunca vio
 durante el entrenamiento), las coloca a tamaño físico controlado en hojas
 tamaño carta y genera un PDF listo para imprimir, junto con una tabla de
 respuestas.

 POR QUÉ ASÍ
   - Se usa el conjunto de prueba: cualquier otra selección daría una
     medición optimista, ya que el modelo vio esas imágenes al entrenar.
   - Cada imagen se imprime COMPLETA, con su fondo original. Recortar el
     fruto alteraría la composición que el modelo aprendió.
   - El orden se mezcla y la clase real NO aparece en la hoja: la prueba se
     realiza a ciegas y se compara después contra la tabla de respuestas.
   - Se incluye una tira de referencia de color para verificar que la
     impresora no desvíe los tonos, dado que la señal discriminante del
     modelo es cromática.

 USO
     pip install pillow pandas numpy
     python hoja_impresion.py --csv split_test.csv ^
            --base datos\\lemon_dataset ^
            --n 12

     Por omisión imprime dos imágenes de 11 cm por hoja. El objeto debe
     llenar el encuadre: a 7 cm el limón ocupaba ~35 % del cuadro y el F1
     se desploma.

 SALIDA
     hoja_pruebas.pdf        enviar a imprimir (SIN ajuste de escala)
     clave_respuestas.csv    qué es cada número, para calificar después
     registro_pruebas.csv    plantilla para anotar los resultados
================================================================================
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Carta: 21.59 x 27.94 cm
ANCHO_CM, ALTO_CM = 21.59, 27.94
MARGEN_CM = 1.4
COLS, FILAS = 1, 2


def cm(v, dpi):
    return int(round(v / 2.54 * dpi))


def fuente(px):
    for nombre in ('arial.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(nombre, px)
        except OSError:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
def marcas_corte(d, x, y, lado, largo, color=(150, 150, 150)):
    """Marcas en las esquinas, fuera del área de imagen, para cortar recto."""
    for dx, dy in ((0, 0), (lado, 0), (0, lado), (lado, lado)):
        px, py = x + dx, y + dy
        sx = -1 if dx == 0 else 1
        sy = -1 if dy == 0 else 1
        d.line([px, py, px + sx * largo, py], fill=color, width=2)
        d.line([px, py, px, py + sy * largo], fill=color, width=2)


def tira_referencia(pagina, d, x, y, ancho, alto, dpi):
    """Parches de referencia para verificar la reproducción de color."""
    parches = [
        ((255, 255, 255), 'blanco'),
        ((190, 190, 190), 'gris claro'),
        ((128, 128, 128), 'gris medio'),
        ((60, 60, 60),    'gris oscuro'),
        ((225, 200, 60),  'amarillo'),
        ((140, 100, 55),  'cafe'),
    ]
    f = fuente(max(11, int(dpi / 28)))
    ancho_p = ancho // len(parches)

    for i, (color, nombre) in enumerate(parches):
        px = x + i * ancho_p
        d.rectangle([px, y, px + ancho_p - 2, y + alto], fill=color,
                    outline=(120, 120, 120))
        d.text((px + 4, y + alto + 4), nombre, fill=(60, 60, 60), font=f)

    d.text((x, y - int(dpi / 18)),
           'Referencia de color: verifica que el amarillo y el cafe se '
           'impriman fieles', fill=(90, 90, 90), font=f)


# ---------------------------------------------------------------------------
def construir(seleccion, lado_cm, dpi):
    W, H = cm(ANCHO_CM, dpi), cm(ALTO_CM, dpi)
    M = cm(MARGEN_CM, dpi)
    L = cm(lado_cm, dpi)

    util_w = W - 2 * M
    util_h = H - 2 * M - cm(2.2, dpi)          # deja sitio al pie de página

    sep_x = (util_w - COLS * L) // max(1, COLS - 1) if COLS > 1 else 0
    sep_y = (util_h - FILAS * L) // max(1, FILAS - 1) if FILAS > 1 else 0

    if sep_x < 0 or sep_y < 0:
        # Máximo que cabe, truncado al milímetro para no pasarse
        lado_max = int(min(util_w // COLS, util_h // FILAS) / dpi * 25.4) / 10
        print(f'ERROR: con lado de {lado_cm} cm no caben {COLS}x{FILAS} '
              f'por hoja. Usa --lado {lado_max} o menos.')
        sys.exit(1)

    f_id = fuente(max(16, int(dpi / 16)))
    f_pie = fuente(max(11, int(dpi / 26)))

    paginas = []
    por_hoja = COLS * FILAS

    for inicio in range(0, len(seleccion), por_hoja):
        lote = seleccion[inicio:inicio + por_hoja]
        pag = Image.new('RGB', (W, H), (255, 255, 255))
        d = ImageDraw.Draw(pag)

        for k, item in enumerate(lote):
            c, r = k % COLS, k // COLS
            x = M + c * (L + sep_x)
            y = M + r * (L + sep_y)

            img = Image.open(item['ruta']).convert('RGB')
            pag.paste(img.resize((L, L), Image.LANCZOS), (x, y))

            d.rectangle([x, y, x + L, y + L], outline=(180, 180, 180), width=1)
            marcas_corte(d, x, y, L, cm(0.4, dpi))
            d.text((x, y - int(dpi / 12)), f"#{item['id']:02d}",
                   fill=(40, 40, 40), font=f_id)

        n_pag = len(paginas) + 1
        pie_y = H - M - cm(1.6, dpi)

        if n_pag == 1:
            tira_referencia(pag, d, M, pie_y, util_w, cm(0.9, dpi), dpi)
        else:
            d.text((M, pie_y), 'Imprimir sin ajuste de escala (100 %). '
                               'Papel mate.', fill=(90, 90, 90), font=f_pie)

        d.text((W - M - cm(3.2, dpi), H - M - cm(0.3, dpi)),
               f'hoja {n_pag}', fill=(150, 150, 150), font=f_pie)
        paginas.append(pag)

    return paginas


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='split_test.csv de Colab')
    ap.add_argument('--base', default=None,
                    help='Carpeta local del dataset (contiene good_quality '
                         'y bad_quality)')
    ap.add_argument('--n', type=int, default=12,
                    help='Imágenes totales, repartidas entre clases')
    ap.add_argument('--lado', type=float, default=11.0,
                    help='Lado de cada imagen impresa, en cm')
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--semilla', type=int, default=7,
                    help='Cambia la semilla para obtener otro juego distinto')
    ap.add_argument('--salida', default='hoja_pruebas.pdf')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.base:
        base = Path(args.base)
        df['ruta'] = df['ruta'].apply(
            lambda r: str(base / Path(r).parent.name / Path(r).name))

    faltantes = [r for r in df['ruta'] if not Path(r).exists()]
    if faltantes:
        print(f'ERROR: {len(faltantes)} rutas no existen. Ejemplo:')
        print('  ', faltantes[0])
        print('Usa --base para apuntar a la carpeta local del dataset.')
        sys.exit(1)

    # Selección balanceada entre clases
    por_clase = max(1, args.n // df['clase'].nunique())
    partes = [g.sample(min(len(g), por_clase), random_state=args.semilla)
              for _, g in df.groupby('clase')]
    sel = pd.concat(partes)

    # Mezcla: la prueba se hace a ciegas
    sel = sel.sample(frac=1, random_state=args.semilla).reset_index(drop=True)

    seleccion = [{'id': i + 1, 'ruta': r['ruta'], 'clase': r['clase'],
                  'archivo': Path(r['ruta']).name}
                 for i, r in sel.iterrows()]

    print(f'Imágenes seleccionadas: {len(seleccion)}')
    print(sel['clase'].value_counts().to_string())
    print()

    paginas = construir(seleccion, args.lado, args.dpi)
    paginas[0].save(args.salida, save_all=True,
                    append_images=paginas[1:], resolution=args.dpi)

    clave = pd.DataFrame([{'id': s['id'], 'clase_real': s['clase'],
                           'archivo': s['archivo']} for s in seleccion])
    clave.to_csv('clave_respuestas.csv', index=False)

    registro = clave[['id']].copy()
    registro['clase_real'] = ''          # se llena al calificar
    registro['prediccion'] = ''
    registro['confianza'] = ''
    registro['observaciones'] = ''
    registro.to_csv('registro_pruebas.csv', index=False)

    print(f'PDF generado : {args.salida}  ({len(paginas)} hoja(s))')
    print('Clave        : clave_respuestas.csv')
    print('Plantilla    : registro_pruebas.csv')
    print()
    print('INSTRUCCIONES')
    print('-' * 62)
    print('1. Imprime el PDF en papel MATE, con escala al 100 %.')
    print('   En el diálogo de impresión desactiva "ajustar a la página".')
    print('2. Verifica la tira de color de la primera hoja: el amarillo y el')
    print('   cafe deben verse fieles. Si salen desviados, el resultado de la')
    print('   prueba reflejará la impresora, no el modelo.')
    print('3. Anota el número al REVERSO de cada cuadro antes de recortarlo.')
    print('4. Recorta siguiendo las marcas de las esquinas.')
    print('5. Sin mirar la clave, muestra cada cuadro a la cámara y anota la')
    print('   predicción en registro_pruebas.csv.')
    print('6. Al terminar, compara contra clave_respuestas.csv y calcula')
    print('   cuántos acertó.')
    print()
    print('CONDICIONES: luz de dia indirecta, sin sol directo ni focos de')
    print('color. El cuadro impreso debe LLENAR el encuadre. Inclina la hoja')
    print('si aparecen reflejos. Usa previsualizar.py para encuadrar.')


if __name__ == '__main__':
    main()
