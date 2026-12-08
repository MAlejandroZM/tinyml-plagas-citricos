#!/usr/bin/env python3
"""
================================================================================
 Máscaras de hoja y fracción de «píxeles de hoja» (CitrusUAT preparado)
================================================================================

 1. Máscara de cada hoja, con el criterio del notebook 08 v2 (coincidencia de
    puntos SIFT): saturación > 60, apertura 5x5, componente mayor y contorno
    relleno, para incluir las minas y las manchas claras. La usa el notebook 10
    para cambiar el fondo durante el entrenamiento.

 2. Fracción de píxeles «de hoja» con el criterio que aplica la placa antes de
    clasificar (S > 60, 50° <= H <= 150°, V > 40, sobre la entrada de 160x160).
    Sirve para fijar el umbral por debajo del cual la placa responde «sin
    hoja» en lugar de forzar una de las tres clases.

 USO
     python -I mascaras_hojas.py <carpeta imagenes> <salida> [negativos...]

 Escribe en <salida>: mascaras_160.npz (clave = clase/archivo), hoja_fraccion.csv
 y hoja_contacto_mascaras.jpg (la máscara sobre cada imagen, para revisarla).
================================================================================
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

CLASES = ['acaro_texas', 'minador', 'sana']


def mascara_hoja(rgb):
    """Máscara binaria (uint8 0/1) de la hoja en una imagen RGB uint8."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] > 60).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m)
    mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (etiquetas == mayor).astype(np.uint8)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    relleno = np.zeros_like(m)
    cv2.drawContours(relleno, contornos, -1, 1, thickness=cv2.FILLED)
    return relleno


def fraccion_hoja(rgb160):
    """El criterio de la placa (OpenCV: H en 0-179, es decir, grados / 2).

    El tono va de 50 a 150°: el de las hojas del conjunto va de 46 a 92°
    (percentiles 1 y 99) y la cámara lo corre hacia el amarillo (40-58° en
    las capturas de la pantalla); con 35° pasaba la madera de un mueble."""
    hsv = cv2.cvtColor(rgb160, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int) * 2, hsv[..., 1], hsv[..., 2]
    return float(((s > 60) & (h >= 50) & (h <= 150) & (v > 40)).mean())


def a160(img):
    """Como el entrenamiento: bilineal de centros de píxel, sin suavizado."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'demo_web'))
    from servidor_demo import redimensionar_bilineal
    return redimensionar_bilineal(img, 160)


def main():
    carpeta, salida = Path(sys.argv[1]), Path(sys.argv[2])
    salida.mkdir(parents=True, exist_ok=True)
    mascaras, filas, miniaturas = {}, [], []
    for c in CLASES:
        for p in sorted((carpeta / c).glob('*.jpg')):
            rgb = np.asarray(Image.open(p).convert('RGB'))
            m640 = mascara_hoja(rgb)
            x160 = a160(rgb)
            m160 = cv2.resize(m640, (160, 160), interpolation=cv2.INTER_AREA if False else cv2.INTER_NEAREST)
            mascaras[f'{c}/{p.name}'] = m160
            filas.append({'clase': c, 'archivo': p.name, 'area_mascara': round(float(m160.mean()), 4),
                          'fraccion_hoja': round(fraccion_hoja(x160), 4)})
            vista = x160.copy()
            borde = cv2.dilate(m160, np.ones((3, 3), np.uint8)) - m160
            vista[borde > 0] = (255, 0, 255)
            vista[m160 == 0] = (vista[m160 == 0] * 0.35).astype(np.uint8)
            miniaturas.append((f'{c[:5]} {p.stem[-3:]}', vista))
    np.savez_compressed(salida / 'mascaras_160.npz', **{k.replace('/', '__'): v for k, v in mascaras.items()})
    with open(salida / 'hoja_fraccion.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    # Hoja de contacto: 20 columnas de 80 px
    cols, lado = 20, 80
    filas_img = (len(miniaturas) + cols - 1) // cols
    hoja = Image.new('RGB', (cols * lado, filas_img * (lado + 12)), 'white')
    d = ImageDraw.Draw(hoja)
    for i, (txt, v) in enumerate(miniaturas):
        x, y = (i % cols) * lado, (i // cols) * (lado + 12)
        hoja.paste(Image.fromarray(v).resize((lado, lado)), (x, y))
        d.text((x + 2, y + lado), txt, fill='black')
    hoja.save(salida / 'hoja_contacto_mascaras.jpg', quality=90)

    areas = np.array([f['area_mascara'] for f in filas])
    frac = np.array([f['fraccion_hoja'] for f in filas])
    print(f'Máscaras: área (fracción del cuadro) mín {areas.min():.3f}, p5 {np.percentile(areas, 5):.3f}, '
          f'mediana {np.median(areas):.3f}, máx {areas.max():.3f}')
    print(f'Píxeles de hoja (criterio de la placa): mín {frac.min():.3f}, p1 {np.percentile(frac, 1):.3f}, '
          f'p5 {np.percentile(frac, 5):.3f}, mediana {np.median(frac):.3f}')
    for c in CLASES:
        fc = np.array([f['fraccion_hoja'] for f in filas if f['clase'] == c])
        print(f'  {c:12s} mín {fc.min():.3f}  mediana {np.median(fc):.3f}')
    bajas = sorted(filas, key=lambda f: f['fraccion_hoja'])[:5]
    print('Las cinco con menos píxeles de hoja:', [(f['archivo'], f['fraccion_hoja']) for f in bajas])
    for neg in sys.argv[3:]:
        rgb = np.asarray(Image.open(neg).convert('RGB').resize((160, 160)))
        print(f'Negativo {Path(neg).name}: {fraccion_hoja(rgb):.3f}')


if __name__ == '__main__':
    main()
