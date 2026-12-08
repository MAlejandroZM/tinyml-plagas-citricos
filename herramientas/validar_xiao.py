#!/usr/bin/env python3
"""
================================================================================
 Validación del modelo desplegado en XIAO ESP32-S3 mediante entrada controlada
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos
 Versión:  v4 — protocolo de texto, línea por línea

 QUÉ HACE
 Envía las imágenes del conjunto de prueba a la placa por el puerto serial,
 recoge las predicciones del modelo cuantizado que corre en el
 microcontrolador y las compara contra las etiquetas reales.

 PARA QUÉ SIRVE
 Separa dos fuentes de error que de otro modo quedan mezcladas:
   - Si la precisión obtenida aquí coincide con la de Colab, el modelo
     desplegado funciona correctamente y los fallos en operación real
     provienen de la cadena de captura (óptica, iluminación, color).
   - Si es menor, el problema está en la conversión del modelo o en la
     inferencia dentro del microcontrolador.

 REQUISITOS
     pip install pyserial pillow numpy pandas scikit-learn

 USO
     python validar_xiao.py --puerto COM9 --csv split_test.csv ^
            --base "C:\\ruta\\lemon_dataset" --n 60

     Agrega --verbose para ver el diálogo completo con la placa.

 NOTA METODOLÓGICA
 El redimensionado se hace aquí con PIL (bilineal), mientras que en el
 entrenamiento se usó tf.image.resize. Ambos son bilineales pero difieren en
 el manejo de bordes, por lo que pueden haber discrepancias marginales. Se
 documenta para no atribuir a la placa una diferencia del preprocesado.
================================================================================
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import serial
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

LADO = 96
BYTES_FILA = LADO * 3          # 288
VERBOSE = False


def log(msg):
    if VERBOSE:
        print(f'      [serial] {msg}')


# ---------------------------------------------------------------------------
def cargar_filas_hex(ruta):
    """Devuelve 96 líneas de texto hexadecimal, una por fila de la imagen."""
    im = Image.open(ruta).convert('RGB').resize((LADO, LADO), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)          # (96, 96, 3)
    return [arr[y].tobytes().hex().upper() for y in range(LADO)]


# ---------------------------------------------------------------------------
def leer_linea(ser, timeout=5.0):
    """Lee una línea de texto. Devuelve '' si se agota el tiempo."""
    t0 = time.time()
    buf = bytearray()
    while time.time() - t0 < timeout:
        b = ser.read(1)
        if not b:
            continue
        if b == b'\n':
            return buf.decode('utf-8', errors='ignore').strip()
        if b != b'\r':
            buf.extend(b)
    return ''


def enviar_linea(ser, texto):
    ser.write((texto + '\n').encode('ascii'))
    ser.flush()


# ---------------------------------------------------------------------------
def saludar(ser, intentos=15):
    """Pregunta a la placa hasta que responda PONG.

    No depende del mensaje de arranque: la placa puede haber iniciado mucho
    antes de que este script abriera el puerto, en cuyo caso ese mensaje ya
    se perdió. Preguntar activamente funciona en cualquier momento.
    """
    for i in range(intentos):
        ser.reset_input_buffer()
        enviar_linea(ser, 'PING')

        t0 = time.time()
        while time.time() - t0 < 1.5:
            linea = leer_linea(ser, timeout=1.0)
            if not linea:
                continue
            log(f'<- {linea}')
            if linea.startswith('PONG'):
                p = linea.split(',')
                if len(p) >= 5:
                    print(f'    Placa detectada: versión {p[1]}, '
                          f'entrada {p[2]}x{p[3]}, {p[4]} clases')
                    return True
                print(f'    Respondió "{linea}": ese es otro firmware.')
                print('    Carga validacion_serial_xiao.ino en la placa.')
                return False
        print(f'    intento {i+1}/{intentos} sin respuesta...')
    return False


# ---------------------------------------------------------------------------
def clasificar(ser, filas_hex):
    """Envía una imagen fila por fila y devuelve (etiqueta, confianza, us)."""
    ser.reset_input_buffer()
    enviar_linea(ser, 'IMG')

    # La placa confirma que está lista para recibir
    t0 = time.time()
    while time.time() - t0 < 5:
        linea = leer_linea(ser, timeout=1.0)
        if linea == 'GO':
            break
        if linea.startswith('ERR'):
            raise RuntimeError(linea)
        if linea:
            log(f'<- (ignorado) {linea}')
    else:
        raise TimeoutError('la placa no envió GO')

    # Envío de las 96 filas; cada una se confirma con K, salvo la última
    for y, fila in enumerate(filas_hex):
        enviar_linea(ser, fila)

        if y == len(filas_hex) - 1:
            break                      # tras la última viene RES

        resp = leer_linea(ser, timeout=8.0)
        if resp == 'K':
            continue
        if resp.startswith('ERR'):
            raise RuntimeError(f'{resp} (fila {y})')
        raise RuntimeError(f'confirmación inesperada en fila {y}: {resp!r}')

    # Resultado de la inferencia
    t0 = time.time()
    while time.time() - t0 < 20:
        linea = leer_linea(ser, timeout=5.0)
        if not linea:
            continue
        log(f'<- {linea}')
        if linea.startswith('RES,'):
            p = linea.split(',')
            return p[2], float(p[3]), int(p[4])
        if linea.startswith('ERR'):
            raise RuntimeError(linea)
    raise TimeoutError('sin resultado de inferencia')


# ---------------------------------------------------------------------------
def main():
    global VERBOSE

    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True,
                    help='COM9 en Windows, /dev/ttyACM0 en Linux')
    ap.add_argument('--csv', required=True,
                    help='split_test.csv generado en Colab')
    ap.add_argument('--base', default=None,
                    help='Carpeta local del dataset (la que contiene '
                         'good_quality y bad_quality)')
    ap.add_argument('--n', type=int, default=0,
                    help='Número de imágenes, estratificado (0 = todas)')
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--salida', default='resultados_xiao.csv')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    VERBOSE = args.verbose

    # ---- Conjunto de prueba ----------------------------------------------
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

    if args.n > 0:
        por_clase = max(1, args.n // df['clase'].nunique())
        partes = [g.sample(min(len(g), por_clase), random_state=42)
                  for _, g in df.groupby('clase')]
        df = pd.concat(partes).reset_index(drop=True)

    print(f'Imágenes a enviar: {len(df)}')
    print(df['clase'].value_counts().to_string())
    print()

    # ---- Conexión --------------------------------------------------------
    print(f'Abriendo {args.puerto} ...')
    try:
        ser = serial.Serial(args.puerto, args.baud, timeout=0.1)
    except serial.SerialException as e:
        print(f'ERROR: {e}')
        print()
        print('Causas habituales:')
        print('  - El Monitor Serial de Arduino IDE está abierto: ciérralo.')
        print('  - Otra ventana de este script sigue corriendo.')
        print('  - El puerto cambió de número: revisa Herramientas > Puerto.')
        sys.exit(1)

    time.sleep(2.0)    # margen por si abrir el puerto reinicia la placa

    print('Estableciendo comunicación con la placa...')
    if not saludar(ser):
        print()
        print('La placa no respondió.')
        print('  1. Confirma que cargaste validacion_serial_xiao.ino (v4).')
        print('  2. Presiona el botón R de la XIAO y reintenta.')
        print('  3. Verifica que el Monitor Serial esté cerrado.')
        ser.close()
        sys.exit(1)
    print()

    # ---- Envío y clasificación -------------------------------------------
    filas = []
    fallos = 0
    t_inicio = time.time()

    for i, (_, row) in enumerate(df.iterrows(), 1):
        nombre = Path(row['ruta']).name
        try:
            hex_filas = cargar_filas_hex(row['ruta'])
            etiqueta, conf, t_us = clasificar(ser, hex_filas)
        except Exception as e:
            fallos += 1
            print(f'  [{i}/{len(df)}] FALLO {nombre}: {e}')
            if fallos >= 5 and len(filas) == 0:
                print()
                print('Cinco fallos consecutivos sin ningún éxito.')
                print('Ejecuta con --verbose para ver el diálogo completo.')
                ser.close()
                sys.exit(1)
            continue

        ok = (etiqueta == row['clase'])
        filas.append({
            'archivo': nombre,
            'real': row['clase'],
            'predicho': etiqueta,
            'confianza': conf,
            'us': t_us,
            'correcto': ok,
        })

        marca = 'OK ' if ok else 'ERR'
        print(f'  [{i}/{len(df)}] {marca} {nombre[:32]:<34} '
              f'{etiqueta:<13} {conf:.3f}  {t_us/1000:.0f} ms')

    ser.close()
    print()

    if not filas:
        print('No se obtuvo ninguna predicción.')
        sys.exit(1)

    # ---- Métricas --------------------------------------------------------
    res = pd.DataFrame(filas)
    res.to_csv(args.salida, index=False)

    y_true = res['real'].values
    y_pred = res['predicho'].values
    clases = sorted(set(list(y_true) + list(y_pred)))

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')

    print('=' * 68)
    print(' RESULTADO — modelo ejecutándose en XIAO ESP32-S3')
    print('=' * 68)
    print(classification_report(y_true, y_pred, digits=3, zero_division=0))
    print(f'Accuracy : {acc:.4f}')
    print(f'F1 macro : {f1:.4f}')
    print(f'Imágenes : {len(res)} procesadas, {fallos} fallidas')
    print()

    print('Matriz de confusión (filas = real, columnas = predicho)')
    cm = confusion_matrix(y_true, y_pred, labels=clases)
    print('            ' + ''.join(f'{c:>16}' for c in clases))
    for nom, fila in zip(clases, cm):
        print(f'{nom:>12}' + ''.join(f'{v:>16}' for v in fila))
    print()

    print('Latencia de inferencia medida en la placa')
    print(f'  media  : {res["us"].mean()/1000:.2f} ms')
    print(f'  mínimo : {res["us"].min()/1000:.2f} ms')
    print(f'  máximo : {res["us"].max()/1000:.2f} ms')
    if len(res) > 1:
        print(f'  desv.  : {res["us"].std()/1000:.2f} ms')
    print()

    print('Confianza media')
    aciertos = res[res['correcto']]
    if len(aciertos):
        print(f'  aciertos : {aciertos["confianza"].mean():.4f}')
    errores = res[~res['correcto']]
    if len(errores):
        print(f'  errores  : {errores["confianza"].mean():.4f}')
        print()
        print('Imágenes mal clasificadas:')
        for _, r in errores.iterrows():
            print(f'  {r["archivo"]:<34} real={r["real"]:<13} '
                  f'pred={r["predicho"]:<13} conf={r["confianza"]:.3f}')
    print()

    print(f'Tiempo total: {time.time()-t_inicio:.1f} s')
    print(f'Resultados guardados en: {args.salida}')
    print()
    print('-' * 68)
    print('Compara este F1 con el obtenido en Colab (0.9807 en prueba).')
    print('Si coinciden, el modelo desplegado es correcto y los fallos en')
    print('operación real provienen de la captura, no del modelo.')
    print('-' * 68)


if __name__ == '__main__':
    main()
