#!/usr/bin/env python3
"""
================================================================================
 Validación del clasificador de plagas (CitrusUAT) en la XIAO ESP32-S3
================================================================================

 Envía las imágenes de prueba del notebook 08 a la placa, que corre
 validacion_plagas_xiao.ino, y compara su salida int8 con la del intérprete
 de TensorFlow Lite de la PC sobre exactamente los mismos bytes.

 El redimensionado es el del notebook 08 (tf.image.resize, bilineal sin
 suavizado), así que el resultado de la PC reproduce el de Colab y cualquier
 diferencia con la placa se debe a la inferencia en el microcontrolador.

 USO
     python -I validar_plagas_xiao.py --puerto COM9 ^
            --imagenes datos/imagenes_prueba ^
            --tflite modelos/plagas/modelo_orientacion_160_s42_int8.tflite

     --arena PSRAM obliga a poner la arena en la PSRAM (por omisión la placa
     intenta la SRAM interna). --verbose muestra el diálogo con la placa.

 Cerrar antes el Monitor Serial del IDE: solo un programa puede abrir el puerto.
================================================================================
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import serial

sys.modules["jax"] = None          # TF 2.21 falla al importar la jax instalada
import tensorflow as tf            # noqa: E402
sys.modules.pop("jax", None)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

CLASES = ["acaro_texas", "minador", "sana"]
VERBOSE = False


def log(msg):
    if VERBOSE:
        print(f'      [serial] {msg}')


def preparar(ruta, lado):
    """Bytes RGB de lado x lado, redimensionados como en el notebook 08."""
    img = tf.image.decode_image(tf.io.read_file(str(ruta)), channels=3, expand_animations=False)
    x = tf.image.resize(img, [lado, lado]).numpy()
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def leer_linea(ser, timeout=5.0):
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


def esperar(ser, prefijos, timeout=10.0):
    """Devuelve la primera línea que empiece con alguno de los prefijos."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        linea = leer_linea(ser, timeout=1.0)
        if not linea:
            continue
        log(f'<- {linea}')
        if linea.startswith('ERR'):
            raise RuntimeError(linea)
        if linea.startswith(prefijos):
            return linea
    raise TimeoutError(f'la placa no envió {prefijos}')


def saludar(ser, lado, intentos=15):
    for i in range(intentos):
        ser.reset_input_buffer()
        enviar_linea(ser, 'PING')
        try:
            p = esperar(ser, 'PONG', timeout=1.5).split(',')
        except TimeoutError:
            print(f'    intento {i + 1}/{intentos} sin respuesta...')
            continue
        if p[1] != 'p1':
            sys.exit(f'    Respondió "{",".join(p)}": carga validacion_plagas_xiao.ino')
        if int(p[2]) != lado:
            sys.exit(f'    La placa tiene el modelo de {p[2]}x{p[3]} y el .tflite es de {lado}x{lado}')
        print(f'    Placa detectada: entrada {p[2]}x{p[3]}, {p[4]} clases')
        return
    sys.exit('    La placa no respondió')


def clasificar(ser, pixeles):
    ser.reset_input_buffer()
    enviar_linea(ser, 'IMG')
    esperar(ser, 'GO', timeout=5)
    filas = [f.tobytes().hex().upper() for f in pixeles]
    for y, fila in enumerate(filas):
        enviar_linea(ser, fila)
        if y < len(filas) - 1:
            resp = leer_linea(ser, timeout=8.0)
            if resp != 'K':
                raise RuntimeError(f'confirmación inesperada en la fila {y}: {resp!r}')
    res = esperar(ser, 'RES,', timeout=30).split(',')
    perf = esperar(ser, 'PERF', timeout=5).split(',')[1:]
    return (res[2], int(res[4]), [int(v) for v in res[5:8]],
            {k: int(v) for k, v in (c.split('=') for c in perf)})


def main():
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True)
    ap.add_argument('--imagenes', required=True, help='imagenes_prueba/ del notebook 08')
    ap.add_argument('--tflite', required=True, help='el mismo modelo que lleva modelo.h')
    ap.add_argument('--tabla', default=None,
                    help='.npy de quitar_reescalado.py, si el modelo no tiene la capa de reescalado')
    ap.add_argument('--arena', choices=['SRAM', 'PSRAM'], default=None)
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--salida', default=None)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    VERBOSE = args.verbose

    interp = tf.lite.Interpreter(model_path=args.tflite)
    interp.allocate_tensors()
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    lado = int(ent['shape'][1])
    escala, cero = ent['quantization']
    tabla = np.load(args.tabla) if args.tabla else None
    salida = Path(args.salida or f'resultados_xiao_plagas_{lado}.csv')

    fotos = sorted((c, p) for c in CLASES for p in (Path(args.imagenes) / c).glob('*.jpg'))
    print(f'Imágenes de prueba: {len(fotos)}; modelo de {lado}x{lado}')

    print(f'Abriendo {args.puerto} ...')
    try:
        ser = serial.Serial(args.puerto, args.baud, timeout=0.1)
    except serial.SerialException as e:
        sys.exit(f'ERROR: {e}\n  ¿Está abierto el Monitor Serial del IDE?')
    time.sleep(2.0)
    saludar(ser, lado)
    if args.arena:
        enviar_linea(ser, f'ARENA,{args.arena}')
    enviar_linea(ser, 'PING')     # la respuesta a ARENA llega antes que el PONG
    t0 = time.time()
    info = ''
    while time.time() - t0 < 10:
        linea = leer_linea(ser, timeout=1.0)
        if linea.startswith('INFO,arena'):
            info = linea
        if linea.startswith('PONG'):
            break
    if info:
        print('   ', info)

    filas, perfs = [], []
    for k, (clase, ruta) in enumerate(fotos, 1):
        pix = preparar(ruta, lado)
        if tabla is not None:
            q = tabla[pix][None]
        else:
            q = np.clip(np.round(pix / escala + cero), -128, 127).astype(np.int8)[None]
        interp.set_tensor(ent['index'], q)
        interp.invoke()
        q_pc = interp.get_tensor(sal['index'])[0].astype(int).tolist()
        etiqueta, us, q_placa, perf = clasificar(ser, pix)
        perfs.append(perf)
        filas.append({'archivo': ruta.name, 'clase': clase, 'pred_placa': etiqueta,
                      'pred_pc': CLASES[int(np.argmax(q_pc))], 'us': us,
                      'q_placa': q_placa, 'q_pc': q_pc, 'int8_identica': q_placa == q_pc})
        marca = 'ok' if etiqueta == clase else 'ERROR'
        print(f'  [{k:2d}/{len(fotos)}] {ruta.name:24s} {clase:12s} -> {etiqueta:12s} '
              f'{us / 1000:7.1f} ms  {marca}{"" if q_placa == q_pc else "  (salida distinta a la PC)"}')

    ser.close()

    df = pd.DataFrame(filas)
    df.to_csv(salida, index=False)
    pd.DataFrame(perfs).to_csv(salida.with_name(salida.stem + '_perf.csv'), index=False)

    y, p_placa, p_pc = df.clase, df.pred_placa, df.pred_pc
    print('\n=== Resultado ===')
    print(f'Exactitud en la placa: {accuracy_score(y, p_placa):.4f}   F1 macro: '
          f'{f1_score(y, p_placa, average="macro"):.4f}   errores: {int((y != p_placa).sum())} de {len(df)}')
    print(f'Exactitud en la PC:    {accuracy_score(y, p_pc):.4f}   F1 macro: '
          f'{f1_score(y, p_pc, average="macro"):.4f}')
    print(f'Misma clase que la PC: {int((p_placa == p_pc).sum())} de {len(df)}; '
          f'salida int8 idéntica: {int(df.int8_identica.sum())} de {len(df)}')
    print('Matriz de confusión en la placa (filas = real):', CLASES)
    print(confusion_matrix(y, p_placa, labels=CLASES))
    estable = pd.DataFrame(perfs).iloc[3:]          # sin las tres primeras inferencias
    print(f'\nLatencia de inferencia (sin las tres primeras): {estable.total.mean() / 1000:.2f} ± '
          f'{estable.total.std() / 1000:.3f} ms')
    print('Tiempo por tipo de operación (ms; "entrada" es la conversión a int8, fuera del total):')
    for op, v in estable.drop(columns=['total']).mean().sort_values(ascending=False).items():
        print(f'  {op:20s} {v / 1000:8.2f}  {v / estable.total.mean():6.1%}')
    print(f'\nResultados en {salida}')


if __name__ == '__main__':
    main()
