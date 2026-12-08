#!/usr/bin/env python3
"""
================================================================================
 Desglose del tiempo de inferencia por tipo de kernel en XIAO ESP32-S3
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos

 QUÉ HACE
 Envía UNA imagen a la placa con el mismo protocolo que validar_xiao.py,
 lee la línea RES y la línea PERF que la sigue, e imprime cuánto tiempo
 tomó cada tipo de operación (Conv2D, MUL, ADD, pooling, etc.).

 La latencia no depende del contenido de la imagen, así que por omisión se
 envía una imagen gris sintética. Con --imagen se puede usar una real.

 REQUISITOS
     Los mismos que validar_xiao.py (este script reutiliza sus funciones).
     En la placa: validacion_serial_xiao.ino con la línea PERF.

 USO
     python perf_xiao.py --puerto COM9
     python perf_xiao.py --puerto COM9 --imagen "C:\\ruta\\foto.jpg"
================================================================================
"""

import argparse
import sys
import time

import serial

from validar_xiao import (BYTES_FILA, LADO, cargar_filas_hex, clasificar,
                          leer_linea, saludar)

# Orden y nombre con que se muestran los contadores de la línea PERF
KERNELS = [
    ('conv', 'Conv2D'),
    ('mul', 'MUL (BatchNorm)'),
    ('add', 'ADD (BatchNorm)'),
    ('pool', 'MaxPool'),
    ('fc', 'FullyConnected'),
    ('softmax', 'Softmax'),
]


# ---------------------------------------------------------------------------
def leer_perf(ser, timeout=3.0):
    """Lee la línea PERF que la placa envía justo después de RES."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        linea = leer_linea(ser, timeout=1.0)
        if linea.startswith('PERF,'):
            return linea, {k: int(v) for k, v in
                           (campo.split('=') for campo in linea.split(',')[1:])}
    return None, None


def mostrar_desglose(perf):
    total = perf['total']

    def fila(nombre, us):
        print(f'  {nombre:<34} {us/1000:>9.2f} ms  {100*us/total:>6.1f} %')

    print('Desglose de una inferencia (medido en la placa)')
    print('-' * 60)
    for clave, nombre in KERNELS:
        fila(nombre, perf[clave])

    suma_kernels = sum(perf[clave] for clave, _ in KERNELS)
    fila('Resto de la red (MEAN, intérprete)', perf['nn'] - suma_kernels)
    fila('Preprocesado (DSP)', perf['dsp'])
    fila('Otros dentro de run_classifier', total - perf['nn'] - perf['dsp'])
    print('-' * 60)
    fila('TOTAL run_classifier', total)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True,
                    help='COM9 en Windows, /dev/ttyACM0 en Linux')
    ap.add_argument('--imagen', default=None,
                    help='Imagen a enviar (por omisión, gris sintética)')
    ap.add_argument('--baud', type=int, default=921600)
    args = ap.parse_args()

    if args.imagen:
        filas = cargar_filas_hex(args.imagen)
    else:
        filas = ['80' * BYTES_FILA] * LADO

    print(f'Abriendo {args.puerto} ...')
    try:
        ser = serial.Serial(args.puerto, args.baud, timeout=0.1)
    except serial.SerialException as e:
        print(f'ERROR: {e}')
        print('¿Está abierto el Monitor Serial de Arduino IDE? Ciérralo.')
        sys.exit(1)

    time.sleep(2.0)    # margen por si abrir el puerto reinicia la placa

    if not saludar(ser):
        print('La placa no respondió. Presiona el botón R y reintenta.')
        ser.close()
        sys.exit(1)

    etiqueta, conf, t_us = clasificar(ser, filas)
    linea, perf = leer_perf(ser)
    ser.close()

    print(f'    Resultado: {etiqueta} ({conf:.3f}), {t_us/1000:.2f} ms')
    print()

    if perf is None:
        print('La placa no envió la línea PERF.')
        print('Carga la versión de validacion_serial_xiao.ino que la incluye.')
        sys.exit(1)

    print(linea)
    print()
    mostrar_desglose(perf)


if __name__ == '__main__':
    main()
