#!/usr/bin/env python3
"""
================================================================================
 Validación en la XIAO del clasificador de plagas con las hojas giradas
================================================================================

 Envía las 45 imágenes de prueba del notebook 08, giradas 0, 90, 180 y 270°, a
 la placa que corre clasificador_plagas_xiao.ino (comando IMG, la misma ruta
 que usa la página de la computadora) y compara la clase y las
 probabilidades de la placa con las del intérprete de TensorFlow Lite de la PC
 sobre exactamente los mismos bytes.

 Las entradas son las de validar_plagas_xiao.py (tf.image.resize sobre el JPEG
 decodificado por TensorFlow), guardadas por servidor_demo.py en
 datos/entradas_prueba_160_tf.npz.

 Si la placa promedia los cuatro giros (INFO con tta=1, campo «vistas» = 4 en
 la línea CSV), la PC hace lo mismo: suma las salidas int8 de las cuatro vistas
 y toma la clase de mayor suma. La PC informa además la clase de una sola vista
 (sin promediar), para ver qué aporta el promedio. Con el promedio, cada hoja
 debe dar la misma clase en los cuatro giros (columna «misma clase en 4 giros»).

 USO
     python -I validar_giros_xiao.py --puerto COM9 ^
            --tflite modelos/plagas/modelo_orientacion_160_s42_int8_sin_reescalado.tflite

     La tabla de entrada (.npy) se busca junto al .tflite. Cerrar antes el
     Monitor Serial y la página de la computadora: solo un programa puede
     abrir el puerto.
================================================================================
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import serial

sys.modules["jax"] = None          # TF 2.21 falla al importar la jax instalada
import tensorflow as tf            # noqa: E402
sys.modules.pop("jax", None)

CLASES = ["acaro_texas", "minador", "sana"]
RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
CACHE = RAIZ / 'datos' / 'entradas_prueba_160_tf.npz'
RE_PROB = re.compile(r'^\s*(' + '|'.join(CLASES) + r')\s*:\s*([0-9.]+)')


def abrir_puerto(puerto, timeout):
    """Abre el puerto con DTR y RTS apagados desde el principio: si se abren
    encendidos, al cerrarlo cambian y el USB del ESP32-S3 reinicia la placa."""
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 115200, timeout
    s.dtr = s.rts = False
    s.open()
    return s


class Placa:
    def __init__(self, puerto):
        self.ser = abrir_puerto(puerto, 0.1)
        self.buf = b''

    def linea(self, timeout):
        fin = time.time() + timeout
        while time.time() < fin:
            if b'\n' in self.buf:
                l, self.buf = self.buf.split(b'\n', 1)
                return l.decode('utf-8', 'ignore').rstrip('\r')
            # read(n) espera hasta reunir n bytes o el timeout: se pide lo que ya
            # llegó (o 1 byte) para no perder 0.1 s en cada una de las 160 filas
            self.buf += self.ser.read(self.ser.in_waiting or 1)
        raise TimeoutError('la placa no respondió')

    def escribir(self, texto):
        self.ser.write((texto + '\n').encode('ascii'))
        self.ser.flush()

    def esperar(self, prefijo, timeout=10):
        fin = time.time() + timeout
        while time.time() < fin:
            l = self.linea(fin - time.time())
            if l.startswith('ERR'):
                raise RuntimeError(l)
            if l.startswith(prefijo):
                return l
        raise TimeoutError(f'no llegó {prefijo}')

    def clasificar(self, pix):
        self.escribir('IMG')
        self.esperar('GO', 8)
        for y in range(pix.shape[0]):
            self.escribir(pix[y].tobytes().hex().upper())
            if y < pix.shape[0] - 1:
                self.esperar('K', 8)
        probs = {}
        while True:
            l = self.linea(15)
            m = RE_PROB.match(l)
            if m:
                probs[m.group(1)] = float(m.group(2))
            elif l.startswith('CSV,'):
                p = l.split(',')
                return (probs, p[4], float(p[3]), (float(p[10]) if len(p) > 10 else None),
                        (int(p[11]) if len(p) > 11 else 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True)
    ap.add_argument('--tflite', required=True, help='modelo sin reescalado (el de modelo.h)')
    ap.add_argument('--giros', default='0,1,2,3')
    args = ap.parse_args()
    ruta = Path(args.tflite)
    tabla = np.load(ruta.with_suffix('.npy'))
    with np.load(CACHE) as d:
        entradas = {k: d[k] for k in d.files}
    claves = sorted(entradas, key=lambda k: (CLASES.index(k.split('__')[0]), k))
    interp = tf.lite.Interpreter(model_path=str(ruta))
    interp.allocate_tensors()
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    escala, cero = sal['quantization']

    placa = Placa(args.puerto)
    time.sleep(1.5)
    placa.escribir('CAMARA,0')
    placa.escribir('PREV,0')
    time.sleep(2.0)
    placa.ser.reset_input_buffer()
    placa.buf = b''
    placa.escribir('PING')
    pong = placa.esperar('PONG', 5)
    info = placa.esperar('INFO', 5)
    print(pong, '|', info)
    tta = 'tta=1' in info.split(',')
    print('La placa promedia los 4 giros' if tta else 'La placa usa una sola vista (sin promediar)')

    def salida_pc(pix):
        interp.set_tensor(ent['index'], tabla[pix][None])
        interp.invoke()
        return interp.get_tensor(sal['index'])[0].astype(int)

    filas = []
    for giro in [int(g) for g in args.giros.split(',')]:
        for k in claves:
            real = k.split('__')[0]
            pix = np.ascontiguousarray(np.rot90(entradas[k], giro))
            q1 = salida_pc(pix)                                   # una sola vista
            if tta:
                suma = sum(salida_pc(np.ascontiguousarray(np.rot90(pix, v))) for v in range(4))
                p_pc, pred_pc = (suma - 4 * cero) * escala / 4, int(np.argmax(suma))
            else:
                p_pc, pred_pc = (q1 - cero) * escala, int(np.argmax(q1))
            probs, veredicto, t_inf, hoja, vistas = placa.clasificar(pix)
            if vistas != (4 if tta else 1):
                raise RuntimeError(f'la placa informó {vistas} vistas')
            p_xiao = np.array([probs[c] for c in CLASES])
            filas.append({'giro': giro * 90, 'archivo': k.split('__')[1], 'real': real,
                          'pred_pc': CLASES[pred_pc], 'pred_xiao': 'sin_hoja' if veredicto == 'sin_hoja' else CLASES[int(np.argmax(p_xiao))],
                          'pred_pc_una_vista': CLASES[int(np.argmax(q1))],
                          'veredicto_xiao': veredicto, 'conf_xiao': float(p_xiao.max()),
                          'dif_max': float(np.abs(p_xiao - p_pc).max()),
                          't_inf': t_inf, 'vistas': vistas, 'hoja': hoja})
        g = [f for f in filas if f['giro'] == giro * 90]
        print(f"giro {giro * 90:3d}°: placa {sum(f['pred_xiao'] == f['real'] for f in g)}/{len(g)}, "
              f"PC {sum(f['pred_pc'] == f['real'] for f in g)}/{len(g)} "
              f"(una sola vista {sum(f['pred_pc_una_vista'] == f['real'] for f in g)}/{len(g)}), misma clase "
              f"placa-PC {sum(f['pred_xiao'] == f['pred_pc'] for f in g)}/{len(g)}, dif. máx. de probabilidad "
              f"{max(f['dif_max'] for f in g):.4f}, inferencia {np.mean([f['t_inf'] for f in g]):.1f} ms "
              f"({vistas} vista(s)), «sin hoja» {sum(f['veredicto_xiao'] == 'sin_hoja' for f in g)}, "
              f"«sin clasificar» {sum(f['veredicto_xiao'] == 'sin_clasificar' for f in g)}", flush=True)
    placa.escribir('CAMARA,1')
    giros = sorted({f['giro'] for f in filas})
    if len(giros) > 1:
        por_hoja = {}
        for f in filas:
            por_hoja.setdefault(f['archivo'], {})[f['giro']] = f
        for quien, col in (('placa', 'pred_xiao'), ('PC con una sola vista', 'pred_pc_una_vista')):
            iguales = sum(len({d[g][col] for g in giros}) == 1 for d in por_hoja.values())
            print(f"Misma clase en los {len(giros)} giros ({quien}): {iguales}/{len(por_hoja)} hojas")
    import csv
    salida = RAIZ / 'resultados' / 'plagas' / 'placa' / f'resultados_xiao_giros_{ruta.stem}.csv'
    with open(salida, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    errores = [f for f in filas if f['pred_xiao'] != f['real']]
    print(f"Total: placa {len(filas) - len(errores)}/{len(filas)}. Errores de la placa:")
    for f in errores:
        print(f"  {f['giro']:3d}° {f['archivo']:24s} {f['real']:12s} -> {f['pred_xiao']}")
    print(f'Resultados en {salida}')


if __name__ == '__main__':
    main()
