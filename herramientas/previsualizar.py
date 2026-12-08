#!/usr/bin/env python3
"""
================================================================================
 Visor de encuadre en vivo — XIAO ESP32-S3 Sense
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos
 Requiere: clasificador_limon_xiao.ino con el parche de previsualización

 QUÉ HACE
 Muestra en una ventana la imagen de 96x96 que realmente entra al modelo,
 actualizada con cada inferencia, junto con la clase predicha y su confianza.
 Permite encuadrar con certeza en lugar de hacerlo a ciegas.

 GUÍAS DE ENCUADRE
   - Recuadro blanco: región central. El objeto debe cubrirla por completo.
   - Cruz central: para centrar.
   - Indicadores de exposición y de reflejos especulares.

 USO
     pip install pyserial pillow numpy
     python previsualizar.py --puerto COM9

 TECLAS
     G  guarda la captura actual como PNG (evidencia para el reporte)
     Q  salir
================================================================================
"""

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
from PIL import Image, ImageDraw, ImageTk

LADO = 96
CHARS_FILA = LADO * 3 * 2          # 576
ESCALA = 5                          # 96 -> 480 px


# ---------------------------------------------------------------------------
class LectorPlaca(threading.Thread):
    """Lee el puerto serial en un hilo aparte para no congelar la ventana."""

    def __init__(self, puerto, baud, cola):
        super().__init__(daemon=True)
        self.cola = cola
        self.detener = False
        self.ser = serial.Serial(puerto, baud, timeout=0.05)
        self.buf = bytearray()

    def _linea(self):
        while True:
            i = self.buf.find(b'\n')
            if i >= 0:
                l = bytes(self.buf[:i])
                del self.buf[:i + 1]
                return l.decode('ascii', errors='ignore').strip()
            n = self.ser.in_waiting
            datos = self.ser.read(n if n else 1)
            if datos:
                self.buf.extend(datos)
            elif self.detener:
                return None

    def run(self):
        time.sleep(2.0)
        self.ser.write(b'PREV,1\n')
        self.ser.flush()

        filas = None
        while not self.detener:
            l = self._linea()
            if l is None:
                break

            if l == 'PREV':
                filas = []
            elif l == 'ENDPREV':
                if filas and len(filas) == LADO:
                    datos = bytearray()
                    for f in filas:
                        datos.extend(bytes.fromhex(f))
                    img = np.frombuffer(bytes(datos), dtype=np.uint8)
                    self.cola.put(('img', img.reshape(LADO, LADO, 3)))
                filas = None
            elif filas is not None:
                if len(l) == CHARS_FILA:
                    filas.append(l)
                else:
                    filas = None          # línea corrupta: se descarta el cuadro
            elif l.startswith('CSV,'):
                p = l.split(',')
                if len(p) >= 6:
                    self.cola.put(('res', (p[4], float(p[5]),
                                           float(p[3]))))

    def cerrar(self):
        self.detener = True
        time.sleep(0.2)
        try:
            self.ser.write(b'PREV,0\n')
            self.ser.flush()
            self.ser.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
def evaluar_encuadre(img):
    """Avisos objetivos sobre exposición, reflejos y centrado."""
    avisos = []
    f = img.astype(np.float32)
    lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]

    media = lum.mean() / 255 * 100
    if media < 30:
        avisos.append(('Muy oscuro: acerca la luz', '#cc3333'))
    elif media > 80:
        avisos.append(('Muy claro: reduce la luz', '#cc3333'))

    quemados = (lum >= 250).mean() * 100
    if quemados > 3:
        avisos.append((f'Reflejos: {quemados:.0f}% quemado. Inclina la hoja',
                       '#cc3333'))

    # Contraste entre la región central y el borde: indica si el objeto llena
    centro = lum[24:72, 24:72].mean()
    borde = np.concatenate([lum[:12].ravel(), lum[-12:].ravel(),
                            lum[:, :12].ravel(), lum[:, -12:].ravel()]).mean()
    if abs(centro - borde) > 45:
        avisos.append(('El objeto no llena el cuadro: acércate', '#cc8800'))

    if not avisos:
        avisos.append(('Encuadre correcto', '#228822'))
    return avisos, media


# ---------------------------------------------------------------------------
class Ventana:
    def __init__(self, raiz, cola, lector):
        self.cola = cola
        self.lector = lector
        self.ultima = None
        self.destino = Path('capturas_encuadre')

        raiz.title('Lo que ve el modelo — XIAO ESP32-S3')
        raiz.configure(bg='#1e1e1e')

        self.lienzo = tk.Label(raiz, bg='#1e1e1e')
        self.lienzo.pack(padx=12, pady=(12, 6))

        self.txt_res = tk.Label(raiz, text='esperando a la placa...',
                                font=('Consolas', 15, 'bold'),
                                fg='#dddddd', bg='#1e1e1e')
        self.txt_res.pack()

        self.txt_t = tk.Label(raiz, text='', font=('Consolas', 10),
                              fg='#999999', bg='#1e1e1e')
        self.txt_t.pack()

        self.txt_aviso = tk.Label(raiz, text='', font=('Consolas', 11),
                                  fg='#dddddd', bg='#1e1e1e',
                                  justify='left')
        self.txt_aviso.pack(pady=(6, 4))

        tk.Label(raiz, text='G = guardar PNG      Q = salir',
                 font=('Consolas', 9), fg='#666666', bg='#1e1e1e').pack(pady=(0, 10))

        raiz.bind('<KeyPress-g>', self.guardar)
        raiz.bind('<KeyPress-G>', self.guardar)
        raiz.bind('<KeyPress-q>', lambda e: self.salir(raiz))
        raiz.bind('<KeyPress-Q>', lambda e: self.salir(raiz))
        raiz.protocol('WM_DELETE_WINDOW', lambda: self.salir(raiz))

        self.raiz = raiz
        self.refrescar()

    def dibujar(self, img):
        vista = Image.fromarray(img).resize(
            (LADO * ESCALA, LADO * ESCALA), Image.NEAREST)
        d = ImageDraw.Draw(vista)
        L = LADO * ESCALA

        # Región central: el objeto debe cubrirla por completo
        m = int(L * 0.25)
        d.rectangle([m, m, L - m, L - m], outline=(255, 255, 255), width=2)

        # Cruz de centrado
        c = L // 2
        d.line([c - 14, c, c + 14, c], fill=(255, 255, 255), width=1)
        d.line([c, c - 14, c, c + 14], fill=(255, 255, 255), width=1)

        self.tk_img = ImageTk.PhotoImage(vista)
        self.lienzo.configure(image=self.tk_img)

    def refrescar(self):
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == 'img':
                    self.ultima = dato
                    self.dibujar(dato)
                    avisos, media = evaluar_encuadre(dato)
                    self.txt_aviso.configure(
                        text='\n'.join(a for a, _ in avisos),
                        fg=avisos[0][1])
                elif tipo == 'res':
                    clase, conf, t_inf = dato
                    color = {'good_quality': '#44bb44',
                             'bad_quality': '#dd4444'}.get(clase, '#dddddd')
                    self.txt_res.configure(
                        text=f'{clase}   {conf*100:.1f}%', fg=color)
                    self.txt_t.configure(text=f'inferencia {t_inf:.0f} ms')
        except queue.Empty:
            pass
        self.raiz.after(60, self.refrescar)

    def guardar(self, _=None):
        if self.ultima is None:
            return
        self.destino.mkdir(exist_ok=True)
        nombre = self.destino / f'encuadre_{datetime.now():%H%M%S}.png'
        Image.fromarray(self.ultima).resize((384, 384), Image.NEAREST).save(nombre)
        self.txt_aviso.configure(text=f'guardado: {nombre.name}', fg='#4488cc')

    def salir(self, raiz):
        self.lector.cerrar()
        raiz.destroy()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True)
    ap.add_argument('--baud', type=int, default=115200,
                    help='115200 es la velocidad del sketch clasificador')
    args = ap.parse_args()

    cola = queue.Queue()
    try:
        lector = LectorPlaca(args.puerto, args.baud, cola)
    except serial.SerialException as e:
        print(f'ERROR: {e}')
        print('Cierra el Monitor Serial de Arduino IDE y reintenta.')
        sys.exit(1)

    lector.start()
    print('Ventana abierta. Si no aparece imagen en unos segundos:')
    print('  - Confirma que aplicaste el parche de previsualización.')
    print('  - Verifica la velocidad con --baud (115200 por omisión).')

    raiz = tk.Tk()
    Ventana(raiz, cola, lector)
    raiz.mainloop()


if __name__ == '__main__':
    main()
