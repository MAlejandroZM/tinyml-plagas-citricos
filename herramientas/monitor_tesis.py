#!/usr/bin/env python3
"""
================================================================================
 Monitor del sistema en operación — XIAO ESP32-S3 Sense
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos
 Requiere: clasificador_plagas_xiao.ino (160x160, tres clases) o
           clasificador_limon_xiao.ino (96x96, dos clases)

 QUÉ HACE
 Igual que previsualizar.py muestra la imagen que entra al modelo, pero con
 fondo claro y la información que interesa documentar: probabilidad de cada
 categoría frente al umbral de confianza, veredicto, tiempo de captura y de
 inferencia, y memoria libre. Con la tecla S genera una figura a 300 DPI
 lista para la tesina, en lugar de depender de una captura de pantalla.
 El tamaño de la imagen se deduce de las filas que envía la placa.

 Todo lo que la placa envía se guarda en capturas_tesis/monitor_<fecha>.log,
 incluido el reporte de memoria del arranque.

 USO
     python monitor_tesis.py --puerto COM9

 TECLAS
     S  guarda la figura del estado actual (PNG, 300 DPI)
     C  cambia el modo de captura de clasificador_plagas_xiao
        (1024x768 con recorte de 640, o 240x240 directa)
     A  cambia el ajuste del sensor (de fábrica, o nitidez +3 sin
        reducción de ruido)
     Q  salir
================================================================================
"""

import argparse
import queue
import re
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
from PIL import Image, ImageTk

VISTA = 384                         # lado de la imagen en la ventana, en píxeles
UMBRAL = 0.70                       # UMBRAL_CONFIANZA de los sketches

ETIQUETAS = {'bad_quality': 'Con daño', 'good_quality': 'Buena calidad',
             'sana': 'Sana', 'acaro_texas': 'Ácaro de Texas', 'minador': 'Minador',
             'sin_clasificar': 'Sin clasificar'}
# Mismos colores que las figuras de la tesina: sano o buena calidad en azul, daño en
# naranja; el minador, tercera clase, en aguamarina
COLORES = {'good_quality': '#2a78d6', 'bad_quality': '#eb6834',
           'sana': '#2a78d6', 'acaro_texas': '#eb6834', 'minador': '#1baf7a',
           'sin_clasificar': '#52514e'}
ORDEN = ['good_quality', 'bad_quality', 'sana', 'acaro_texas', 'minador']
FONDO, TINTA, TINTA2, REJILLA = '#ffffff', '#0b0b0b', '#52514e', '#d9d8d4'

RE_PROB = re.compile(r'^\s*(' + '|'.join(ORDEN) + r')\s*:\s*([0-9.]+)')
RE_MODO = re.compile(r'\(modo (\d)')             # «Captura : 92.10 ms (modo 1: ..., ajuste 0)»
RE_AJUSTE = re.compile(r'ajuste (\d)\)')
MODOS = {0: '240×240', 1: '1024×768, recorte 640'}
AJUSTES = {0: 'sensor de fábrica', 1: 'nitidez +3, sin reducción de ruido'}


def clases_de(probs):
    return [k for k in ORDEN if k in probs]
DESTINO = Path('capturas_tesis')


# ---------------------------------------------------------------------------
class LectorPlaca(threading.Thread):
    """Lee el puerto serial en un hilo aparte para no congelar la ventana."""

    def __init__(self, puerto, baud, cola, registro):
        super().__init__(daemon=True)
        self.puerto, self.baud = puerto, baud
        self.cola, self.registro = cola, registro
        self.detener = False
        self.ser = serial.Serial(puerto, baud, timeout=0.05)
        self.buf = bytearray()
        self.modo = None          # modo de captura y ajuste del sensor que informa la placa
        self.ajuste = None

    def enviar(self, texto):
        try:
            self.ser.write((texto + '\n').encode('ascii'))
            self.ser.flush()
        except serial.SerialException:
            pass

    def _reconectar(self):
        """Si se desconecta el cable, espera a que el puerto vuelva y reanuda."""
        self.cola.put(('estado', 'Conexión perdida: reconecta la placa…'))
        try:
            self.ser.close()
        except Exception:
            pass
        while not self.detener:
            try:
                self.ser = serial.Serial(self.puerto, self.baud, timeout=0.05)
                self.buf.clear()
                time.sleep(1.0)
                self.ser.write(b'PREV,1\n')
                self.ser.flush()
                self.cola.put(('estado', 'Placa reconectada'))
                return
            except serial.SerialException:
                time.sleep(1.0)

    def _linea(self):
        while True:
            i = self.buf.find(b'\n')
            if i >= 0:
                l = bytes(self.buf[:i])
                del self.buf[:i + 1]
                return l.decode('utf-8', errors='ignore').rstrip('\r')
            n = self.ser.in_waiting
            datos = self.ser.read(n if n else 1)
            if datos:
                self.buf.extend(datos)
            elif self.detener:
                return None

    def run(self):
        time.sleep(1.0)
        self.ser.write(b'PREV,1\n')
        self.ser.flush()
        filas, probs = None, {}
        while not self.detener:
            try:
                l = self._linea()
            except serial.SerialException:
                self._reconectar()
                filas, probs = None, {}
                continue
            if l is None:
                break
            if l == 'PREV':
                filas = []
                continue
            if l == 'ENDPREV':
                lado = len(filas[0]) // 6 if filas else 0
                if filas and len(filas) == lado:
                    datos = bytes.fromhex(''.join(filas))
                    img = np.frombuffer(datos, dtype=np.uint8).reshape(lado, lado, 3)
                    self.cola.put(('img', img))
                filas = None
                continue
            if filas is not None:
                if len(l) % 6 == 0 and (not filas or len(l) == len(filas[0])):
                    filas.append(l)
                else:
                    filas = None          # línea corrupta: se descarta el cuadro
                continue
            self.registro.write(l + '\n')
            self.registro.flush()
            m = RE_PROB.match(l)
            mm, ma = RE_MODO.search(l), RE_AJUSTE.search(l)
            if mm:
                self.modo = int(mm.group(1))
            if ma:
                self.ajuste = int(ma.group(1))
            if m:
                probs[m.group(1)] = float(m.group(2))
            elif l.startswith('OK,CAP,'):
                self.modo = int(l.split(',')[2])
                self.cola.put(('modo', self.modo))
            elif l.startswith('OK,AJ,'):
                self.ajuste = int(l.split(',')[2])
                self.cola.put(('ajuste', l))
            elif l.startswith('CSV,'):
                p = l.split(',')
                if len(p) >= 7:
                    self.cola.put(('res', {'n': int(p[1]), 't_cap': float(p[2]),
                                           't_inf': float(p[3]), 'veredicto': p[4],
                                           'conf': float(p[5]), 'heap': int(p[6]),
                                           'probs': dict(probs), 'modo': self.modo,
                                           'ajuste': self.ajuste}))
                probs = {}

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
def guardar_figura(img, res, ruta):
    """Figura del estado actual: entrada del modelo y resultado de la placa."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': TINTA2,
                         'xtick.color': TINTA2, 'ytick.color': TINTA2})
    fig = plt.figure(figsize=(6.3, 2.75))
    ax_img = fig.add_axes([0.01, 0.06, 0.34, 0.86])
    ax_img.imshow(img, interpolation='nearest')
    ax_img.set_xticks([]); ax_img.set_yticks([])
    for s in ax_img.spines.values():
        s.set_visible(False)
    lado = img.shape[0]
    ax_img.set_title(f'Entrada del modelo ({lado} por {lado})', fontsize=9, color=TINTA)

    claves = clases_de(res['probs'])
    ax = fig.add_axes([0.53, 0.30 - 0.06 * (len(claves) - 2), 0.44, 0.42 + 0.12 * (len(claves) - 2)])
    valores = [res['probs'].get(k, 0.0) for k in claves]
    y = np.arange(len(claves))[::-1]
    ax.barh(y, valores, 0.55, color=[COLORES[k] for k in claves], edgecolor='white')
    for yi, v in zip(y, valores):
        if v > 0.84:            # dentro de la barra, para no salirse de los ejes
            ax.text(v - 0.02, yi, f'{v:.3f}', va='center', ha='right', fontsize=8.5, color=FONDO)
        else:
            ax.text(v + 0.02, yi, f'{v:.3f}', va='center', fontsize=8.5, color=TINTA)
    ax.axvline(UMBRAL, color=TINTA2, linestyle=(0, (3, 2)), linewidth=0.9)
    ax.set_ylim(-0.55, len(claves) - 0.25)   # deja sitio para la etiqueta del umbral dentro de los ejes
    ax.text(UMBRAL, len(claves) - 0.5, 'umbral 0.70', ha='center', fontsize=7.5, color=TINTA2,
            bbox={'facecolor': FONDO, 'edgecolor': 'none', 'pad': 1.0})
    ax.set_yticks(y, [ETIQUETAS[k] for k in claves]); ax.set_xlim(0, 1)
    ax.set_xlabel('Probabilidad asignada por el modelo')
    ax.grid(axis='x', color=REJILLA, linewidth=0.6); ax.set_axisbelow(True)

    v = res['veredicto']
    fig.text(0.53, 0.88, f"Resultado: {ETIQUETAS.get(v, v)}", fontsize=11,
             fontweight='bold', color=COLORES.get(v, TINTA))
    modo = f"   ·   cámara {MODOS[res['modo']]}" if res.get('modo') in MODOS else ''
    fig.text(0.53, 0.79, f"Captura {res['t_cap']:.1f} ms   ·   inferencia {res['t_inf']:.1f} ms{modo}",
             fontsize=8.5 if not modo else 7.5, color=TINTA2)
    if res.get('ajuste') == 1:
        fig.text(0.53, 0.755, f"Sensor: {AJUSTES[1]}", fontsize=7.5, color=TINTA2)
    fig.savefig(ruta, dpi=300, facecolor=FONDO, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
class Ventana:
    def __init__(self, raiz, cola, lector):
        self.cola, self.lector = cola, lector
        self.img, self.res = None, None
        raiz.title('Sistema en operación — XIAO ESP32-S3')
        raiz.configure(bg=FONDO)

        cuerpo = tk.Frame(raiz, bg=FONDO)
        cuerpo.pack(padx=16, pady=16)
        self.lienzo = tk.Label(cuerpo, bg=REJILLA, bd=0)
        self.lienzo.grid(row=0, column=0, rowspan=6, padx=(0, 18))

        tk.Label(cuerpo, text='Clasificación en el microcontrolador', bg=FONDO, fg=TINTA2,
                 font=('Segoe UI', 10)).grid(row=0, column=1, sticky='w')
        self.txt_v = tk.Label(cuerpo, text='esperando a la placa…', bg=FONDO, fg=TINTA,
                              font=('Segoe UI', 20, 'bold'))
        self.txt_v.grid(row=1, column=1, sticky='w', pady=(2, 10))
        self.barras = tk.Canvas(cuerpo, width=360, height=96, bg=FONDO, highlightthickness=0)
        self.barras.grid(row=2, column=1, sticky='w')
        self.txt_t = tk.Label(cuerpo, text='', bg=FONDO, fg=TINTA2, font=('Segoe UI', 10),
                              justify='left')
        self.txt_t.grid(row=3, column=1, sticky='w', pady=(10, 0))
        self.txt_aviso = tk.Label(cuerpo, text='S = guardar figura   C = modo de captura   A = ajuste del sensor'
                                               '   Q = salir', bg=FONDO, fg=TINTA2, font=('Segoe UI', 9))
        self.txt_aviso.grid(row=5, column=1, sticky='sw', pady=(18, 0))

        for k in ('s', 'S'):
            raiz.bind(f'<KeyPress-{k}>', self.guardar)
        for k in ('c', 'C'):
            raiz.bind(f'<KeyPress-{k}>', self.cambiar_modo)
        for k in ('a', 'A'):
            raiz.bind(f'<KeyPress-{k}>', self.cambiar_ajuste)
        for k in ('q', 'Q'):
            raiz.bind(f'<KeyPress-{k}>', lambda e: self.salir(raiz))
        raiz.protocol('WM_DELETE_WINDOW', lambda: self.salir(raiz))
        self.raiz = raiz
        self.refrescar()

    def dibujar_barras(self, probs):
        c = self.barras
        c.delete('all')
        claves = clases_de(probs)
        alto = 16 + 40 * len(claves)
        c.configure(height=alto + 10)
        x0, ancho = 130, 200
        for i, k in enumerate(claves):
            y = 14 + i * 40
            v = probs.get(k, 0.0)
            c.create_text(x0 - 8, y + 10, text=ETIQUETAS[k], anchor='e', fill=TINTA,
                          font=('Segoe UI', 10))
            c.create_rectangle(x0, y, x0 + ancho, y + 20, fill='#f1f0ed', outline='')
            c.create_rectangle(x0, y, x0 + ancho * v, y + 20, fill=COLORES[k], outline='')
            c.create_text(x0 + ancho + 6, y + 10, text=f'{v:.3f}', anchor='w', fill=TINTA,
                          font=('Segoe UI', 9))
        xu = x0 + ancho * UMBRAL
        c.create_line(xu, 6, xu, alto - 14, fill=TINTA2, dash=(3, 2))
        c.create_text(xu, alto - 4, text='umbral 0.70', fill=TINTA2, font=('Segoe UI', 8))

    def refrescar(self):
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == 'img':
                    self.img = dato
                    vista = Image.fromarray(dato).resize((VISTA, VISTA), Image.NEAREST)
                    self.tk_img = ImageTk.PhotoImage(vista)
                    self.lienzo.configure(image=self.tk_img)
                elif tipo == 'estado':
                    self.txt_aviso.configure(text=dato, fg=COLORES['bad_quality'])
                elif tipo == 'modo':
                    self.txt_aviso.configure(text=f'Cámara: {MODOS.get(dato, dato)} '
                                                  '(espera unas clasificaciones)', fg=TINTA2)
                elif tipo == 'ajuste':
                    p = dato.split(',')
                    texto = AJUSTES.get(int(p[2]), p[2])
                    if 'rechazado' in dato:
                        texto += ' — el sensor rechazó: ' + ', '.join(x.split('=')[0] for x in p[3:]
                                                                    if 'rechazado' in x)
                    self.txt_aviso.configure(text=f'Ajuste: {texto} (espera unas clasificaciones)',
                                             fg=COLORES['bad_quality'] if 'rechazado' in dato else TINTA2)
                else:
                    self.res = dato
                    v = dato['veredicto']
                    self.txt_v.configure(text=ETIQUETAS.get(v, v), fg=COLORES.get(v, TINTA))
                    self.dibujar_barras(dato['probs'])
                    modo = (f"Cámara: {MODOS[dato['modo']]}\n" if dato.get('modo') in MODOS else '')
                    if dato.get('ajuste') in AJUSTES:
                        modo += f"Sensor: {AJUSTES[dato['ajuste']]}\n"
                    self.txt_t.configure(text=(
                        modo +
                        f"Captura: {dato['t_cap']:.1f} ms\n"
                        f"Inferencia: {dato['t_inf']:.1f} ms\n"
                        f"Memoria interna libre: {dato['heap']:,} bytes\n"
                        f"Inferencia número {dato['n']}"))
        except queue.Empty:
            pass
        self.raiz.after(60, self.refrescar)

    def cambiar_modo(self, _=None):
        actual = self.lector.modo if self.lector.modo is not None else 1
        self.lector.enviar(f'CAP,{1 - actual}')

    def cambiar_ajuste(self, _=None):
        actual = self.lector.ajuste if self.lector.ajuste is not None else 0
        self.lector.enviar(f'AJ,{1 - actual}')

    def guardar(self, _=None):
        if self.img is None or self.res is None:
            return
        DESTINO.mkdir(exist_ok=True)
        sufijo = f"_cap{self.res['modo']}" if self.res.get('modo') in MODOS else ''
        sufijo += f"_aj{self.res['ajuste']}" if self.res.get('ajuste') in AJUSTES else ''
        ruta = DESTINO / f"sistema_{datetime.now():%H%M%S}_{self.res['veredicto']}{sufijo}.png"
        guardar_figura(self.img, self.res, ruta)
        self.txt_aviso.configure(text=f'guardada: {ruta.name}', fg=COLORES['good_quality'])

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

    DESTINO.mkdir(exist_ok=True)
    registro = open(DESTINO / f'monitor_{datetime.now():%Y%m%d_%H%M%S}.log', 'w',
                    encoding='utf-8')
    cola = queue.Queue()
    for intento in range(20):          # tras cargar el firmware el puerto tarda en volver
        try:
            lector = LectorPlaca(args.puerto, args.baud, cola, registro)
            break
        except serial.SerialException as e:
            if intento == 19:
                print(f'ERROR: {e}')
                print('Cierra el Monitor Serial de Arduino IDE y reintenta.')
                sys.exit(1)
            time.sleep(0.5)
    lector.start()

    raiz = tk.Tk()
    Ventana(raiz, cola, lector)
    raiz.mainloop()
    registro.close()


if __name__ == '__main__':
    main()
