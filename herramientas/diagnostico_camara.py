#!/usr/bin/env python3
"""
================================================================================
 Diagnóstico colorimétrico de la cámara — XIAO ESP32-S3 Sense
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos
 Requiere: diagnostico_camara_xiao.ino cargado en la placa

 QUÉ HACE
 Guía la captura de siete escenas de referencia. Cada escena se captura con
 dos configuraciones del sensor:
     auto   balance de blancos, exposición y ganancia automáticos
     crudo  balance de blancos desactivado (respuesta cruda del sensor)
 Guarda cada imagen como PNG, mide los canales y genera un diagnóstico.

 PREGUNTAS QUE RESPONDE
   1. ¿El búfer de la cámara está en orden BGR o RGB?
      (define si el intercambio de canales del firmware es correcto)
   2. ¿El balance de blancos del controlador tiene efecto real?
   3. ¿Qué ganancias por canal neutralizan el sesgo del sensor?
   4. ¿Un objeto amarillo llega al modelo como amarillo?

 USO
     pip install pyserial pillow numpy
     python diagnostico_camara.py --puerto COM9

 RESULTADO
 Se crea una carpeta diag_camara_<fecha>/ con:
     resumen.txt        el diagnóstico (envíalo completo)
     hoja_contacto.png  todas las capturas en una imagen (envíala)
     mediciones.csv     valores numéricos de cada captura
     *.png              cada captura individual
================================================================================
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
from PIL import Image, ImageDraw

ANCHO = ALTO = 240
CHARS_FILA = ANCHO * 3 * 2          # 1440

# Ganancias que están actualmente en el firmware de clasificación
GANANCIAS_ACTUALES = (1.478, 1.000, 1.603)   # R, G, B

ESCENAS = [
    ('blanco',   'Hoja de papel BLANCA llenando todo el encuadre.'),
    ('gris',     'Objeto GRIS neutro y mate (playera gris, banqueta de concreto).'),
    ('rojo',     'Objeto ROJO intenso (tela o papel rojo) llenando el encuadre.'),
    ('verde',    'Objeto VERDE (hoja de planta, tela verde) llenando el encuadre.'),
    ('azul',     'Objeto AZUL intenso (tu camisa azul rey) llenando el encuadre.'),
    ('amarillo', 'Objeto AMARILLO (papel amarillo, plátano maduro o limón amarillo).'),
    ('oscuro',   'TAPA la lente por completo (dedo o algo opaco).'),
]

CONFIGS = [
    ('auto',  [('awb', 1), ('awb_gain', 1), ('wb_mode', 0),
               ('aec', 1), ('aec2', 1), ('agc', 1)]),
    ('crudo', [('awb', 0), ('awb_gain', 0),
               ('aec', 1), ('aec2', 1), ('agc', 1)]),
]


# ---------------------------------------------------------------------------
class Enlace:
    """Lectura de líneas con búfer propio: mucho más rápida que readline()
    de pyserial para imágenes de 345,600 caracteres."""

    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()

    def linea(self, timeout=5.0):
        limite = time.time() + timeout
        while True:
            i = self.buf.find(b'\n')
            if i >= 0:
                l = bytes(self.buf[:i])
                del self.buf[:i + 1]
                return l.decode('ascii', errors='ignore').strip()
            if time.time() > limite:
                return None
            n = self.ser.in_waiting
            datos = self.ser.read(n if n else 1)
            if datos:
                self.buf.extend(datos)
                limite = time.time() + timeout

    def enviar(self, texto):
        self.ser.write((texto + '\n').encode('ascii'))
        self.ser.flush()

    def limpiar(self):
        self.ser.reset_input_buffer()
        self.buf.clear()

    def esperar(self, prefijos, timeout=10.0):
        limite = time.time() + timeout
        while time.time() < limite:
            l = self.linea(timeout=1.0)
            if l is None:
                continue
            for p in prefijos:
                if l.startswith(p):
                    return l
        return None


# ---------------------------------------------------------------------------
def saludar(en):
    for i in range(15):
        en.limpiar()
        en.enviar('PING')
        r = en.esperar(['PONG', 'ERR'], timeout=1.5)
        if r and r.startswith('PONG'):
            return r
        if r:
            print(f'    la placa reporta: {r}')
        print(f'    intento {i+1}/15 sin respuesta...')
    return None


def configurar(en, params):
    for p, v in params:
        en.enviar(f'SET,{p},{v}')
        r = en.esperar(['OK', 'ERR'], timeout=3.0)
        if r is None or r.startswith('ERR'):
            print(f'    aviso: {p}={v} -> {r}')


def parsear_status(l):
    d = {}
    for par in l.split(',')[1:]:
        if '=' in par:
            k, v = par.split('=', 1)
            try:
                d[k] = int(v)
            except ValueError:
                d[k] = v
    return d


def capturar(en, descartar=10):
    en.limpiar()
    en.enviar(f'CAP,{descartar}')

    cab = en.esperar(['IMG', 'ERR'], timeout=15.0)
    if cab is None:
        raise TimeoutError('la placa no envió la imagen')
    if cab.startswith('ERR'):
        raise RuntimeError(cab)

    datos = bytearray()
    for y in range(ALTO):
        l = en.linea(timeout=5.0)
        if l is None:
            raise TimeoutError(f'se interrumpió en la fila {y}')
        if len(l) != CHARS_FILA:
            raise RuntimeError(f'fila {y} con {len(l)} caracteres '
                               f'(esperados {CHARS_FILA})')
        datos.extend(bytes.fromhex(l))

    st = en.esperar(['STATUS'], timeout=3.0)
    en.esperar(['END'], timeout=3.0)

    crudo = np.frombuffer(bytes(datos), dtype=np.uint8).reshape(ALTO, ANCHO, 3)
    return crudo, (parsear_status(st) if st else {})


# ---------------------------------------------------------------------------
def medir(crudo):
    """Estadísticos sobre el 50 % central, en el orden de bytes original
    (b0, b1, b2) y bajo la hipótesis BGR (R=b2, G=b1, B=b0)."""
    c = crudo[60:180, 60:180].reshape(-1, 3).astype(np.float64)
    b0, b1, b2 = c.mean(axis=0)
    R, G, B = b2, b1, b0
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    satur = float((c >= 250).any(axis=1).mean() * 100)
    return {
        'b0': b0, 'b1': b1, 'b2': b2,
        'R': R, 'G': G, 'B': B,
        'G_R': G / R if R > 0 else float('nan'),
        'G_B': G / B if B > 0 else float('nan'),
        'lum_pct': lum / 255 * 100,
        'saturados_pct': satur,
    }


def a_rgb(crudo):
    return crudo[..., ::-1].copy()     # hipótesis BGR -> RGB


def con_ganancias(rgb, g):
    f = rgb.astype(np.float32) * np.array(g, dtype=np.float32)
    return np.clip(f + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
def hoja_contacto(capturas, destino):
    T = 180
    cols = [('auto', False), ('auto', True), ('crudo', False)]
    titulos = ['auto', 'auto + ganancias', 'crudo (sin AWB)']
    margen_izq, margen_sup = 90, 26

    W = margen_izq + T * len(cols)
    H = margen_sup + T * len(ESCENAS)
    lienzo = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(lienzo)

    for j, t in enumerate(titulos):
        d.text((margen_izq + j * T + 6, 6), t, fill=(0, 0, 0))

    for i, (esc, _) in enumerate(ESCENAS):
        d.text((6, margen_sup + i * T + T // 2 - 6), esc, fill=(0, 0, 0))
        for j, (cfg, gan) in enumerate(cols):
            clave = (esc, cfg)
            if clave not in capturas:
                continue
            rgb = a_rgb(capturas[clave])
            if gan:
                rgb = con_ganancias(rgb, GANANCIAS_ACTUALES)
            mini = Image.fromarray(rgb).resize((T - 4, T - 4), Image.BILINEAR)
            lienzo.paste(mini, (margen_izq + j * T + 2, margen_sup + i * T + 2))

    lienzo.save(destino)


# ---------------------------------------------------------------------------
def diagnosticar(med, status):
    L = []
    def p(s=''):
        L.append(s)

    def fmt(m):
        return (f"R={m['R']:6.1f}  G={m['G']:6.1f}  B={m['B']:6.1f}  "
                f"G/R={m['G_R']:.2f}  G/B={m['G_B']:.2f}  "
                f"lum={m['lum_pct']:4.0f}%  sat={m['saturados_pct']:4.1f}%")

    p('=' * 72)
    p(' DIAGNÓSTICO COLORIMÉTRICO — XIAO ESP32-S3 Sense')
    p('=' * 72)
    p()
    p('Mediciones (región central, interpretación BGR: R=byte2, B=byte0)')
    p('-' * 72)
    for esc, _ in ESCENAS:
        for cfg, _ in CONFIGS:
            if (esc, cfg) in med:
                p(f'{esc:9s} {cfg:6s} {fmt(med[(esc, cfg)])}')
    p()

    # ---- 1. Orden de canales ---------------------------------------------
    p('1. ORDEN DE CANALES DEL BÚFER')
    p('-' * 72)
    conclusiones = []
    for esc, esperado_byte in (('rojo', 2), ('azul', 0)):
        m = med.get((esc, 'auto'))
        if not m:
            continue
        bytes_ = [m['b0'], m['b1'], m['b2']]
        orden = sorted(range(3), key=lambda k: -bytes_[k])
        mayor, segundo = orden[0], orden[1]
        margen = bytes_[mayor] / max(bytes_[segundo], 1)
        p(f'   {esc}: byte0={bytes_[0]:.0f} byte1={bytes_[1]:.0f} '
          f'byte2={bytes_[2]:.0f} -> dominante byte{mayor} '
          f'(margen {margen:.2f}x)')
        if margen < 1.15:
            conclusiones.append(None)
        else:
            conclusiones.append(mayor == esperado_byte)

    validas = [c for c in conclusiones if c is not None]
    if not validas:
        p('   INCONCLUSO: los objetos no son suficientemente saturados.')
    elif all(validas):
        p('   CONCLUSIÓN: búfer en orden BGR. El intercambio de canales del')
        p('   firmware de clasificación es CORRECTO.')
    elif not any(validas):
        p('   CONCLUSIÓN: búfer en orden RGB. El intercambio de canales del')
        p('   firmware INVIERTE rojo y azul y debe eliminarse.')
    else:
        p('   CONCLUSIÓN: resultados contradictorios entre rojo y azul.')
    p()

    # ---- 2. Efecto del balance de blancos --------------------------------
    p('2. EFECTO DEL BALANCE DE BLANCOS DEL CONTROLADOR')
    p('-' * 72)
    ma, mc = med.get(('blanco', 'auto')), med.get(('blanco', 'crudo'))
    sa, sc = status.get(('blanco', 'auto'), {}), status.get(('blanco', 'crudo'), {})
    if ma and mc:
        p(f"   blanco auto : G/R={ma['G_R']:.2f}  G/B={ma['G_B']:.2f}   "
          f"(estado awb={sa.get('awb','?')}, awb_gain={sa.get('awb_gain','?')})")
        p(f"   blanco crudo: G/R={mc['G_R']:.2f}  G/B={mc['G_B']:.2f}   "
          f"(estado awb={sc.get('awb','?')}, awb_gain={sc.get('awb_gain','?')})")

        neutral_a = 0.90 <= ma['G_R'] <= 1.10 and 0.90 <= ma['G_B'] <= 1.10
        cambio = abs(ma['G_R'] - mc['G_R']) + abs(ma['G_B'] - mc['G_B'])

        if sa.get('awb') != 1:
            p('   AVISO: el estado no refleja awb=1; el ajuste no se aplicó.')
        if neutral_a:
            p('   CONCLUSIÓN: con balance automático el blanco queda NEUTRO.')
            p('   El controlador sí corrige; las ganancias fijas por software')
            p('   podrían sobrecorregir y deberían revisarse.')
        elif cambio < 0.10:
            p('   CONCLUSIÓN: activar o desactivar el balance automático NO')
            p('   modifica las proporciones. El controlador no corrige este')
            p('   sesgo en este sensor: la calibración por software es necesaria.')
        else:
            p('   CONCLUSIÓN: el balance automático corrige parcialmente.')
            p('   Conviene combinarlo con ganancias por software.')
    else:
        p('   Faltan capturas de la escena blanca.')
    p()

    # ---- 3. Ganancias recomendadas ---------------------------------------
    p('3. GANANCIAS POR CANAL')
    p('-' * 72)
    p(f'   Actuales en firmware: R={GANANCIAS_ACTUALES[0]:.3f}  '
      f'G=1.000  B={GANANCIAS_ACTUALES[2]:.3f}')
    for esc in ('blanco', 'gris'):
        m = med.get((esc, 'auto'))
        if m and m['R'] > 0 and m['B'] > 0:
            gR, gB = m['G'] / m['R'], m['G'] / m['B']
            p(f'   Derivadas de {esc:6s}  : R={gR:.3f}  G=1.000  B={gB:.3f}')
    if ma:
        R2 = ma['R'] * GANANCIAS_ACTUALES[0]
        B2 = ma['B'] * GANANCIAS_ACTUALES[2]
        p(f"   Blanco con ganancias actuales: G/R={ma['G']/R2:.2f}  "
          f"G/B={ma['G']/B2:.2f}  (ideal 1.00)")
    p()

    # ---- 4. Amarillo -----------------------------------------------------
    p('4. ¿UN OBJETO AMARILLO LLEGA AL MODELO COMO AMARILLO?')
    p('-' * 72)
    m = med.get(('amarillo', 'auto'))
    if m:
        R = min(255, m['R'] * GANANCIAS_ACTUALES[0])
        G = m['G']
        B = min(255, m['B'] * GANANCIAS_ACTUALES[2])
        p(f"   sin ganancias : R={m['R']:.0f}  G={m['G']:.0f}  B={m['B']:.0f}")
        p(f'   con ganancias : R={R:.0f}  G={G:.0f}  B={B:.0f}')
        if B < 0.65 * min(R, G) and abs(R - G) < 0.35 * max(R, G):
            p('   CONCLUSIÓN: con ganancias se registra como AMARILLO.')
        elif G > 1.25 * R:
            p('   CONCLUSIÓN: se registra VERDOSO; el sesgo persiste.')
        else:
            p('   CONCLUSIÓN: el tono no corresponde claramente a amarillo.')
    else:
        p('   Falta la captura amarilla.')
    p()

    # ---- 5. Nivel de negro y exposición ----------------------------------
    p('5. NIVEL DE NEGRO Y EXPOSICIÓN')
    p('-' * 72)
    mo = med.get(('oscuro', 'auto'))
    if mo:
        p(f"   oscuro: R={mo['R']:.1f}  G={mo['G']:.1f}  B={mo['B']:.1f}")
        if max(mo['R'], mo['G'], mo['B']) > 25:
            p('   AVISO: nivel de negro elevado (luz filtrándose o ganancia alta).')
        else:
            p('   Nivel de negro correcto.')
    if ma:
        if ma['lum_pct'] < 35:
            p(f"   AVISO: blanco subexpuesto ({ma['lum_pct']:.0f}%). Más luz.")
        elif ma['saturados_pct'] > 5:
            p(f"   AVISO: blanco saturado ({ma['saturados_pct']:.1f}%). "
              f"Reduce la luz directa.")
        else:
            p(f"   Exposición del blanco adecuada ({ma['lum_pct']:.0f}%).")
    p()
    p('=' * 72)
    return '\n'.join(L)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--puerto', required=True)
    ap.add_argument('--baud', type=int, default=921600)
    args = ap.parse_args()

    carpeta = Path(f'diag_camara_{datetime.now():%Y%m%d_%H%M%S}')
    carpeta.mkdir()

    print(f'Abriendo {args.puerto} ...')
    try:
        ser = serial.Serial(args.puerto, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f'ERROR: {e}')
        print('Cierra el Monitor Serial de Arduino IDE y reintenta.')
        sys.exit(1)
    time.sleep(2.0)
    en = Enlace(ser)

    print('Estableciendo comunicación...')
    pong = saludar(en)
    if not pong:
        print('La placa no respondió. Verifica que cargaste '
              'diagnostico_camara_xiao.ino y presiona el botón R.')
        sys.exit(1)
    print(f'    {pong}')
    if 'cam=0' in pong:
        print('ERROR: la cámara no inicializó. Revisa PSRAM = OPI PSRAM.')
        sys.exit(1)
    print()

    print('INSTRUCCIONES GENERALES')
    print('  - Misma iluminación para todas las escenas: luz de día indirecta,')
    print('    junto a una ventana, sin sol directo ni focos de color.')
    print('  - Distancia de 20 a 30 cm. El objeto debe LLENAR el encuadre.')
    print('  - Objetos mates, sin brillo ni reflejos.')
    print('  - No muevas la placa mientras captura (unos 5 segundos).')
    print()

    capturas, med, status = {}, {}, {}
    filas_csv = []

    for k, (esc, instruccion) in enumerate(ESCENAS, 1):
        print(f'[{k}/{len(ESCENAS)}] {esc.upper()}: {instruccion}')
        input('    Coloca el objeto y presiona Enter... ')

        for cfg, params in CONFIGS:
            print(f'    capturando ({cfg})... ', end='', flush=True)
            try:
                configurar(en, params)
                crudo, st = capturar(en, descartar=12)
            except Exception as e:
                print(f'FALLO: {e}')
                continue

            capturas[(esc, cfg)] = crudo
            m = medir(crudo)
            med[(esc, cfg)] = m
            status[(esc, cfg)] = st

            Image.fromarray(a_rgb(crudo)).save(carpeta / f'{esc}_{cfg}.png')
            if cfg == 'auto':
                Image.fromarray(con_ganancias(a_rgb(crudo), GANANCIAS_ACTUALES)
                                ).save(carpeta / f'{esc}_{cfg}_ganancias.png')

            filas_csv.append({'escena': esc, 'config': cfg,
                              **{k2: round(v, 4) for k2, v in m.items()},
                              **{f'st_{k2}': v for k2, v in st.items()}})
            print(f"G/R={m['G_R']:.2f}  G/B={m['G_B']:.2f}  "
                  f"lum={m['lum_pct']:.0f}%")
        print()

    ser.close()

    if not med:
        print('No se obtuvo ninguna captura.')
        sys.exit(1)

    # ---- Salidas ---------------------------------------------------------
    claves = sorted({k for f in filas_csv for k in f})
    with open(carpeta / 'mediciones.csv', 'w', newline='',
              encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=claves)
        w.writeheader()
        w.writerows(filas_csv)

    hoja_contacto(capturas, carpeta / 'hoja_contacto.png')

    resumen = diagnosticar(med, status)
    (carpeta / 'resumen.txt').write_text(resumen, encoding='utf-8')

    print(resumen)
    print()
    print(f'Resultados en la carpeta: {carpeta.resolve()}')
    print('Envía el contenido de resumen.txt y la imagen hoja_contacto.png.')


if __name__ == '__main__':
    main()
