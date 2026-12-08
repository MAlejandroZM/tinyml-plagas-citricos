#!/usr/bin/env python3
"""
Capturas de la página que sirve la propia placa (http://192.168.4.1), con el
tamaño de pantalla de un celular. La laptop debe estar en la red XIAO-Plagas.

Abre Edge sin ventana y lo maneja con su protocolo de depuración (solo
biblioteca estándar):
  1. Cámara en vivo -> celular_camara.png
  2. «Foto o microSD», «Evaluar todas en la placa», espera las 45 ->
     celular_microsd.png
Al terminar regresa la página al modo de cámara. No cambia el promedio de giros.
No abre el puerto serie.

Uso: python -I demo_web/capturar_pagina_placa.py [camara|microsd|todo]
"""
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PLACA = 'http://192.168.4.1'
EDGE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
SALIDA = Path(__file__).resolve().parent.parent / 'capturas_tesis' / 'celular'
PUERTO = 9333
ANCHO, ALTO, ESCALA = 412, 915, 2.5
web = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def estado():
    for _ in range(5):
        try:
            return json.load(web.open(PLACA + '/api/estado', timeout=8))
        except OSError:
            time.sleep(1)
    raise RuntimeError('la placa no responde')


class Pestana:
    """Cliente mínimo del protocolo de depuración (WebSocket)."""

    def __init__(self, url):
        resto = url.split('://', 1)[1]
        host, ruta = resto.split('/', 1)
        h, p = host.split(':')
        self.s = socket.create_connection((h, int(p)), timeout=60)
        clave = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f'GET /{ruta} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                        f'Sec-WebSocket-Key: {clave}\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
        r = b''
        while b'\r\n\r\n' not in r:
            r += self.s.recv(1)
        if b' 101 ' not in r.split(b'\r\n')[0]:
            raise RuntimeError(r.decode('latin-1'))
        self.n = 0

    def _leer(self, k):
        d = b''
        while len(d) < k:
            x = self.s.recv(k - len(d))
            if not x:
                raise RuntimeError('Edge cerró la conexión')
            d += x
        return d

    def _mensaje(self):
        datos = b''
        while True:
            a, b = self._leer(2)
            largo = b & 0x7F
            if largo == 126:
                largo = struct.unpack('>H', self._leer(2))[0]
            elif largo == 127:
                largo = struct.unpack('>Q', self._leer(8))[0]
            datos += self._leer(largo)
            if a & 0x80:
                return datos

    def cmd(self, metodo, **params):
        self.n += 1
        d = json.dumps({'id': self.n, 'method': metodo, 'params': params}).encode()
        cab = bytes([0x81]) + (bytes([0x80 | len(d)]) if len(d) < 126 else
                               bytes([0xFE]) + struct.pack('>H', len(d)) if len(d) < 65536 else
                               bytes([0xFF]) + struct.pack('>Q', len(d)))
        m = os.urandom(4)
        self.s.sendall(cab + m + bytes(c ^ m[i % 4] for i, c in enumerate(d)))
        while True:
            r = json.loads(self._mensaje())
            if r.get('id') == self.n:
                if 'error' in r:
                    raise RuntimeError(f'{metodo}: {r["error"]}')
                return r['result']

    def js(self, expr):
        return self.cmd('Runtime.evaluate', expression=expr, returnByValue=True)['result'].get('value')

    def esperar(self, expr, seg, que):
        fin = time.time() + seg
        while time.time() < fin:
            if self.js(expr):
                return
            time.sleep(0.5)
        raise RuntimeError(f'no se cumplió a tiempo: {que}')

    def foto(self, ruta):
        # Página completa a resolución de celular
        alto = self.js('Math.ceil(document.documentElement.scrollHeight)')
        r = self.cmd('Page.captureScreenshot', format='png', captureBeyondViewport=True,
                     clip={'x': 0, 'y': 0, 'width': ANCHO, 'height': alto, 'scale': 1})
        ruta.write_bytes(base64.b64decode(r['data']))
        print('guardada', ruta, f'({ANCHO}x{alto})')


def main():
    que = sys.argv[1] if len(sys.argv) > 1 else 'todo'
    SALIDA.mkdir(parents=True, exist_ok=True)
    e = estado()
    camara_al_inicio = e['camara']
    print('placa:', e['modelo'], 'tta', e['tta'], 'camara', camara_al_inicio, 'n', e['n'])
    if e['eval']['activa']:
        sys.exit('Ya hay una evaluación en curso: espera a que termine.')
    perfil = tempfile.mkdtemp(prefix='edge_captura_')
    edge = subprocess.Popen([EDGE, '--headless=new', '--disable-gpu', '--disable-extensions', '--no-first-run',
                             '--no-proxy-server', f'--remote-debugging-port={PUERTO}', f'--user-data-dir={perfil}',
                             'about:blank'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = None
    try:
        for _ in range(40):
            try:
                pags = json.load(web.open(f'http://127.0.0.1:{PUERTO}/json', timeout=3))
                url = next(x['webSocketDebuggerUrl'] for x in pags if x['type'] == 'page')
                break
            except (OSError, StopIteration):
                time.sleep(0.5)
        else:
            raise RuntimeError('Edge no abrió')
        p = Pestana(url)
        p.cmd('Page.enable')
        p.cmd('Emulation.setDeviceMetricsOverride', width=ANCHO, height=ALTO, deviceScaleFactor=ESCALA, mobile=True)
        p.cmd('Emulation.setTouchEmulationEnabled', enabled=True)
        p.cmd('Emulation.setEmulatedMedia', features=[{'name': 'prefers-color-scheme', 'value': 'light'}])
        p.cmd('Page.navigate', url=PLACA + '/')
        p.esperar("document.querySelector('#estado') && document.querySelector('#estado').classList.contains('conectada')",
                  40, 'la página se conectó con la placa')
        if que in ('camara', 'todo'):
            p.js("document.querySelector('[data-fuente=camara]').getAttribute('aria-pressed') === 'true' || "
                 "document.querySelector('[data-fuente=camara]').click()")
            p.esperar("ultimoN > 0 && !document.getElementById('img-entrada').hidden && historial.length >= 3 && "
                      "historial[0].img", 60, 'tres resultados de la cámara con su imagen')
            p.foto(SALIDA / 'celular_camara.png')
        if que in ('microsd', 'todo'):
            p.js("document.querySelector('[data-fuente=enviar]').click()")
            p.esperar("!document.getElementById('evaluar').disabled", 60, 'la lista de la microSD')
            time.sleep(8)                              # las miniaturas terminan de cargar
            p.js("document.getElementById('evaluar').click()")
            t0 = time.time()
            time.sleep(4)
            while True:
                ev = estado()['eval']
                print(f"  {ev['k']}/{ev['total']} aciertos {ev['aciertos']} ({time.time() - t0:.0f} s)", flush=True)
                if not ev['activa'] and ev['k'] >= ev['total']:
                    break
                if time.time() - t0 > 400:
                    raise RuntimeError('la evaluación no terminó en 400 s')
                time.sleep(15)
            time.sleep(6)
            p.foto(SALIDA / 'celular_microsd.png')
            print('evaluacion final:', json.dumps(estado()['eval'], ensure_ascii=False))
    finally:
        try:                                           # la placa queda como estaba
            if estado()['camara'] != camara_al_inicio:
                web.open(urllib.request.Request(PLACA + f'/api/comando?c=CAMARA,{int(camara_al_inicio)}',
                                                method='POST'), timeout=8).read()
            time.sleep(1.5)
            e = estado()
            print('placa al final: camara', e['camara'], 'tta', e['tta'])
        except Exception as ex:                        # noqa: BLE001
            print('No se pudo comprobar el estado final de la placa:', ex)
        try:
            if p:
                p.cmd('Browser.close')
        except Exception:                              # noqa: BLE001
            edge.terminate()
        try:
            edge.wait(10)
        except subprocess.TimeoutExpired:
            edge.kill()
        shutil.rmtree(perfil, ignore_errors=True)


if __name__ == '__main__':
    main()
