#!/usr/bin/env python3
"""
================================================================================
 Demostración en vivo del clasificador de plagas — página web local
================================================================================

 Proyecto: Sistema TinyML para la clasificación de plagas en cultivos
 Requiere: clasificador_plagas_xiao.ino con el comando IMG (PONG,...,2)

 QUÉ HACE
 Abre el puerto serial de la XIAO ESP32-S3 Sense y sirve una página en
 http://localhost:8000 que muestra en vivo lo que la placa clasifica:

   - Cámara de la placa: la imagen de 160x160 que entra al modelo, la
     probabilidad de cada clase frente al umbral, el veredicto y los tiempos.
   - Imagen de la computadora: una foto elegida o arrastrada a la página, o
     una de las 45 imágenes de prueba de CitrusUAT. La computadora solo la
     redimensiona; la inferencia la hace la placa. Con «Evaluar las 45» se
     repite en vivo la validación por serial y se arma la matriz de confusión.

 El redimensionado de las imágenes de prueba es el del notebook 08
 (tf.image.resize bilineal, sin suavizado), el mismo de validar_plagas_xiao.py.
 Todo lo que envía la placa se guarda en capturas_tesis/demo_<fecha>.log.

 USO
     python -I demo_web/servidor_demo.py              (busca la placa sola)
     python -I demo_web/servidor_demo.py --puerto COM4
     python -I demo_web/servidor_demo.py --red        (también desde el celular)

 Con --red la página se puede abrir desde otro equipo de la misma red Wi-Fi
 (el botón «Ver en el celular» muestra la dirección y un código QR). Sin
 --red solo responde a esta computadora.

 Cerrar antes el Monitor Serial del IDE y monitor_tesis.py: solo un programa
 puede abrir el puerto.
================================================================================
"""

import argparse
import base64
import collections
import csv
import io
import json
import queue
import re
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import serial
from PIL import Image, ImageOps
from serial.tools import list_ports

RAIZ = Path(__file__).resolve().parent
PROYECTO = RAIZ.parent
EJEMPLOS = PROYECTO / 'datos' / 'imagenes_prueba'
CACHE_TF = EJEMPLOS.parent / 'entradas_prueba_160_tf.npz'
REGISTROS = PROYECTO / 'capturas_tesis'
LADO = 160                 # entrada del modelo
LADO_GUARDADO = 640        # lado de las hojas guardadas por el notebook 08
CLASES = ['acaro_texas', 'minador', 'sana']
MODELO_ANTERIOR = 'nb08_base_s42'   # el que llevaban las placas antes del firmware v4
COMANDOS = {'CAP,0', 'CAP,1', 'AJ,0', 'AJ,1', 'CAMARA,0', 'CAMARA,1', 'PREV,1', 'PING', 'TTA,0', 'TTA,1'}
MAX_SUBIDA = 40 * 1024 * 1024

RE_PROB = re.compile(r'^\s*(' + '|'.join(CLASES) + r')\s*:\s*([0-9.]+)')
RE_MODO = re.compile(r'\(modo (\d)')
RE_AJUSTE = re.compile(r'ajuste (\d)\)')
RE_ARENA = re.compile(r'Arena del modelo\s*:\s*(\d+)')


# ---------------------------------------------------------------------------
# Preparación de las imágenes
# ---------------------------------------------------------------------------
def redimensionar_bilineal(img, lado):
    """tf.image.resize bilineal: centros de píxel y sin suavizado, igual que el
    firmware de la cámara. Redondea al par, como np.round en la evaluación."""
    x = img.astype(np.float32)

    def ejes(n_ent):
        esc = np.float32(n_ent / lado)
        f = np.maximum((np.arange(lado, dtype=np.float32) + 0.5) * esc - 0.5, 0).astype(np.float32)
        i0 = np.floor(f).astype(int)
        return i0, np.minimum(i0 + 1, n_ent - 1), (f - i0).astype(np.float32)

    y0, y1, wy = ejes(x.shape[0])
    x0, x1, wx = ejes(x.shape[1])
    wx = wx[None, :, None]
    arriba = x[y0][:, x0] + (x[y0][:, x1] - x[y0][:, x0]) * wx
    abajo = x[y1][:, x0] + (x[y1][:, x1] - x[y1][:, x0]) * wx
    r = arriba + (abajo - arriba) * wy[:, None, None]
    return np.clip(np.rint(r), 0, 255).astype(np.uint8)


_entradas_tf = None


def entradas_tf():
    """Las 45 entradas tal como las prepara validar_plagas_xiao.py. El
    decodificador JPEG de TensorFlow difiere del de PIL hasta en 15 niveles,
    así que se calculan una vez con TensorFlow y se guardan junto a las
    imágenes de prueba. Sin TensorFlow se usa PIL (diferencias de unos niveles)."""
    global _entradas_tf
    if _entradas_tf is not None:
        return _entradas_tf
    if CACHE_TF.exists():
        with np.load(CACHE_TF) as d:
            _entradas_tf = {k: d[k] for k in d.files}
        return _entradas_tf
    _entradas_tf = {}
    if not lista_ejemplos():
        return _entradas_tf
    try:
        sys.modules['jax'] = None          # TF 2.21 falla al importar la jax instalada
        import tensorflow as tf
        sys.modules.pop('jax', None)
    except ImportError:
        sys.modules.pop('jax', None)
        return _entradas_tf
    print('Preparando las 45 imágenes de prueba con TensorFlow (solo la primera vez)…')
    for e in lista_ejemplos():
        img = tf.image.decode_image(tf.io.read_file(str(EJEMPLOS / e['clase'] / e['nombre'])),
                                    channels=3, expand_animations=False)
        x = tf.image.resize(img, [LADO, LADO]).numpy()
        _entradas_tf[f"{e['clase']}__{e['nombre']}"] = np.clip(np.round(x), 0, 255).astype(np.uint8)
    np.savez_compressed(CACHE_TF, **_entradas_tf)
    return _entradas_tf


def preparar_ejemplo(ruta):
    """Imagen de prueba del notebook 08 (640x640): como validar_plagas_xiao.py."""
    clave = f'{ruta.parent.name}__{ruta.name}'
    pix = entradas_tf().get(clave)
    if pix is not None:
        return pix
    return redimensionar_bilineal(np.asarray(Image.open(ruta).convert('RGB')), LADO)


def preparar_foto(datos, ajuste):
    """Foto cualquiera: cuadrada, a 640 y luego a 160 como las de prueba.
    «rellenar» la centra sobre un cuadro del color mediano del borde (así se
    prepararon las hojas de CitrusUAT); «recortar» toma el cuadro central."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(datos))).convert('RGB')
    w, h = img.size
    if ajuste == 'recortar':
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    elif w != h:
        a = np.asarray(img)
        borde = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        color = tuple(int(v) for v in np.median(borde, axis=0))
        s = max(w, h)
        lienzo = Image.new('RGB', (s, s), color)
        lienzo.paste(img, ((s - w) // 2, (s - h) // 2))
        img = lienzo
    if img.size[0] != LADO_GUARDADO:
        img = img.resize((LADO_GUARDADO, LADO_GUARDADO), Image.LANCZOS)
    return redimensionar_bilineal(np.asarray(img), LADO)


def png_base64(pix):
    buf = io.BytesIO()
    Image.fromarray(pix).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def direcciones_locales():
    """IPv4 de esta computadora en la red local (para abrir la página desde el celular)."""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))      # no envía nada: solo elige la interfaz de salida
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for inf in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(inf[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(('127.', '169.254.', '0.')))


def lista_ejemplos():
    if not EJEMPLOS.is_dir():
        return []
    return [{'clase': c, 'nombre': p.name}
            for c in CLASES for p in sorted((EJEMPLOS / c).glob('*.jpg'))]


# ---------------------------------------------------------------------------
# Difusión de eventos a las páginas abiertas (Server-Sent Events)
# ---------------------------------------------------------------------------
class Difusor:
    def __init__(self):
        self.clientes = []
        self.lock = threading.Lock()
        self.ultimo = {}            # último evento de cada tipo, para quien se conecta después
        # Para el respaldo por consultas (/api/sondeo), cuando algo entre el
        # navegador y el servidor retiene el flujo de eventos.
        self.nuevo = threading.Condition(self.lock)
        self.seq = 0
        self.historia = collections.deque(maxlen=300)

    def sondeo(self, desde, espera=8.0):
        """Eventos posteriores a «desde»; espera hasta «espera» s si no hay."""
        with self.nuevo:
            if desde <= 0 or (self.historia and desde < self.historia[0][0] - 1):
                return self.seq, list(self.ultimo.values())
            self.nuevo.wait_for(lambda: self.seq > desde, timeout=espera)
            return self.seq, [ev for s, ev in self.historia if s > desde]

    def suscribir(self):
        q = queue.Queue(maxsize=200)
        with self.lock:
            self.clientes.append(q)
            for ev in self.ultimo.values():
                q.put_nowait(ev)
        return q

    def retirar(self, q):
        with self.lock:
            if q in self.clientes:
                self.clientes.remove(q)

    def enviar(self, tipo, datos, recordar=False):
        ev = json.dumps({'tipo': tipo, **datos}, ensure_ascii=False)
        with self.lock:
            if recordar:
                self.ultimo[tipo] = ev
            self.seq += 1
            self.historia.append((self.seq, ev))
            self.nuevo.notify_all()
            for q in self.clientes:
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass                  # página lenta: pierde ese evento


# ---------------------------------------------------------------------------
# Comunicación con la placa
# ---------------------------------------------------------------------------
def abrir_puerto(puerto, timeout):
    """Abre el puerto con DTR y RTS apagados desde el principio: si se abren
    encendidos, al cerrarlo cambian y el USB del ESP32-S3 reinicia la placa."""
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 115200, timeout
    s.dtr = s.rts = False
    s.open()
    return s


class Placa(threading.Thread):
    def __init__(self, puerto, difusor, registro):
        super().__init__(daemon=True)
        self.puerto_pedido = puerto
        self.dif, self.registro = difusor, registro
        self.ser = None
        self.lock_escritura = threading.Lock()
        self.lock_imagen = threading.Lock()
        self.control = queue.Queue()
        self.pendiente = None
        self.camara_deseada = True
        self.estado = {'conectada': False, 'puerto': None, 'modo': None, 'ajuste': None,
                       'camara': None, 'firmware': None, 'arena': None, 'wifi': None, 'sd': None,
                       'modelo': None, 'tta': None, 'mensaje': 'Buscando la placa…'}
        self.n_previa = None

    # -- conexión ----------------------------------------------------------
    def _publicar_estado(self, **cambios):
        self.estado.update(cambios)
        self.dif.enviar('estado', {'estado': dict(self.estado)}, recordar=True)

    def _elegir_puerto(self):
        if self.puerto_pedido:
            return self.puerto_pedido
        puertos = list(list_ports.comports())
        for p in puertos:
            if p.vid == 0x303A:          # Espressif
                return p.device
        return puertos[0].device if len(puertos) == 1 else None

    def _conectar(self):
        while True:
            puerto = self._elegir_puerto()
            if puerto:
                try:
                    self.ser = abrir_puerto(puerto, 0.05)
                    time.sleep(0.5)
                    self._publicar_estado(conectada=True, puerto=puerto, mensaje='')
                    self.escribir('PREV,1')
                    self.escribir('CAMARA,' + ('1' if self.camara_deseada else '0'))
                    self.escribir('PING')
                    return
                except serial.SerialException as e:
                    texto = str(e)
                    msg = (f'{puerto} está ocupado: cierra el Monitor Serial o monitor_tesis.py'
                           if 'denied' in texto.lower() or 'acceso' in texto.lower()
                           else f'No se pudo abrir {puerto}')
                    self._publicar_estado(conectada=False, puerto=puerto, mensaje=msg)
            else:
                self._publicar_estado(conectada=False, puerto=None,
                                      mensaje='Conecta la XIAO por USB')
            time.sleep(1.5)

    def escribir(self, texto):
        with self.lock_escritura:
            self.ser.write((texto + '\n').encode('ascii'))
            self.ser.flush()

    def _lineas(self):
        buf = bytearray()
        while True:
            i = buf.find(b'\n')
            if i >= 0:
                linea = bytes(buf[:i]).decode('utf-8', errors='ignore').rstrip('\r')
                del buf[:i + 1]
                yield linea
                continue
            n = self.ser.in_waiting
            datos = self.ser.read(n if n else 1)
            if datos:
                buf.extend(datos)

    # -- lectura -----------------------------------------------------------
    def run(self):
        while True:
            self._conectar()
            try:
                self._leer()
            except (serial.SerialException, OSError):
                pass
            try:
                self.ser.close()
            except Exception:
                pass
            self._publicar_estado(conectada=False, mensaje='Se perdió la conexión: reconecta la placa')
            if self.pendiente:
                self.pendiente['error'] = 'se perdió la conexión'
                self.pendiente['evento'].set()
            time.sleep(1.0)

    def _leer(self):
        filas, probs = None, {}
        for l in self._lineas():
            if l == 'PREV':
                filas = []
                continue
            if filas is not None:
                if l == 'ENDPREV':
                    if len(filas) == LADO:
                        try:
                            pix = np.frombuffer(bytes.fromhex(''.join(filas)), np.uint8)
                            pix = pix.reshape(LADO, LADO, 3)
                            self.dif.enviar('previa', {'n': self.n_previa, 'img': png_base64(pix)},
                                            recordar=True)
                        except ValueError:
                            pass
                    filas = None
                elif len(l) == LADO * 6:
                    filas.append(l)
                else:
                    filas = None          # fila corrupta: se descarta el cuadro
                continue

            self.registro.write(l + '\n')
            self.registro.flush()
            if l in ('GO', 'K', 'OK,SDW') or l.startswith('ERR'):
                self.control.put(l)
            if l != 'K':
                self.dif.enviar('linea', {'texto': l})

            m = RE_PROB.match(l)
            if m:
                probs[m.group(1)] = float(m.group(2))
            if l.lstrip().startswith('Captura'):
                mm, ma = RE_MODO.search(l), RE_AJUSTE.search(l)
                if mm and ma and (int(mm.group(1)), int(ma.group(1))) != (self.estado['modo'], self.estado['ajuste']):
                    self._publicar_estado(modo=int(mm.group(1)), ajuste=int(ma.group(1)))
            elif l.startswith('OK,CAP,'):
                self._publicar_estado(modo=int(l.split(',')[2]))
            elif l.startswith('OK,AJ,'):
                self._publicar_estado(ajuste=int(l.split(',')[2]))
            elif l.startswith('OK,CAMARA,'):
                self._publicar_estado(camara=l.endswith('1'))
            elif l.startswith('OK,TTA,'):
                self._publicar_estado(tta=l.endswith('1'))
            elif l.startswith('PONG'):
                p = l.split(',')
                self._publicar_estado(firmware=p[2] if len(p) > 2 else '1')
            elif l.startswith('INFO,wifi='):
                # INFO,wifi=1,red=XIAO-Plagas,ip=192.168.4.1,sd=1,sd_mb=29000,imagenes=45
                d = dict(c.split('=', 1) for c in l.split(',')[1:] if '=' in c)
                self._publicar_estado(wifi=d.get('red') if d.get('wifi') == '1' else None,
                                      sd=int(d.get('imagenes', 0)) if d.get('sd') == '1' else None,
                                      modelo=d.get('modelo', MODELO_ANTERIOR),
                                      tta=(d['tta'] == '1') if 'tta' in d else None)
            elif RE_ARENA.search(l):
                self._publicar_estado(arena=int(RE_ARENA.search(l).group(1)))
            elif l.startswith('CSV,'):
                self._resultado(l.split(','), probs)
                probs = {}

    def _resultado(self, p, probs):
        if len(p) < 7:
            return
        fuente = p[7] if len(p) > 7 else 'camara'
        nombre = p[8] if len(p) > 8 else ''
        real = p[9] if len(p) > 9 else ''
        try:
            hoja = float(p[10]) if len(p) > 10 else None
            vistas = int(p[11]) if len(p) > 11 else 1      # 4 = promedio de los cuatro giros
        except ValueError:
            hoja, vistas = None, 1
        res = {'n': int(p[1]), 't_cap': float(p[2]), 't_inf': float(p[3]), 'veredicto': p[4],
               'conf': float(p[5]), 'heap': int(p[6]), 'fuente': fuente, 'probs': dict(probs),
               'modo': self.estado['modo'], 'ajuste': self.estado['ajuste'], 'hoja': hoja, 'vistas': vistas,
               'hora': datetime.now().strftime('%H:%M:%S'), 'meta': None, 'img': None}
        self.n_previa = res['n']
        pend = self.pendiente
        if fuente == 'computadora' and pend is not None:
            res['meta'] = pend['meta']
            res['img'] = pend['img']
            pend['resultado'] = res
            pend['evento'].set()
        elif fuente in ('microsd', 'celular'):        # pedidas desde la página de la placa
            res['meta'] = {'nombre': nombre, 'real': real or None}
        self.dif.enviar('resultado', {'res': res}, recordar=True)

    # -- imagen de la computadora ------------------------------------------
    def _esperar_control(self, esperado, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                l = self.control.get(timeout=0.2)
            except queue.Empty:
                continue
            if l.startswith('ERR'):
                raise RuntimeError(f'la placa respondió {l}')
            if l == esperado:
                return
        raise TimeoutError(f'la placa no respondió {esperado}')

    def clasificar(self, pix, meta):
        """Envía la imagen de 160x160 y espera el resultado de la placa."""
        with self.lock_imagen:
            if not self.estado['conectada']:
                raise RuntimeError('la placa no está conectada')
            if self.estado['firmware'] not in (None, '2', '3', '4', '5'):
                raise RuntimeError('el firmware de la placa no recibe imágenes: carga la versión nueva')
            while not self.control.empty():
                self.control.get_nowait()
            self.pendiente = {'evento': threading.Event(), 'resultado': None, 'error': None,
                              'meta': meta, 'img': png_base64(pix)}
            try:
                self.escribir('IMG')
                # con la cámara activa, la placa atiende el comando al terminar su ciclo
                self._esperar_control('GO', 6)
                for y in range(LADO):
                    self.escribir(pix[y].tobytes().hex().upper())
                    if y < LADO - 1:
                        self._esperar_control('K', 8)
                if not self.pendiente['evento'].wait(15):
                    raise TimeoutError('la placa no devolvió el resultado')
                if self.pendiente['error']:
                    raise RuntimeError(self.pendiente['error'])
                return self.pendiente['resultado']
            finally:
                self.pendiente = None

    def guardar_sd(self, pix, clase, nombre):
        """Guarda la imagen de 160x160 en la microSD de la placa (comando SDW)."""
        with self.lock_imagen:
            if not self.estado['conectada']:
                raise RuntimeError('la placa no está conectada')
            if self.estado['firmware'] not in (None, '3', '4', '5'):
                raise RuntimeError('el firmware de la placa no maneja la microSD: carga la versión nueva')
            while not self.control.empty():
                self.control.get_nowait()
            self.escribir(f'SDW,{clase},{nombre}')
            self._esperar_control('GO', 6)
            for y in range(LADO):
                self.escribir(pix[y].tobytes().hex().upper())
                if y < LADO - 1:
                    self._esperar_control('K', 8)
            self._esperar_control('OK,SDW', 10)


# ---------------------------------------------------------------------------
# Evaluación de las 45 imágenes de prueba
# ---------------------------------------------------------------------------
class Evaluacion:
    def __init__(self, placa, difusor):
        self.placa, self.dif = placa, difusor
        self.hilo = None
        self.cancelar = False

    def iniciar(self, giro=0):
        if self.hilo and self.hilo.is_alive():
            return False
        self.cancelar = False
        self.hilo = threading.Thread(target=self._correr, args=(giro % 4,), daemon=True)
        self.hilo.start()
        return True

    def _correr(self, giro):
        ejemplos = lista_ejemplos()
        matriz = [[0] * len(CLASES) for _ in CLASES]
        aciertos, errores, tiempos = 0, [], []
        for k, e in enumerate(ejemplos, 1):
            if self.cancelar:
                break
            try:
                pix = np.ascontiguousarray(np.rot90(preparar_ejemplo(EJEMPLOS / e['clase'] / e['nombre']), giro))
                res = self.placa.clasificar(pix, {'nombre': e['nombre'], 'real': e['clase']})
            except Exception as ex:          # noqa: BLE001 - se informa en la página
                self.dif.enviar('evaluacion', {'fin': True, 'error': str(ex), 'k': k - 1, 'giro': giro,
                                               'total': len(ejemplos)}, recordar=True)
                return
            # la clase con mayor probabilidad, aunque no pase el umbral (como en la validación)
            pred = clase_probable(res['probs'])
            if pred in CLASES:
                matriz[CLASES.index(e['clase'])][CLASES.index(pred)] += 1
            if pred == e['clase']:
                aciertos += 1
            else:
                errores.append({'nombre': e['nombre'], 'real': e['clase'], 'pred': pred,
                                'conf': res['probs'].get(pred, 0)})
            tiempos.append(res['t_inf'] / res.get('vistas', 1))     # por inferencia
            vistas = res.get('vistas', 1)
            self.dif.enviar('evaluacion', {'fin': False, 'k': k, 'total': len(ejemplos), 'giro': giro,
                                           'aciertos': aciertos, 'matriz': matriz, 'vistas': vistas,
                                           'errores': errores, 't_inf': float(np.mean(tiempos))},
                            recordar=True)
        self.dif.enviar('evaluacion', {'fin': True, 'cancelada': self.cancelar, 'k': len(tiempos),
                                       'total': len(ejemplos), 'aciertos': aciertos, 'giro': giro,
                                       'vistas': vistas if tiempos else 1,
                                       'matriz': matriz, 'errores': errores,
                                       't_inf': float(np.mean(tiempos)) if tiempos else None},
                        recordar=True)


CLAVE_HOJA = PROYECTO / 'datos' / 'pruebas_impresas' / 'clave_hoja_plagas.csv'
REGISTRO_PRUEBAS = PROYECTO / 'capturas_tesis' / 'prueba_configuraciones.csv'
CAMPOS_PRUEBA = ['prueba', 'modelo', 'giro', 'hoja_id', 'archivo', 'clase_real', 'modo', 'ajuste', 'lectura', 'n',
                 'p_acaro_texas', 'p_minador', 'p_sana', 'veredicto', 'conf', 't_cap', 't_inf']


def migrar_registro():
    """Los registros anteriores al firmware v4 no tenían modelo ni giro: fueron con
    el modelo del notebook 08 y la hoja impresa sin girar."""
    if not REGISTRO_PRUEBAS.exists():
        return
    with open(REGISTRO_PRUEBAS, encoding='utf-8') as f:
        lector = csv.DictReader(f)
        if 'modelo' in (lector.fieldnames or []):
            return
        filas = list(lector)
    for r in filas:
        r['modelo'], r['giro'] = MODELO_ANTERIOR, 0
    with open(REGISTRO_PRUEBAS, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_PRUEBA)
        w.writeheader()
        w.writerows(filas)
    print(f'Registro de pruebas: {len(filas)} lecturas anteriores marcadas como {MODELO_ANTERIOR}, sin girar')
N_DESCARTE, N_LECTURAS = 4, 5       # el balance de blancos se estabiliza en 3 o 4 cuadros


def leer_clave():
    if not CLAVE_HOJA.exists():
        return []
    with open(CLAVE_HOJA, encoding='utf-8') as f:
        return [{'id': int(r['id']), 'clase': r['clase_real'], 'archivo': r['archivo']}
                for r in csv.DictReader(f)]


def resumen_pruebas():
    """Por configuración (modo, ajuste): con la media de las lecturas de cada
    prueba, la clase más probable, si supera el umbral y la probabilidad
    asignada a la clase real."""
    if not REGISTRO_PRUEBAS.exists():
        return []
    pruebas = {}
    with open(REGISTRO_PRUEBAS, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            pruebas.setdefault((r['prueba'], r['hoja_id'], r['modelo'], r['giro'], r['modo'], r['ajuste']),
                               []).append(r)
    combos = {}
    for (_, _, modelo, giro, modo, ajuste), filas in pruebas.items():
        p = {c: float(np.mean([float(x[f'p_{c}']) for x in filas])) for c in CLASES}
        real = filas[0]['clase_real']
        pred = clase_probable(p)
        c = combos.setdefault((modelo, int(modo), int(ajuste), int(giro)),
                              {'modelo': modelo, 'modo': int(modo), 'ajuste': int(ajuste), 'giro': int(giro),
                               'hojas': 0, 'aciertos': 0, 'sin_clasificar': 0, 'p_real': [],
                               't_inf': [], 'por_clase': {k: [0, 0] for k in CLASES}})
        c['hojas'] += 1
        c['aciertos'] += pred == real
        c['sin_clasificar'] += p.get(pred, 0) < 0.70
        c['p_real'].append(p[real])
        c['t_inf'] += [float(x['t_inf']) for x in filas]
        c['por_clase'][real][0] += pred == real
        c['por_clase'][real][1] += 1
    salida = []
    for clave in sorted(combos, key=lambda k: (k[0] == MODELO_ANTERIOR, k[0], -k[1], k[2], k[3])):
        c = combos[clave]
        c['p_real'] = float(np.mean(c['p_real']))
        c['t_inf'] = float(np.mean(c['t_inf']))
        salida.append(c)
    return salida


def clase_probable(p):
    """La clase con mayor probabilidad; 'sin_hoja' si todas son cero (desde el
    firmware v5 la placa no ejecuta el modelo cuando no ve una hoja)."""
    mejor = max(p, key=p.get) if p else None
    return mejor if mejor and p[mejor] > 0 else 'sin_hoja'


class PruebaConfig:
    """Con una hoja impresa frente a la cámara, mide los ajustes del sensor
    pedidos (el de fábrica, o los dos) en el modo de captura actual: descarta
    N_DESCARTE resultados tras cada
    cambio y registra los N_LECTURAS siguientes en REGISTRO_PRUEBAS, junto con
    la imagen que entró al modelo."""

    def __init__(self, placa, difusor):
        self.placa, self.dif = placa, difusor
        self.hilo = None
        self.cancelar = False

    def iniciar(self, item, giro=0, ajustes=(0, 1)):
        if self.hilo and self.hilo.is_alive():
            return False
        self.cancelar = False
        self.hilo = threading.Thread(target=self._correr, args=(dict(item, giro=giro % 4, ajustes=list(ajustes)),),
                                     daemon=True)
        self.hilo.start()
        return True

    def _avisar(self, **datos):
        self.dif.enviar('prueba', datos, recordar=True)

    def _correr(self, item):
        q = self.dif.suscribir()
        try:
            self._medir(item, q)
        except Exception as ex:          # noqa: BLE001 - se informa en la página
            self._avisar(fin=True, error=str(ex), resumen=resumen_pruebas())
        finally:
            self.dif.retirar(q)
            try:
                self.placa.escribir('AJ,0')          # vuelve al ajuste de fábrica
            except Exception:                        # noqa: BLE001
                pass

    def _medir(self, item, q):
        est = self.placa.estado
        if not est['conectada']:
            raise RuntimeError('la placa no está conectada')
        if est['camara'] is False:
            raise RuntimeError('la cámara está en pausa: reanúdala')
        modo = est['modo']
        if modo is None:
            raise RuntimeError('espera a que la placa haga su primera clasificación')
        prueba = datetime.now().strftime('%Y%m%d_%H%M%S')
        modelo = est['modelo'] or MODELO_ANTERIOR
        carpeta = REGISTROS / 'configuraciones'
        carpeta.mkdir(parents=True, exist_ok=True)
        filas, resultado = [], []
        for i_aj, ajuste in enumerate(item['ajustes'], 1):
            self.placa.escribir(f'AJ,{ajuste}')
            descartar, lecturas, previa, t0 = N_DESCARTE, [], None, time.time()
            while len(lecturas) < N_LECTURAS or previa is None:
                if self.cancelar:
                    raise RuntimeError('prueba detenida')
                if time.time() - t0 > 90:        # con el promedio de giros, ~2.7 s por resultado
                    raise TimeoutError('la placa no entregó resultados con ese ajuste')
                try:
                    ev = json.loads(q.get(timeout=1))
                except queue.Empty:
                    continue
                if ev['tipo'] == 'resultado' and len(lecturas) < N_LECTURAS:
                    r = ev['res']
                    if r['fuente'] != 'camara' or r['modo'] != modo or r['ajuste'] != ajuste:
                        continue
                    if descartar:
                        descartar -= 1
                        self._avisar(fin=False, mensaje=f'Ajuste {i_aj} de {len(item["ajustes"])}: '
                                                        'estabilizando la cámara…')
                        continue
                    lecturas.append(r)
                    self._avisar(fin=False, mensaje=f'Ajuste {i_aj} de {len(item["ajustes"])}: '
                                                    f'lectura {len(lecturas)} de {N_LECTURAS}')
                elif ev['tipo'] == 'previa' and len(lecturas) == N_LECTURAS and ev['n'] == lecturas[-1]['n']:
                    previa = ev['img']
            if lecturas[0].get('vistas', 1) > 1:        # el registro distingue el promedio de giros
                modelo = f"{est['modelo'] or MODELO_ANTERIOR}+tta{lecturas[0]['vistas']}"
            png = carpeta / f"{prueba}_{modelo}_hoja{item['id']:02d}_giro{item['giro'] * 90}_cap{modo}_aj{ajuste}.png"
            png.write_bytes(base64.b64decode(previa.split(',', 1)[1]))
            for k, r in enumerate(lecturas, 1):
                filas.append({'prueba': prueba, 'modelo': modelo, 'giro': item['giro'],
                              'hoja_id': item['id'], 'archivo': item['archivo'],
                              'clase_real': item['clase'], 'modo': modo, 'ajuste': ajuste, 'lectura': k,
                              'n': r['n'], **{f'p_{c}': r['probs'].get(c, 0) for c in CLASES},
                              'veredicto': r['veredicto'], 'conf': r['conf'], 't_cap': r['t_cap'],
                              't_inf': r['t_inf']})
            p = {c: float(np.mean([r['probs'].get(c, 0) for r in lecturas])) for c in CLASES}
            pred = clase_probable(p)
            resultado.append({'modo': modo, 'ajuste': ajuste, 'pred': pred, 'p': p,
                              'acierto': pred == item['clase'], 'img': previa})
        nuevo = not REGISTRO_PRUEBAS.exists()
        with open(REGISTRO_PRUEBAS, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS_PRUEBA)
            if nuevo:
                w.writeheader()
            w.writerows(filas)
        self._avisar(fin=True, hoja=item, resultado=resultado, resumen=resumen_pruebas())


class CopiaSD:
    """Copia las 45 imágenes de prueba (ya en 160x160) a la microSD de la placa."""

    def __init__(self, placa, difusor):
        self.placa, self.dif = placa, difusor
        self.hilo = None

    def iniciar(self):
        if self.hilo and self.hilo.is_alive():
            return False
        self.hilo = threading.Thread(target=self._correr, daemon=True)
        self.hilo.start()
        return True

    def _correr(self):
        ejemplos = lista_ejemplos()
        for k, e in enumerate(ejemplos, 1):
            try:
                self.placa.guardar_sd(preparar_ejemplo(EJEMPLOS / e['clase'] / e['nombre']),
                                      e['clase'], Path(e['nombre']).stem)
            except Exception as ex:          # noqa: BLE001 - se informa en la página
                self.dif.enviar('copia', {'fin': True, 'error': str(ex), 'k': k - 1,
                                          'total': len(ejemplos)}, recordar=True)
                return
            self.dif.enviar('copia', {'fin': False, 'k': k, 'total': len(ejemplos)}, recordar=True)
        self.placa.escribir('SDLISTAR')     # la placa responde con INFO (imágenes en la tarjeta)
        self.dif.enviar('copia', {'fin': True, 'k': len(ejemplos), 'total': len(ejemplos)}, recordar=True)


# ---------------------------------------------------------------------------
# Servidor HTTP
# ---------------------------------------------------------------------------
def crear_manejador(placa, difusor, evaluacion, copia, prueba):
    miniaturas = {}

    class Manejador(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def _json(self, datos, codigo=200):
            cuerpo = json.dumps(datos, ensure_ascii=False).encode('utf-8')
            self.send_response(codigo)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def _archivo(self, datos, tipo, cache='max-age=3600'):
            self.send_response(200)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(len(datos)))
            self.send_header('Cache-Control', cache)
            self.end_headers()
            self.wfile.write(datos)

        def _cuerpo(self):
            n = int(self.headers.get('Content-Length') or 0)
            if n > MAX_SUBIDA:
                raise ValueError('archivo demasiado grande')
            return self.rfile.read(n)

        def _ejemplo(self, clase, nombre):
            if not any(e['clase'] == clase and e['nombre'] == nombre for e in lista_ejemplos()):
                return None
            return EJEMPLOS / clase / nombre

        # -- GET ---------------------------------------------------------------
        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ('/', '/index.html'):
                # sin caché: tras actualizar la página, el navegador no debe usar la anterior
                self._archivo((RAIZ / 'index.html').read_bytes(), 'text/html; charset=utf-8', 'no-store')
            elif url.path == '/api/eventos':
                self._eventos()
            elif url.path == '/api/sondeo':
                try:
                    desde = int(parse_qs(url.query).get('desde', ['0'])[0])
                except ValueError:
                    desde = 0
                seq, eventos = difusor.sondeo(desde)
                cuerpo = ('{"seq": %d, "eventos": [%s]}' % (seq, ','.join(eventos))).encode('utf-8')
                self._archivo(cuerpo, 'application/json; charset=utf-8', 'no-store')
            elif url.path == '/api/ejemplos':
                self._json({'ejemplos': lista_ejemplos()})
            elif url.path == '/api/hoja':
                # solo los números: la clase se revela al terminar cada prueba
                self._json({'hojas': [h['id'] for h in leer_clave()]})
            elif url.path.startswith('/miniatura/'):
                partes = url.path.split('/')
                ruta = self._ejemplo(partes[2], partes[3]) if len(partes) == 4 else None
                if ruta is None:
                    self.send_error(404)
                    return
                if ruta not in miniaturas:
                    img = Image.open(ruta).convert('RGB')
                    img.thumbnail((120, 120), Image.LANCZOS)
                    buf = io.BytesIO()
                    img.save(buf, format='JPEG', quality=85)
                    miniaturas[ruta] = buf.getvalue()
                self._archivo(miniaturas[ruta], 'image/jpeg')
            else:
                self.send_error(404)

        def _eventos(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            q = difusor.suscribir()
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                        self.wfile.write(f'data: {ev}\n\n'.encode('utf-8'))
                    except queue.Empty:
                        self.wfile.write(b': sigo aqui\n\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                difusor.retirar(q)

        # -- POST --------------------------------------------------------------
        def do_POST(self):
            url = urlparse(self.path)
            try:
                if url.path == '/api/comando':
                    cmd = json.loads(self._cuerpo() or b'{}').get('cmd', '')
                    if cmd not in COMANDOS:
                        self._json({'error': 'comando no permitido'}, 400)
                        return
                    if cmd.startswith('CAMARA,'):
                        placa.camara_deseada = cmd.endswith('1')
                    if not placa.estado['conectada']:
                        self._json({'error': 'la placa no está conectada'}, 503)
                        return
                    placa.escribir(cmd)
                    self._json({'ok': True})
                elif url.path == '/api/clasificar':
                    ajuste = parse_qs(url.query).get('ajuste', ['rellenar'])[0]
                    nombre = parse_qs(url.query).get('nombre', ['imagen'])[0]
                    try:
                        pix = preparar_foto(self._cuerpo(), ajuste)
                    except Exception:          # noqa: BLE001
                        self._json({'error': 'no se pudo abrir la imagen'}, 400)
                        return
                    self._json({'res': placa.clasificar(pix, {'nombre': nombre, 'real': None})})
                elif url.path == '/api/clasificar_ejemplo':
                    d = json.loads(self._cuerpo() or b'{}')
                    ruta = self._ejemplo(d.get('clase', ''), d.get('nombre', ''))
                    if ruta is None:
                        self._json({'error': 'imagen desconocida'}, 404)
                        return
                    pix = np.ascontiguousarray(np.rot90(preparar_ejemplo(ruta), int(d.get('giro', 0)) % 4))
                    self._json({'res': placa.clasificar(pix, {'nombre': ruta.name, 'real': d['clase']})})
                elif url.path == '/api/evaluar':
                    if not placa.estado['conectada']:
                        self._json({'error': 'la placa no está conectada'}, 503)
                        return
                    giro = int(json.loads(self._cuerpo() or b'{}').get('giro', 0))
                    self._json({'ok': evaluacion.iniciar(giro)})
                elif url.path == '/api/copiar_sd':
                    if not placa.estado['conectada']:
                        self._json({'error': 'la placa no está conectada'}, 503)
                        return
                    self._json({'ok': copia.iniciar()})
                elif url.path == '/api/prueba':
                    d = json.loads(self._cuerpo() or b'{}')
                    item = next((h for h in leer_clave() if h['id'] == int(d.get('id', 0))), None)
                    if item is None:
                        self._json({'error': 'número de hoja desconocido'}, 404)
                        return
                    ajustes = [a for a in (0, 1) if a in d.get('ajustes', [0, 1])] or [0]
                    self._json({'ok': prueba.iniciar(item, int(d.get('giro', 0)), ajustes)})
                elif url.path == '/api/prueba_cancelar':
                    prueba.cancelar = True
                    self._json({'ok': True})
                elif url.path == '/api/evaluar_cancelar':
                    evaluacion.cancelar = True
                    self._json({'ok': True})
                else:
                    self.send_error(404)
            except (RuntimeError, TimeoutError, ValueError) as e:
                self._json({'error': str(e)}, 500)

    return Manejador


def main():
    ap = argparse.ArgumentParser(description='Página web local para ver en vivo la clasificación de la XIAO')
    ap.add_argument('--puerto', default=None, help='p. ej. COM4; por omisión busca una placa de Espressif')
    ap.add_argument('--http', type=int, default=8000, help='puerto de la página (localhost)')
    ap.add_argument('--sin-navegador', action='store_true', help='no abrir el navegador')
    ap.add_argument('--red', action='store_true',
                    help='permite abrir la página desde el celular u otro equipo de la misma red Wi-Fi')
    args = ap.parse_args()

    entradas_tf()
    REGISTROS.mkdir(exist_ok=True)
    ruta_registro = REGISTROS / f'demo_{datetime.now():%Y%m%d_%H%M%S}.log'
    registro = open(ruta_registro, 'w', encoding='utf-8')

    difusor = Difusor()
    placa = Placa(args.puerto, difusor, registro)
    placa.start()
    evaluacion = Evaluacion(placa, difusor)
    copia = CopiaSD(placa, difusor)
    prueba = PruebaConfig(placa, difusor)
    migrar_registro()
    difusor.enviar('prueba', {'fin': True, 'resumen': resumen_pruebas()}, recordar=True)

    servidor = ThreadingHTTPServer(('0.0.0.0' if args.red else '127.0.0.1', args.http),
                                   crear_manejador(placa, difusor, evaluacion, copia, prueba))
    servidor.daemon_threads = True
    direccion = f'http://localhost:{args.http}'
    urls = [f'http://{ip}:{args.http}' for ip in direcciones_locales()] if args.red else []
    difusor.enviar('info', {'red': args.red, 'urls': urls}, recordar=True)
    print(f'Página: {direccion}')
    if args.red:
        print('Desde el celular (conectado a la misma red Wi-Fi): ' + (', '.join(urls) or 'sin dirección de red'))
    print(f'Registro de la placa: {ruta_registro}')
    print(f'Imágenes de prueba: {len(lista_ejemplos())} en {EJEMPLOS}')
    print('Ctrl+C para salir')
    if not args.sin_navegador:
        threading.Timer(1.0, webbrowser.open, args=(direccion,)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        registro.close()


if __name__ == '__main__':
    main()
