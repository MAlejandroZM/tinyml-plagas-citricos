#!/usr/bin/env python3
"""
Envía comandos a la XIAO por el puerto serie y muestra sus respuestas.

Sirve para dejar grabada una configuración antes de conectar la placa a un
medidor USB que no pasa datos: TTA (promedio de giros) y WIFI se guardan en la
placa y se conservan al reiniciarla.

Uso (cerrar antes la página de la computadora, que ocupa el puerto):
    python -I demo_web/comando_placa.py WIFI,0 TTA,1
    python -I demo_web/comando_placa.py TTA,0
    python -I demo_web/comando_placa.py WIFI,1 TTA,1      (deja la placa como estaba)

WIFI reinicia la placa, así que se envía al final aunque se escriba antes.
"""
import sys
import time

import serial
from serial.tools import list_ports

PERMITIDOS = {'WIFI,0', 'WIFI,1', 'TTA,0', 'TTA,1', 'CAMARA,0', 'CAMARA,1', 'PING',
             'REG', 'REG,0', 'REG,1', 'REG,BORRAR'}


def abrir_puerto(puerto, timeout):
    """Abre el puerto con DTR y RTS apagados desde el principio: si se abren
    encendidos, al cerrarlo cambian y el USB del ESP32-S3 reinicia la placa."""
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 115200, timeout
    s.dtr = s.rts = False
    s.open()
    return s


def buscar_puerto():
    for p in list_ports.comports():
        if p.vid == 0x303A:                     # Espressif
            return p.device
    sys.exit('No se encontró la XIAO. Conéctala directo a la laptop (sin el medidor).')


def main():
    cmds = [c.upper() for c in sys.argv[1:]]
    malos = [c for c in cmds if c not in PERMITIDOS]
    if not cmds or malos:
        sys.exit(f'Comandos válidos: {", ".join(sorted(PERMITIDOS))}')
    cmds = sorted(cmds, key=lambda c: c.startswith('WIFI'))    # WIFI al final: reinicia
    puerto = buscar_puerto()
    try:
        ser = abrir_puerto(puerto, 0.2)
    except serial.SerialException:
        sys.exit(f'{puerto} está ocupado: cierra la página de la computadora y vuelve a intentar.')
    time.sleep(1.0)
    ser.reset_input_buffer()
    for c in cmds:
        ser.write((c + '\n').encode('ascii'))
        ser.flush()
        fin, ok = time.time() + 8, False          # la placa responde al terminar la clasificación en curso
        while time.time() < fin and not ok:
            linea = ser.readline().decode('utf-8', 'ignore').strip()
            if linea.startswith('REGFILA,'):
                print(linea)
            if linea.startswith(('OK,', 'PONG', 'ERR')) or 'Wi-Fi' in linea:
                print(f'{c:9s} -> {linea}')
                ok = linea.startswith(('OK,', 'PONG')) or 'Wi-Fi' in linea
        if not ok:
            print(f'{c:9s} -> sin confirmación (si era WIFI, la placa se reinició: es normal)')
    ser.close()
    print(f'Listo ({puerto}). Ya puedes pasar la placa al medidor.')


if __name__ == '__main__':
    main()
