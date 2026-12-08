#!/usr/bin/env python3
"""
Consumo energético del sistema (29/nov/2026, firmware v5).

Cruza las lecturas del medidor USB (dos fotos por medición, en
resultados/energia/lecturas.csv) con el registro de actividad que guardó la
placa (resultados/energia/registro_medicion*.log), que comprueba qué estuvo
haciendo: resultados, inferencias y tiempo de inferencia cada 30 s.

Potencia media = diferencia de energía / diferencia de tiempo del medidor. El
medidor muestra 1 mWh: la diferencia de dos lecturas tiene un error de hasta
±1 mWh (±0.012 W en 5 min). No se cuenta con la exactitud del instrumento.

Uso: python -I herramientas/consumo_energia.py   -> resultados/energia/lecturas.csv
"""
import csv
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent   # raíz del repositorio
CARPETA = RAIZ / 'resultados' / 'energia'
# medición: (configuración, (hora EXIF, s del medidor, mWh, mAh) de las dos fotos, registro, arranque, hora de arranque)
M = {
    'R': ('Reposo, sin hoja, Wi-Fi apagado', ('12:27:15', 60, 6, 1), ('12:32:14', 360, 40, 8), 1, 5, '12:16:58'),
    'C': ('Una vista, Wi-Fi apagado', ('12:43:12', 1021, 130, 25), ('12:48:10', 1320, 168, 33), 3, 5, '12:16:58'),
    'B': ('Cuatro giros, Wi-Fi apagado', ('12:36:53', 640, 77, 15), ('12:41:52', 941, 119, 23), 2, 5, '12:16:58'),
    'D': ('Cuatro giros, Wi-Fi encendido', ('12:52:14', 1565, 218, 42), ('12:57:13', 1865, 285, 56), 4, 6, '12:49:03'),
}
BATERIA_WH = 3.7       # 1,000 mAh a 3.7 V


def seg(h):
    a, b, c = map(int, h.split(':'))
    return a * 3600 + b * 60 + c


def main():
    salida, reposo = [], None
    for k, (conf, f1, f2, log, arranque, hora) in M.items():
        dt, e = f2[1] - f1[1], f2[2] - f1[2]
        p, inc = e * 3.6 / dt, 3.6 / dt
        filas = [list(map(int, l.strip().split(',')[1:])) for l in
                 open(CARPETA / f'registro_medicion{log}.log', encoding='utf-8') if l.startswith('REGFILA')]
        # renglones del registro que caen dentro de la medición (con 30 s de margen)
        filas = [x for x in filas if x[0] == arranque and
                 seg(f1[0]) - 30 <= seg(hora) + x[2] <= seg(f2[0]) + 30]
        a, b = filas[0], filas[-1]
        ts, res, inf, sin, tinf = (b[i] - a[i] for i in (2, 3, 4, 5, 6))
        ciclo = ts / res if res else None
        r = {'medicion': k, 'configuracion': conf, 'inicio': f1[0], 'fin': f2[0], 'segundos': dt, 'mWh': e,
             'W': p, 'W_error_max': inc, 'mA_a_5.09V': p / 5.09 * 1000, 'registro_s': ts, 'resultados': res,
             'inferencias': inf, 'sin_hoja': sin, 'ms_por_inferencia': tinf / inf if inf else None, 's_por_resultado': ciclo,
             'J_por_resultado': p * ciclo if ciclo else None}
        if k == 'R':
            reposo = p
        r['W_sobre_reposo'] = p - reposo
        r['J_por_resultado_sobre_reposo'] = (p - reposo) * ciclo if ciclo else None
        r['h_con_bateria_1000mAh_ideal'] = BATERIA_WH / p
        salida.append(r)
        print(f"{k} {conf:32s} {e:3d} mWh / {dt} s = {p:.3f} ± {inc:.3f} W ({r['mA_a_5.09V']:.0f} mA) | registro {ts} s: "
              f"{res} resultados, {inf} inferencias, {sin} sin hoja"
              + (f", {r['ms_por_inferencia']:.1f} ms/inf, {ciclo:.2f} s/resultado | {r['J_por_resultado']:.2f} J/resultado, "
                 f"{r['J_por_resultado_sobre_reposo']:.3f} J sobre reposo ± {2 * inc * ciclo:.3f}" if ciclo else '')
              + f" | {r['h_con_bateria_1000mAh_ideal']:.1f} h")
    p = {r['medicion']: r['W'] for r in salida}
    print(f"4 giros contra una vista: {100 * (p['B'] / p['C'] - 1):+.0f} % de potencia; energia por resultado x"
          f"{salida[2]['J_por_resultado'] / salida[1]['J_por_resultado']:.2f}")
    print(f"Wi-Fi: {p['D'] - p['B']:+.3f} W ({100 * (p['D'] / p['B'] - 1):+.0f} %)")
    with open(CARPETA / 'lecturas.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(salida[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in salida)


if __name__ == '__main__':
    main()
