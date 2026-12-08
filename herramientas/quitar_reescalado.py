"""Quita del modelo int8 la capa de reescalado de la entrada (MUL y ADD).

MobileNetV2 empieza con Rescaling(1/127.5, -1). En el .tflite queda como un MUL
y un ADD con un escalar, que TFLite Micro ejecuta con la implementación de
referencia para difusión (BroadcastMul4DSlow y BroadcastAdd4DSlow): en la XIAO
cuestan unos 230 ms de los 724 de la inferencia, igual que el BatchNorm sin
fusionar del limón.

Las dos operaciones actúan píxel por píxel, así que su efecto completo, con
las dos recuantizaciones intermedias, cabe en una tabla de 256 valores. El
modelo nuevo toma como entrada la salida del ADD y la placa convierte cada
píxel con la tabla. La tabla se obtiene ejecutando el modelo original, de modo
que la salida es idéntica bit a bit; el script lo comprueba.

Uso: python -I quitar_reescalado.py <modelo.tflite> [<carpeta imagenes_prueba>] [--id=<nombre>]
Escribe junto al modelo: <nombre>_sin_reescalado.tflite, el .h para la placa
(modelo_plagas_citrusuat_<lado>_sin_reescalado_int8.h) y la tabla en .npy.
Con --id, el .h define MODELO_ID (p. ej. nb10_completa_s42): la placa lo
informa y los registros de pruebas distinguen qué modelo se usó.
"""
import sys
from pathlib import Path

import numpy as np

sys.modules["jax"] = None          # TF 2.21 falla al importar la jax instalada
import tensorflow as tf            # noqa: E402
from tensorflow.lite.python import schema_py_generated as esquema  # noqa: E402
from tensorflow.lite.tools import flatbuffer_utils  # noqa: E402

CLASES = ["acaro_texas", "minador", "sana"]


def operacion(modelo, op):
    codigo = modelo.operatorCodes[op.opcodeIndex]
    return max(codigo.builtinCode, codigo.deprecatedBuiltinCode)


def ejecutar(ruta, entrada, tensor=None):
    interp = tf.lite.Interpreter(model_path=str(ruta), experimental_preserve_all_tensors=True)
    interp.allocate_tensors()
    interp.set_tensor(interp.get_input_details()[0]["index"], entrada)
    interp.invoke()
    return interp.get_tensor(tensor if tensor is not None else interp.get_output_details()[0]["index"])


def main():
    ids = [a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--id=')]
    sys.argv[1:] = [a for a in sys.argv[1:] if not a.startswith('--id=')]
    modelo_id = ids[0] if ids else None
    original = Path(sys.argv[1])
    modelo = flatbuffer_utils.read_model(str(original))
    sg = modelo.subgraphs[0]
    mul, add = sg.operators[0], sg.operators[1]
    assert operacion(modelo, mul) == esquema.BuiltinOperator.MUL and sg.inputs[0] in mul.inputs
    assert operacion(modelo, add) == esquema.BuiltinOperator.ADD and mul.outputs[0] in add.inputs
    entrada, nueva = int(sg.inputs[0]), int(add.outputs[0])
    lado = int(sg.tensors[entrada].shape[1])

    # Tabla: salida del ADD para cada valor de píxel (entrada int8 = píxel - 128)
    pix = np.resize(np.arange(256, dtype=np.int16), (1, lado, lado, 3))
    salida_add = ejecutar(original, (pix - 128).astype(np.int8), nueva)
    tabla = np.zeros(256, np.int8)
    for p in range(256):
        valores = np.unique(salida_add[pix == p])
        assert len(valores) == 1, f"el píxel {p} no da un valor único"
        tabla[p] = valores[0]

    # Cirugía: la entrada pasa a ser la salida del ADD y se quitan las dos operaciones
    sg.inputs = np.array([nueva], dtype=np.int32)
    del sg.operators[:2]
    for firma in modelo.signatureDefs or []:
        for t in firma.inputs:
            if t.tensorIndex == entrada:
                t.tensorIndex = nueva
    destino = original.with_name(original.stem + "_sin_reescalado.tflite")
    flatbuffer_utils.write_model(modelo, str(destino))

    # Verificación: misma salida int8 con imágenes al azar y, si se dan, las de prueba
    rng = np.random.default_rng(0)
    lotes = [rng.integers(0, 256, (1, lado, lado, 3)) for _ in range(20)]
    if len(sys.argv) > 2:
        lotes += [np.clip(np.round(tf.image.resize(tf.image.decode_image(tf.io.read_file(str(f)), channels=3,
                                                                          expand_animations=False),
                                                   [lado, lado]).numpy()), 0, 255)[None].astype(int)
                  for c in CLASES for f in sorted((Path(sys.argv[2]) / c).glob("*.jpg"))]
    for x in lotes:
        a = ejecutar(original, (x - 128).astype(np.int8))
        b = ejecutar(destino, tabla[x])
        assert np.array_equal(a, b), "la salida cambió"
    det = tf.lite.Interpreter(model_path=str(destino)).get_input_details()[0]
    print(f"Verificado con {len(lotes)} imágenes: salida int8 idéntica. "
          f"Operaciones: {len(sg.operators) + 2} -> {len(sg.operators)}")
    print(f"Nueva entrada: {det['shape'].tolist()} {det['dtype'].__name__}, "
          f"escala {det['quantization'][0]:.8f}, cero {det['quantization'][1]}")
    print(f"Valores distintos en la tabla: {len(np.unique(tabla))} de 256")

    datos = destino.read_bytes()
    np.save(destino.with_suffix(".npy"), tabla)
    h = destino.with_name(f"modelo_plagas_citrusuat_{lado}_sin_reescalado_int8.h")
    with open(h, "w", encoding="utf-8") as f:
        f.write(f"// Modelo int8 ({modelo_id or original.stem}, CitrusUAT, {lado}x{lado}) sin la capa de "
                f"reescalado - clases: {', '.join(CLASES)}\n#pragma once\n#include <cstdint>\n\n")
        if modelo_id:
            f.write(f'#define MODELO_ID "{modelo_id}"\n\n')
        f.write("// Entrada: cada píxel (0-255) se convierte con MODELO_TABLA_ENTRADA, que reproduce\n"
                "// el MUL y el ADD de Rescaling(1/127.5, -1) que se quitaron del modelo.\n")
        f.write(f"const int MODELO_ANCHO = {lado}, MODELO_ALTO = {lado};\n")
        f.write(f"const float MODELO_ENTRADA_ESCALA = {det['quantization'][0]:.8f}f;\n"
                f"const int MODELO_ENTRADA_CERO = {det['quantization'][1]};\n")
        f.write("const char* MODELO_CLASES[] = {" + ", ".join(f'"{c}"' for c in CLASES) + "};\n\n")
        f.write("#define MODELO_CON_TABLA 1\nconst int8_t MODELO_TABLA_ENTRADA[256] = {\n")
        for i in range(0, 256, 16):
            f.write("  " + ", ".join(f"{v:4d}" for v in tabla[i:i + 16]) + ",\n")
        f.write("};\n\n")
        f.write(f"const unsigned int modelo_plagas_len = {len(datos)};\n")
        f.write("alignas(16) const unsigned char modelo_plagas[] = {\n")
        for i in range(0, len(datos), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in datos[i:i + 12]) + ",\n")
        f.write("};\n")
    print("Escrito:", destino.name, "|", h.name, "|", destino.with_suffix(".npy").name)


if __name__ == "__main__":
    main()
