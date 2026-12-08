# Clasificación de plagas en hojas de naranjo con TinyML

Sistema que clasifica fotografías de hojas de naranjo en tres categorías
(**ácaro de Texas**, **minador de los cítricos** y **hoja sana**) dentro de un
microcontrolador de 325 pesos, sin computadora ni conexión a internet. Usa una
red convolucional ligera (MobileNetV2) cuantizada a enteros de 8 bits y se
ejecuta en una **Seeed Studio XIAO ESP32-S3 Sense** con su cámara OV3660.

Proyecto de estadía de la carrera de Ingeniería en Tecnologías de la
Información, Universidad Politécnica de Victoria (Cd. Victoria, Tamaulipas),
septiembre a diciembre de 2026, con la asesoría del Dr. Said Polanco Martagón
(asesor empresarial).

> **English summary.** A TinyML system that classifies orange leaves (Texas
> citrus mite, citrus leafminer, healthy) on a XIAO ESP32-S3 Sense board,
> offline. MobileNetV2 (α = 0.35, 160×160, int8) reaches a macro F1 of
> 0.940 ± 0.035 over ten leaf-level splits of the CitrusUAT dataset; on the
> board it classifies 44 of 45 test leaves correctly in each of four
> rotations, with the same answers as the reference interpreter on the PC.
> The repository includes the training notebooks, the Arduino firmware, the
> conversion and validation tools, and the thesis (in Spanish).

<p align="center">
  <img src="docs/img/foto_montaje.jpg" width="460" alt="La placa clasificando una hoja impresa con minador y la página web que sirve la propia placa">
</p>

## Resultados

Modelo final: MobileNetV2 con multiplicador de anchura de 0.35, entrada de
160×160, cuantizado a int8, entrenado con giros de 90° y con el promedio de
los cuatro giros al clasificar. Todas las cifras de exactitud son del modelo
cuantizado.

| Métrica | Valor |
|---|---|
| F1 macro, 10 particiones por hoja (prueba) | **0.940 ± 0.035** |
| En la placa, 45 hojas de prueba × 4 giros | 176 de 180 correctas (F1 0.978); 45 de 45 hojas con la misma respuesta en los cuatro giros |
| Placa contra la computadora | Misma clase en las 180 clasificaciones |
| Tamaño del modelo | 630.5 KB (1,592 KB en punto flotante) |
| Tiempo de una inferencia en la placa | 496 ms (724 ms antes de sustituir la capa de reescalado) |
| Sistema completo con cámara y cuatro giros | Un resultado cada 2.7 s |
| Memoria de trabajo del modelo | 775 KB, en la PSRAM |
| Firmware | 1.83 MB, 22 % de la memoria de programa |
| Potencia de la placa | 0.41 W en reposo, 0.50 W clasificando, 0.80 W con Wi-Fi |

Por categoría (media de las 10 particiones; cada prueba tiene 15 hojas de cada
categoría):

| Categoría | Precisión | Exhaustividad | F1 |
|---|---|---|---|
| Ácaro de Texas | 0.909 | 0.987 | 0.944 |
| Minador de los cítricos | 0.986 | 0.940 | 0.962 |
| Hoja sana | 0.943 | 0.893 | 0.913 |

El error más frecuente es tomar por ácaro una hoja sana: el daño del ácaro es
un punteado muy fino.

<p align="center">
  <img src="docs/img/fig_confusion_final.png" width="380" alt="Matriz de confusión del modelo final">
  <img src="docs/img/fig_latencia_plagas.png" width="420" alt="Tiempo de inferencia en la placa">
</p>

## Cómo funciona

1. **Datos.** Se usó [CitrusUAT](https://doi.org/10.1016/j.dib.2023.109908):
   100 hojas de cada categoría, fotografiadas en estudio. Cada hoja se recorta
   con su máscara, se centra en un cuadro de 640×640 y se comprueba que no
   haya fotos repetidas de la misma hoja (coincidencia de puntos SIFT con
   RANSAC): las 300 fotos resultaron ser 299 hojas distintas. La partición
   70/15/15 se hace por hoja y se repite con 10 semillas.
2. **Modelo.** MobileNetV2 preentrenada con ImageNet, ajustada por
   transferencia a las tres categorías (414,051 parámetros). La aumentación
   incluye giros de 90°, rotaciones de hasta 45°, acercamientos y
   desplazamientos.
3. **Cuantización.** Cuantización posterior al entrenamiento a int8, con 224
   imágenes de calibración fijas.
4. **Sustitución del reescalado.** La capa que lleva los píxeles a [−1, 1]
   quedaba en el modelo como una multiplicación y una suma que la placa
   ejecutaba sin aceleración. `herramientas/quitar_reescalado.py` la quita del
   `.tflite` y la reemplaza por una tabla de 256 valores, sin reentrenar y con
   salidas idénticas: la inferencia bajó de 724 a 496 ms.
5. **Firmware.** La placa captura a 1024×768, recorta el centro y lo reduce a
   160×160 con la misma interpolación del entrenamiento. Si no detecta una
   hoja por su color, responde «sin hoja» sin ejecutar el modelo. Si la hay,
   clasifica la imagen en sus cuatro giros, promedia las salidas y solo
   responde si la confianza es de al menos 0.70. Además crea su propia red
   Wi-Fi y sirve una página para usarla desde el celular.

<p align="center">
  <img src="docs/img/fig_pagina_placa.jpg" width="620" alt="Página que sirve la placa: cámara en vivo y evaluación de las imágenes de la microSD">
</p>

## Lo que se aprendió en el camino

El proyecto tuvo dos fases. Primero se construyó y depuró todo el flujo con un
conjunto de calidad de limón (bueno o dañado). Después se aplicó el mismo flujo
a las plagas. El firmware, la calibración de la cámara y las herramientas de
medición se reutilizaron sin cambios.

- **Un 100 % que no era real.** El primer clasificador de plagas, con un
  [conjunto público de Mendeley](https://doi.org/10.1016/j.dib.2024.110713),
  acertó el 100 % de la prueba. Al agrupar las fotos por hoja con SIFT
  resultó que ese conjunto tenía solo tres hojas de mosca blanca y seis
  grupos de cochinilla, y que todas las imágenes de prueba tenían su misma
  hoja en el entrenamiento. Con una partición por hojas, el F1 bajó a
  0.760 ± 0.100. Por eso se cambió a CitrusUAT (cuadernos 06 a 08).
- **El orden de las capas.** En la fase del limón, la red propia (unos 28 mil
  parámetros) tardaba 984 ms por inferencia. Midiendo el tiempo de cada
  operación en la placa, el 77 % se iba en la normalización por lotes, porque
  estaba después de la activación y no se integraba en la convolución. Con el
  orden convolución → normalización → activación bajó a **221 ms (4.45 veces
  menos)**, ocupa 37.1 KB y dejó de perder exactitud al cuantizar (cuadernos
  04 y 05).
- **La orientación de la hoja.** Todas las hojas de CitrusUAT están
  fotografiadas acostadas, así que el modelo fallaba con hojas giradas y
  ninguna métrica de prueba lo mostraba. Con giros de 90° en el entrenamiento
  y el promedio de los cuatro giros en la placa, la respuesta ya no depende de
  la orientación: antes, solo 29 de 45 hojas daban la misma respuesta en los
  cuatro giros; ahora, 45 de 45 (cuadernos 10 y 11).
- **El enfoque de la cámara.** Con imágenes impresas, el minador y la hoja
  sana se reconocen bien, pero el ácaro casi no. En una simulación, con dos
  píxeles de desenfoque el ácaro pasa de 15 a 3 aciertos de 15: el desenfoque
  borra su punteado fino. Para plagas con síntomas finos, la calidad de la
  captura importa tanto como el modelo.

## Contenido del repositorio

```
├── docs/           tesina y presentación (PDF) e imágenes de este README
├── notebooks/      entrenamiento y experimentos (Colab o la computadora)
├── modelos/        modelos int8 (.tflite) del limón y de plagas
├── firmware/       programas de Arduino para la XIAO ESP32-S3 Sense
├── herramientas/   conversión del modelo, validación en la placa y análisis
├── demo_web/       página de demostración que corre en la computadora
├── datos/          45 imágenes de prueba y enlaces a los conjuntos completos
└── resultados/     resultados de los experimentos y de las mediciones
```

### Cuadernos

| Cuaderno | Fase | Qué hace |
|---|---|---|
| `01_dataset_y_baseline` | Limón | Análisis del conjunto, partición 70/15/15 y red propia |
| `02_transfer_learning_y_cuantizacion` | Limón | MobileNetV1 por transferencia y cuantización int8 |
| `03_ablacion_aumentacion` | Limón | Efecto de la aumentación ante 10 perturbaciones, 10 semillas |
| `04_bn_fusionado` | Limón | Red con el orden convolución → normalización → activación |
| `05_semillas_bn_fusionado` | Limón | Comparación de los dos órdenes con 10 semillas |
| `clasificador_plagas_naranjo` | Plagas, Mendeley | Primer clasificador (el 100 % con fuga) |
| `06_duplicados_plagas` | Plagas, Mendeley | Búsqueda de casi duplicados con firmas perceptuales |
| `07_particion_por_hojas_plagas` | Plagas, Mendeley | Agrupación por hoja con SIFT y partición por hojas |
| `08_plagas_citrusuat` | Plagas, CitrusUAT | Preparación, independencia y MobileNetV2 a 160 y 96 px |
| `09_aumentacion_camara` | Plagas, CitrusUAT | Aumentación con desenfoque, ruido y brillo |
| `10_orientacion_robustez` | Plagas, CitrusUAT | Tres formas de entrenar ante la orientación de la hoja |
| `11_tta_semillas` | Plagas, CitrusUAT | Promedio de los cuatro giros, 10 semillas (modelo final) |

Los cuadernos 01 a 05 y el primer clasificador se corrieron en Google Colab
con una GPU T4 y leen sus datos de Google Drive. Del 06 en adelante también se
pueden correr en la computadora con los programas `herramientas/correr_XX_local.py`.

### Modelos

| Archivo | Descripción |
|---|---|
| `modelos/plagas/modelo_orientacion_160_s42_int8.tflite` | Modelo final de plagas (cuaderno 11, semilla 42) |
| `modelos/plagas/modelo_orientacion_160_s42_int8_sin_reescalado.tflite` | El mismo, sin la capa de reescalado (el que usa la placa) |
| `modelos/plagas/modelo_orientacion_160_s42_int8_sin_reescalado.npy` | Tabla de 256 valores que sustituye al reescalado |
| `modelos/limon/cnn_bnfus_int8.tflite` | Red propia del limón con el orden corregido (37.1 KB) |
| `modelos/limon/baseline_int8.tflite` | Red propia del limón con el orden original (38.8 KB) |

## Cómo reproducirlo

### Requisitos

- Python 3.11 y las bibliotecas de `requirements.txt`:
  `pip install -r requirements.txt`
- Arduino IDE 2 o `arduino-cli`, con el núcleo `esp32` de Espressif (se usó
  la versión 3.3.11).
- Seeed Studio XIAO ESP32-S3 Sense. Opcional: tarjeta microSD en FAT32.

Los comandos se ejecutan desde la raíz del repositorio.

### 1. Datos

Los conjuntos completos no caben en el repositorio. En
[`datos/README.md`](datos/README.md) están los enlaces y cómo prepararlos. Para
probar la placa y la página de demostración bastan las 45 imágenes de prueba
que ya vienen en `datos/imagenes_prueba/`.

### 2. Entrenamiento

En Colab basta con abrir el cuaderno y ejecutarlo. El 08 descarga CitrusUAT de
Zenodo, prepara las hojas y las guarda en Google Drive, en
`MyDrive/citrusuat_plagas`. Para correr los cuadernos 08 a 11 en la
computadora, descarga esa carpeta en `citrusuat_local/citrusuat_plagas` y
ejecuta:

```
python -I herramientas/correr_08_local.py citrusuat_local/citrusuat_plagas
python -I herramientas/mascaras_hojas.py citrusuat_local/citrusuat_plagas/imagenes citrusuat_local/citrusuat_plagas/nb10
python -I herramientas/correr_11_local.py citrusuat_local/citrusuat_plagas
```

Agrega `rapida` al final para una prueba corta. En CPU, cada entrenamiento
tarda unos 2.5 minutos; los 20 del cuaderno 11, cerca de una hora.

### 3. Preparar el modelo para la placa

```
python -I herramientas/quitar_reescalado.py modelos/plagas/modelo_orientacion_160_s42_int8.tflite datos/imagenes_prueba --id=nb11_orientacion_s42
```

Escribe junto al modelo el `.tflite` sin reescalado, la tabla `.npy` y el
archivo `.h` para la placa, y comprueba que las salidas sean idénticas. El
`.h` se copia como `modelo.h` en la carpeta del firmware.
`firmware/clasificador_plagas_xiao/modelo.h` ya contiene el modelo final.

### 4. Compilar y cargar el firmware

1. Instala la biblioteca `firmware/libreria/alejandro.z-project-1_inferencing.zip`
   (en el IDE: *Programa → Incluir biblioteca → Añadir biblioteca .ZIP*). Es la
   biblioteca que exportó Edge Impulse para el modelo del limón; el firmware
   de plagas solo usa de ella TensorFlow Lite Micro con las rutinas
   optimizadas ESP-NN.
2. Abre `firmware/clasificador_plagas_xiao/clasificador_plagas_xiao.ino`.
3. En *Herramientas*: placa **XIAO_ESP32S3**, **PSRAM: OPI PSRAM**,
   **Partition Scheme: Maximum APP (7.9MB No OTA/No FS)** y **USB CDC On
   Boot: Enabled**. Sin la PSRAM en OPI la cámara y el modelo no arrancan.
4. Compila y carga. La primera compilación tarda de 15 a 25 minutos.

Con `arduino-cli`:

```
arduino-cli compile -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB --build-path C:\b\plagas firmware/clasificador_plagas_xiao
arduino-cli upload -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB --input-dir C:\b\plagas -p COM9
```

En Windows conviene una ruta de compilación corta (`--build-path`): con rutas
largas la compilación falla con «opening dependency file».

Otros programas de `firmware/`:

| Carpeta | Para qué sirve |
|---|---|
| `clasificador_plagas_xiao` | Sistema final: cámara, cuatro giros, Wi-Fi y microSD |
| `validacion_plagas_xiao` | Recibe imágenes por el puerto serie y devuelve la salida del modelo; necesita el mismo `modelo.h` |
| `clasificador_limon_xiao` | Clasificador de calidad de limón con cámara (fase de validación) |
| `validacion_serial_xiao` | Validación por puerto serie del modelo del limón |
| `diagnostico_camara_xiao` | Mide la respuesta de color del sensor con escenas de referencia |

Si cambias `firmware/pagina_xiao.html`, regenera `pagina.h` con
`python -I firmware/generar_pagina_xiao.py`.

### 5. Validar en la placa

Envía las 45 imágenes de prueba en sus cuatro giros, compara la respuesta de
la placa con la del intérprete de la computadora y escribe el resultado en
`resultados/plagas/placa/`:

```
python -I herramientas/validar_giros_xiao.py --puerto COM9 --tflite modelos/plagas/modelo_orientacion_160_s42_int8_sin_reescalado.tflite
```

Cierra antes el Monitor Serie del IDE: solo un programa puede abrir el puerto.

### 6. Usarlo

- **Sin computadora:** conecta el celular a la red **XIAO-Plagas** (clave
  `tinyml2026`, definida en el firmware) y abre `http://192.168.4.1`. Desde
  ahí se ve la cámara en vivo, se puede mandar una foto o evaluar las
  imágenes de la microSD.
- **Con la computadora:** `python -I demo_web/servidor_demo.py` busca la placa,
  abre `http://localhost:8000` y permite clasificar las 45 imágenes de prueba
  o cualquier foto, y copiarlas a la microSD. Con `--red` también se abre
  desde el celular.
- **Monitor:** `python -I herramientas/monitor_tesis.py --puerto COM9` muestra
  la entrada del modelo, las probabilidades y los tiempos.

Comandos por el puerto serie (115200 baudios):

| Comando | Efecto |
|---|---|
| `TTA,1` / `TTA,0` | Promediar los cuatro giros (por omisión) o usar una sola vista |
| `WIFI,1` / `WIFI,0` | Encender o apagar la red Wi-Fi (se guarda y reinicia la placa) |
| `CAP,1` / `CAP,0` | Captura a 1024×768 con recorte (por omisión) o a 240×240 |
| `CAMARA,0` / `CAMARA,1` | Pausar o reanudar la clasificación con la cámara |
| `PREV,1` / `PREV,0` | Enviar o no la imagen de 160×160 que entra al modelo |
| `EVSD` / `EVSD,k` | Evaluar las imágenes de la microSD, giradas k cuartos de vuelta |
| `REG,1` / `REG` | Activar y mostrar el registro de actividad (para medir el consumo) |
| `PING` | Versión del firmware y estado |

## Herramientas principales

| Programa | Qué hace |
|---|---|
| `quitar_reescalado.py` | Sustituye la capa de reescalado por una tabla y genera el `.h` |
| `validar_giros_xiao.py` | Valida el sistema final en la placa con las hojas giradas |
| `validar_plagas_xiao.py` / `validar_xiao.py` | Validación por puerto serie (plagas / limón) |
| `perf_xiao.py` | Tiempo por tipo de operación en la placa (limón) |
| `analizar_modelo.py` | Operaciones y multiplicaciones por capa de un modelo |
| `metricas_por_categoria.py` | Precisión, exhaustividad y F1 por categoría del modelo final |
| `consumo_energia.py` | Potencia y energía a partir de las lecturas del medidor USB |
| `monitor_tesis.py` | Ventana con la entrada, las probabilidades y los tiempos |
| `diagnostico_camara.py` | Análisis de color del sensor (con `diagnostico_camara_xiao`) |
| `hoja_impresion_plagas.py` | Hoja carta con imágenes de prueba para fotografiarlas impresas |

Por ejemplo, `python -I herramientas/metricas_por_categoria.py` reproduce las
métricas por categoría a partir de `resultados/`.

## Limitaciones

- No se probó con hojas reales en campo. Las pruebas con la cámara se
  hicieron con imágenes en pantalla e impresas, y con ellas el ácaro casi no
  se reconoce.
- Es un clasificador de conjunto cerrado: no tiene una categoría para hojas
  de otras plagas o enfermedades. El detector de hoja por color solo filtra
  escenas sin hoja.
- CitrusUAT tiene 100 hojas por categoría, fotografiadas en estudio sobre un
  fondo uniforme; cada partición de prueba tiene 15 hojas de cada una.
- La potencia es de la placa completa, medida con un medidor USB comercial
  (una medición de cinco minutos por condición).

## Documentos

- [Tesina](docs/tesina.pdf) (en español), con el marco teórico, la metodología
  y todos los resultados. Se omitieron las cartas y formatos institucionales.
- [Presentación](docs/presentacion.pdf) de la exposición final.

## Créditos

- **Autor:** Manuel Alejandro Zapata Morales.
- **Asesor empresarial:** Dr. Said Polanco Martagón.
- **Asesor institucional:** Dr. Jorge Arturo Hernández Almazán.
- Universidad Politécnica de Victoria, Ingeniería en Tecnologías de la
  Información.

Conjuntos de datos: CitrusUAT (Gómez-Flores, Garza-Saldaña y Varela-Fuentes,
2024), el conjunto de hojas de naranjo de Emon, Ahad y Rabbany (2024) y el
Lemon Quality Dataset de Kaggle. Las referencias completas están en
[`datos/README.md`](datos/README.md).

## Licencia

El código de este repositorio se distribuye con la [licencia MIT](LICENSE).
Excepciones:

- Las imágenes de `datos/imagenes_prueba/` son de CitrusUAT (CC BY 4.0),
  recortadas y redimensionadas.
- `firmware/libreria/` contiene el SDK de Edge Impulse, con sus propias
  licencias (BSD 3-Clause Clear y Apache 2.0), incluidas dentro del archivo.
- La tesina y la presentación de `docs/` se incluyen para consulta.

## Cómo citar

```bibtex
@thesis{zapata2026tinyml,
  author      = {Zapata Morales, Manuel Alejandro},
  title       = {Desarrollo de un sistema TinyML para la clasificación de plagas
                 en cultivos mediante redes neuronales convolucionales ligeras},
  type        = {Tesina de estadía},
  institution = {Universidad Politécnica de Victoria},
  location    = {Ciudad Victoria, Tamaulipas},
  year        = {2026}
}
```
