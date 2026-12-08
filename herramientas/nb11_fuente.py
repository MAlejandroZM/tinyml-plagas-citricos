# %% [markdown]
# # 11 — Promedio de los cuatro giros (TTA) con diez semillas (CitrusUAT, 160×160)
#
# El notebook 10 comparó tres aumentaciones. Su regla eligió **base**: en el
# puntaje de orientación (media de limpia, 90, 180, 270 y 45°) no difirió de
# forma significativa de **orientacion** (p = 0.075) y fue mejor en las
# condiciones de cámara. Pero ese puntaje diluye justo la falla observada: en
# 90 y 270°, orientacion superó a base en 9 de 10 semillas (+0.076, p = 0.011),
# y con la semilla 42 base solo da la misma clase en los cuatro giros para 30 de
# las 45 hojas de validación.
#
# La placa ahora puede **promediar los cuatro giros**: clasifica la imagen
# girada 0, 90, 180 y 270° y suma las cuatro salidas int8. Las cuatro vistas de
# una hoja y de esa hoja girada 90° son las mismas, así que la respuesta no
# depende de cómo se gire la hoja en pasos de 90°, sea cual sea el modelo. Con
# los modelos de la semilla 42 del notebook 10 (evaluar_tta_nb10.py) el
# promedio ayudó en unas condiciones y perjudicó en otras (sobre todo el
# desenfoque de 2 px), así que hace falta medirlo con las diez semillas.
#
# Este notebook vuelve a entrenar **base** y **orientacion** con el mismo código
# y las mismas diez particiones del notebook 10 (completa quedó dominada:
# peor que orientacion en orientación, p = 0.035, y sin ventaja en cámara),
# guarda todos los modelos y evalúa cada uno sin y con el promedio de giros, en
# las mismas 14 condiciones.
#
# **Regla de elección (fijada antes de correr este notebook), con la validación
# y con el promedio de giros, que es como funcionará la placa:**
# 1. Puntaje de orientación con TTA: F1 int8 medio sobre limpia y 45° (con TTA,
#    90, 180 y 270° dan exactamente lo mismo que limpia).
# 2. Gana la variante con mayor puntaje de orientación con TTA. Si no difieren de
#    forma significativa (t pareada, p ≥ 0.05), gana la de mayor puntaje de
#    cámara con TTA (media de las nueve degradaciones).
# 3. Se informa además, para cada variante, el efecto del promedio (con − sin)
#    y cuántas hojas dan la misma clase en los cuatro giros sin promediar.
#
# Aviso: antes de fijar la regla se vieron los resultados con TTA de los tres
# modelos de la semilla 42 del notebook 10 (una de las diez semillas).
#
# La prueba solo se reporta. **Datos:** `citrusuat_plagas` con `imagenes/`,
# `nb08_v2/particion.csv` y `nb10/mascaras_160.npz`. En la PC se ejecuta con
# `correr_11_local.py`.

# %%
import os, sys, json, time, pathlib, importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score, confusion_matrix

SEED = 42
CLASS_NAMES = ["acaro_texas", "minador", "sana"]
TAM, ALPHA, BATCH = 160, 0.35, 32
VARIANTES = ["orientacion", "base"]                  # orden dentro de cada semilla

EN_COLAB = importlib.util.find_spec("google.colab") is not None
PRUEBA_RAPIDA = not EN_COLAB and os.environ.get("NB11_COMPLETO") != "1"
SEMILLAS = [42, 7, 123, 2024, 11, 77, 505, 1337, 88, 360] if not PRUEBA_RAPIDA else [42]
EPOCAS_1, EPOCAS_2 = (20, 40) if not PRUEBA_RAPIDA else (1, 1)

if EN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = pathlib.Path('/content/drive/MyDrive/citrusuat_plagas')
else:
    OUT = pathlib.Path(os.environ['NB11_DATOS'])
RES = OUT / ('nb11' if not PRUEBA_RAPIDA else 'nb11_prueba')
RES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(OUT / 'nb08_v2' / 'particion.csv')
df['ruta'] = [str(OUT / 'imagenes' / a) for a in df.archivo]
assert all(pathlib.Path(r).exists() for r in df.ruta), "Faltan imágenes en citrusuat_plagas/imagenes"
_m = np.load(OUT / 'nb10' / 'mascaras_160.npz')
MASC = np.stack([_m[a.replace('/', '__')] for a in df.archivo]).astype(np.float32)   # (300, 160, 160)
df['i'] = np.arange(len(df))
print("TensorFlow", tf.__version__, "| imágenes:", len(df), "| máscaras:", MASC.shape,
      "| semillas:", len(SEMILLAS), "| resultados en", RES)

# %% [markdown]
# ## 1. Aumentaciones
#
# Las capas trabajan sobre píxeles de 0 a 255, antes del reescalado del modelo, y
# solo actúan durante el entrenamiento. El cambio de fondo se aplica antes que
# todo lo demás, para que la hoja con su fondo nuevo también se gire y se escale.

# %%
class Giro90(tf.keras.layers.Layer):
    """Gira cada imagen 0, 90, 180 o 270° al azar (sin pérdida)."""
    def call(self, x, training=None):
        if not training:
            return x
        k = tf.reshape(tf.random.uniform([tf.shape(x)[0]], 0, 4, dtype=tf.int32), [-1, 1, 1, 1])
        r1, r2, r3 = tf.image.rot90(x, 1), tf.image.rot90(x, 2), tf.image.rot90(x, 3)
        return tf.where(k == 0, x, tf.where(k == 1, r1, tf.where(k == 2, r2, r3)))

class GananciaColor(tf.keras.layers.Layer):
    """Multiplica cada canal por una ganancia al azar: balance de blancos o tinta de impresora."""
    def __init__(self, rango=0.12, **kw):
        super().__init__(**kw)
        self.rango = rango
    def call(self, x, training=None):
        if not training:
            return x
        g = tf.random.uniform([tf.shape(x)[0], 1, 1, 3], 1 - self.rango, 1 + self.rango)
        return tf.clip_by_value(x * g, 0.0, 255.0)

class DesenfoqueAleatorio(tf.keras.layers.Layer):
    def __init__(self, prob=0.5, sigma=(0.3, 1.8), **kw):
        super().__init__(**kw)
        self.prob, self.sigma = prob, sigma
    def call(self, x, training=None):
        if not training:
            return x
        s = tf.random.uniform([], *self.sigma)
        t = tf.range(-3.0, 4.0)
        k1 = tf.exp(-t ** 2 / (2 * s ** 2)); k1 = k1 / tf.reduce_sum(k1)
        k = tf.tile((k1[:, None] * k1[None, :])[:, :, None, None], [1, 1, 3, 1])
        borrosa = tf.nn.depthwise_conv2d(tf.pad(x, [[0, 0], [3, 3], [3, 3], [0, 0]], "REFLECT"),
                                         k, [1, 1, 1, 1], "VALID")
        elige = tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < self.prob
        return tf.where(elige, borrosa, x)

class RuidoGaussiano(tf.keras.layers.Layer):
    def __init__(self, maximo=8.0, **kw):
        super().__init__(**kw)
        self.maximo = maximo
    def call(self, x, training=None):
        if not training:
            return x
        sd = tf.random.uniform([tf.shape(x)[0], 1, 1, 1], 0.0, self.maximo)
        return tf.clip_by_value(x + tf.random.normal(tf.shape(x)) * sd, 0.0, 255.0)

def cambiar_fondo(x, m, prob=0.5):
    """Con probabilidad prob, el fondo (máscara = 0) pasa a un gris al azar con un
    tinte leve y algo de ruido: la hoja deja de depender del tablero gris."""
    b = tf.shape(x)[0]
    gris = tf.random.uniform([b, 1, 1, 1], 20.0, 235.0)
    tinte = tf.random.uniform([b, 1, 1, 3], -25.0, 25.0)
    fondo = tf.clip_by_value(gris + tinte + tf.random.normal(tf.shape(x)) * 6.0, 0.0, 255.0)
    elige = tf.random.uniform([b, 1, 1, 1]) < prob
    return tf.where(tf.logical_and(elige, m < 0.5), fondo, x)

def aumentacion(variante):
    L = tf.keras.layers
    if variante == "base":
        capas = [L.RandomFlip("horizontal_and_vertical"), L.RandomRotation(0.15),
                 L.RandomZoom(0.15), L.RandomContrast(0.15)]
    else:
        capas = [Giro90(), L.RandomFlip("horizontal_and_vertical"),
                 L.RandomRotation(0.125, fill_mode="nearest"),
                 L.RandomZoom((-0.2, 0.3), fill_mode="nearest"),
                 L.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
                 L.RandomContrast(0.15)]
        if variante == "completa":
            capas += [GananciaColor(0.12), L.RandomBrightness(0.2, value_range=(0, 255)),
                      DesenfoqueAleatorio(), RuidoGaussiano()]
    return tf.keras.Sequential(capas, name=f"aumento_{variante}")

AUTOTUNE = tf.data.AUTOTUNE

def cargar(sub, barajar=False, semilla=SEED, aumento=None, fondo=False):
    etiquetas = sub.clase.map(CLASS_NAMES.index).values
    masc = MASC[sub.i.values][..., None]
    def leer(r, m, y):
        img = tf.image.decode_image(tf.io.read_file(r), channels=3, expand_animations=False)
        return tf.image.resize(img, [TAM, TAM]), m, y
    ds = tf.data.Dataset.from_tensor_slices((sub.ruta.values, masc, etiquetas)).map(leer, AUTOTUNE).cache()
    if barajar:
        ds = ds.shuffle(1000, seed=semilla).batch(BATCH)
        if fondo:
            ds = ds.map(lambda x, m, y: (aumento(cambiar_fondo(x, m), training=True), y), AUTOTUNE)
        else:
            ds = ds.map(lambda x, m, y: (aumento(x, training=True), y), AUTOTUNE)
    else:
        ds = ds.batch(BATCH).map(lambda x, m, y: (x, y), AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

# Muestra de las aumentaciones sobre una hoja de cada clase (para revisarlas a ojo)
muestra = pd.concat([df[df.clase == c].head(1) for c in CLASS_NAMES])
fig, axs = plt.subplots(2, 7, figsize=(14, 4.2))
for fila_ax, v in zip(axs, ["base", "orientacion"]):
    aum = aumentacion(v)
    x0, m0, _ = next(iter(tf.data.Dataset.from_tensor_slices(
        (muestra.ruta.values, MASC[muestra.i.values][..., None], np.zeros(3, np.int64)))
        .map(lambda r, m, y: (tf.image.resize(tf.image.decode_image(tf.io.read_file(r), channels=3,
                                                                    expand_animations=False), [TAM, TAM]), m, y))
        .batch(3)))
    fila_ax[0].imshow(x0[0].numpy().astype("uint8")); fila_ax[0].set_title("original", fontsize=8)
    for k, ax in enumerate(fila_ax[1:]):
        xb = cambiar_fondo(x0, m0) if v == "completa" else x0
        ax.imshow(tf.clip_by_value(aum(xb, training=True)[k % 3], 0, 255).numpy().astype("uint8"))
    fila_ax[0].set_ylabel(v, fontsize=9)
for ax in axs.flat:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(RES / 'fig_aumentaciones_nb11.jpg', dpi=150); plt.show()

# %% [markdown]
# ## 2. Modelo, cuantización y condiciones de evaluación
#
# Mismo modelo, fases, callbacks, pesos de clase y calibración fija que los
# notebooks 08 y 09. Las condiciones se aplican a la imagen de 160×160 ya
# redimensionada. Los giros de 45° y la hoja reducida rellenan con el color
# mediano del borde, que es el fondo.

# %%
def crear_modelo():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(TAM, TAM, 3), alpha=ALPHA, include_top=False, weights="imagenet")
    base.trainable = False
    entradas = tf.keras.Input((TAM, TAM, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(entradas)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    salidas = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return tf.keras.Model(entradas, salidas), base

def callbacks():
    return [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)]

def cuantizar(model, sub_train):
    calib = sub_train.sample(min(224, len(sub_train)), random_state=SEED)
    ds_cal = cargar(calib)
    def representativo():
        for x, _ in ds_cal.unbatch():
            yield [tf.expand_dims(x, 0)]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representativo
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv._experimental_disable_per_channel_quantization_for_dense_layers = True
    return conv.convert()

def predecir_int8(tflite, imagenes):
    interp = tf.lite.Interpreter(model_content=tflite)
    interp.allocate_tensors()
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    escala, cero = ent["quantization"]
    pred = []
    for x in imagenes:
        q = np.clip(np.round(x / escala + cero), -128, 127).astype(np.int8)[None]
        interp.set_tensor(ent["index"], q); interp.invoke()
        pred.append(int(np.argmax(interp.get_tensor(sal["index"])[0])))
    return np.array(pred)

def crear_interprete(tflite):
    interp = tf.lite.Interpreter(model_content=tflite)
    interp.allocate_tensors()
    return interp

def salidas_int8(interp, imagenes):
    """Salida int8 (sin descuantizar) de cada imagen: la placa suma estos valores."""
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    escala, cero = ent["quantization"]
    out = []
    for x in imagenes:
        q = np.clip(np.round(x / escala + cero), -128, 127).astype(np.int8)[None]
        interp.set_tensor(ent["index"], q); interp.invoke()
        out.append(interp.get_tensor(sal["index"])[0].astype(np.int32))
    return np.array(out)

def vistas_int8(interp, imagenes):
    """(4, n, 3): salida int8 de cada imagen girada k·90° (antihorario, np.rot90)."""
    return np.stack([salidas_int8(interp, [np.rot90(x, k) for x in imagenes]) for k in range(4)])

def a_uint8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)

def color_borde(x):
    b = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
    return tuple(int(v) for v in np.median(b, axis=0))

def girar(x, ang):
    return np.asarray(Image.fromarray(a_uint8(x)).rotate(ang, resample=Image.BILINEAR,
                                                          fillcolor=color_borde(x))).astype(np.float32)

def escalar(x, f):
    lado = int(round(TAM * f))
    chica = Image.fromarray(a_uint8(x)).resize((lado, lado), Image.BILINEAR)
    lienzo = Image.new("RGB", (TAM, TAM), color_borde(x))
    lienzo.paste(chica, ((TAM - lado) // 2, (TAM - lado) // 2))
    return np.asarray(lienzo).astype(np.float32)

def desenfocar(x, r):
    return np.asarray(Image.fromarray(a_uint8(x)).filter(ImageFilter.GaussianBlur(r))).astype(np.float32)

def con_fondo(x, m, color):
    return np.where(m[..., None] > 0, x, np.array(color, np.float32)).astype(np.float32)

DEGRADACIONES = {
    "giro_90":      lambda x, m, i: np.rot90(x, 1).copy(),
    "giro_180":     lambda x, m, i: np.rot90(x, 2).copy(),
    "giro_270":     lambda x, m, i: np.rot90(x, 3).copy(),
    "giro_45":      lambda x, m, i: girar(x, 45),
    "desenfoque_1": lambda x, m, i: desenfocar(x, 1),
    "desenfoque_2": lambda x, m, i: desenfocar(x, 2),
    "aclarado_20":  lambda x, m, i: x + (255 - x) * 0.20,
    "ruido_8":      lambda x, m, i: np.clip(x + np.random.default_rng(i).normal(0, 8, x.shape), 0, 255).astype(np.float32),
    "calido":       lambda x, m, i: np.clip(x * np.array([1.12, 1.0, 0.88], np.float32), 0, 255),
    "frio":         lambda x, m, i: np.clip(x * np.array([0.88, 1.0, 1.12], np.float32), 0, 255),
    "escala_75":    lambda x, m, i: escalar(x, 0.75),
    "fondo_blanco": lambda x, m, i: con_fondo(x, m, (235, 235, 235)),
    "fondo_cafe":   lambda x, m, i: con_fondo(x, m, (150, 110, 70)),
}
ORIENTACION = ["limpia", "giro_90", "giro_180", "giro_270", "giro_45"]
GIROS_90 = {"giro_90": 1, "giro_180": 2, "giro_270": 3}
CAMARA = ["desenfoque_1", "desenfoque_2", "aclarado_20", "ruido_8", "calido", "frio",
          "escala_75", "fondo_blanco", "fondo_cafe"]

# Las condiciones sobre una imagen de prueba (para revisarlas a ojo)
x_ej = np.concatenate([x.numpy() for x, _ in cargar(df[df.split_42 == 'test'].head(1))])[0]
m_ej = MASC[df[df.split_42 == 'test'].head(1).i.values[0]]
fig, axs = plt.subplots(2, 7, figsize=(14, 4.4))
for ax, (n, f) in zip(axs.flat, [("limpia", lambda x, m, i: x)] + list(DEGRADACIONES.items())):
    ax.imshow(a_uint8(f(x_ej, m_ej, 0))); ax.set_title(n, fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(RES / 'fig_condiciones_nb11.jpg', dpi=150); plt.show()

# %%
def entrenar(semilla, variante):
    col = f'split_{semilla}'
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(semilla)
    sub = {s: df[df[col] == s] for s in ('train', 'val', 'test')}
    y = {s: sub[s].clase.map(CLASS_NAMES.index).values for s in sub}
    ds_tr = cargar(sub['train'], barajar=True, semilla=semilla, aumento=aumentacion(variante),
                   fondo=(variante == "completa"))
    ds = {s: cargar(sub[s]) for s in ('val', 'test')}
    cuenta = np.bincount(y['train'], minlength=len(CLASS_NAMES))
    pesos = {i: cuenta.sum() / (len(cuenta) * c) for i, c in enumerate(cuenta)}

    t0 = time.time()
    model, base = crear_modelo()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(ds_tr, validation_data=ds['val'], epochs=EPOCAS_1,
                   class_weight=pesos, callbacks=callbacks(), verbose=0)
    base.trainable = True
    for capa in base.layers[:-60]:
        capa.trainable = False
    for capa in base.layers:
        if isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(ds_tr, validation_data=ds['val'], epochs=EPOCAS_2,
                   class_weight=pesos, callbacks=callbacks(), verbose=0)
    tflite = cuantizar(model, sub['train'])

    fila = {'variante': variante, 'semilla': semilla,
            'epocas_1': len(h1.history['loss']), 'epocas_2': len(h2.history['loss'])}
    interp = crear_interprete(tflite)
    for s in ('val', 'test'):
        imgs = np.concatenate([x.numpy() for x, _ in ds[s]])
        masc = MASC[sub[s].i.values]
        p_f = np.argmax(model.predict(ds[s], verbose=0), axis=1)
        fila[f'f1_{s}_float32'] = f1_score(y[s], p_f, average='macro')
        v_limpia = vistas_int8(interp, imgs)
        for nombre in ['limpia'] + list(DEGRADACIONES):
            if nombre == 'limpia':
                v = v_limpia
            elif nombre in GIROS_90:
                # vista j de la hoja girada g·90° = vista (g + j) mod 4 de la limpia
                v = np.roll(v_limpia, -GIROS_90[nombre], axis=0)
            else:
                v = vistas_int8(interp, [DEGRADACIONES[nombre](x, masc[i], i) for i, x in enumerate(imgs)])
            sin, con = v[0].argmax(1), v.sum(0).argmax(1)       # una vista / suma de las cuatro
            fila[f'f1_{s}_{nombre}'] = f1_score(y[s], sin, average='macro')
            fila[f'f1_{s}_{nombre}_tta'] = f1_score(y[s], con, average='macro')
            fila[f'iguales_{s}_{nombre}'] = int((v.argmax(2) == v[0].argmax(1)).all(0).sum())
            if s == 'test':
                for suf, pred in (('', sin), ('_tta', con)):
                    rec = recall_score(y[s], pred, average=None, labels=range(3), zero_division=0)
                    for c, r_c in zip(CLASS_NAMES, rec):
                        fila[f'recall_test_{nombre}{suf}_{c}'] = r_c
                    if nombre == 'limpia':
                        fila[f'matriz_test_limpia{suf}'] = json.dumps(
                            confusion_matrix(y[s], pred, labels=range(3)).tolist())
        for suf in ('', '_tta'):
            fila[f'orient_{s}{suf}'] = np.mean([fila[f'f1_{s}_{n}{suf}'] for n in ORIENTACION])
            fila[f'camara_{s}{suf}'] = np.mean([fila[f'f1_{s}_{n}{suf}'] for n in CAMARA])
        fila[f'orient2_{s}_tta'] = np.mean([fila[f'f1_{s}_limpia_tta'], fila[f'f1_{s}_giro_45_tta']])
    fila['minutos'] = (time.time() - t0) / 60
    return fila, tflite

ARCH = RES / 'resultados_semillas.csv'
hechos = pd.read_csv(ARCH) if ARCH.exists() else pd.DataFrame(columns=['variante', 'semilla'])
for semilla in SEMILLAS:
    for variante in VARIANTES:
        if ((hechos.variante == variante) & (hechos.semilla == semilla)).any():
            continue
        fila, tflite = entrenar(semilla, variante)
        hechos = pd.concat([hechos, pd.DataFrame([fila])], ignore_index=True)
        hechos.to_csv(ARCH, index=False)
        (RES / 'modelos').mkdir(exist_ok=True)
        (RES / 'modelos' / f'modelo_{variante}_160_s{semilla}_int8.tflite').write_bytes(tflite)
        print(f"semilla {semilla:5d}  {variante:11s} val sin/con TTA: limpia {fila['f1_val_limpia']:.3f}/"
              f"{fila['f1_val_limpia_tta']:.3f}, orient {fila['orient_val']:.3f}/{fila['orient2_val_tta']:.3f}, "
              f"cámara {fila['camara_val']:.3f}/{fila['camara_val_tta']:.3f}, misma clase en 4 giros "
              f"{fila['iguales_val_limpia']}/45 | prueba: limpia {fila['f1_test_limpia']:.3f}/"
              f"{fila['f1_test_limpia_tta']:.3f} | épocas {fila['epocas_1']}+{fila['epocas_2']} | "
              f"{fila['minutos']:.1f} min", flush=True)

# %% [markdown]
# ## 3. Resultados (media ± desviación estándar muestral), comparación pareada y elección

# %%
from scipy import stats
r = pd.read_csv(ARCH)
CONDS = ORIENTACION + CAMARA
resumen_m = (['f1_val_float32', 'f1_test_float32']
             + [f'{m}_{s}{suf}' for s in ('val', 'test') for m in ('orient', 'camara') for suf in ('', '_tta')]
             + [f'orient2_{s}_tta' for s in ('val', 'test')]
             + [f'f1_{s}_{c}{suf}' for s in ('val', 'test') for c in CONDS for suf in ('', '_tta')]
             + [f'iguales_{s}_{c}' for s in ('val', 'test') for c in CONDS]
             + [f'recall_test_{c}{suf}_{k}' for c in CONDS for suf in ('', '_tta') for k in CLASS_NAMES]
             + ['epocas_1', 'epocas_2', 'minutos'])
resumen = r.groupby('variante')[resumen_m].agg(['mean', 'std']).T.unstack()
pd.set_option('display.width', 250)
print(resumen.loc[['f1_val_limpia', 'f1_val_limpia_tta', 'orient_val', 'orient2_val_tta', 'camara_val',
                   'camara_val_tta', 'iguales_val_limpia', 'f1_test_limpia', 'f1_test_limpia_tta',
                   'orient_test', 'orient2_test_tta', 'camara_test', 'camara_test_tta', 'iguales_test_limpia',
                   'epocas_1', 'epocas_2', 'minutos']].round(4).to_string())
resumen.to_csv(RES / 'resumen.csv')

def comparar(a, b, desc):
    """Diferencia pareada por semilla b − a (dos series indexadas por semilla)."""
    comunes = a.index.intersection(b.index)
    dif = (b[comunes] - a[comunes]).values.astype(float)
    fila = {'comparacion': desc, 'n': len(dif), 'dif': dif.mean(),
            'desv': dif.std(ddof=1) if len(dif) > 1 else np.nan,
            'mayor/igual/menor': f"{(dif > 0).sum()}/{(dif == 0).sum()}/{(dif < 0).sum()}",
            'p_t': np.nan, 'p_wilcoxon': np.nan}
    if len(dif) > 1 and np.any(dif != 0):
        fila['p_t'] = stats.ttest_rel(b[comunes], a[comunes]).pvalue
        fila['p_wilcoxon'] = stats.wilcoxon(dif).pvalue
    return fila

def serie(v, m):
    return r[r.variante == v].set_index('semilla')[m]

filas_c = []
for m in ['orient2_val_tta', 'camara_val_tta', 'f1_val_limpia_tta', 'orient2_test_tta', 'camara_test_tta',
          'f1_test_limpia_tta'] + [f'f1_val_{c}_tta' for c in CONDS] + [f'f1_test_{c}_tta' for c in CONDS]:
    filas_c.append({'metrica': m, **comparar(serie('base', m), serie('orientacion', m), 'orientacion - base')})
for v in ['base', 'orientacion']:
    for m in ['limpia', 'giro_45'] + CAMARA:
        for s in ('val', 'test'):
            filas_c.append({'metrica': f'f1_{s}_{m}',
                            **comparar(serie(v, f'f1_{s}_{m}'), serie(v, f'f1_{s}_{m}_tta'), f'{v}: con TTA - sin TTA')})
    for s in ('val', 'test'):
        filas_c.append({'metrica': f'orient_{s} -> orient2_{s}_tta',
                        **comparar(serie(v, f'orient_{s}'), serie(v, f'orient2_{s}_tta'), f'{v}: con TTA - sin TTA')})
        filas_c.append({'metrica': f'camara_{s}',
                        **comparar(serie(v, f'camara_{s}'), serie(v, f'camara_{s}_tta'), f'{v}: con TTA - sin TTA')})
comp = pd.DataFrame(filas_c)
print("\nComparación pareada por semilla\n" + comp.round(4).to_string(index=False))
comp.to_csv(RES / 'comparacion.csv', index=False)

# Elección con la regla fijada al inicio
medias = r.groupby('variante')['orient2_val_tta'].mean().sort_values(ascending=False)
primera, segunda = medias.index[0], medias.index[1]
p_or = comparar(serie(segunda, 'orient2_val_tta'), serie(primera, 'orient2_val_tta'), '')['p_t']
camara = r.groupby('variante')['camara_val_tta'].mean()
if np.isnan(p_or) or p_or >= 0.05:
    elegida = primera if camara[primera] >= camara[segunda] else segunda
    motivo = (f"orientación con TTA sin diferencia significativa entre {primera} y {segunda} "
              f"({medias[primera]:.3f} contra {medias[segunda]:.3f}, p = {p_or:.3f}); decide el puntaje de "
              f"cámara con TTA ({camara[primera]:.3f} contra {camara[segunda]:.3f})")
else:
    elegida = primera
    motivo = (f"mayor puntaje de orientación con TTA ({medias[primera]:.3f} contra {medias[segunda]:.3f}, "
              f"p = {p_or:.3f})")
print(f"\nVariante elegida: {elegida} con promedio de giros — {motivo}")
(RES / 'eleccion.json').write_text(json.dumps({'variante': elegida, 'tta': True, 'motivo': motivo},
                                              ensure_ascii=False, indent=1), encoding='utf-8')

# Figura: F1 de prueba int8 por condición, sin y con promedio de giros
colores = {'base': '#2a78d6', 'orientacion': '#eb6834'}
nombres = {'base': 'aumentación del notebook 08', 'orientacion': 'con giros y escala'}
series = [(v, suf) for v in ['base', 'orientacion'] for suf in ('', '_tta')]
fig, ax = plt.subplots(figsize=(11, 4.3))
for k, (v, suf) in enumerate(series):
    sub = r[r.variante == v]
    cols = [f'f1_test_{c}{suf}' for c in CONDS]
    ax.bar(np.arange(len(CONDS)) + (k - 1.5) * 0.2, sub[cols].mean(), 0.18,
           yerr=sub[cols].std(ddof=1) if len(sub) > 1 else None, capsize=2, color=colores[v],
           alpha=1.0 if suf else 0.45, label=nombres[v] + (', promedio de 4 giros' if suf else ', una vista'))
ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([c.replace('_', ' ') for c in CONDS], fontsize=8, rotation=30)
ax.set_ylabel('F1 macro de prueba (int8)'); ax.set_ylim(0, 1); ax.grid(axis='y', alpha=.3)
ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
plt.tight_layout(); plt.savefig(RES / 'fig_tta_nb11.png', dpi=300); plt.show()
