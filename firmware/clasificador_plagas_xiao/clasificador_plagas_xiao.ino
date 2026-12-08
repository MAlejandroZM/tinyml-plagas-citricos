/*
 * ============================================================================
 *  Clasificador de plagas en hojas de naranjo con cámara - TinyML
 * ============================================================================
 *
 *  Proyecto:  Sistema TinyML para la clasificación de plagas en cultivos
 *  Hardware:  Seeed Studio XIAO ESP32-S3 Sense (sensor OV3660)
 *  Modelo:    MobileNetV2 α = 0.35, 160x160, int8, sin la capa de reescalado
 *             (notebook 08 y quitar_reescalado.py); clases ácaro de Texas,
 *             minador y sana
 *
 *  Captura con la configuración depurada en la fase del limón
 *  (clasificador_limon_xiao.ino): RGB565, doble búfer, cuadro más reciente,
 *  balance de blancos automático y volteo vertical del OV3660. La imagen se
 *  clasifica con el mismo intérprete de validacion_plagas_xiao.ino: el
 *  TensorFlow Lite Micro con ESP-NN de la librería de Edge Impulse, sin
 *  modificarla.
 *
 *  DOS MODOS DE CAPTURA (comando CAP,1 / CAP,0; tecla C del monitor)
 *    1 (por omisión): 1024x768, recorte central de 640x640 y reducción a
 *      160x160. Reproduce la del entrenamiento: las hojas se guardaron a
 *      640x640 y tf.image.resize las llevó a 160 (bilineal con centros de
 *      píxel, que a escala 4 promedia bloques de 2x2).
 *    0: 240x240 directa del sensor, reducida a 160 (la del limón, 240 -> 96).
 *  Ambos usan la misma interpolación bilineal, leída directamente del búfer
 *  RGB565 sin convertir el cuadro completo.
 *
 *  DOS AJUSTES DEL SENSOR (comando AJ,0 / AJ,1; tecla A del monitor)
 *    0 (por omisión): los de fábrica del OV3660.
 *    1: nitidez al máximo (+3) y reducción de ruido apagada.
 *
 *  FUNCIONAMIENTO SIN COMPUTADORA (Wi-Fi propio y microSD)
 *    La placa crea la red Wi-Fi «XIAO-Plagas» (clave tinyml2026) y sirve en
 *    http://192.168.4.1 una página (pagina.h, generada de pagina_xiao.html)
 *    con el resultado en vivo. Desde la página se puede clasificar con la
 *    cámara, enviar una foto del celular (la página la reduce a 160x160) o
 *    clasificar las imágenes guardadas en la microSD, una por una o todas
 *    («Evaluar»). WIFI,0 / WIFI,1 apagan o encienden la red (se guarda y la
 *    placa se reinicia); sin red, el consumo es solo el de la clasificación.
 *
 *    Las imágenes de la microSD son las de prueba ya reducidas a 160x160 en
 *    RGB crudo (76,800 bytes), en /plagas/<clase>/<nombre>.rgb. Se copian
 *    desde la página de la computadora (comando SDW) o con un lector de
 *    tarjetas (demo_web/preparar_microsd.py). La microSD usa el GPIO21, el
 *    mismo del LED: con tarjeta, el LED no parpadea.
 *
 *  IMAGEN DESDE LA COMPUTADORA (comando IMG; demo_web/servidor_demo.py)
 *    Con el protocolo de validacion_plagas_xiao.ino: la placa responde GO,
 *    recibe 160 filas RGB en hexadecimal (responde K a cada una salvo la
 *    última) y clasifica esa imagen en lugar de la de la cámara. CAMARA,0
 *    pausa la clasificación continua con la cámara y CAMARA,1 la reanuda.
 *
 *  Salida compatible con monitor_tesis.py: probabilidad por clase, línea CSV
 *  (al final: fuente, nombre y clase real) y, con el comando PREV,1, la
 *  imagen de 160x160 que entra al modelo. Si no hay computadora conectada
 *  no se escribe nada por el puerto serie.
 *
 *  DETECTOR DE HOJA
 *    Antes de clasificar se cuenta la fracción de píxeles «de hoja» de la
 *    entrada (tono entre 50 y 150°, saturación > 60, valor > 40; el criterio
 *    de mascaras_hojas.py). Con menos de UMBRAL_HOJA la placa responde
 *    «sin_hoja» en lugar de forzar una de las tres clases: el modelo es de
 *    conjunto cerrado y ante una pared o una mesa respondía «minador» con
 *    0.99. Las 300 hojas de CitrusUAT dan 0.16 o más; escenas sin hoja,
 *    entre 0.01 y 0.07. Es un filtro para escenas claramente sin hoja: una
 *    superficie amarillo verdosa puede pasarlo. Desde la versión 5, sin hoja
 *    NO se ejecuta el modelo (hasta la 4 se ejecutaba y solo se cambiaba la
 *    respuesta): las probabilidades y el tiempo de inferencia salen en cero.
 *
 *  REGISTRO DE ACTIVIDAD (comandos REG,1 / REG,0 / REG / REG,BORRAR)
 *    Con REG,1 (se guarda) la placa anota cada 30 s en su memoria no volátil
 *    los acumulados desde el arranque: resultados, inferencias ejecutadas,
 *    veces sin hoja y tiempo de inferencia. Sirve para comprobar qué hizo
 *    mientras estaba en el medidor de corriente, sin computadora. Conserva los
 *    últimos 8 arranques y, de cada uno, los últimos 15 min. REG los muestra.
 *
 *  PUERTO SERIE SIN LECTOR
 *    Con el cable de datos conectado pero el puerto cerrado, el controlador
 *    USB sigue dando por conectada a la computadora y cada escritura esperaba
 *    hasta 2 s: la placa casi dejaba de clasificar. lector_activo() lo detecta
 *    y deja de escribir.
 *
 *  GIRO (página de la placa y comando EVSD,k)
 *    Las imágenes de la microSD se pueden clasificar giradas k cuartos de
 *    vuelta (antihorario, como np.rot90), para mostrar que el modelo del
 *    notebook 10 no depende de la orientación de la hoja.
 *
 *  PROMEDIO DE LOS CUATRO GIROS (comando TTA,1 / TTA,0; se guarda)
 *    Con TTA,1 (por omisión) cada clasificación ejecuta el modelo con la
 *    entrada girada 0, 90, 180 y 270° y promedia las cuatro salidas (suma
 *    entera de los valores int8, que no depende del orden). Las cuatro vistas
 *    de una hoja y de esa hoja girada 90° son las mismas, así que la
 *    respuesta no cambia al girar la hoja en pasos de 90°: queda garantizado
 *    por construcción, no solo por el entrenamiento. Cuesta cuatro
 *    inferencias por clasificación; la línea CSV informa el tiempo total y el
 *    número de vistas (la latencia de una inferencia es su cociente).
 *
 *  CONFIGURACIÓN (Herramientas del IDE, o FQBN de arduino-cli):
 *    esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB
 * ============================================================================
 */

#include <alejandro.z-project-1_inferencing.h>   // aporta TFLite Micro con ESP-NN
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_interpreter.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "edge-impulse-sdk/tensorflow/lite/schema/schema_generated.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include <WiFi.h>
#include <WebServer.h>
#include <SPI.h>
#include <SD.h>
#include <Preferences.h>
#include "modelo.h"   // modelo_plagas_citrusuat_160_sin_reescalado_int8.h
#include "pagina.h"   // página web comprimida (firmware/generar_pagina_xiao.py)

#ifndef MODELO_CON_TABLA
#error "modelo.h debe ser el exportado por quitar_reescalado.py (con MODELO_TABLA_ENTRADA)"
#endif
#ifndef MODELO_ID
#define MODELO_ID "nb08_base_s42"   // modelo.h exportado antes de que llevara su nombre
#endif

/* Pines de la cámara de la XIAO ESP32-S3 Sense (GPIO13 = PCLK, GPIO14 = Y6:
 * no configurarlos como entradas, ver la modificación 12 del limón). */
#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     10
#define SIOD_GPIO_NUM     40
#define SIOC_GPIO_NUM     39
#define Y9_GPIO_NUM       48
#define Y8_GPIO_NUM       11
#define Y7_GPIO_NUM       12
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       16
#define Y4_GPIO_NUM       18
#define Y3_GPIO_NUM       17
#define Y2_GPIO_NUM       15
#define VSYNC_GPIO_NUM    38
#define HREF_GPIO_NUM     47
#define PCLK_GPIO_NUM     13
#define LED_INTERNO       21   // lógica invertida: LOW = encendido
#define SD_CS             21   // la microSD usa el mismo pin que el LED

#define N_CLASES          3
#define N_BYTES           (MODELO_ANCHO * MODELO_ALTO * 3)
#define UMBRAL_CONFIANZA  0.70f   // por debajo: "sin_clasificar"
#define UMBRAL_HOJA       0.08f   // fracción mínima de píxeles de hoja; por debajo: "sin_hoja"
#define PERIODO_MS        500     // pausa entre clasificaciones
#define N_CALENTAMIENTO   3       // inferencias que no entran en las estadísticas

#define WIFI_NOMBRE       "XIAO-Plagas"
#define WIFI_CLAVE        "tinyml2026"
#define SD_CARPETA        "/plagas"
#define MAX_IMAGENES_SD   300

static camera_config_t camera_config = {
    .pin_pwdn     = PWDN_GPIO_NUM,
    .pin_reset    = RESET_GPIO_NUM,
    .pin_xclk     = XCLK_GPIO_NUM,
    .pin_sscb_sda = SIOD_GPIO_NUM,
    .pin_sscb_scl = SIOC_GPIO_NUM,
    .pin_d7       = Y9_GPIO_NUM,
    .pin_d6       = Y8_GPIO_NUM,
    .pin_d5       = Y7_GPIO_NUM,
    .pin_d4       = Y6_GPIO_NUM,
    .pin_d3       = Y5_GPIO_NUM,
    .pin_d2       = Y4_GPIO_NUM,
    .pin_d1       = Y3_GPIO_NUM,
    .pin_d0       = Y2_GPIO_NUM,
    .pin_vsync    = VSYNC_GPIO_NUM,
    .pin_href     = HREF_GPIO_NUM,
    .pin_pclk     = PCLK_GPIO_NUM,
    .xclk_freq_hz = 20000000,
    .ledc_timer   = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,
    .pixel_format = PIXFORMAT_RGB565,     // sin JPEG
    .frame_size   = FRAMESIZE_XGA,        // el mayor de los dos modos: fija el tamaño de los búferes
    .jpeg_quality = 10,
    .fb_count     = 2,                    // doble búfer y cuadro más reciente:
    .fb_location  = CAMERA_FB_IN_PSRAM,   // sin ellos la imagen sale verdosa
    .grab_mode    = CAMERA_GRAB_LATEST,
};

struct ModoCaptura {
    framesize_t tamano;
    int ancho, alto, recorte;    // cuadro del sensor y lado del recorte central
    const char *nombre;
};
static const ModoCaptura MODOS[2] = {
    {FRAMESIZE_240X240, 240, 240, 240, "240x240 -> 160"},
    {FRAMESIZE_XGA, 1024, 768, 640, "1024x768, recorte 640 -> 160"},
};
static int modo = 1;
static int ajuste = 0;

static uint8_t *entrada_rgb = nullptr;   // 160x160x3 en RGB: lo que entra al modelo
static tflite::MicroMutableOpResolver<8> resolvedor;
static tflite::MicroInterpreter *interprete = nullptr;
static uint8_t *arena = nullptr;
static size_t arena_bytes = 0;

static uint32_t n_inferencias = 0, n_medidas = 0;
static uint64_t t_captura_acum = 0, t_inferencia_acum = 0;
static bool enviar_previa = false;
static bool camara_activa = true;          // CAMARA,0 la pausa
static bool tta = true;                    // TTA,0: una sola vista (sin girar)
static char cmd_linea[96];
static char fila_hex[MODELO_ANCHO * 6 + 16];   // una fila de la imagen de la computadora

/* ---- Estado compartido con la página web (la atiende una tarea en el
 * núcleo 0; la clasificación corre en loop(), en el núcleo 1) ------------ */
static SemaphoreHandle_t mutex_estado = nullptr, mutex_sd = nullptr;
static WebServer servidor(80);
static Preferences preferencias;
static bool wifi_activo = false;
static bool sd_ok = false;
static uint32_t sd_mb = 0;

struct Resultado {
    uint32_t n;
    float prob[N_CLASES];
    int mejor, vistas;
    bool confiable;
    float t_cap, t_inf, hoja;
    uint32_t heap;
    char fuente[12], nombre[48], real[16];
};
static Resultado ultimo = {};
static uint8_t *previa_rgb = nullptr;    // entrada del último resultado
static uint8_t *pedido_rgb = nullptr;    // foto recibida por la página
static uint8_t *web_rgb = nullptr;       // trabajo de la tarea web (JPEG)
static uint8_t *sd_rgb = nullptr;        // recepción por serie para la microSD

enum TipoPedido { PEDIDO_NINGUNO, PEDIDO_RGB, PEDIDO_SD };
static volatile TipoPedido pedido = PEDIDO_NINGUNO;
static char pedido_ruta[80], pedido_nombre[48], pedido_real[16];
static int pedido_giro = 0;
static char cmd_web[16];
static volatile bool hay_cmd_web = false;

struct ImagenSD { char clase[16]; char nombre[40]; };
static ImagenSD *imagenes_sd = nullptr;
static int n_imagenes_sd = 0;

struct Evaluacion {
    bool activa, cancelar;
    int k, total, aciertos, giro;
    int matriz[N_CLASES][N_CLASES];
    double t_inf_suma;
    char errores[900];
};
static Evaluacion eval_sd = {};

/* ---- Registro de actividad (ver REGISTRO DE ACTIVIDAD) ------------------- */
#define REG_ARRANQUES  8
#define REG_FILAS      30
#define REG_PERIODO_S  30
struct FilaRegistro {
    uint32_t t_s, n_res, n_inf, n_sin, t_inf_ms;   // acumulados desde el arranque
    uint32_t config;                               // bit 0 tta, 1 wifi, 2 cámara
};
struct Registro {
    uint32_t arranque;
    uint8_t motivo, n, libre[2];
    FilaRegistro f[REG_FILAS];
};
static Preferences pref_registro;
static Registro registro = {};
static bool reg_activo = false;
static uint32_t reg_ultima = 0;
static uint32_t cuenta_res = 0, cuenta_inf = 0, cuenta_sin = 0;
static uint64_t cuenta_t_inf_us = 0;

/* ¿Hay alguien leyendo el puerto? flush() espera a que se vacíe y, si en 250 ms
 * no avanza, da la conexión por terminada (hasta que la computadora vuelva a
 * leer), de modo que ninguna escritura se queda esperando. */
static bool lector_activo()
{
    if (!Serial) return false;
    if (Serial.availableForWrite() < 2048) Serial.flush();
    return (bool)Serial && Serial.availableForWrite() >= 1024;
}

/* ------------------------------------------------------------------------ */
static void reportar_memoria(const char *etapa)
{
    Serial.printf("[MEM] %s\n", etapa);
    Serial.printf("      SRAM libre    : %7u bytes (mayor bloque %u)\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    Serial.printf("      PSRAM libre   : %7u bytes de %u totales\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                  (unsigned)ESP.getPsramSize());
}

static int clase_indice(const char *c)
{
    for (int i = 0; i < N_CLASES; i++)
        if (!strcmp(c, MODELO_CLASES[i])) return i;
    return -1;
}

/* Copia s en d dejando solo letras, dígitos, '_', '-' y '.', sin "..". */
static void limpiar_nombre(const char *s, char *d, size_t n)
{
    size_t k = 0;
    for (; *s && k < n - 1; s++) {
        char c = *s;
        if (isalnum((unsigned char)c) || c == '_' || c == '-' || (c == '.' && k && d[k - 1] != '.'))
            d[k++] = c;
    }
    d[k] = '\0';
}

/* Mide la arena en PSRAM y la recoloca con el tamaño justo. No cabe en la
 * SRAM interna (775 KB frente a un mayor bloque libre de unos 290 KB). */
static bool preparar_modelo()
{
    const tflite::Model *modelo = tflite::GetModel(modelo_plagas);
    resolvedor.AddConv2D();
    resolvedor.AddDepthwiseConv2D();
    resolvedor.AddAdd();
    resolvedor.AddMul();
    resolvedor.AddMean();
    resolvedor.AddFullyConnected();
    resolvedor.AddSoftmax();
    resolvedor.AddReshape();

    for (size_t bytes : {(size_t)(3 * 1024 * 1024), (size_t)0}) {
        if (bytes == 0) bytes = arena_bytes;
        delete interprete;
        if (arena) heap_caps_free(arena);
        arena = (uint8_t*)heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!arena) return false;
        interprete = new tflite::MicroInterpreter(modelo, resolvedor, arena, bytes);
        if (interprete->AllocateTensors(true) != kTfLiteOk) return false;
        arena_bytes = interprete->arena_used_bytes() + 1024;
    }
    return true;
}

/* ------------------------------------------------------------------------ */
static bool iniciar_camara()
{
    if (esp_camera_init(&camera_config) != ESP_OK) return false;
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return false;
    Serial.printf("Sensor detectado  : PID 0x%02X\n", s->id.PID);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gain_ctrl(s, 1);
    if (s->id.PID == OV3660_PID) s->set_vflip(s, 1);   // el OV3660 entrega la imagen invertida
    return true;
}

/* Un píxel RGB565 del búfer (byte alto primero) en R, G, B de 8 bits, con la
 * misma expansión que fmt2rgb888. */
static inline void leer_rgb565(const uint8_t *p, float &r, float &g, float &b)
{
    uint8_t alto = p[0], bajo = p[1];
    r = alto & 0xF8;
    g = ((alto & 0x07) << 5) | ((bajo & 0xE0) >> 3);
    b = (bajo & 0x1F) << 3;
}

/* Captura y reduce el recorte central a 160x160 con interpolación bilineal
 * de centros de píxel, la de tf.image.resize: la coordenada de origen de
 * cada píxel de salida es (i + 0.5) * escala - 0.5. Se lee directo del
 * búfer RGB565, sin convertir el cuadro completo. */
static bool capturar()
{
    const ModoCaptura &m = MODOS[modo];
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return false;
    if (fb->width != m.ancho || fb->height != m.alto || fb->len < (size_t)m.ancho * m.alto * 2) {
        if (lector_activo()) Serial.printf("AVISO,cuadro_inesperado,%u,%u,%u\n", (unsigned)fb->width,
                                  (unsigned)fb->height, (unsigned)fb->len);
        esp_camera_fb_return(fb);     // p. ej., un cuadro del modo anterior tras un cambio
        return false;
    }
    const int x_ini = (m.ancho - m.recorte) / 2, y_ini = (m.alto - m.recorte) / 2;
    const float escala = (float)m.recorte / MODELO_ANCHO;

    for (int oy = 0; oy < MODELO_ALTO; oy++) {
        float fy = fmaxf((oy + 0.5f) * escala - 0.5f, 0.0f);
        int y0 = (int)fy, y1 = min(y0 + 1, m.recorte - 1);
        float wy = fy - y0;
        const uint8_t *f0 = fb->buf + ((size_t)(y_ini + y0) * m.ancho + x_ini) * 2;
        const uint8_t *f1 = fb->buf + ((size_t)(y_ini + y1) * m.ancho + x_ini) * 2;
        for (int ox = 0; ox < MODELO_ANCHO; ox++) {
            float fx = fmaxf((ox + 0.5f) * escala - 0.5f, 0.0f);
            int x0 = (int)fx, x1 = min(x0 + 1, m.recorte - 1);
            float wx = fx - x0;
            float c[4][3];
            leer_rgb565(f0 + x0 * 2, c[0][0], c[0][1], c[0][2]);
            leer_rgb565(f0 + x1 * 2, c[1][0], c[1][1], c[1][2]);
            leer_rgb565(f1 + x0 * 2, c[2][0], c[2][1], c[2][2]);
            leer_rgb565(f1 + x1 * 2, c[3][0], c[3][1], c[3][2]);
            uint8_t *d = entrada_rgb + ((size_t)oy * MODELO_ANCHO + ox) * 3;
            for (int k = 0; k < 3; k++) {
                float arriba = c[0][k] + (c[1][k] - c[0][k]) * wx;
                float abajo  = c[2][k] + (c[3][k] - c[2][k]) * wx;
                /* nearbyintf redondea los .5 al par, como np.round en la evaluación */
                d[k] = (uint8_t)nearbyintf(arriba + (abajo - arriba) * wy);
            }
        }
    }
    esp_camera_fb_return(fb);
    return true;
}

/* Ajuste 1 del sensor. Cada función devuelve 0 si el OV3660 la acepta. */
static void aplicar_ajuste()
{
    if (ajuste == 0) {
        Serial.println("OK,AJ,0,fabrica");
        return;
    }
    sensor_t *s = esp_camera_sensor_get();
    int r_nitidez = s->set_sharpness(s, 3);
    int r_ruido = s->set_denoise(s, 0);
    Serial.printf("OK,AJ,1,nitidez+3=%s,sin_reduccion_ruido=%s\n",
                  r_nitidez == 0 ? "aceptado" : "rechazado", r_ruido == 0 ? "aceptado" : "rechazado");
}

/* Cambiar el tamaño con set_framesize en marcha no funciona: la transferencia
 * DMA quedó dimensionada para el tamaño del arranque y la cámara deja de
 * entregar cuadros. Se reinicia la cámara con el tamaño nuevo; el reinicio
 * también devuelve los ajustes de fábrica, y luego se aplica el ajuste
 * elegido. */
static void reiniciar_camara(int nuevo_modo, int nuevo_ajuste)
{
    esp_camera_deinit();
    camera_config.frame_size = MODOS[nuevo_modo].tamano;
    if (!iniciar_camara()) {
        Serial.println("ERR,CAP");
        return;
    }
    modo = nuevo_modo;
    ajuste = nuevo_ajuste;
    Serial.printf("OK,CAP,%d,%s\n", modo, MODOS[modo].nombre);
    aplicar_ajuste();
}

/* ------------------------------------------------------------------------
 * microSD
 * ------------------------------------------------------------------------ */
static int comparar_imagenes(const void *a, const void *b)
{
    const ImagenSD *x = (const ImagenSD *)a, *y = (const ImagenSD *)b;
    int c = clase_indice(x->clase) - clase_indice(y->clase);
    return c ? c : strcmp(x->nombre, y->nombre);
}

/* Lista /plagas/<clase>/*.rgb de 76,800 bytes. Solo se llama desde loop(). */
static void listar_sd()
{
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    n_imagenes_sd = 0;
    for (int c = 0; sd_ok && c < N_CLASES; c++) {
        char ruta[48];
        snprintf(ruta, sizeof(ruta), SD_CARPETA "/%s", MODELO_CLASES[c]);
        File dir = SD.open(ruta);
        if (!dir || !dir.isDirectory()) continue;
        for (File f = dir.openNextFile(); f && n_imagenes_sd < MAX_IMAGENES_SD; f = dir.openNextFile()) {
            const char *nom = f.name();
            size_t n = strlen(nom);
            if (!f.isDirectory() && n > 4 && !strcasecmp(nom + n - 4, ".rgb") && f.size() == N_BYTES && n - 4 < 40) {
                ImagenSD &im = imagenes_sd[n_imagenes_sd++];
                strlcpy(im.clase, MODELO_CLASES[c], sizeof(im.clase));
                memcpy(im.nombre, nom, n - 4);
                im.nombre[n - 4] = '\0';
            }
            f.close();
        }
        dir.close();
    }
    qsort(imagenes_sd, n_imagenes_sd, sizeof(ImagenSD), comparar_imagenes);
    xSemaphoreGive(mutex_sd);
}

static void informar()
{
    Serial.printf("INFO,wifi=%d,red=%s,ip=%s,sd=%d,sd_mb=%u,imagenes=%d,modelo=%s,tta=%d,reg=%d,seg=%lu,motivo=%d\n",
                  wifi_activo ? 1 : 0, WIFI_NOMBRE, wifi_activo ? WiFi.softAPIP().toString().c_str() : "-",
                  sd_ok ? 1 : 0, (unsigned)sd_mb, n_imagenes_sd, MODELO_ID, tta ? 1 : 0,
                  reg_activo ? 1 : 0, (unsigned long)(millis() / 1000), (int)esp_reset_reason());
}

/* ------------------------------------------------------------------------
 * Registro de actividad
 * ------------------------------------------------------------------------ */
static void clave_registro(uint32_t arranque, char *clave)
{
    snprintf(clave, 8, "r%u", (unsigned)(arranque % REG_ARRANQUES));
}

static void iniciar_registro()
{
    reg_activo = preferencias.getBool("reg", false);
    pref_registro.begin("energia", false);
    if (!reg_activo) return;
    memset(&registro, 0, sizeof(registro));
    registro.arranque = pref_registro.getUInt("arranque", 0) + 1;
    registro.motivo = (uint8_t)esp_reset_reason();
    pref_registro.putUInt("arranque", registro.arranque);
}

static void anotar_registro()
{
    uint32_t t = millis() / 1000;
    if (!reg_activo || (registro.n && t - reg_ultima < REG_PERIODO_S)) return;
    reg_ultima = t;
    if (registro.n == REG_FILAS) {          // se conservan las últimas
        memmove(registro.f, registro.f + 1, sizeof(FilaRegistro) * (REG_FILAS - 1));
        registro.n--;
    }
    FilaRegistro &f = registro.f[registro.n++];
    f.t_s = t;
    f.n_res = cuenta_res;
    f.n_inf = cuenta_inf;
    f.n_sin = cuenta_sin;
    f.t_inf_ms = (uint32_t)(cuenta_t_inf_us / 1000);
    f.config = (tta ? 1 : 0) | (wifi_activo ? 2 : 0) | (camara_activa ? 4 : 0);
    char clave[8];
    clave_registro(registro.arranque, clave);
    pref_registro.putBytes(clave, &registro, offsetof(Registro, f) + registro.n * sizeof(FilaRegistro));
}

static void mostrar_registro()
{
    static Registro r;
    uint32_t ultimo_arranque = pref_registro.getUInt("arranque", 0);
    for (uint32_t k = REG_ARRANQUES; k-- > 0;) {
        if (k >= ultimo_arranque) continue;
        uint32_t a = ultimo_arranque - k;
        char clave[8];
        clave_registro(a, clave);
        memset(&r, 0, sizeof(r));
        size_t n = pref_registro.getBytes(clave, &r, sizeof(r));
        if (n < offsetof(Registro, f) || r.arranque != a || r.n > REG_FILAS) continue;
        for (int i = 0; i < r.n; i++)
            Serial.printf("REGFILA,%lu,%d,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n", (unsigned long)r.arranque, r.motivo,
                          (unsigned long)r.f[i].t_s, (unsigned long)r.f[i].n_res, (unsigned long)r.f[i].n_inf,
                          (unsigned long)r.f[i].n_sin, (unsigned long)r.f[i].t_inf_ms,
                          (unsigned long)(r.f[i].config & 1), (unsigned long)((r.f[i].config >> 1) & 1),
                          (unsigned long)((r.f[i].config >> 2) & 1));
    }
    Serial.printf("OK,REG,%d,%lu\n", reg_activo ? 1 : 0, (unsigned long)ultimo_arranque);
}

/* Monta la microSD. Con formatear = true, la formatea en FAT si no tiene un
 * sistema de archivos que se pueda montar. */
static bool iniciar_sd(bool formatear)
{
    SD.end();
    sd_ok = false;
    for (uint32_t frec : {20000000u, 4000000u}) {
        if (SD.begin(SD_CS, SPI, frec, "/sd", 5, formatear)) { sd_ok = true; break; }
        SD.end();
    }
    if (sd_ok && SD.cardType() == CARD_NONE) { SD.end(); sd_ok = false; }
    if (sd_ok) {
        sd_mb = (uint32_t)(SD.cardSize() / (1024ULL * 1024ULL));
        SD.mkdir(SD_CARPETA);
        for (int c = 0; c < N_CLASES; c++) {
            char ruta[48];
            snprintf(ruta, sizeof(ruta), SD_CARPETA "/%s", MODELO_CLASES[c]);
            SD.mkdir(ruta);
        }
    } else {
        sd_mb = 0;
        pinMode(LED_INTERNO, OUTPUT);       // sin tarjeta, el pin vuelve a ser del LED
        digitalWrite(LED_INTERNO, HIGH);
    }
    listar_sd();
    return sd_ok;
}

static bool leer_sd(const char *ruta, uint8_t *destino)
{
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    File f = SD.open(ruta, FILE_READ);
    bool ok = f && f.size() == N_BYTES && f.read(destino, N_BYTES) == N_BYTES;
    if (f) f.close();
    xSemaphoreGive(mutex_sd);
    return ok;
}

/* ------------------------------------------------------------------------
 * Puerto serie
 * ------------------------------------------------------------------------ */
static int leer_fila(uint32_t ms_espera)
{
    size_t n = 0;
    uint32_t limite = millis() + ms_espera;
    while (millis() < limite) {
        while (Serial.available()) {
            char c = (char)Serial.read();
            if (c == '\n') { fila_hex[n] = '\0'; return (int)n; }
            if (c == '\r') continue;
            if (n < sizeof(fila_hex) - 1) fila_hex[n++] = c;
            limite = millis() + ms_espera;
        }
        delay(1);
    }
    return -1;
}

static inline int valor_hex(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* Imagen de 160x160 en RGB enviada por la computadora, ya redimensionada. */
static bool recibir_imagen(uint8_t *destino)
{
    const int chars = MODELO_ANCHO * 6;
    Serial.println("GO");
    for (int y = 0; y < MODELO_ALTO; y++) {
        int n = leer_fila(8000);
        if (n < 0)      { Serial.printf("ERR,timeout_fila,%d\n", y); return false; }
        if (n != chars) { Serial.printf("ERR,largo_fila,%d,%d,%d\n", y, n, chars); return false; }
        uint8_t *d = destino + (size_t)y * MODELO_ANCHO * 3;
        for (int i = 0; i < MODELO_ANCHO * 3; i++) {
            int alto = valor_hex(fila_hex[i * 2]), bajo = valor_hex(fila_hex[i * 2 + 1]);
            if (alto < 0 || bajo < 0) { Serial.printf("ERR,hex_invalido,%d\n", y); return false; }
            d[i] = (uint8_t)((alto << 4) | bajo);
        }
        if (y < MODELO_ALTO - 1) Serial.println("K");
    }
    return true;
}

/* SDW,<clase>,<nombre>: recibe una imagen como IMG y la guarda en la microSD. */
static void guardar_en_sd(char *args)
{
    char *coma = strchr(args, ',');
    if (!coma) { Serial.println("ERR,formato"); return; }
    *coma = '\0';
    char nombre[40];
    limpiar_nombre(coma + 1, nombre, sizeof(nombre));
    if (!sd_ok)                      { Serial.println("ERR,sin_sd"); return; }
    if (clase_indice(args) < 0 || !nombre[0]) { Serial.println("ERR,nombre"); return; }
    if (!recibir_imagen(sd_rgb)) return;

    char ruta[96];
    snprintf(ruta, sizeof(ruta), SD_CARPETA "/%s/%s.rgb", args, nombre);
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    File f = SD.open(ruta, FILE_WRITE);
    bool ok = f && f.write(sd_rgb, N_BYTES) == N_BYTES;
    if (f) f.close();
    xSemaphoreGive(mutex_sd);
    Serial.println(ok ? "OK,SDW" : "ERR,escritura_sd");
}

static int clasificar_y_reportar(int64_t t_inicio, const char *fuente, const char *nombre, const char *real);
static void iniciar_evaluacion(int giro);

/* La imagen que entra al modelo, en RGB, una fila hexadecimal por línea. */
static void enviar_previa_modelo()
{
    static const char HEXD[] = "0123456789ABCDEF";
    static char fila[MODELO_ANCHO * 6 + 1];
    Serial.println("PREV");
    for (int y = 0; y < MODELO_ALTO; y++) {
        if (!lector_activo()) return;     // cerraron el puerto a la mitad
        int k = 0;
        const uint8_t *p = entrada_rgb + (size_t)y * MODELO_ANCHO * 3;
        for (int i = 0; i < MODELO_ANCHO * 3; i++) {
            fila[k++] = HEXD[p[i] >> 4];
            fila[k++] = HEXD[p[i] & 0x0F];
        }
        fila[k] = '\0';
        Serial.println(fila);
    }
    Serial.println("ENDPREV");
}

/* La imagen del último resultado como JPEG (la que sirve la página), en
 * hexadecimal: sirve para comprobar el orden de los canales de fmt2jpg. */
static void enviar_jpg_serie()
{
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    for (int i = 0; i < N_BYTES; i += 3) {
        sd_rgb[i] = previa_rgb[i + 2];
        sd_rgb[i + 1] = previa_rgb[i + 1];
        sd_rgb[i + 2] = previa_rgb[i];
    }
    xSemaphoreGive(mutex_estado);
    uint8_t *jpg = nullptr;
    size_t largo = 0;
    if (!fmt2jpg(sd_rgb, N_BYTES, MODELO_ANCHO, MODELO_ALTO, PIXFORMAT_RGB888, 85, &jpg, &largo)) {
        Serial.println("ERR,jpg");
        return;
    }
    Serial.printf("JPG,%u\n", (unsigned)largo);
    static const char HEXD[] = "0123456789ABCDEF";
    char linea[129];
    for (size_t i = 0; i < largo; i += 64) {
        int k = 0;
        for (size_t j = i; j < largo && j < i + 64; j++) {
            linea[k++] = HEXD[jpg[j] >> 4];
            linea[k++] = HEXD[jpg[j] & 0x0F];
        }
        linea[k] = '\0';
        Serial.println(linea);
    }
    Serial.println("ENDJPG");
    free(jpg);
}

/* Comandos que llegan por la página web o por el puerto serie. */
static void ejecutar_comando(char *c)
{
    lector_activo();      // los comandos de la página web también responden por serie
    if      (!strcmp(c, "PREV,1"))   { enviar_previa = true;  Serial.println("OK,PREV,1"); }
    else if (!strcmp(c, "PREV,0"))   { enviar_previa = false; Serial.println("OK,PREV,0"); }
    else if (!strcmp(c, "PING"))     { Serial.println("PONG,clasificador_plagas,5"); informar(); }
    else if (!strcmp(c, "CAP,0"))    { reiniciar_camara(0, ajuste); }
    else if (!strcmp(c, "CAP,1"))    { reiniciar_camara(1, ajuste); }
    else if (!strcmp(c, "AJ,0"))     { reiniciar_camara(modo, 0); }
    else if (!strcmp(c, "AJ,1"))     { ajuste = 1; aplicar_ajuste(); }
    else if (!strcmp(c, "CAMARA,0")) { camara_activa = false; Serial.println("OK,CAMARA,0"); }
    else if (!strcmp(c, "CAMARA,1")) { camara_activa = true;  Serial.println("OK,CAMARA,1"); }
    else if (!strcmp(c, "TTA,0") || !strcmp(c, "TTA,1")) {
        tta = c[4] == '1';
        preferencias.putBool("tta", tta);
        Serial.printf("OK,TTA,%d\n", tta ? 1 : 0);
    }
    else if (!strcmp(c, "IMG")) {
        if (recibir_imagen(entrada_rgb)) clasificar_y_reportar(esp_timer_get_time(), "computadora", "", "");
    }
    else if (!strncmp(c, "SDW,", 4))  { guardar_en_sd(c + 4); }
    else if (!strcmp(c, "SDLISTAR"))  { listar_sd(); informar(); }
    else if (!strcmp(c, "SDINFO"))    { informar(); }
    else if (!strcmp(c, "SDMONTAR"))  { iniciar_sd(false); informar(); }
    else if (!strcmp(c, "SDMONTAR,FORMATEAR")) { iniciar_sd(true); informar(); }
    else if (!strncmp(c, "EVSD", 4))  { iniciar_evaluacion(c[4] == ',' ? atoi(c + 5) : 0); }
    else if (!strcmp(c, "JPG"))       { enviar_jpg_serie(); }
    else if (!strcmp(c, "REG"))       { mostrar_registro(); }
    else if (!strcmp(c, "REG,BORRAR")) {
        bool estaba = reg_activo;
        pref_registro.clear();
        memset(&registro, 0, sizeof(registro));
        if (estaba) { registro.arranque = 1; pref_registro.putUInt("arranque", 1); }
        registro.motivo = (uint8_t)esp_reset_reason();
        Serial.println("OK,REG,BORRAR");
    }
    else if (!strcmp(c, "REG,0") || !strcmp(c, "REG,1")) {
        bool nuevo = c[4] == '1';
        preferencias.putBool("reg", nuevo);
        if (nuevo && !reg_activo) {
            memset(&registro, 0, sizeof(registro));
            registro.arranque = pref_registro.getUInt("arranque", 0) + 1;
            registro.motivo = (uint8_t)esp_reset_reason();
            pref_registro.putUInt("arranque", registro.arranque);
        }
        reg_activo = nuevo;
        Serial.printf("OK,REG,%d\n", nuevo ? 1 : 0);
    }
    else if (!strcmp(c, "WIFI,0") || !strcmp(c, "WIFI,1")) {
        preferencias.putBool("wifi", c[5] == '1');
        Serial.printf("OK,%s,reiniciando\n", c);
        delay(300);
        ESP.restart();
    }
}

static void atender_comandos()
{
    if (hay_cmd_web) {
        char c[sizeof(cmd_web)];
        strlcpy(c, cmd_web, sizeof(c));
        hay_cmd_web = false;
        ejecutar_comando(c);
    }
    if (!Serial.available()) return;
    size_t n = 0;
    uint32_t limite = millis() + 200;
    while (millis() < limite && n < sizeof(cmd_linea) - 1) {
        if (!Serial.available()) { delay(1); continue; }
        char ch = (char)Serial.read();
        if (ch == '\n') break;
        if (ch == '\r') continue;
        cmd_linea[n++] = ch;
        limite = millis() + 200;
    }
    cmd_linea[n] = '\0';
    ejecutar_comando(cmd_linea);
}

static void parpadear(int veces, int ms)
{
    if (sd_ok) return;               // el pin del LED es el de la microSD
    for (int i = 0; i < veces; i++) {
        digitalWrite(LED_INTERNO, LOW);  delay(ms);
        digitalWrite(LED_INTERNO, HIGH); delay(ms);
    }
}

/* ------------------------------------------------------------------------
 * Clasificación
 * ------------------------------------------------------------------------ */
/* Fracción de píxeles «de hoja» en entrada_rgb (ver DETECTOR DE HOJA). */
static float fraccion_hoja()
{
    int n = 0;
    for (int i = 0; i < N_BYTES; i += 3) {
        int r = entrada_rgb[i], g = entrada_rgb[i + 1], b = entrada_rgb[i + 2];
        int mx = max(r, max(g, b)), mn = min(r, min(g, b)), d = mx - mn;
        if (mx <= 40 || d * 255 <= 60 * mx) continue;      // valor > 40 y saturación > 60
        int h;                                              // tono en grados
        if (mx == r)      h = (60 * (g - b)) / d;
        else if (mx == g) h = 120 + (60 * (b - r)) / d;
        else              h = 240 + (60 * (r - g)) / d;
        if (h < 0) h += 360;
        if (h >= 50 && h <= 150) n++;
    }
    return (float)n / (MODELO_ANCHO * MODELO_ALTO);
}

/* Píxel de origen (sy, sx) del píxel (y, x) de la imagen girada k cuartos de
 * vuelta en sentido antihorario, como np.rot90(img, k). */
static inline int origen_giro(int k, int y, int x)
{
    const int N = MODELO_ANCHO;
    int sy, sx;
    if (k == 1)      { sy = x;         sx = N - 1 - y; }
    else if (k == 2) { sy = N - 1 - y; sx = N - 1 - x; }
    else if (k == 3) { sy = N - 1 - x; sx = y; }
    else             { sy = y;         sx = x; }
    return (sy * N + sx) * 3;
}

/* Gira entrada_rgb k cuartos de vuelta en sentido antihorario. */
static void girar_entrada(int k)
{
    k &= 3;
    if (!k) return;
    const int N = MODELO_ANCHO;
    memcpy(sd_rgb, entrada_rgb, N_BYTES);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
            memcpy(entrada_rgb + (y * N + x) * 3, sd_rgb + origen_giro(k, y, x), 3);
}

/* Llena el tensor de entrada con entrada_rgb girada k cuartos de vuelta,
 * convertida con la tabla del reescalado. */
static void cargar_entrada(int8_t *destino, int k)
{
    const int N = MODELO_ANCHO;
    if (k == 0) {
        for (int i = 0; i < N_BYTES; i++) destino[i] = MODELO_TABLA_ENTRADA[entrada_rgb[i]];
        return;
    }
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            const uint8_t *s = entrada_rgb + origen_giro(k, y, x);
            int8_t *d = destino + (y * N + x) * 3;
            d[0] = MODELO_TABLA_ENTRADA[s[0]];
            d[1] = MODELO_TABLA_ENTRADA[s[1]];
            d[2] = MODELO_TABLA_ENTRADA[s[2]];
        }
}
/* Convierte entrada_rgb con la tabla, clasifica e informa. t_inicio es el
 * inicio de la captura (cámara) o el fin de la recepción (otras fuentes).
 * Con tta, promedia las salidas de las cuatro vistas giradas (ver PROMEDIO
 * DE LOS CUATRO GIROS). Sin hoja no ejecuta el modelo. Devuelve la clase más
 * probable, o -1 si no hay hoja o si falla. */
static int clasificar_y_reportar(int64_t t_inicio, const char *fuente, const char *nombre, const char *real)
{
    const bool desde_camara = !strcmp(fuente, "camara");
    const float hoja = fraccion_hoja();
    const bool hay_hoja = hoja >= UMBRAL_HOJA;
    const int vistas = tta ? 4 : 1;
    TfLiteTensor *entrada = interprete->input(0);
    int32_t suma[N_CLASES] = {0};
    uint32_t t_captura = 0, t_inferencia = 0;
    if (!hay_hoja) t_captura = (uint32_t)(esp_timer_get_time() - t_inicio);
    for (int k = 0; hay_hoja && k < vistas; k++) {
        int64_t t0 = k ? esp_timer_get_time() : t_inicio;
        cargar_entrada(entrada->data.int8, k);
        t_captura += (uint32_t)(esp_timer_get_time() - t0);
        t0 = esp_timer_get_time();
        if (interprete->Invoke() != kTfLiteOk) {
            if (lector_activo()) Serial.println("ERROR: fallo la inferencia");
            return -1;
        }
        t_inferencia += (uint32_t)(esp_timer_get_time() - t0);
        cuenta_inf++;
        TfLiteTensor *salida = interprete->output(0);
        for (int i = 0; i < N_CLASES; i++) suma[i] += salida->data.int8[i];
    }
    if (hay_hoja) { cuenta_res++; cuenta_t_inf_us += t_inferencia; }
    else          { cuenta_sin++; }

    TfLiteTensor *salida = interprete->output(0);
    float prob[N_CLASES] = {0};
    int mejor = 0;
    for (int i = 0; hay_hoja && i < N_CLASES; i++) {
        prob[i] = (suma[i] - vistas * salida->params.zero_point) * salida->params.scale / vistas;
        if (suma[i] > suma[mejor]) mejor = i;
    }
    bool confiable = hay_hoja && prob[mejor] >= UMBRAL_CONFIANZA;
    const char *veredicto = !hay_hoja ? "sin_hoja" : confiable ? MODELO_CLASES[mejor] : "sin_clasificar";
    uint32_t heap = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);

    n_inferencias++;
    if (hay_hoja && desde_camara && n_inferencias > N_CALENTAMIENTO) {   // por vista: la latencia de una inferencia
        n_medidas++;
        t_captura_acum += t_captura;
        t_inferencia_acum += t_inferencia / vistas;
    }

    /* Para la página web */
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    ultimo.n = n_inferencias;
    memcpy(ultimo.prob, prob, sizeof(prob));
    ultimo.mejor = mejor;
    ultimo.vistas = vistas;
    ultimo.confiable = confiable;
    ultimo.t_cap = t_captura / 1000.0f;
    ultimo.t_inf = t_inferencia / 1000.0f;
    ultimo.hoja = hoja;
    ultimo.heap = heap;
    strlcpy(ultimo.fuente, fuente, sizeof(ultimo.fuente));
    strlcpy(ultimo.nombre, nombre, sizeof(ultimo.nombre));
    strlcpy(ultimo.real, real, sizeof(ultimo.real));
    memcpy(previa_rgb, entrada_rgb, N_BYTES);
    xSemaphoreGive(mutex_estado);

    if (lector_activo()) {     // si nadie lee el puerto no se escribe nada
        Serial.println();
        Serial.printf("--- Inferencia #%lu ---\n", (unsigned long)n_inferencias);
        for (int i = 0; i < N_CLASES; i++) Serial.printf("  %-14s : %.4f\n", MODELO_CLASES[i], prob[i]);
        Serial.printf("  >> RESULTADO   : %s (%.2f%%)\n", veredicto, prob[mejor] * 100.0f);
        if (desde_camara)
            Serial.printf("  Captura        : %.2f ms (modo %d: %s, ajuste %d)\n", t_captura / 1000.0f,
                          modo, MODOS[modo].nombre, ajuste);
        else
            Serial.printf("  Entrada        : %.2f ms (imagen de: %s %s)\n", t_captura / 1000.0f, fuente, nombre);
        if (vistas > 1)
            Serial.printf("  Inferencia     : %.2f ms (%d giros, %.2f ms cada uno)\n", t_inferencia / 1000.0f,
                          vistas, t_inferencia / 1000.0f / vistas);
        else
            Serial.printf("  Inferencia     : %.2f ms\n", t_inferencia / 1000.0f);
        Serial.printf("  Hoja en imagen : %.1f %% (minimo %.0f %%)\n", hoja * 100.0f, UMBRAL_HOJA * 100.0f);
        if (n_medidas)
            Serial.printf("  Promedio       : captura %.2f ms, inferencia %.2f ms por vista (n=%lu)\n",
                          t_captura_acum / 1000.0f / n_medidas, t_inferencia_acum / 1000.0f / n_medidas,
                          (unsigned long)n_medidas);
        Serial.printf("CSV,%lu,%.2f,%.2f,%s,%.4f,%u,%s,%s,%s,%.3f,%d\n", (unsigned long)n_inferencias,
                      t_captura / 1000.0f, t_inferencia / 1000.0f, veredicto, prob[mejor],
                      (unsigned)heap, fuente, nombre, real, hoja, vistas);
        if (enviar_previa) enviar_previa_modelo();
    }

    /* LED: 1 parpadeo = sana, 2 = ácaro de Texas, 3 = minador, largo = sin clasificar o sin hoja */
    if (!hay_hoja || !confiable)                           parpadear(1, 400);
    else if (!strcmp(MODELO_CLASES[mejor], "sana"))        parpadear(1, 120);
    else if (!strcmp(MODELO_CLASES[mejor], "acaro_texas")) parpadear(2, 120);
    else                                                   parpadear(3, 120);
    return hay_hoja ? mejor : -1;
}

/* ---- Evaluación de las imágenes de la microSD --------------------------- */
static void iniciar_evaluacion(int giro)
{
    if (eval_sd.activa || !sd_ok || n_imagenes_sd == 0) {
        Serial.println("ERR,evaluacion");
        return;
    }
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    memset(&eval_sd, 0, sizeof(eval_sd));
    eval_sd.total = n_imagenes_sd;
    eval_sd.giro = giro & 3;
    eval_sd.activa = true;
    xSemaphoreGive(mutex_estado);
    Serial.printf("OK,EVSD,%d,giro=%d\n", n_imagenes_sd, giro & 3);
}

static void paso_evaluacion()
{
    lector_activo();
    if (eval_sd.cancelar || eval_sd.k >= eval_sd.total) {
        xSemaphoreTake(mutex_estado, portMAX_DELAY);
        eval_sd.activa = false;
        xSemaphoreGive(mutex_estado);
        Serial.printf("EVSD,fin,%d,%d,%d\n", eval_sd.k, eval_sd.total, eval_sd.aciertos);
        return;
    }
    ImagenSD im;
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    im = imagenes_sd[eval_sd.k];
    xSemaphoreGive(mutex_sd);
    char ruta[96];
    snprintf(ruta, sizeof(ruta), SD_CARPETA "/%s/%s.rgb", im.clase, im.nombre);
    int real = clase_indice(im.clase), pred = -1;
    if (leer_sd(ruta, entrada_rgb)) {
        girar_entrada(eval_sd.giro);
        pred = clasificar_y_reportar(esp_timer_get_time(), "microsd", im.nombre, im.clase);
    }

    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    eval_sd.k++;
    if (pred >= 0 && real >= 0) {
        eval_sd.matriz[real][pred]++;
        eval_sd.t_inf_suma += ultimo.t_inf;
        if (pred == real) eval_sd.aciertos++;
        else {
            size_t n = strlen(eval_sd.errores);
            snprintf(eval_sd.errores + n, sizeof(eval_sd.errores) - n, "%s|%s|%s|%.2f;",
                     im.nombre, im.clase, MODELO_CLASES[pred], ultimo.prob[pred]);
        }
    }
    xSemaphoreGive(mutex_estado);
}

/* ---- Pedido de la página: foto del celular o imagen de la microSD ------- */
static void atender_pedido()
{
    bool ok = true;
    if (pedido == PEDIDO_RGB) memcpy(entrada_rgb, pedido_rgb, N_BYTES);
    else if ((ok = leer_sd(pedido_ruta, entrada_rgb))) girar_entrada(pedido_giro);
    const char *fuente = pedido == PEDIDO_RGB ? "celular" : "microsd";
    pedido = PEDIDO_NINGUNO;
    if (ok) clasificar_y_reportar(esp_timer_get_time(), fuente, pedido_nombre, pedido_real);
}

/* ------------------------------------------------------------------------
 * Página web (tarea en el núcleo 0)
 * ------------------------------------------------------------------------ */
static void web_pagina()
{
    servidor.sendHeader("Content-Encoding", "gzip");
    servidor.sendHeader("Cache-Control", "no-store");
    servidor.send_P(200, "text/html; charset=utf-8", (const char *)PAGINA_GZ, PAGINA_GZ_LEN);
}

static void web_estado()
{
    Resultado r;
    Evaluacion e;
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    r = ultimo;
    e = eval_sd;
    xSemaphoreGive(mutex_estado);

    String s;
    s.reserve(2200);
    char b[256];
    snprintf(b, sizeof(b), "{\"n\":%lu,\"clases\":[\"%s\",\"%s\",\"%s\"],\"prob\":[%.4f,%.4f,%.4f],",
             (unsigned long)r.n, MODELO_CLASES[0], MODELO_CLASES[1], MODELO_CLASES[2],
             r.prob[0], r.prob[1], r.prob[2]);
    s += b;
    snprintf(b, sizeof(b), "\"veredicto\":\"%s\",\"conf\":%.4f,\"t_cap\":%.2f,\"t_inf\":%.2f,\"heap\":%lu,",
             r.n ? (r.hoja < UMBRAL_HOJA ? "sin_hoja" : r.confiable ? MODELO_CLASES[r.mejor] : "sin_clasificar") : "",
             r.prob[r.mejor], r.t_cap, r.t_inf, (unsigned long)r.heap);
    s += b;
    snprintf(b, sizeof(b), "\"fuente\":\"%s\",\"nombre\":\"%s\",\"real\":\"%s\",\"modo\":%d,\"ajuste\":%d,"
             "\"camara\":%s,\"ocupado\":%s,\"umbral\":%.2f,",
             r.fuente, r.nombre, r.real, modo, ajuste, camara_activa ? "true" : "false",
             pedido != PEDIDO_NINGUNO ? "true" : "false", UMBRAL_CONFIANZA);
    s += b;
    snprintf(b, sizeof(b), "\"sd\":{\"ok\":%s,\"mb\":%u,\"imagenes\":%d},\"red\":\"%s\",\"arena\":%u,"
             "\"hoja\":%.3f,\"umbral_hoja\":%.2f,\"modelo\":\"%s\",\"tta\":%s,\"vistas\":%d,",
             sd_ok ? "true" : "false", (unsigned)sd_mb, n_imagenes_sd, WIFI_NOMBRE, (unsigned)arena_bytes,
             r.hoja, UMBRAL_HOJA, MODELO_ID, tta ? "true" : "false", r.vistas);
    s += b;
    snprintf(b, sizeof(b), "\"eval\":{\"activa\":%s,\"k\":%d,\"total\":%d,\"aciertos\":%d,\"giro\":%d,"
             "\"t_inf\":%.2f,\"matriz\":[",
             e.activa ? "true" : "false", e.k, e.total, e.aciertos, e.giro,
             e.k ? e.t_inf_suma / e.k : 0.0);
    s += b;
    for (int i = 0; i < N_CLASES; i++) {
        snprintf(b, sizeof(b), "%s[%d,%d,%d]", i ? "," : "", e.matriz[i][0], e.matriz[i][1], e.matriz[i][2]);
        s += b;
    }
    s += "],\"errores\":\"";
    s += e.errores;
    s += "\"}}";
    servidor.sendHeader("Cache-Control", "no-store");
    servidor.send(200, "application/json", s);
}

/* Envía web_rgb (RGB de 160x160) como JPEG. fmt2jpg espera el orden BGR del
 * controlador de la cámara, así que primero se intercambian R y B. */
static void web_enviar_jpg()
{
    for (int i = 0; i < N_BYTES; i += 3) {
        uint8_t t = web_rgb[i];
        web_rgb[i] = web_rgb[i + 2];
        web_rgb[i + 2] = t;
    }
    uint8_t *jpg = nullptr;
    size_t largo = 0;
    if (!fmt2jpg(web_rgb, N_BYTES, MODELO_ANCHO, MODELO_ALTO, PIXFORMAT_RGB888, 85, &jpg, &largo)) {
        servidor.send(500, "text/plain", "jpg");
        return;
    }
    servidor.sendHeader("Cache-Control", "max-age=60");
    servidor.setContentLength(largo);
    servidor.send(200, "image/jpeg", "");
    servidor.sendContent((const char *)jpg, largo);
    free(jpg);
}

static void web_previa()
{
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    memcpy(web_rgb, previa_rgb, N_BYTES);
    xSemaphoreGive(mutex_estado);
    web_enviar_jpg();
}

/* Busca clase/nombre en la lista de la microSD y arma su ruta. */
static bool ruta_sd(const String &f, char *ruta, size_t n, char *clase, char *nombre)
{
    int barra = f.indexOf('/');
    if (barra < 0) return false;
    String c = f.substring(0, barra), nom = f.substring(barra + 1);
    bool encontrada = false;
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    for (int i = 0; i < n_imagenes_sd && !encontrada; i++)
        encontrada = c == imagenes_sd[i].clase && nom == imagenes_sd[i].nombre;
    xSemaphoreGive(mutex_sd);
    if (!encontrada) return false;
    snprintf(ruta, n, SD_CARPETA "/%s/%s.rgb", c.c_str(), nom.c_str());
    if (clase) strlcpy(clase, c.c_str(), 16);
    if (nombre) strlcpy(nombre, nom.c_str(), 48);
    return true;
}

static void web_miniatura()
{
    char ruta[96];
    if (!ruta_sd(servidor.arg("f"), ruta, sizeof(ruta), nullptr, nullptr) || !leer_sd(ruta, web_rgb)) {
        servidor.send(404, "text/plain", "no encontrada");
        return;
    }
    web_enviar_jpg();
}

static void web_lista_sd()
{
    String s;
    s.reserve(64 + n_imagenes_sd * 40);
    s += "{\"ok\":";
    s += sd_ok ? "true" : "false";
    s += ",\"imagenes\":[";
    xSemaphoreTake(mutex_sd, portMAX_DELAY);
    for (int i = 0; i < n_imagenes_sd; i++) {
        if (i) s += ',';
        s += "[\"";
        s += imagenes_sd[i].clase;
        s += "\",\"";
        s += imagenes_sd[i].nombre;
        s += "\"]";
    }
    xSemaphoreGive(mutex_sd);
    s += "]}";
    servidor.sendHeader("Cache-Control", "no-store");
    servidor.send(200, "application/json", s);
}

static void web_comando()
{
    static const char *PERMITIDOS[] = {"CAP,0", "CAP,1", "AJ,0", "AJ,1", "CAMARA,0", "CAMARA,1", "SDLISTAR",
                                       "TTA,0", "TTA,1"};
    String c = servidor.arg("c");
    for (const char *p : PERMITIDOS) {
        if (c == p) {
            if (hay_cmd_web) { servidor.send(503, "application/json", "{\"error\":\"ocupada\"}"); return; }
            strlcpy(cmd_web, p, sizeof(cmd_web));
            hay_cmd_web = true;
            servidor.send(200, "application/json", "{\"ok\":true}");
            return;
        }
    }
    servidor.send(400, "application/json", "{\"error\":\"comando no permitido\"}");
}

static size_t subida_pos = 0;
static bool subida_ok = false;

static void web_subida()
{
    HTTPUpload &u = servidor.upload();
    if (u.status == UPLOAD_FILE_START) {
        subida_pos = 0;
        subida_ok = pedido == PEDIDO_NINGUNO;
    } else if (u.status == UPLOAD_FILE_WRITE) {
        if (subida_ok && subida_pos + u.currentSize <= N_BYTES) {
            memcpy(pedido_rgb + subida_pos, u.buf, u.currentSize);
            subida_pos += u.currentSize;
        } else {
            subida_ok = false;
        }
    } else if (u.status == UPLOAD_FILE_END) {
        subida_ok = subida_ok && subida_pos == N_BYTES;
    } else {
        subida_ok = false;
    }
}

static void web_clasificar()
{
    if (!subida_ok) {
        servidor.send(400, "application/json", "{\"error\":\"imagen invalida o placa ocupada\"}");
        return;
    }
    subida_ok = false;
    limpiar_nombre(servidor.arg("nombre").c_str(), pedido_nombre, sizeof(pedido_nombre));
    pedido_real[0] = '\0';
    pedido = PEDIDO_RGB;
    servidor.send(200, "application/json", "{\"ok\":true}");
}

static void web_clasificar_sd()
{
    if (pedido != PEDIDO_NINGUNO || eval_sd.activa) {
        servidor.send(503, "application/json", "{\"error\":\"placa ocupada\"}");
        return;
    }
    if (!ruta_sd(servidor.arg("f"), pedido_ruta, sizeof(pedido_ruta), pedido_real, pedido_nombre)) {
        servidor.send(404, "application/json", "{\"error\":\"imagen no encontrada\"}");
        return;
    }
    pedido_giro = servidor.arg("giro").toInt() & 3;
    pedido = PEDIDO_SD;
    servidor.send(200, "application/json", "{\"ok\":true}");
}

static void web_evaluar()
{
    if (eval_sd.activa || !sd_ok || n_imagenes_sd == 0) {
        servidor.send(503, "application/json", "{\"error\":\"sin imagenes en la microSD o evaluacion en curso\"}");
        return;
    }
    xSemaphoreTake(mutex_estado, portMAX_DELAY);
    memset(&eval_sd, 0, sizeof(eval_sd));
    eval_sd.total = n_imagenes_sd;
    eval_sd.giro = servidor.arg("giro").toInt() & 3;
    eval_sd.activa = true;
    xSemaphoreGive(mutex_estado);
    servidor.send(200, "application/json", "{\"ok\":true}");
}

static void tarea_web(void *)
{
    for (;;) {
        servidor.handleClient();
        vTaskDelay(pdMS_TO_TICKS(2));
    }
}

static void iniciar_wifi()
{
    WiFi.mode(WIFI_AP);
    if (!WiFi.softAP(WIFI_NOMBRE, WIFI_CLAVE)) {
        Serial.println("ERROR: no se pudo crear la red Wi-Fi");
        return;
    }
    servidor.on("/", HTTP_GET, web_pagina);
    servidor.on("/api/estado", HTTP_GET, web_estado);
    servidor.on("/api/previa.jpg", HTTP_GET, web_previa);
    servidor.on("/api/sd", HTTP_GET, web_lista_sd);
    servidor.on("/sd/mini", HTTP_GET, web_miniatura);
    servidor.on("/api/comando", HTTP_POST, web_comando);
    servidor.on("/api/clasificar", HTTP_POST, web_clasificar, web_subida);
    servidor.on("/api/clasificar_sd", HTTP_POST, web_clasificar_sd);
    servidor.on("/api/evaluar_sd", HTTP_POST, web_evaluar);
    servidor.on("/api/cancelar", HTTP_POST, []() {
        eval_sd.cancelar = true;
        servidor.send(200, "application/json", "{\"ok\":true}");
    });
    servidor.onNotFound([]() { servidor.send(404, "text/plain", "no encontrado"); });
    servidor.begin();
    xTaskCreatePinnedToCore(tarea_web, "web", 16384, nullptr, 1, nullptr, 0);
    wifi_activo = true;
}

/* ========================================================================== */
void setup()
{
    Serial.setRxBufferSize(4096);   // una fila de la imagen de la computadora son 961 bytes
    Serial.setTxBufferSize(4096);   // cabe un informe completo: ver lector_activo()
    Serial.setTxTimeoutMs(250);
    Serial.begin(115200);
    uint32_t t0 = millis();
    while (!Serial && (millis() - t0 < 3000)) { delay(10); }   // no bloquea con batería
    pinMode(LED_INTERNO, OUTPUT);
    digitalWrite(LED_INTERNO, HIGH);

    Serial.println();
    Serial.println("==========================================================");
    Serial.println(" Clasificador de plagas en hojas de naranjo - TinyML");
    Serial.println(" XIAO ESP32-S3 Sense");
    Serial.println("==========================================================");
    Serial.printf("Modelo            : %s\n", MODELO_ID);
    Serial.printf("Entrada           : %dx%dx3\n", MODELO_ANCHO, MODELO_ALTO);
    for (int i = 0; i < N_CLASES; i++) Serial.printf("   [%d] %s\n", i, MODELO_CLASES[i]);
    Serial.printf("Umbral confianza  : %.2f\n", UMBRAL_CONFIANZA);
    Serial.printf("CPU               : %d MHz\n", getCpuFrequencyMhz());
    reportar_memoria("Antes de inicializar camara");

    mutex_estado = xSemaphoreCreateMutex();
    mutex_sd = xSemaphoreCreateMutex();

    if (!iniciar_camara()) {
        Serial.println("ERROR: fallo al inicializar la camara (¿PSRAM en OPI?)");
        while (true) delay(1000);
    }
    entrada_rgb = (uint8_t*)ps_malloc(N_BYTES);
    previa_rgb  = (uint8_t*)ps_calloc(N_BYTES, 1);
    pedido_rgb  = (uint8_t*)ps_malloc(N_BYTES);
    web_rgb     = (uint8_t*)ps_malloc(N_BYTES);
    sd_rgb      = (uint8_t*)ps_malloc(N_BYTES);
    imagenes_sd = (ImagenSD*)ps_calloc(MAX_IMAGENES_SD, sizeof(ImagenSD));
    if (!entrada_rgb || !previa_rgb || !pedido_rgb || !web_rgb || !sd_rgb || !imagenes_sd || !preparar_modelo()) {
        Serial.println("ERROR: sin memoria para los buferes o el modelo");
        while (true) delay(1000);
    }
    Serial.printf("Arena del modelo  : %u bytes en PSRAM\n", (unsigned)arena_bytes);
    Serial.printf("Modo de captura   : %d (%s); CAP,0 o CAP,1 lo cambia\n", modo, MODOS[modo].nombre);
    Serial.printf("Ajuste del sensor : %d (fabrica); AJ,1 sube la nitidez y quita la reduccion de ruido\n", ajuste);

    iniciar_sd(false);
    if (sd_ok) Serial.printf("microSD           : %u MB, %d imagenes en " SD_CARPETA " (el LED queda apagado)\n",
                             (unsigned)sd_mb, n_imagenes_sd);
    else       Serial.println("microSD           : no hay tarjeta o no se pudo montar (SDMONTAR lo reintenta)");

    preferencias.begin("demo", false);
    tta = preferencias.getBool("tta", true);
    iniciar_registro();
    Serial.printf("Registro          : %s (REG,0 o REG,1 lo cambia)\n", reg_activo ? "activo, cada 30 s" : "apagado");
    Serial.printf("Giros promediados : %s (TTA,0 o TTA,1 lo cambia)\n",
                  tta ? "4 (0, 90, 180 y 270 grados)" : "no, una sola vista");
    if (preferencias.getBool("wifi", true)) {
        iniciar_wifi();
        if (wifi_activo)
            Serial.printf("Wi-Fi             : red %s, clave %s, pagina http://%s (WIFI,0 la apaga)\n",
                          WIFI_NOMBRE, WIFI_CLAVE, WiFi.softAPIP().toString().c_str());
    } else {
        Serial.println("Wi-Fi             : apagado (WIFI,1 lo enciende)");
    }
    reportar_memoria("Listo para clasificar");
    informar();
    Serial.println("Formato CSV: n,t_captura_ms,t_inferencia_ms,clase,confianza,heap_libre,fuente,nombre,real,hoja,vistas");
    delay(1000);
}

/* ========================================================================== */
void loop()
{
    atender_comandos();
    anotar_registro();
    if (pedido != PEDIDO_NINGUNO) { atender_pedido(); return; }
    if (eval_sd.activa)           { paso_evaluacion(); return; }
    if (!camara_activa) {
        delay(5);
        return;
    }
    int64_t t0 = esp_timer_get_time();
    if (!capturar()) {
        if (lector_activo()) Serial.println("ERROR: fallo la captura");
        delay(PERIODO_MS);
        return;
    }
    clasificar_y_reportar(t0, "camara", "", "");
    /* Pausa entre clasificaciones, atenta a los pedidos de la página */
    for (uint32_t t = millis(); millis() - t < PERIODO_MS && pedido == PEDIDO_NINGUNO && !hay_cmd_web
                                && !eval_sd.activa && !Serial.available();)
        delay(5);
}
