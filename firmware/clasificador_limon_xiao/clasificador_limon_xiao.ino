/*
 * ============================================================================
 *  Clasificador de calidad de limón — TinyML en XIAO ESP32-S3 Sense
 * ============================================================================
 *
 *  Proyecto:  Sistema TinyML para la clasificación de plagas en cultivos
 *             mediante redes neuronales convolucionales ligeras
 *  Hardware:  Seeed Studio XIAO ESP32-S3 Sense (ESP32-S3, 8 MB PSRAM, OV3660)
 *  Modelo:    CNN propia, 28,322 parámetros, cuantizada a int8 (38.8 KB)
 *             Entrenada en Google Colab · F1 macro test = 0.9807
 *  Clases:    0 = bad_quality   1 = good_quality
 *
 *  Basado en el ejemplo esp32_camera.ino de Edge Impulse (MIT License,
 *  Copyright (c) 2022 EdgeImpulse Inc.), con las modificaciones documentadas
 *  en CAMBIOS_SKETCH.md
 *
 *  ---------------------------------------------------------------------------
 *  CONFIGURACIÓN REQUERIDA EN ARDUINO IDE (Herramientas):
 *    Placa            : XIAO_ESP32S3
 *    PSRAM            : OPI PSRAM          <-- obligatorio
 *    Partition Scheme : Maximum APP (7.9MB No OTA/No FS)
 *    USB CDC On Boot  : Enabled
 *  ---------------------------------------------------------------------------
 */

/* Includes ---------------------------------------------------------------- */
#include <alejandro.z-project-1_inferencing.h>
#include "edge-impulse-sdk/dsp/image/image.hpp"
#include "esp_camera.h"
#include "esp_heap_caps.h"

/* ==========================================================================
 *  MODIFICACIÓN 1 — Pines de cámara para XIAO ESP32-S3 Sense
 *  El ejemplo original usaba los pines del ESP-EYE. Con esa configuración
 *  esp_camera_init() falla y la cámara nunca arranca.
 * ========================================================================== */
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

#define LED_INTERNO       21   // LED de usuario de la XIAO (lógica invertida)

/* ==========================================================================
 *  MODIFICACIÓN 2 — Resolución de captura cuadrada (240x240)
 *  El ejemplo capturaba en QVGA (320x240, relación 4:3). El modelo fue
 *  entrenado con imágenes cuadradas redimensionadas con "squash", de modo
 *  que capturar en 4:3 obliga a un recorte que descarta los bordes
 *  laterales e introduce una diferencia entre entrenamiento y despliegue.
 *  Capturar en 240x240 hace que el reescalado a 96x96 sea un escalado puro.
 * ========================================================================== */
#define EI_CAMERA_RAW_FRAME_BUFFER_COLS   240
#define EI_CAMERA_RAW_FRAME_BUFFER_ROWS   240
#define EI_CAMERA_FRAME_BYTE_SIZE         3

/* ==========================================================================
 *  MODIFICACIÓN 3 — Parámetros de operación configurables
 * ========================================================================== */
#define UMBRAL_CONFIANZA   0.70f   // por debajo de esto -> "sin clasificar"
#define PERIODO_MS         3000    // tiempo entre inferencias
#define N_CALENTAMIENTO    3       // inferencias descartadas antes de medir

/* Variables privadas ------------------------------------------------------ */
static bool debug_nn = false;
static bool is_initialised = false;
uint8_t *snapshot_buf = nullptr;

// Acumuladores para las estadísticas de latencia (Objetivo 5)
static uint32_t n_inferencias   = 0;
static uint32_t t_captura_acum  = 0;
static uint32_t t_inferencia_acum = 0;
static uint32_t t_inferencia_min = UINT32_MAX;
static uint32_t t_inferencia_max = 0;

static camera_config_t camera_config = {
    .pin_pwdn     = PWDN_GPIO_NUM,
    .pin_reset    = RESET_GPIO_NUM,
    .pin_xclk     = XCLK_GPIO_NUM,
    .pin_sscb_sda = SIOD_GPIO_NUM,
    .pin_sscb_scl = SIOC_GPIO_NUM,

    .pin_d7    = Y9_GPIO_NUM,
    .pin_d6    = Y8_GPIO_NUM,
    .pin_d5    = Y7_GPIO_NUM,
    .pin_d4    = Y6_GPIO_NUM,
    .pin_d3    = Y5_GPIO_NUM,
    .pin_d2    = Y4_GPIO_NUM,
    .pin_d1    = Y3_GPIO_NUM,
    .pin_d0    = Y2_GPIO_NUM,
    .pin_vsync = VSYNC_GPIO_NUM,
    .pin_href  = HREF_GPIO_NUM,
    .pin_pclk  = PCLK_GPIO_NUM,

    .xclk_freq_hz = 20000000,
    .ledc_timer   = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,

    /* Captura en RGB565 con doble búfer y cuadro más reciente.
     * RGB565 en lugar de JPEG elimina la compresión y la conversión YCbCr
     * (la captura bajó de 64 a 22 ms). fb_count = 2 con GRAB_LATEST
     * entrega siempre un cuadro reciente, tomado con el balance de blancos
     * ya convergido: con un solo búfer la cámara entregaba cuadros antiguos
     * y la imagen salía verdosa. */
    .pixel_format = PIXFORMAT_RGB565,   // NO JPEG
    .frame_size   = FRAMESIZE_240X240,   // MODIFICACIÓN 2

    .jpeg_quality = 10,   // MODIFICACIÓN 4: 12 -> 10. Sin efecto con RGB565
    .fb_count     = 2,                   // CRÍTICO: doble búfer
    .fb_location  = CAMERA_FB_IN_PSRAM,
    .grab_mode    = CAMERA_GRAB_LATEST,  // CRÍTICO: cuadro más reciente
};

/* Prototipos -------------------------------------------------------------- */
bool ei_camera_init(void);
void ei_camera_deinit(void);
bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_buf);
static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr);
void reportar_memoria(const char *etapa);

/* MODIFICACIÓN 15 — Calibración colorimétrica (ganancias neutras)
 * Se calcularon ganancias fijas por canal (R = 1.478, B = 1.603) cuando se
 * creía que el balance de blancos del controlador no corregía el
 * predominio del verde. El diagnóstico colorimétrico demostró que sí lo
 * corrige (G/B = 1.02 sobre referencia blanca) siempre que la captura use
 * doble búfer y el cuadro más reciente; con el AWB activo, esas ganancias
 * sobrecorregían (blanco morado, canal R saturado). Se dejan en 1.0 y la
 * función se conserva por si hiciera falta recalibrar. Deben declararse
 * antes de enviar_previa_96() y de ei_camera_get_data(). */
#define GANANCIA_R  1.000f
#define GANANCIA_G  1.000f
#define GANANCIA_B  1.000f

static inline uint8_t aplicar_ganancia(uint8_t v, float g) {
    int r = (int)(v * g + 0.5f);
    return (uint8_t)(r > 255 ? 255 : r);
}

/* Previsualización por serial
 * Con el comando PREV,1 la placa envía, después de cada inferencia, la
 * imagen de 96x96 que entra al modelo; previsualizar.py la muestra en la
 * PC. Desactivada por omisión; PREV,0 la apaga. */

static bool enviar_previa = false;
static char cmd_linea[32];

/* Lee un comando si hay uno disponible, sin bloquear el ciclo principal. */
static void atender_comandos()
{
    if (!Serial.available()) return;

    size_t n = 0;
    uint32_t limite = millis() + 200;

    while (millis() < limite && n < sizeof(cmd_linea) - 1) {
        if (!Serial.available()) { delay(1); continue; }
        char c = (char)Serial.read();
        if (c == '\n') break;
        if (c == '\r') continue;
        cmd_linea[n++] = c;
        limite = millis() + 200;
    }
    cmd_linea[n] = '\0';
    if (n == 0) return;

    if      (!strcmp(cmd_linea, "PREV,1")) { enviar_previa = true;  Serial.println("OK,PREV,1"); }
    else if (!strcmp(cmd_linea, "PREV,0")) { enviar_previa = false; Serial.println("OK,PREV,0"); }
    else if (!strcmp(cmd_linea, "PING"))   { Serial.println("PONG,clasificador"); }
}

/* Envía la imagen tal como la recibe el modelo: 96 filas de texto
 * hexadecimal, en orden RGB y con las ganancias de calibración aplicadas. */
static void enviar_previa_96()
{
    static const char HEXD[] = "0123456789ABCDEF";
    static char fila[EI_CLASSIFIER_INPUT_WIDTH * 3 * 2 + 1];

    Serial.println("PREV");

    for (int y = 0; y < EI_CLASSIFIER_INPUT_HEIGHT; y++) {
        int k = 0;
        for (int x = 0; x < EI_CLASSIFIER_INPUT_WIDTH; x++) {
            size_t px = ((size_t)y * EI_CLASSIFIER_INPUT_WIDTH + x) * 3;

            uint8_t r = aplicar_ganancia(snapshot_buf[px + 2], GANANCIA_R);
            uint8_t g = aplicar_ganancia(snapshot_buf[px + 1], GANANCIA_G);
            uint8_t b = aplicar_ganancia(snapshot_buf[px],     GANANCIA_B);

            fila[k++] = HEXD[r >> 4];  fila[k++] = HEXD[r & 0x0F];
            fila[k++] = HEXD[g >> 4];  fila[k++] = HEXD[g & 0x0F];
            fila[k++] = HEXD[b >> 4];  fila[k++] = HEXD[b & 0x0F];
        }
        fila[k] = '\0';
        Serial.println(fila);
    }
    Serial.println("ENDPREV");
}

/* ========================================================================== */
void setup()
{
    /* Búfer de recepción ampliado para los comandos de la PC; debe ir
     * antes de Serial.begin(). */
    Serial.setRxBufferSize(1024);
    Serial.begin(115200);

    /* MODIFICACIÓN 5 — while(!Serial) con timeout
     * El original bloqueaba indefinidamente. En la XIAO, que usa USB CDC
     * nativo, eso deja la placa colgada si se alimenta sin abrir el monitor
     * serial (por ejemplo, con batería en campo). */
    uint32_t t0 = millis();
    while (!Serial && (millis() - t0 < 3000)) { delay(10); }

    pinMode(LED_INTERNO, OUTPUT);
    digitalWrite(LED_INTERNO, HIGH);   // apagado (lógica invertida)

    Serial.println();
    Serial.println("==========================================================");
    Serial.println(" Clasificador de calidad de limon - TinyML");
    Serial.println(" XIAO ESP32-S3 Sense");
    Serial.println("==========================================================");

    /* MODIFICACIÓN 6 — Reporte de recursos del sistema
     * Datos para el Objetivo 5: memoria disponible antes y después de
     * inicializar la cámara y de asignar el búfer de captura. */
    Serial.printf("Modelo            : %s\n", EI_CLASSIFIER_PROJECT_NAME);
    Serial.printf("Entrada           : %dx%dx3\n",
                  EI_CLASSIFIER_INPUT_WIDTH, EI_CLASSIFIER_INPUT_HEIGHT);
    Serial.printf("Clases            : %d\n", EI_CLASSIFIER_LABEL_COUNT);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf("   [%d] %s\n", i, ei_classifier_inferencing_categories[i]);
    }
    Serial.printf("Umbral confianza  : %.2f\n", UMBRAL_CONFIANZA);
    Serial.printf("CPU               : %d MHz\n", getCpuFrequencyMhz());
    Serial.println();

    reportar_memoria("Antes de inicializar camara");

    if (ei_camera_init() == false) {
        Serial.println("ERROR: fallo al inicializar la camara.");
        Serial.println("Verifica que PSRAM este en 'OPI PSRAM' en Herramientas.");
        while (true) { delay(1000); }
    }
    Serial.println("Camara inicializada correctamente.");

    reportar_memoria("Despues de inicializar camara");

    /* MODIFICACIÓN 7 — Búfer de captura en PSRAM con ps_malloc()
     * El ejemplo usaba malloc(), que toma memoria de la SRAM interna
     * (512 KB) y compite con el tensor arena del modelo (~353 KB segun la
     * estimacion de Edge Impulse). Con 240x240x3 = 172.8 KB, la suma
     * desbordaria la SRAM. ps_malloc() lo coloca en los 8 MB de PSRAM.
     * Ademas se asigna UNA sola vez, no en cada iteracion del loop. */
    size_t tam_buf = EI_CAMERA_RAW_FRAME_BUFFER_COLS *
                     EI_CAMERA_RAW_FRAME_BUFFER_ROWS *
                     EI_CAMERA_FRAME_BYTE_SIZE;
    snapshot_buf = (uint8_t*)ps_malloc(tam_buf);
    if (snapshot_buf == nullptr) {
        Serial.println("ERROR: no se pudo reservar el buffer en PSRAM.");
        while (true) { delay(1000); }
    }
    Serial.printf("Buffer de captura : %u bytes en PSRAM\n", (unsigned)tam_buf);

    reportar_memoria("Despues de reservar buffer");

    Serial.println();
    Serial.println("Formato de salida (CSV para analisis):");
    Serial.println("n,t_captura_ms,t_inferencia_ms,clase,confianza,heap_libre");
    Serial.println("----------------------------------------------------------");
    delay(2000);
}

/* ========================================================================== */
void loop()
{
    atender_comandos();   // PREV,1 / PREV,0 / PING, sin bloquear el ciclo

    ei::signal_t signal;
    signal.total_length = EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT;
    signal.get_data = &ei_camera_get_data;

    /* MODIFICACIÓN 8 — Medición de tiempos con micros()
     * Se separa el tiempo de captura+reescalado del tiempo de inferencia.
     * El ejemplo solo reportaba result.timing.classification en ms enteros,
     * resolucion insuficiente y sin incluir el costo de la captura. */
    uint32_t t_ini_captura = micros();
    if (!ei_camera_capture(EI_CLASSIFIER_INPUT_WIDTH,
                           EI_CLASSIFIER_INPUT_HEIGHT, snapshot_buf)) {
        Serial.println("ERROR: fallo la captura de imagen.");
        delay(PERIODO_MS);
        return;
    }
    uint32_t t_captura = micros() - t_ini_captura;

    ei_impulse_result_t result = { 0 };

    uint32_t t_ini_inf = micros();
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, debug_nn);
    uint32_t t_inferencia = micros() - t_ini_inf;

    if (err != EI_IMPULSE_OK) {
        Serial.printf("ERROR: fallo run_classifier (%d)\n", err);
        delay(PERIODO_MS);
        return;
    }

    /* Buscar la clase con mayor probabilidad */
    float mejor_valor = 0.0f;
    const char *mejor_etiqueta = "";
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > mejor_valor) {
            mejor_valor = result.classification[i].value;
            mejor_etiqueta = ei_classifier_inferencing_categories[i];
        }
    }

    /* MODIFICACIÓN 9 — Umbral de confianza
     * Sin umbral, el modelo esta obligado a responder "bueno" o "malo"
     * aunque no haya fruto frente a la camara. Como el dataset no incluye
     * una clase de fondo, el umbral cumple esa funcion: por debajo de
     * UMBRAL_CONFIANZA el sistema responde "sin clasificar". */
    bool confiable = (mejor_valor >= UMBRAL_CONFIANZA);
    const char *veredicto = confiable ? mejor_etiqueta : "sin_clasificar";

    /* MODIFICACIÓN 10 — Estadisticas acumuladas de latencia
     * Se descartan las primeras N_CALENTAMIENTO inferencias: la primera
     * ejecucion incluye inicializacion de cache y no representa el
     * regimen estable. */
    n_inferencias++;
    if (n_inferencias > N_CALENTAMIENTO) {
        t_captura_acum    += t_captura;
        t_inferencia_acum += t_inferencia;
        if (t_inferencia < t_inferencia_min) t_inferencia_min = t_inferencia;
        if (t_inferencia > t_inferencia_max) t_inferencia_max = t_inferencia;
    }

    /* Salida legible */
    Serial.println();
    Serial.printf("--- Inferencia #%lu ---\n", (unsigned long)n_inferencias);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf("  %-14s : %.4f\n",
                      ei_classifier_inferencing_categories[i],
                      result.classification[i].value);
    }
    Serial.printf("  >> RESULTADO   : %s (%.2f%%)\n", veredicto, mejor_valor * 100.0f);
    Serial.printf("  Captura        : %.2f ms\n", t_captura / 1000.0f);
    Serial.printf("  Inferencia     : %.2f ms\n", t_inferencia / 1000.0f);
    Serial.printf("  Total          : %.2f ms\n", (t_captura + t_inferencia) / 1000.0f);

    if (n_inferencias > N_CALENTAMIENTO) {
        uint32_t n = n_inferencias - N_CALENTAMIENTO;
        Serial.printf("  Promedio inf.  : %.2f ms  (min %.2f / max %.2f)  n=%lu\n",
                      (t_inferencia_acum / (float)n) / 1000.0f,
                      t_inferencia_min / 1000.0f,
                      t_inferencia_max / 1000.0f,
                      (unsigned long)n);
    }

    /* Linea CSV: copiar del monitor serial y pegar en la hoja de resultados */
    Serial.printf("CSV,%lu,%.2f,%.2f,%s,%.4f,%u\n",
                  (unsigned long)n_inferencias,
                  t_captura / 1000.0f,
                  t_inferencia / 1000.0f,
                  veredicto,
                  mejor_valor,
                  (unsigned)ESP.getFreeHeap());

    /* Imagen de entrada del modelo, solo si la PC la pidió con PREV,1 */
    if (enviar_previa) enviar_previa_96();

    /* MODIFICACIÓN 11 — Indicacion visual con el LED
     * Permite operar sin monitor serial, util para las pruebas en campo.
     *   1 parpadeo  = good_quality
     *   3 parpadeos = bad_quality
     *   fijo breve  = sin clasificar */
    if (!confiable) {
        digitalWrite(LED_INTERNO, LOW); delay(400); digitalWrite(LED_INTERNO, HIGH);
    } else {
        int n_parpadeos = (strcmp(mejor_etiqueta, "bad_quality") == 0) ? 3 : 1;
        for (int i = 0; i < n_parpadeos; i++) {
            digitalWrite(LED_INTERNO, LOW);  delay(120);
            digitalWrite(LED_INTERNO, HIGH); delay(120);
        }
    }

    delay(PERIODO_MS);
}

/* ========================================================================== */
bool ei_camera_init(void)
{
    if (is_initialised) return true;

    /* MODIFICACIÓN 12 — Eliminado el bloque especifico del ESP-EYE
     * El ejemplo original ejecutaba:
     *     pinMode(13, INPUT_PULLUP);
     *     pinMode(14, INPUT_PULLUP);
     * En la XIAO, GPIO13 es PCLK y GPIO14 es Y6: son lineas de datos de la
     * camara. Configurarlas como entrada con pull-up corrompe la captura.
     * Tambien se eliminaron set_vflip/set_hmirror del ESP-EYE, que
     * invertian la imagen sin necesidad. */

    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        Serial.printf("Camera init fallo con error 0x%x\n", err);
        return false;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s == nullptr) return false;

    Serial.printf("Sensor detectado  : PID 0x%02X\n", s->id.PID);

    /* Balance de blancos y exposición automáticos.
     * La respuesta cruda del sensor tiene predominio del verde, inherente
     * al patrón de Bayer (G/B = 1.57 sobre referencia blanca), que aleja la
     * entrada del dominio de entrenamiento. El AWB del controlador lo
     * neutraliza (G/B = 1.02) siempre que la captura use doble búfer y el
     * cuadro más reciente (ver camera_config). */
    s->set_whitebal(s, 1);      // balance de blancos ON
    s->set_awb_gain(s, 1);      // ganancia de balance de blancos ON
    s->set_wb_mode(s, 0);       // modo automatico

    s->set_exposure_ctrl(s, 1); // exposicion automatica ON
    s->set_aec2(s, 1);          // control de exposicion mejorado
    s->set_gain_ctrl(s, 1);     // control de ganancia automatico ON

    /* MODIFICACIÓN 13 — Ajustes de sensor para condiciones controladas
     * El balance de blancos y la ganancia automaticos hacen que dos
     * capturas de la misma escena difieran, lo que introduce variabilidad
     * que el modelo no vio en entrenamiento. Se dejan activos por defecto,
     * pero pueden fijarse para las mediciones formales. */
    if (s->id.PID == OV3660_PID) {
        s->set_vflip(s, 1);          // conservado: el OV3660 invierte la imagen
        //s->set_brightness(s, 1);   // desactivado: sobreexpone, reduce contraste
        //s->set_saturation(s, 0);   // desactivado
    }
    // Para capturas reproducibles, descomentar:
    // s->set_whitebal(s, 0);      // desactiva balance de blancos automatico
    // s->set_gain_ctrl(s, 0);     // desactiva control de ganancia automatico
    // s->set_exposure_ctrl(s, 0); // desactiva exposicion automatica

    is_initialised = true;
    return true;
}

/* ========================================================================== */
void ei_camera_deinit(void)
{
    esp_err_t err = esp_camera_deinit();
    if (err != ESP_OK) {
        Serial.println("Camera deinit fallo");
        return;
    }
    is_initialised = false;
}

/* ========================================================================== */
bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_buf)
{
    if (!is_initialised) {
        Serial.println("ERROR: camara no inicializada");
        return false;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("Captura fallida");
        return false;
    }

    bool converted = fmt2rgb888(fb->buf, fb->len, PIXFORMAT_RGB565, out_buf);
    esp_camera_fb_return(fb);

    if (!converted) {
        Serial.println("Conversion a RGB888 fallida");
        return false;
    }

    /* Reescalado de 240x240 a 96x96.
     * Al ser ambas cuadradas, crop_and_interpolate_rgb888 no recorta:
     * realiza un escalado puro, equivalente al "squash" usado al entrenar. */
    if (img_width  != EI_CAMERA_RAW_FRAME_BUFFER_COLS ||
        img_height != EI_CAMERA_RAW_FRAME_BUFFER_ROWS) {
        ei::image::processing::crop_and_interpolate_rgb888(
            out_buf,
            EI_CAMERA_RAW_FRAME_BUFFER_COLS,
            EI_CAMERA_RAW_FRAME_BUFFER_ROWS,
            out_buf,
            img_width,
            img_height);
    }

    return true;
}



/* ========================================================================== */
static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr)
{
    size_t pixel_ix    = offset * 3;
    size_t pixels_left = length;
    size_t out_ptr_ix  = 0;

    /* Intercambio BGR -> RGB. El driver esp32-camera entrega los canales en
     * orden BGR (ver esp32-camera issue #379), mientras que el modelo fue
     * entrenado con imagenes RGB. Sin este intercambio los canales rojo y
     * azul quedan invertidos y la clasificacion se degrada, precisamente en
     * la senal cromatica (amarillo vs cafe) que distingue las clases. */
    
    while (pixels_left != 0) {
        uint8_t r = aplicar_ganancia(snapshot_buf[pixel_ix + 2], GANANCIA_R);
        uint8_t g = aplicar_ganancia(snapshot_buf[pixel_ix + 1], GANANCIA_G);
        uint8_t b = aplicar_ganancia(snapshot_buf[pixel_ix    ], GANANCIA_B);
        out_ptr[out_ptr_ix] = (r << 16) + (g << 8) + b;

        out_ptr_ix++;
        pixel_ix += 3;
        pixels_left--;
    }
    return 0;
}

/* ========================================================================== */
/* MODIFICACIÓN 6 (cont.) — Reporte de memoria para el Objetivo 5 */
void reportar_memoria(const char *etapa)
{
    Serial.printf("[MEM] %s\n", etapa);
    Serial.printf("      SRAM libre    : %7u bytes (min historico %u)\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
    Serial.printf("      PSRAM libre   : %7u bytes de %u totales\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                  (unsigned)ESP.getPsramSize());
    Serial.printf("      Heap total    : %7u bytes\n", (unsigned)ESP.getFreeHeap());
    Serial.println();
}

/* ========================================================================== */
#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_CAMERA
#error "Modelo invalido para el sensor actual"
#endif
