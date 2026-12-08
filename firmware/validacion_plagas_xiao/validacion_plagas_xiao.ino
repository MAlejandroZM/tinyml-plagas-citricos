/*
 * ============================================================================
 *  Validación del clasificador de plagas (CitrusUAT) por puerto serial
 * ============================================================================
 *
 *  Proyecto:  Sistema TinyML para la clasificación de plagas en cultivos
 *  Hardware:  Seeed Studio XIAO ESP32-S3 Sense
 *  Versión:   p1 — MobileNetV2 int8 del notebook 08
 *
 *  PROPÓSITO
 *  Igual que validacion_serial_xiao, pero para el modelo de plagas: recibe
 *  imágenes RGB ya redimensionadas desde la computadora, las clasifica en la
 *  placa y devuelve la salida int8 cruda, para compararla con el intérprete
 *  de referencia de la PC.
 *
 *  MOTOR DE INFERENCIA
 *  El modelo no pasa por Edge Impulse. Se usa el TensorFlow Lite Micro que
 *  trae la librería generada para el limón, porque incluye las rutinas ESP-NN
 *  del ESP32-S3; así los tiempos son comparables con los de la fase de
 *  validación. La librería no se modifica: solo se usa su intérprete con un
 *  resolvedor de operaciones propio y el arreglo de modelo.h.
 *
 *  La arena se reserva primero en la SRAM interna; si no cabe, en la PSRAM.
 *  El tiempo por tipo de operación sale de los contadores que el SDK acumula
 *  en su rama ESP-NN (los mismos de la medición del limón). El perfilador de
 *  TFLite Micro no sirve aquí: el SDK lo compila desactivado
 *  (TF_LITE_STRIP_ERROR_STRINGS en micro_log.h).
 *
 *  PROTOCOLO (texto terminado en salto de línea)
 *    PC -> "PING"          placa -> "PONG,p1,<ancho>,<alto>,<clases>"
 *    PC -> "IMG"           placa -> "GO"
 *    PC -> fila 0 en hex   placa -> "K"      (ancho*3*2 caracteres por fila)
 *    ...
 *    PC -> última fila     placa -> "RES,<n>,<clase>,<conf>,<us>,<q0>,<q1>,<q2>"
 *                          placa -> "PERF,conv=<us>,dwconv=<us>,...,total=<us>"
 *    PC -> "ARENA,SRAM" o "ARENA,PSRAM"   rehace el intérprete en esa memoria
 *
 *  CONFIGURACIÓN (Herramientas del IDE, o FQBN de arduino-cli):
 *    esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB
 * ============================================================================
 */

#include <alejandro.z-project-1_inferencing.h>   // aporta TFLite Micro con ESP-NN
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_interpreter.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "edge-impulse-sdk/tensorflow/lite/schema/schema_generated.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "modelo.h"   // modelo_plagas_citrusuat_<lado>_int8.h del notebook 08

#define VERSION     "p1"
#define N_CLASES    3
#define N_BYTES     (MODELO_ANCHO * MODELO_ALTO * 3)
#define BYTES_FILA  (MODELO_ANCHO * 3)
#define CHARS_FILA  (BYTES_FILA * 2)
#define ARENA_PRUEBA (3 * 1024 * 1024)   // para medir cuánta arena necesita el modelo

static uint8_t *buffer_img = nullptr;
static uint32_t n_procesadas = 0;
static char linea[CHARS_FILA + 16];

/* Contadores del SDK, en microsegundos y acumulativos: se reinician antes de
 * cada inferencia. MEAN no tiene contador. */
extern long long conv_total_time, dc_total_time, mul_total_time, add_total_time,
                 pooling_total_time, fc_total_time, softmax_total_time;

static tflite::MicroMutableOpResolver<8> resolvedor;
static const tflite::Model *modelo = nullptr;
static tflite::MicroInterpreter *interprete = nullptr;
static uint8_t *arena = nullptr;
static size_t arena_bytes = 0;
static bool arena_en_psram = false;

/* ------------------------------------------------------------------------ */
static void liberar_interprete()
{
    delete interprete;
    interprete = nullptr;
    if (arena) heap_caps_free(arena);
    arena = nullptr;
}

/* Crea el intérprete con la arena en la memoria pedida. Devuelve false si no
 * hay memoria o si el modelo no se puede preparar. */
static bool crear_interprete(size_t bytes, uint32_t caps)
{
    liberar_interprete();
    arena = (uint8_t*)heap_caps_aligned_alloc(16, bytes, caps | MALLOC_CAP_8BIT);
    if (!arena) return false;
    interprete = new tflite::MicroInterpreter(modelo, resolvedor, arena, bytes);
    /* La versión de TFLite Micro del SDK pide si se preparan todas las
     * operaciones; la librería de Edge Impulse usa true. */
    if (interprete->AllocateTensors(true) != kTfLiteOk) {
        liberar_interprete();
        return false;
    }
    return true;
}

/* Mide la arena necesaria en PSRAM y después la coloca donde se pida. */
static void preparar_arena(bool preferir_sram)
{
    if (!crear_interprete(ARENA_PRUEBA, MALLOC_CAP_SPIRAM)) {
        Serial.println("ERR,no_se_pudo_preparar_el_modelo");
        return;
    }
    arena_bytes = interprete->arena_used_bytes() + 1024;   // margen de alineación

    bool ok = false;
    if (preferir_sram) {
        ok = crear_interprete(arena_bytes, MALLOC_CAP_INTERNAL);
        arena_en_psram = false;
    }
    if (!ok) {
        ok = crear_interprete(arena_bytes, MALLOC_CAP_SPIRAM);
        arena_en_psram = true;
    }
    if (!ok) {
        Serial.println("ERR,sin_memoria_para_la_arena");
        return;
    }
    /* La arena necesita un bloque contiguo: por eso se informa también el
     * mayor bloque libre de la SRAM interna, no solo el total. */
    Serial.printf("INFO,arena=%u,ubicacion=%s,sram_libre=%u,sram_bloque_mayor=%u,psram_libre=%u\n",
                  (unsigned)arena_bytes, arena_en_psram ? "PSRAM" : "SRAM",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

/* ------------------------------------------------------------------------ */
static int leer_linea(uint32_t ms_espera)
{
    size_t n = 0;
    uint32_t limite = millis() + ms_espera;

    while (millis() < limite) {
        while (Serial.available()) {
            char c = (char)Serial.read();
            if (c == '\n') {
                linea[n] = '\0';
                return (int)n;
            }
            if (c == '\r') continue;
            if (n < sizeof(linea) - 1) linea[n++] = c;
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

static bool decodificar_fila(int y)
{
    uint8_t *destino = buffer_img + (size_t)y * BYTES_FILA;
    for (int i = 0; i < BYTES_FILA; i++) {
        int alto = valor_hex(linea[i * 2]);
        int bajo = valor_hex(linea[i * 2 + 1]);
        if (alto < 0 || bajo < 0) return false;
        destino[i] = (uint8_t)((alto << 4) | bajo);
    }
    return true;
}

static void enviar_identificacion()
{
    Serial.printf("PONG,%s,%d,%d,%d\n", VERSION, MODELO_ANCHO, MODELO_ALTO, N_CLASES);
}

/* ------------------------------------------------------------------------ */
static void recibir_y_clasificar()
{
    if (!interprete) {
        Serial.println("ERR,sin_interprete");
        return;
    }
    Serial.println("GO");

    for (int y = 0; y < MODELO_ALTO; y++) {
        int n = leer_linea(8000);
        if (n < 0)          { Serial.printf("ERR,timeout_fila,%d\n", y); return; }
        if (n != CHARS_FILA) { Serial.printf("ERR,largo_fila,%d,%d,%d\n", y, n, CHARS_FILA); return; }
        if (!decodificar_fila(y)) { Serial.printf("ERR,hex_invalido,%d\n", y); return; }
        if (y < MODELO_ALTO - 1) Serial.println("K");
    }

    TfLiteTensor *entrada = interprete->input(0);
    int64_t t0 = esp_timer_get_time();
#ifdef MODELO_CON_TABLA
    /* Modelo sin la capa de reescalado (quitar_reescalado.py): la tabla
     * reproduce el MUL y el ADD que se quitaron. */
    for (int i = 0; i < N_BYTES; i++) entrada->data.int8[i] = MODELO_TABLA_ENTRADA[buffer_img[i]];
#else
    /* Píxel (0-255) -> int8 con la escala y el cero de la entrada del modelo
     * (1 y -128 en el modelo original: basta restar 128). */
    for (int i = 0; i < N_BYTES; i++) {
        int q = (int)lroundf(buffer_img[i] / MODELO_ENTRADA_ESCALA) + MODELO_ENTRADA_CERO;
        entrada->data.int8[i] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
#endif
    uint32_t t_entrada = (uint32_t)(esp_timer_get_time() - t0);

    conv_total_time = dc_total_time = mul_total_time = add_total_time = 0;
    pooling_total_time = fc_total_time = softmax_total_time = 0;
    t0 = esp_timer_get_time();
    TfLiteStatus st = interprete->Invoke();
    uint32_t t_inf = (uint32_t)(esp_timer_get_time() - t0);
    if (st != kTfLiteOk) {
        Serial.println("ERR,invoke");
        return;
    }

    TfLiteTensor *salida = interprete->output(0);
    float escala = salida->params.scale;
    int cero = salida->params.zero_point;
    int mejor = 0;
    for (int i = 1; i < N_CLASES; i++)
        if (salida->data.int8[i] > salida->data.int8[mejor]) mejor = i;
    float conf = (salida->data.int8[mejor] - cero) * escala;

    n_procesadas++;
    Serial.printf("RES,%lu,%s,%.6f,%lu", (unsigned long)n_procesadas,
                  MODELO_CLASES[mejor], conf, (unsigned long)t_inf);
    for (int i = 0; i < N_CLASES; i++) Serial.printf(",%d", salida->data.int8[i]);
    Serial.println();

    /* "resto" es MEAN más el trabajo del intérprete entre operaciones. */
    long long suma = conv_total_time + dc_total_time + mul_total_time + add_total_time +
                     pooling_total_time + fc_total_time + softmax_total_time;
    Serial.printf("PERF,conv=%lld,dwconv=%lld,mul=%lld,add=%lld,pool=%lld,fc=%lld,"
                  "softmax=%lld,resto=%lld,entrada=%lu,total=%lu\n",
                  conv_total_time, dc_total_time, mul_total_time, add_total_time,
                  pooling_total_time, fc_total_time, softmax_total_time,
                  (long long)t_inf - suma, (unsigned long)t_entrada, (unsigned long)t_inf);
}

/* ------------------------------------------------------------------------ */
void setup()
{
    Serial.setRxBufferSize(4096);
    Serial.begin(921600);
    uint32_t t0 = millis();
    while (!Serial && (millis() - t0 < 3000)) { delay(10); }
    delay(300);

    buffer_img = (uint8_t*)ps_malloc(N_BYTES);
    if (!buffer_img) buffer_img = (uint8_t*)malloc(N_BYTES);

    modelo = tflite::GetModel(modelo_plagas);
    resolvedor.AddConv2D();
    resolvedor.AddDepthwiseConv2D();
    resolvedor.AddAdd();
    resolvedor.AddMul();
    resolvedor.AddMean();
    resolvedor.AddFullyConnected();
    resolvedor.AddSoftmax();
    resolvedor.AddReshape();

    Serial.println();
    Serial.println("READY");
    enviar_identificacion();
    Serial.printf("INFO,modelo_bytes=%u,esp_nn=%d\n", modelo_plagas_len,
                  EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN);
    for (int i = 0; i < N_CLASES; i++) Serial.printf("INFO,clase[%d]=%s\n", i, MODELO_CLASES[i]);
    if (!buffer_img) {
        Serial.println("ERR,sin_memoria_buffer");
        return;
    }
    preparar_arena(true);
}

void loop()
{
    int n = leer_linea(500);
    if (n <= 0) return;

    if (strcmp(linea, "PING") == 0)             enviar_identificacion();
    else if (strcmp(linea, "IMG") == 0)         recibir_y_clasificar();
    else if (strcmp(linea, "ARENA,SRAM") == 0)  preparar_arena(true);
    else if (strcmp(linea, "ARENA,PSRAM") == 0) preparar_arena(false);
}
