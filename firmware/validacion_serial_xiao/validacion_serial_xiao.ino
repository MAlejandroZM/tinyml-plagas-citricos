/*
 * ============================================================================
 *  Validación del modelo desplegado mediante entrada controlada por serial
 * ============================================================================
 *
 *  Proyecto:  Sistema TinyML para la clasificación de plagas en cultivos
 *  Hardware:  Seeed Studio XIAO ESP32-S3 Sense
 *  Versión:   v4 — protocolo de texto, línea por línea
 *
 *  PROPÓSITO
 *  Este sketch NO usa la cámara. Recibe imágenes de 96x96 RGB desde la
 *  computadora por el puerto serial, las clasifica con el mismo modelo
 *  cuantizado del sistema final, y devuelve el resultado.
 *
 *  Permite separar dos fuentes de error que de otro modo se confunden:
 *    - Si la precisión aquí coincide con la obtenida en Colab, el modelo
 *      desplegado es correcto y los fallos provienen de la captura.
 *    - Si es menor, el problema está en la conversión del modelo o en la
 *      cadena de inferencia del microcontrolador.
 *
 *  PROTOCOLO (todo texto terminado en salto de línea)
 *    PC -> "PING"          placa -> "PONG,v4,96,96,2"
 *    PC -> "IMG"           placa -> "GO"
 *    PC -> fila 0 en hex   placa -> "K"      (576 caracteres por fila)
 *    ...  96 filas  ...
 *    PC -> fila 95 en hex  placa -> "RES,<n>,<etiqueta>,<conf>,<us>,<p0>,<p1>"
 *                          placa -> "PERF,conv=<us>,mul=<us>,...,total=<us>"
 *
 *  Se usa texto en lugar de binario porque cada línea queda delimitada por
 *  el salto de línea: si se pierde un byte, la línea se descarta completa y
 *  el protocolo se resincroniza solo. Con datos binarios sin delimitador,
 *  un byte perdido desalinea toda la transferencia.
 *
 *  CONFIGURACIÓN EN ARDUINO IDE (Herramientas):
 *    Placa            : XIAO_ESP32S3
 *    PSRAM            : OPI PSRAM
 *    Partition Scheme : Maximum APP (7.9MB No OTA/No FS)
 *    USB CDC On Boot  : Enabled
 * ============================================================================
 */

#include <alejandro.z-project-1_inferencing.h>
#include "esp_heap_caps.h"

#define VERSION    "v4"
#define ANCHO      EI_CLASSIFIER_INPUT_WIDTH     // 96
#define ALTO       EI_CLASSIFIER_INPUT_HEIGHT    // 96
#define N_BYTES    (ANCHO * ALTO * 3)            // 27648
#define BYTES_FILA (ANCHO * 3)                   // 288
#define CHARS_FILA (BYTES_FILA * 2)              // 576

static uint8_t *buffer_img = nullptr;
static uint32_t n_procesadas = 0;

// Buffer de línea: 576 caracteres + margen + terminador
static char linea[CHARS_FILA + 16];

/* Contadores de tiempo por tipo de kernel, en microsegundos. Los define y
 * acumula el SDK de Edge Impulse dentro de su rama ESP-NN; aquí solo se
 * reinician y se leen, sin modificar la librería. MEAN no tiene contador. */
#if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN == 1
extern long long conv_total_time, mul_total_time, add_total_time,
                 pooling_total_time, fc_total_time, softmax_total_time;
#endif

/* ------------------------------------------------------------------------ */
/* Entrega los píxeles al clasificador.
 * A diferencia del sketch con cámara, aquí NO se intercambian canales ni se
 * aplican ganancias de calibración: la imagen llega desde la computadora ya
 * en el formato RGB con que se entrenó el modelo. */
static int obtener_datos(size_t offset, size_t length, float *out_ptr)
{
    size_t px  = offset * 3;
    size_t out = 0;

    while (length--) {
        out_ptr[out++] = (buffer_img[px]     << 16) +   // R
                         (buffer_img[px + 1] << 8)  +   // G
                          buffer_img[px + 2];           // B
        px += 3;
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Lee una línea completa hasta el salto de línea.
 * Devuelve el número de caracteres útiles, o -1 si se agotó el tiempo.
 * Ignora retornos de carro para tolerar finales de línea de Windows. */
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

            if (n < sizeof(linea) - 1) {
                linea[n++] = c;
            }
            limite = millis() + ms_espera;   // reinicia al recibir datos
        }
        delay(1);
    }
    return -1;
}

/* ------------------------------------------------------------------------ */
static inline int valor_hex(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* Convierte la línea hexadecimal en bytes dentro del buffer de imagen. */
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

/* ------------------------------------------------------------------------ */
static void enviar_identificacion()
{
    Serial.printf("PONG,%s,%d,%d,%d\n", VERSION, ANCHO, ALTO,
                  EI_CLASSIFIER_LABEL_COUNT);
}

/* ------------------------------------------------------------------------ */
static void recibir_y_clasificar()
{
    Serial.println("GO");

    for (int y = 0; y < ALTO; y++) {
        int n = leer_linea(8000);

        if (n < 0) {
            Serial.printf("ERR,timeout_fila,%d\n", y);
            return;
        }
        if (n != CHARS_FILA) {
            Serial.printf("ERR,largo_fila,%d,%d,%d\n", y, n, CHARS_FILA);
            return;
        }
        if (!decodificar_fila(y)) {
            Serial.printf("ERR,hex_invalido,%d\n", y);
            return;
        }

        if (y < ALTO - 1) {
            Serial.println("K");      // pide la siguiente fila
        }
    }

    /* Inferencia */
    ei::signal_t signal;
    signal.total_length = ANCHO * ALTO;
    signal.get_data = &obtener_datos;

    ei_impulse_result_t result = { 0 };

    /* Los contadores son acumulativos: se reinician para medir solo esta
     * inferencia. */
    #if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN == 1
        conv_total_time = mul_total_time = add_total_time = 0;
        pooling_total_time = fc_total_time = softmax_total_time = 0;
    #endif

    uint32_t t0 = micros();
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
    uint32_t t_inf = micros() - t0;

    if (err != EI_IMPULSE_OK) {
        Serial.printf("ERR,clasificador,%d\n", err);
        return;
    }

    /* Clase con mayor probabilidad */
    float mejor = -1.0f;
    const char *etiqueta = "?";
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > mejor) {
            mejor = result.classification[i].value;
            etiqueta = ei_classifier_inferencing_categories[i];
        }
    }

    n_procesadas++;

    Serial.printf("RES,%lu,%s,%.6f,%lu",
                  (unsigned long)n_procesadas, etiqueta, mejor,
                  (unsigned long)t_inf);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf(",%.6f", result.classification[i].value);
    }
    Serial.println();

    /* Desglose por tipo de kernel. Va después de RES para que el script de
     * validación, que regresa al leer RES, no se vea afectado. */
    #if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN == 1
        Serial.printf("PERF,conv=%lu,mul=%lu,add=%lu,pool=%lu,fc=%lu,"
                      "softmax=%lu,dsp=%lu,nn=%lu,total=%lu\n",
                      (unsigned long)conv_total_time,
                      (unsigned long)mul_total_time,
                      (unsigned long)add_total_time,
                      (unsigned long)pooling_total_time,
                      (unsigned long)fc_total_time,
                      (unsigned long)softmax_total_time,
                      (unsigned long)result.timing.dsp_us,
                      (unsigned long)result.timing.classification_us,
                      (unsigned long)t_inf);
    #endif
}

/* ------------------------------------------------------------------------ */
void setup()
{
    /* Buffer de recepción ampliado: cada línea son 576 caracteres y el
     * valor por omisión del USB CDC es menor, lo que provocaría pérdida
     * de datos a mitad de línea. Debe ir antes de Serial.begin(). */
    Serial.setRxBufferSize(4096);
    Serial.begin(921600);

    uint32_t t0 = millis();
    while (!Serial && (millis() - t0 < 3000)) { delay(10); }
    delay(300);

    /* Se intenta PSRAM y se recurre a la SRAM interna si no está
     * disponible: 27 KB caben en ambas, así el sketch no depende de la
     * configuración de PSRAM del IDE. */
    buffer_img = (uint8_t*)ps_malloc(N_BYTES);
    bool en_psram = (buffer_img != nullptr);
    if (!en_psram) buffer_img = (uint8_t*)malloc(N_BYTES);

    if (buffer_img == nullptr) {
        while (true) {
            Serial.println("ERR,sin_memoria");
            delay(2000);
        }
    }

    Serial.println();
    Serial.println("READY");
    enviar_identificacion();
    Serial.printf("INFO,buffer=%s,bytes=%d\n",
                  en_psram ? "PSRAM" : "SRAM", N_BYTES);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf("INFO,clase[%d]=%s\n", i,
                      ei_classifier_inferencing_categories[i]);
    }
    Serial.printf("INFO,sram_libre=%u,psram_libre=%u\n",
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

/* ------------------------------------------------------------------------ */
void loop()
{
    int n = leer_linea(500);
    if (n <= 0) return;

    if (strcmp(linea, "PING") == 0) {
        enviar_identificacion();
    }
    else if (strcmp(linea, "IMG") == 0) {
        recibir_y_clasificar();
    }
    /* Cualquier otra línea se ignora: así la placa se mantiene
     * sincronizada aunque reciba datos residuales. */
}
