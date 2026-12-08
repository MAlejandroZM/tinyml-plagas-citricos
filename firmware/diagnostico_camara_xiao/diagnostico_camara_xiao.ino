/*
 * ============================================================================
 *  Diagnóstico colorimétrico de la cámara — XIAO ESP32-S3 Sense
 * ============================================================================
 *
 *  Proyecto:  Sistema TinyML para la clasificación de plagas en cultivos
 *  Versión:   camdiag_v1
 *
 *  PROPÓSITO
 *  Captura imágenes con el sensor y las envía completas (240x240) a la
 *  computadora, donde se analizan. Permite modificar la configuración del
 *  sensor (balance de blancos, exposición, ganancia) entre capturas para
 *  determinar:
 *    1. Si el orden de canales del búfer es BGR o RGB.
 *    2. Si el balance de blancos del controlador tiene efecto real.
 *    3. Las ganancias por canal que neutralizan el sesgo del sensor.
 *
 *  El búfer se envía en el orden de bytes EXACTO que produce fmt2rgb888,
 *  sin intercambiar canales. La interpretación se hace en la computadora,
 *  para que el diagnóstico no dependa de la suposición que se quiere probar.
 *
 *  PROTOCOLO (texto terminado en salto de línea)
 *    PING              -> PONG,camdiag_v1,pid=0x....,cam=1
 *    SET,<param>,<v>   -> OK,<param>,<v>,ret=<codigo>
 *    STATUS            -> STATUS,awb=..,awb_gain=..,...
 *    CAP,<descartar>   -> IMG,240,240,<formato>
 *                         240 líneas hex (1440 caracteres cada una)
 *                         STATUS,...
 *                         END
 *
 *  Parámetros de SET: awb, awb_gain, wb_mode, aec, aec2, agc,
 *                     brightness, contrast, saturation
 *
 *  CONFIGURACIÓN EN ARDUINO IDE (Herramientas):
 *    Placa            : XIAO_ESP32S3
 *    PSRAM            : OPI PSRAM          <-- obligatorio
 *    Partition Scheme : Maximum APP (7.9MB No OTA/No FS)
 *    USB CDC On Boot  : Enabled
 * ============================================================================
 */

#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"

#define VERSION "camdiag_v1"

/* Pines de cámara — XIAO ESP32-S3 Sense */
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

#define ANCHO       240
#define ALTO        240
#define BYTES_FILA  (ANCHO * 3)          // 720
#define N_BYTES     (ANCHO * ALTO * 3)   // 172800

static uint8_t  *rgb     = nullptr;
static sensor_t *sensor  = nullptr;
static bool      cam_ok  = false;

static char cmd[128];
static char hexfila[BYTES_FILA * 2 + 1];
static const char HEXD[] = "0123456789ABCDEF";

/* RGB565 crudo en lugar de JPEG: elimina compresión y conversión YCbCr,
 * de modo que el diagnóstico mide el sensor y no el códec.
 * fb_count=2 con GRAB_LATEST garantiza cuadros recientes tras cambiar la
 * configuración. */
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
    .pixel_format = PIXFORMAT_RGB565,
    .frame_size   = FRAMESIZE_240X240,
    .jpeg_quality = 12,
    .fb_count     = 2,
    .fb_location  = CAMERA_FB_IN_PSRAM,
    .grab_mode    = CAMERA_GRAB_LATEST,
};

/* ------------------------------------------------------------------------ */
static int leer_linea(uint32_t ms_espera)
{
    size_t n = 0;
    uint32_t limite = millis() + ms_espera;

    while (millis() < limite) {
        while (Serial.available()) {
            char c = (char)Serial.read();
            if (c == '\n') { cmd[n] = '\0'; return (int)n; }
            if (c == '\r') continue;
            if (n < sizeof(cmd) - 1) cmd[n++] = c;
            limite = millis() + ms_espera;
        }
        delay(1);
    }
    return -1;
}

/* ------------------------------------------------------------------------ */
static void enviar_status()
{
    if (!sensor) { Serial.println("STATUS,sin_sensor"); return; }
    camera_status_t &st = sensor->status;
    Serial.printf("STATUS,awb=%d,awb_gain=%d,wb_mode=%d,aec=%d,aec2=%d,"
                  "agc=%d,aec_value=%d,agc_gain=%d,brightness=%d,"
                  "contrast=%d,saturation=%d\n",
                  st.awb, st.awb_gain, st.wb_mode, st.aec, st.aec2,
                  st.agc, st.aec_value, st.agc_gain, st.brightness,
                  st.contrast, st.saturation);
}

/* ------------------------------------------------------------------------ */
static void aplicar_set(const char *p, int v)
{
    if (!sensor) { Serial.println("ERR,sin_sensor"); return; }

    int r = -999;
    if      (!strcmp(p, "awb")        && sensor->set_whitebal)      r = sensor->set_whitebal(sensor, v);
    else if (!strcmp(p, "awb_gain")   && sensor->set_awb_gain)      r = sensor->set_awb_gain(sensor, v);
    else if (!strcmp(p, "wb_mode")    && sensor->set_wb_mode)       r = sensor->set_wb_mode(sensor, v);
    else if (!strcmp(p, "aec")        && sensor->set_exposure_ctrl) r = sensor->set_exposure_ctrl(sensor, v);
    else if (!strcmp(p, "aec2")       && sensor->set_aec2)          r = sensor->set_aec2(sensor, v);
    else if (!strcmp(p, "agc")        && sensor->set_gain_ctrl)     r = sensor->set_gain_ctrl(sensor, v);
    else if (!strcmp(p, "brightness") && sensor->set_brightness)    r = sensor->set_brightness(sensor, v);
    else if (!strcmp(p, "contrast")   && sensor->set_contrast)      r = sensor->set_contrast(sensor, v);
    else if (!strcmp(p, "saturation") && sensor->set_saturation)    r = sensor->set_saturation(sensor, v);
    else { Serial.printf("ERR,param_no_soportado,%s\n", p); return; }

    Serial.printf("OK,%s,%d,ret=%d\n", p, v, r);
}

/* ------------------------------------------------------------------------ */
static void capturar_y_enviar(int descartar)
{
    if (!cam_ok) { Serial.println("ERR,camara_no_inicializada"); return; }

    /* Se descartan cuadros para dar tiempo a que exposición y balance de
     * blancos converjan tras un cambio de configuración o de escena. */
    for (int i = 0; i < descartar; i++) {
        camera_fb_t *f = esp_camera_fb_get();
        if (f) esp_camera_fb_return(f);
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) { Serial.println("ERR,captura"); return; }

    if (fb->width != ANCHO || fb->height != ALTO) {
        Serial.printf("ERR,dimensiones,%d,%d\n", fb->width, fb->height);
        esp_camera_fb_return(fb);
        return;
    }

    int formato = (int)fb->format;
    bool ok = fmt2rgb888(fb->buf, fb->len, fb->format, rgb);
    esp_camera_fb_return(fb);

    if (!ok) { Serial.println("ERR,conversion"); return; }

    Serial.printf("IMG,%d,%d,%d\n", ANCHO, ALTO, formato);

    for (int y = 0; y < ALTO; y++) {
        const uint8_t *fila = rgb + (size_t)y * BYTES_FILA;
        for (int i = 0; i < BYTES_FILA; i++) {
            hexfila[i * 2]     = HEXD[fila[i] >> 4];
            hexfila[i * 2 + 1] = HEXD[fila[i] & 0x0F];
        }
        Serial.write((const uint8_t*)hexfila, BYTES_FILA * 2);
        Serial.write('\n');
    }

    enviar_status();
    Serial.println("END");
}

/* ------------------------------------------------------------------------ */
void setup()
{
    Serial.setRxBufferSize(1024);
    Serial.begin(921600);
    uint32_t t0 = millis();
    while (!Serial && (millis() - t0 < 3000)) { delay(10); }
    delay(300);

    rgb = (uint8_t*)ps_malloc(N_BYTES);
    if (!rgb) {
        Serial.println("ERR,sin_psram — activa OPI PSRAM en Herramientas");
    }

    esp_err_t err = esp_camera_init(&camera_config);
    if (err == ESP_OK && rgb) {
        sensor = esp_camera_sensor_get();
        cam_ok = (sensor != nullptr);
        if (sensor && sensor->id.PID == OV3660_PID) {
            sensor->set_vflip(sensor, 1);     // solo orientación
        }
    } else {
        Serial.printf("ERR,camera_init,0x%x\n", err);
    }

    Serial.println("READY");
}

/* ------------------------------------------------------------------------ */
void loop()
{
    int n = leer_linea(500);
    if (n <= 0) return;

    if (!strcmp(cmd, "PING")) {
        Serial.printf("PONG,%s,pid=0x%04X,cam=%d\n", VERSION,
                      sensor ? sensor->id.PID : 0, cam_ok ? 1 : 0);
    }
    else if (!strcmp(cmd, "STATUS")) {
        enviar_status();
    }
    else if (!strncmp(cmd, "SET,", 4)) {
        char p[32]; int v;
        if (sscanf(cmd, "SET,%31[^,],%d", p, &v) == 2) aplicar_set(p, v);
        else Serial.println("ERR,formato_set");
    }
    else if (!strncmp(cmd, "CAP", 3)) {
        int descartar = 8;
        sscanf(cmd, "CAP,%d", &descartar);
        capturar_y_enviar(descartar);
    }
}
