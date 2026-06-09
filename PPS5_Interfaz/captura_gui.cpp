/*
 * captura_gui.cpp  v4  -  Backend optimizado: protocolo binario + JPEG
 *
 * Cambios vs v3:
 *  - Protocolo BINARIO con encabezado de 16 bytes de longitud fija.
 *  - Frames de color comprimidos a JPEG con stb_image_write (header-only).
 *  - Frames de profundidad enviados como uint16 crudo (sin perdida).
 *  - IMU y mensajes de texto usan el mismo protocolo binario con tag = 'T'.
 *  - Eliminado completamente el uso de Base64 (~33% menos datos).
 *
 * PROTOCOLO STDOUT (binario):
 *   Cada mensaje empieza con un encabezado de 16 bytes:
 *     bytes 0-3   : magic    "FRMB"  (4 chars)
 *     byte  4     : tag      'C' = color JPEG, 'D' = depth uint16, 'T' = texto
 *     byte  5     : reservado (0)
 *     bytes 6-7   : width    (uint16 little-endian) - 0 si tag = 'T'
 *     bytes 8-9   : height   (uint16 little-endian) - 0 si tag = 'T'
 *     bytes 10-13 : payload_size (uint32 little-endian) - bytes que siguen
 *     bytes 14-15 : reservado (0)
 *   Luego payload_size bytes con los datos.
 *
 * PROTOCOLO STDIN (texto, sin cambios):
 *   START <res> <fps>   res: 720|1080|1440|2160   fps: 5|15|30
 *   STOP
 *   SET_EXPOSURE <us>   0 = auto
 *   SET_GAIN <val>      0 = auto
 *   SET_QUALITY <0-100> calidad JPEG (default 75)
 *   QUIT
 *
 * COMPILACION (x64 Native Tools Command Prompt):
 *   cl /EHsc /I. captura_gui.cpp /link k4a.lib /out:captura_gui.exe
 *
 * REQUIERE:
 *   - stb_image_write.h en la misma carpeta (https://github.com/nothings/stb)
 */

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#include "k4a/k4a.h"

#pragma comment(lib, "k4a.lib")

// ─── Mutex de salida ─────────────────────────────────────────────────────────
static CRITICAL_SECTION g_out_cs;

/*
 * Escribe un mensaje completo a stdout de forma atomica:
 *   header (16 bytes) + payload (payload_size bytes)
 */
static void write_message(char tag, uint16_t w, uint16_t h,
                          const uint8_t* payload, uint32_t payload_size)
{
    uint8_t hdr[16] = {0};
    hdr[0] = 'F'; hdr[1] = 'R'; hdr[2] = 'M'; hdr[3] = 'B';
    hdr[4] = (uint8_t)tag;
    hdr[5] = 0;
    hdr[6] = (uint8_t)( w        & 0xFF);
    hdr[7] = (uint8_t)((w >> 8)  & 0xFF);
    hdr[8] = (uint8_t)( h        & 0xFF);
    hdr[9] = (uint8_t)((h >> 8)  & 0xFF);
    hdr[10]= (uint8_t)( payload_size        & 0xFF);
    hdr[11]= (uint8_t)((payload_size >> 8)  & 0xFF);
    hdr[12]= (uint8_t)((payload_size >> 16) & 0xFF);
    hdr[13]= (uint8_t)((payload_size >> 24) & 0xFF);

    EnterCriticalSection(&g_out_cs);
    fwrite(hdr, 1, 16, stdout);
    if (payload && payload_size > 0)
        fwrite(payload, 1, payload_size, stdout);
    fflush(stdout);
    LeaveCriticalSection(&g_out_cs);
}

static void send_text(const char* prefix, const char* msg)
{
    char tmp[512];
    int n = _snprintf(tmp, sizeof(tmp), "%s:%s", prefix, msg);
    if (n > 0) write_message('T', 0, 0, (const uint8_t*)tmp, (uint32_t)n);
}
static void send_status(const char* msg) { send_text("STATUS", msg); }
static void send_error (const char* msg) { send_text("ERROR",  msg); }

// ─── Buffer dinamico para JPEG ────────────────────────────────────────────────
typedef struct {
    uint8_t* data;
    size_t   size;
    size_t   capacity;
} jpeg_buf_t;

static void jpeg_write_callback(void* context, void* data, int size)
{
    jpeg_buf_t* b = (jpeg_buf_t*)context;
    if (b->size + (size_t)size > b->capacity) {
        size_t new_cap = (b->capacity == 0) ? 65536 : b->capacity * 2;
        while (new_cap < b->size + (size_t)size) new_cap *= 2;
        uint8_t* p = (uint8_t*)realloc(b->data, new_cap);
        if (!p) return;
        b->data     = p;
        b->capacity = new_cap;
    }
    memcpy(b->data + b->size, data, (size_t)size);
    b->size += (size_t)size;
}

// ─── Estado global ────────────────────────────────────────────────────────────
static CRITICAL_SECTION g_cs;
static k4a_device_t     g_device      = NULL;
static volatile BOOL    g_running     = FALSE;
static volatile BOOL    g_quit        = FALSE;
static volatile int     g_jpeg_quality = 75;   // 0-100

// ─── Parsers de configuracion ─────────────────────────────────────────────────
static k4a_color_resolution_t parse_res(int r) {
    switch(r) {
        case 720:  return K4A_COLOR_RESOLUTION_720P;
        case 1080: return K4A_COLOR_RESOLUTION_1080P;
        case 1440: return K4A_COLOR_RESOLUTION_1440P;
        case 2160: return K4A_COLOR_RESOLUTION_2160P;
        default:   return K4A_COLOR_RESOLUTION_720P;
    }
}
static k4a_fps_t parse_fps(int f) {
    switch(f) {
        case 5:  return K4A_FRAMES_PER_SECOND_5;
        case 15: return K4A_FRAMES_PER_SECOND_15;
        case 30: return K4A_FRAMES_PER_SECOND_30;
        default: return K4A_FRAMES_PER_SECOND_15;
    }
}

// ─── Conversion BGRA -> RGB para JPEG ────────────────────────────────────────
/*
 * stb_image_write espera RGB (3 canales). La camara entrega BGRA (4 canales).
 * Hacemos la conversion en el mismo buffer de salida para evitar mallocs extra.
 */
static void bgra_to_rgb(const uint8_t* src, uint8_t* dst, int w, int h)
{
    int n = w * h;
    for (int i = 0; i < n; i++) {
        // BGRA -> RGB: byte 2 (R), byte 1 (G), byte 0 (B), descartar A (byte 3)
        dst[i*3 + 0] = src[i*4 + 2];
        dst[i*3 + 1] = src[i*4 + 1];
        dst[i*3 + 2] = src[i*4 + 0];
    }
}

// ─── Hilo de captura ──────────────────────────────────────────────────────────
static DWORD WINAPI capture_thread(LPVOID /*unused*/)
{
    // Buffers reutilizables entre frames para evitar malloc/free constantes
    uint8_t*    rgb_buf    = NULL;
    size_t      rgb_cap    = 0;
    jpeg_buf_t  jpeg_buf   = { NULL, 0, 0 };

    while (!g_quit)
    {
        if (!g_running) { Sleep(20); continue; }

        EnterCriticalSection(&g_cs);
        k4a_device_t dev = g_device;
        LeaveCriticalSection(&g_cs);
        if (!dev) { Sleep(20); continue; }

        // ── IMU no bloqueante ──
        k4a_imu_sample_t s;
        while (k4a_device_get_imu_sample(dev, &s, 0)
               == K4A_WAIT_RESULT_SUCCEEDED)
        {
            char imu[256];
            int n = _snprintf(imu, sizeof(imu),
                "IMU:%.3f:%.4f:%.4f:%.4f:%.4f:%.4f:%.4f",
                s.temperature,
                s.acc_sample.xyz.x,  s.acc_sample.xyz.y,  s.acc_sample.xyz.z,
                s.gyro_sample.xyz.x, s.gyro_sample.xyz.y, s.gyro_sample.xyz.z);
            if (n > 0) write_message('T', 0, 0, (const uint8_t*)imu, (uint32_t)n);
        }

        // ── Captura ──
        k4a_capture_t cap = NULL;
        k4a_wait_result_t wr = k4a_device_get_capture(dev, &cap, 66);

        if (wr == K4A_WAIT_RESULT_FAILED) {
            send_error("ERROR_CAPTURA_CRITICO");
            EnterCriticalSection(&g_cs);
            g_running = FALSE;
            LeaveCriticalSection(&g_cs);
            continue;
        }

        if (wr == K4A_WAIT_RESULT_SUCCEEDED && cap) {

            // ── Color: convertir BGRA->RGB y comprimir a JPEG ──
            k4a_image_t img_c = k4a_capture_get_color_image(cap);
            if (img_c) {
                int w = k4a_image_get_width_pixels(img_c);
                int h = k4a_image_get_height_pixels(img_c);
                size_t need_rgb = (size_t)w * (size_t)h * 3;

                if (need_rgb > rgb_cap) {
                    uint8_t* p = (uint8_t*)realloc(rgb_buf, need_rgb);
                    if (p) { rgb_buf = p; rgb_cap = need_rgb; }
                }

                if (rgb_buf && rgb_cap >= need_rgb) {
                    bgra_to_rgb(k4a_image_get_buffer(img_c), rgb_buf, w, h);

                    // Reset del buffer JPEG (mantenemos capacidad)
                    jpeg_buf.size = 0;

                    int ok = stbi_write_jpg_to_func(
                        jpeg_write_callback, &jpeg_buf,
                        w, h, 3, rgb_buf, g_jpeg_quality);

                    if (ok && jpeg_buf.size > 0) {
                        write_message('C', (uint16_t)w, (uint16_t)h,
                                      jpeg_buf.data, (uint32_t)jpeg_buf.size);
                    }
                }
                k4a_image_release(img_c);
            }

            // ── Depth: enviar uint16 crudo (sin perdida) ──
            k4a_image_t img_d = k4a_capture_get_depth_image(cap);
            if (img_d) {
                int w = k4a_image_get_width_pixels(img_d);
                int h = k4a_image_get_height_pixels(img_d);
                size_t sz = k4a_image_get_size(img_d);
                write_message('D', (uint16_t)w, (uint16_t)h,
                              k4a_image_get_buffer(img_d), (uint32_t)sz);
                k4a_image_release(img_d);
            }

            k4a_capture_release(cap);
        }
    }

    if (rgb_buf)       free(rgb_buf);
    if (jpeg_buf.data) free(jpeg_buf.data);
    return 0;
}

// ─── Abrir y arrancar camaras ─────────────────────────────────────────────────
static BOOL start_cameras(int res_val, int fps_val)
{
    if (k4a_device_get_installed_count() == 0) {
        send_error("No se detecto ningun dispositivo");
        return FALSE;
    }
    k4a_device_t dev = NULL;
    if (K4A_FAILED(k4a_device_open(K4A_DEVICE_DEFAULT, &dev))) {
        send_error("No se pudo abrir el dispositivo");
        return FALSE;
    }

    k4a_device_configuration_t cfg;
    cfg.color_format                      = K4A_IMAGE_FORMAT_COLOR_BGRA32;
    cfg.color_resolution                  = parse_res(res_val);
    cfg.depth_mode                        = K4A_DEPTH_MODE_NFOV_UNBINNED;
    cfg.camera_fps                        = parse_fps(fps_val);
    cfg.synchronized_images_only          = FALSE;
    cfg.depth_delay_off_color_usec        = 0;
    cfg.wired_sync_mode                   = K4A_WIRED_SYNC_MODE_STANDALONE;
    cfg.subordinate_delay_off_master_usec = 0;
    cfg.disable_streaming_indicator       = FALSE;

    if (K4A_FAILED(k4a_device_start_cameras(dev, &cfg))) {
        send_error("No se pudieron iniciar las camaras");
        k4a_device_close(dev);
        return FALSE;
    }

    if (K4A_FAILED(k4a_device_start_imu(dev)))
        send_status("ADVERTENCIA:IMU_NO_DISPONIBLE");

    EnterCriticalSection(&g_cs);
    g_device  = dev;
    g_running = TRUE;
    LeaveCriticalSection(&g_cs);

    send_status("CAMARAS_INICIADAS");
    return TRUE;
}

static void stop_cameras(void)
{
    EnterCriticalSection(&g_cs);
    g_running = FALSE;
    k4a_device_t dev = g_device;
    g_device = NULL;
    LeaveCriticalSection(&g_cs);

    if (dev) {
        k4a_device_stop_imu(dev);
        k4a_device_stop_cameras(dev);
        k4a_device_close(dev);
    }
    send_status("CAMARAS_DETENIDAS");
}

// ─── main ────────────────────────────────────────────────────────────────────
int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    _setmode(_fileno(stdout), _O_BINARY);

    InitializeCriticalSection(&g_out_cs);
    InitializeCriticalSection(&g_cs);

    HANDLE hThread = CreateThread(NULL, 0, capture_thread, NULL, 0, NULL);
    if (!hThread) {
        send_error("No se pudo crear el hilo de captura");
        return 1;
    }

    send_status("LISTO");

    char line[256];
    while (!g_quit && fgets(line, sizeof(line), stdin))
    {
        size_t n = strlen(line);
        while (n > 0 && (line[n-1]=='\n' || line[n-1]=='\r')) line[--n] = '\0';
        if (n == 0) continue;

        if (strcmp(line, "QUIT") == 0) {
            g_quit = TRUE;

        } else if (strcmp(line, "STOP") == 0) {
            if (g_running) stop_cameras();

        } else if (strncmp(line, "START", 5) == 0) {
            if (g_running) stop_cameras();
            int r = 720, f = 15;
            sscanf(line + 5, " %d %d", &r, &f);
            start_cameras(r, f);

        } else if (strncmp(line, "SET_EXPOSURE ", 13) == 0) {
            EnterCriticalSection(&g_cs);
            k4a_device_t dev = g_device;
            LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 13);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO
                         : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("EXPOSICION_OK");

        } else if (strncmp(line, "SET_GAIN ", 9) == 0) {
            EnterCriticalSection(&g_cs);
            k4a_device_t dev = g_device;
            LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 9);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_GAIN,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO
                         : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("GANANCIA_OK");

        } else if (strncmp(line, "SET_QUALITY ", 12) == 0) {
            int q = atoi(line + 12);
            if (q < 1)   q = 1;
            if (q > 100) q = 100;
            g_jpeg_quality = q;
            send_status("CALIDAD_OK");

        } else {
            send_error("COMANDO_DESCONOCIDO");
        }
    }

    g_quit = TRUE;
    if (g_running) stop_cameras();
    WaitForSingleObject(hThread, 3000);
    CloseHandle(hThread);
    DeleteCriticalSection(&g_cs);
    DeleteCriticalSection(&g_out_cs);
    send_status("FIN");
    return 0;
}
