/*
 * captura_gui.cpp  v5
 *
 * Cambios vs v4:
 *  + Grabacion en MKV nativo del SDK (k4a_record_*).
 *  + Snapshot: guarda PNG (color) + PLY (nube de puntos) sincronizados.
 *  + Streaming de nube de puntos en vivo (submuestreada para tiempo real).
 *
 * PROTOCOLO STDOUT (binario, mismo header de 16 bytes):
 *   tag 'C' : color JPEG
 *   tag 'D' : depth uint16
 *   tag 'T' : texto (STATUS, ERROR, IMU)
 *   tag 'P' : nube de puntos submuestreada
 *             payload = N puntos, cada uno = 12 bytes float32 (X,Y,Z mm)
 *                                     + 3 bytes uint8 (R,G,B)
 *             total = N * 15 bytes; width=N (low), height=N (high)
 *
 * PROTOCOLO STDIN (texto):
 *   START <res> <fps>
 *   STOP
 *   SET_EXPOSURE <us>
 *   SET_GAIN <val>
 *   SET_QUALITY <0-100>
 *   REC_START <ruta_mkv>
 *   REC_STOP
 *   SNAPSHOT <prefijo_archivo>     guarda <prefijo>.png y <prefijo>.ply
 *   CLOUD_ON / CLOUD_OFF           activa/desactiva streaming de nube
 *   CLOUD_STRIDE <N>               submuestreo (default 4 = 1 de cada 4 px)
 *   QUIT
 *
 * COMPILACION (x64 Native Tools Command Prompt):
 *   cl /EHsc /I. captura_gui.cpp /link k4a.lib k4arecord.lib /out:captura_gui.exe
 *
 * REQUIERE:
 *   - stb_image_write.h en la misma carpeta
 *   - k4arecord.lib y k4arecord.dll del SDK (junto a k4a.dll)
 */

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#include "k4a/k4a.h"
#include "k4arecord/record.h"

#pragma comment(lib, "k4a.lib")
#pragma comment(lib, "k4arecord.lib")

// ─── Mutex de salida ─────────────────────────────────────────────────────────
static CRITICAL_SECTION g_out_cs;

static void write_message(char tag, uint16_t w, uint16_t h,
                          const uint8_t* payload, uint32_t payload_size)
{
    uint8_t hdr[16] = {0};
    hdr[0]='F'; hdr[1]='R'; hdr[2]='M'; hdr[3]='B';
    hdr[4]=(uint8_t)tag;
    hdr[6]=(uint8_t)( w        & 0xFF);
    hdr[7]=(uint8_t)((w >> 8)  & 0xFF);
    hdr[8]=(uint8_t)( h        & 0xFF);
    hdr[9]=(uint8_t)((h >> 8)  & 0xFF);
    hdr[10]=(uint8_t)( payload_size        & 0xFF);
    hdr[11]=(uint8_t)((payload_size >> 8)  & 0xFF);
    hdr[12]=(uint8_t)((payload_size >> 16) & 0xFF);
    hdr[13]=(uint8_t)((payload_size >> 24) & 0xFF);

    EnterCriticalSection(&g_out_cs);
    fwrite(hdr, 1, 16, stdout);
    if (payload && payload_size > 0)
        fwrite(payload, 1, payload_size, stdout);
    fflush(stdout);
    LeaveCriticalSection(&g_out_cs);
}

static void send_text(const char* prefix, const char* msg) {
    char tmp[512];
    int n = _snprintf(tmp, sizeof(tmp), "%s:%s", prefix, msg);
    if (n > 0) write_message('T', 0, 0, (const uint8_t*)tmp, (uint32_t)n);
}
static void send_status(const char* m) { send_text("STATUS", m); }
static void send_error (const char* m) { send_text("ERROR",  m); }

// ─── Buffer dinamico para JPEG/PNG ────────────────────────────────────────────
typedef struct { uint8_t* data; size_t size; size_t capacity; } byte_buf_t;

static void buf_write_callback(void* ctx, void* data, int size) {
    byte_buf_t* b = (byte_buf_t*)ctx;
    if (b->size + (size_t)size > b->capacity) {
        size_t nc = (b->capacity == 0) ? 65536 : b->capacity * 2;
        while (nc < b->size + (size_t)size) nc *= 2;
        uint8_t* p = (uint8_t*)realloc(b->data, nc);
        if (!p) return;
        b->data = p; b->capacity = nc;
    }
    memcpy(b->data + b->size, data, (size_t)size);
    b->size += (size_t)size;
}

// ─── Estado global ────────────────────────────────────────────────────────────
static CRITICAL_SECTION g_cs;
static k4a_device_t      g_device       = NULL;
static k4a_calibration_t g_calib;
static BOOL              g_calib_ok     = FALSE;
static volatile BOOL     g_running      = FALSE;
static volatile BOOL     g_quit         = FALSE;
static volatile int      g_jpeg_quality = 75;
static volatile BOOL     g_cloud_stream = FALSE;
static volatile int      g_cloud_stride = 4;

// Grabacion
static k4a_record_t      g_record       = NULL;
static volatile BOOL     g_recording    = FALSE;

// Snapshot pendiente (lo procesa el hilo de captura en el siguiente frame)
static char              g_snapshot_prefix[260] = {0};
static volatile BOOL     g_snapshot_pending     = FALSE;

// ─── Parsers ─────────────────────────────────────────────────────────────────
static k4a_color_resolution_t parse_res(int r) {
    switch(r){case 720:return K4A_COLOR_RESOLUTION_720P;case 1080:return K4A_COLOR_RESOLUTION_1080P;
              case 1440:return K4A_COLOR_RESOLUTION_1440P;case 2160:return K4A_COLOR_RESOLUTION_2160P;
              default:return K4A_COLOR_RESOLUTION_720P;}
}
static k4a_fps_t parse_fps(int f) {
    switch(f){case 5:return K4A_FRAMES_PER_SECOND_5;case 15:return K4A_FRAMES_PER_SECOND_15;
              case 30:return K4A_FRAMES_PER_SECOND_30;default:return K4A_FRAMES_PER_SECOND_15;}
}

// ─── Conversion BGRA -> RGB ───────────────────────────────────────────────────
static void bgra_to_rgb(const uint8_t* src, uint8_t* dst, int w, int h) {
    int n = w * h;
    for (int i = 0; i < n; i++) {
        dst[i*3+0] = src[i*4+2];
        dst[i*3+1] = src[i*4+1];
        dst[i*3+2] = src[i*4+0];
    }
}

// ─── Modelo pinhole para nube de puntos ───────────────────────────────────────
/*
 * Convierte un pixel (u,v) de la imagen de profundidad + valor de profundidad
 * en milimetros a coordenadas 3D (X,Y,Z) usando los parametros intrinsecos.
 * Igual al metodo que usaste en captura_nube.cpp.
 */
static void depth_to_xyz(const k4a_calibration_intrinsic_parameters_t* p,
                         float u, float v, float depth_mm,
                         float* x, float* y, float* z)
{
    float xn = (u - p->param.cx) / p->param.fx;
    float yn = (v - p->param.cy) / p->param.fy;
    *x = xn * depth_mm;
    *y = yn * depth_mm;
    *z = depth_mm;
}

// ─── Generacion de nube de puntos (submuestreada) ────────────────────────────
/*
 * Recorre el mapa de profundidad con paso 'stride' y genera N puntos.
 * Cada punto = float32 X, Y, Z (12 bytes) + uint8 R, G, B (3 bytes) = 15 bytes.
 * 'rgb_image' es opcional: si es NULL, todos los puntos son grises.
 *
 * NOTA: Para mantener el codigo simple no proyectamos color sobre profundidad
 *       (eso requiere k4a_calibration_2d_to_2d y aumenta complejidad).
 *       En su lugar usamos el valor de profundidad para colorear (heatmap).
 */
static byte_buf_t generate_pointcloud(const uint16_t* depth, int dw, int dh,
                                      int stride, BOOL with_color)
{
    byte_buf_t out = {0};

    const k4a_calibration_intrinsic_parameters_t* ip =
        &g_calib.depth_camera_calibration.intrinsics.parameters;

    // Estimacion del numero maximo de puntos
    size_t max_pts = ((size_t)dw / stride + 1) * ((size_t)dh / stride + 1);
    out.capacity = max_pts * 15;
    out.data     = (uint8_t*)malloc(out.capacity);
    if (!out.data) { out.capacity = 0; return out; }

    // Rango para colormap (azul=lejos, rojo=cerca)
    const float D_MIN = 300.0f;    // mm
    const float D_MAX = 4000.0f;   // mm

    for (int v = 0; v < dh; v += stride) {
        for (int u = 0; u < dw; u += stride) {
            uint16_t d = depth[v * dw + u];
            if (d == 0) continue;  // sin lectura

            float x, y, z;
            depth_to_xyz(ip, (float)u, (float)v, (float)d, &x, &y, &z);

            // Colormap simple por profundidad
            float t = (z - D_MIN) / (D_MAX - D_MIN);
            if (t < 0) t = 0; if (t > 1) t = 1;
            uint8_t r = (uint8_t)(255.0f * (1.0f - t));
            uint8_t g = (uint8_t)(64);
            uint8_t b = (uint8_t)(255.0f * t);
            (void)with_color;

            uint8_t* p = out.data + out.size;
            memcpy(p +  0, &x, 4);
            memcpy(p +  4, &y, 4);
            memcpy(p +  8, &z, 4);
            p[12] = r; p[13] = g; p[14] = b;
            out.size += 15;
        }
    }
    return out;
}

// ─── Guardar nube de puntos en PLY (resolucion completa) ─────────────────────
static BOOL save_pointcloud_ply(const char* path,
                                const uint16_t* depth, int dw, int dh)
{
    FILE* f = fopen(path, "wb");
    if (!f) return FALSE;

    // Primera pasada: contar puntos validos
    size_t valid = 0;
    for (int i = 0; i < dw * dh; i++)
        if (depth[i] != 0) valid++;

    // Header PLY ASCII
    fprintf(f, "ply\n");
    fprintf(f, "format ascii 1.0\n");
    fprintf(f, "comment Generado por captura_gui.exe\n");
    fprintf(f, "element vertex %zu\n", valid);
    fprintf(f, "property float x\n");
    fprintf(f, "property float y\n");
    fprintf(f, "property float z\n");
    fprintf(f, "property uchar red\n");
    fprintf(f, "property uchar green\n");
    fprintf(f, "property uchar blue\n");
    fprintf(f, "end_header\n");

    const k4a_calibration_intrinsic_parameters_t* ip =
        &g_calib.depth_camera_calibration.intrinsics.parameters;

    const float D_MIN = 300.0f, D_MAX = 4000.0f;
    for (int v = 0; v < dh; v++) {
        for (int u = 0; u < dw; u++) {
            uint16_t d = depth[v * dw + u];
            if (d == 0) continue;
            float x, y, z;
            depth_to_xyz(ip, (float)u, (float)v, (float)d, &x, &y, &z);
            float t = (z - D_MIN) / (D_MAX - D_MIN);
            if (t < 0) t = 0; if (t > 1) t = 1;
            int r = (int)(255.0f * (1.0f - t));
            int g = 64;
            int b = (int)(255.0f * t);
            fprintf(f, "%.2f %.2f %.2f %d %d %d\n", x, y, z, r, g, b);
        }
    }
    fclose(f);
    return TRUE;
}

// ─── Snapshot: PNG color + PLY ────────────────────────────────────────────────
static void do_snapshot(const char* prefix,
                        const uint8_t* color_bgra, int cw, int ch,
                        const uint16_t* depth, int dw, int dh)
{
    // 1. PNG color
    char png_path[300];
    _snprintf(png_path, sizeof(png_path), "%s.png", prefix);

    uint8_t* rgb = (uint8_t*)malloc((size_t)cw * ch * 3);
    if (rgb) {
        bgra_to_rgb(color_bgra, rgb, cw, ch);
        if (stbi_write_png(png_path, cw, ch, 3, rgb, cw * 3))
            send_status("SNAPSHOT_PNG_OK");
        else
            send_error("SNAPSHOT_PNG_FALLO");
        free(rgb);
    }

    // 2. PLY nube
    char ply_path[300];
    _snprintf(ply_path, sizeof(ply_path), "%s.ply", prefix);
    if (save_pointcloud_ply(ply_path, depth, dw, dh))
        send_status("SNAPSHOT_PLY_OK");
    else
        send_error("SNAPSHOT_PLY_FALLO");
}

// ─── Hilo de captura ──────────────────────────────────────────────────────────
static DWORD WINAPI capture_thread(LPVOID)
{
    uint8_t*   rgb_buf  = NULL; size_t rgb_cap = 0;
    byte_buf_t jpeg_buf = {0};

    while (!g_quit) {
        if (!g_running) { Sleep(20); continue; }

        EnterCriticalSection(&g_cs);
        k4a_device_t dev = g_device;
        LeaveCriticalSection(&g_cs);
        if (!dev) { Sleep(20); continue; }

        // IMU
        k4a_imu_sample_t s;
        while (k4a_device_get_imu_sample(dev, &s, 0) == K4A_WAIT_RESULT_SUCCEEDED) {
            char imu[256];
            int n = _snprintf(imu, sizeof(imu),
                "IMU:%.3f:%.4f:%.4f:%.4f:%.4f:%.4f:%.4f",
                s.temperature,
                s.acc_sample.xyz.x, s.acc_sample.xyz.y, s.acc_sample.xyz.z,
                s.gyro_sample.xyz.x, s.gyro_sample.xyz.y, s.gyro_sample.xyz.z);
            if (n > 0) write_message('T', 0, 0, (const uint8_t*)imu, (uint32_t)n);
        }

        // Captura
        k4a_capture_t cap = NULL;
        k4a_wait_result_t wr = k4a_device_get_capture(dev, &cap, 66);
        if (wr == K4A_WAIT_RESULT_FAILED) {
            send_error("ERROR_CAPTURA_CRITICO");
            EnterCriticalSection(&g_cs); g_running = FALSE; LeaveCriticalSection(&g_cs);
            continue;
        }
        if (wr != K4A_WAIT_RESULT_SUCCEEDED || !cap) continue;

        // Grabacion: pasar el capture entero al recorder
        if (g_recording && g_record) {
            if (K4A_FAILED(k4a_record_write_capture(g_record, cap)))
                send_error("REC_WRITE_FALLO");
        }

        k4a_image_t img_c = k4a_capture_get_color_image(cap);
        k4a_image_t img_d = k4a_capture_get_depth_image(cap);

        // ── Snapshot pendiente ──
        if (g_snapshot_pending && img_c && img_d && g_calib_ok) {
            int cw = k4a_image_get_width_pixels(img_c);
            int ch = k4a_image_get_height_pixels(img_c);
            int dw = k4a_image_get_width_pixels(img_d);
            int dh = k4a_image_get_height_pixels(img_d);

            char prefix_local[260];
            EnterCriticalSection(&g_cs);
            strncpy(prefix_local, g_snapshot_prefix, sizeof(prefix_local));
            g_snapshot_pending = FALSE;
            LeaveCriticalSection(&g_cs);

            do_snapshot(prefix_local,
                        k4a_image_get_buffer(img_c), cw, ch,
                        (const uint16_t*)k4a_image_get_buffer(img_d), dw, dh);
        }

        // ── Color JPEG para preview ──
        if (img_c) {
            int w = k4a_image_get_width_pixels(img_c);
            int h = k4a_image_get_height_pixels(img_c);
            size_t need = (size_t)w * h * 3;
            if (need > rgb_cap) {
                uint8_t* p = (uint8_t*)realloc(rgb_buf, need);
                if (p) { rgb_buf = p; rgb_cap = need; }
            }
            if (rgb_buf && rgb_cap >= need) {
                bgra_to_rgb(k4a_image_get_buffer(img_c), rgb_buf, w, h);
                jpeg_buf.size = 0;
                if (stbi_write_jpg_to_func(buf_write_callback, &jpeg_buf,
                                           w, h, 3, rgb_buf, g_jpeg_quality)
                    && jpeg_buf.size > 0)
                {
                    write_message('C', (uint16_t)w, (uint16_t)h,
                                  jpeg_buf.data, (uint32_t)jpeg_buf.size);
                }
            }
        }

        // ── Depth raw para preview ──
        if (img_d) {
            int w = k4a_image_get_width_pixels(img_d);
            int h = k4a_image_get_height_pixels(img_d);
            size_t sz = k4a_image_get_size(img_d);
            write_message('D', (uint16_t)w, (uint16_t)h,
                          k4a_image_get_buffer(img_d), (uint32_t)sz);

            // ── Nube de puntos en vivo ──
            if (g_cloud_stream && g_calib_ok) {
                int stride = g_cloud_stride;
                if (stride < 1) stride = 1;
                byte_buf_t cloud = generate_pointcloud(
                    (const uint16_t*)k4a_image_get_buffer(img_d),
                    w, h, stride, FALSE);
                if (cloud.data && cloud.size > 0) {
                    // Pasamos el numero de puntos en el campo width/height
                    // dividiendolo en 16+16 bits (uint32 logico).
                    uint32_t n_pts = (uint32_t)(cloud.size / 15);
                    write_message('P',
                                  (uint16_t)( n_pts        & 0xFFFF),
                                  (uint16_t)((n_pts >> 16) & 0xFFFF),
                                  cloud.data, (uint32_t)cloud.size);
                }
                if (cloud.data) free(cloud.data);
            }
        }

        if (img_c) k4a_image_release(img_c);
        if (img_d) k4a_image_release(img_d);
        k4a_capture_release(cap);
    }

    if (rgb_buf)       free(rgb_buf);
    if (jpeg_buf.data) free(jpeg_buf.data);
    return 0;
}

// ─── Arrancar/detener camara ─────────────────────────────────────────────────
static k4a_device_configuration_t g_last_cfg;  // guardada para grabacion

static BOOL start_cameras(int res_val, int fps_val)
{
    if (k4a_device_get_installed_count() == 0) {
        send_error("No se detecto ningun dispositivo"); return FALSE;
    }
    k4a_device_t dev = NULL;
    if (K4A_FAILED(k4a_device_open(K4A_DEVICE_DEFAULT, &dev))) {
        send_error("No se pudo abrir el dispositivo"); return FALSE;
    }

    k4a_device_configuration_t cfg;
    cfg.color_format                      = K4A_IMAGE_FORMAT_COLOR_BGRA32;
    cfg.color_resolution                  = parse_res(res_val);
    cfg.depth_mode                        = K4A_DEPTH_MODE_NFOV_UNBINNED;
    cfg.camera_fps                        = parse_fps(fps_val);
    cfg.synchronized_images_only          = TRUE;   // mejor para grabacion
    cfg.depth_delay_off_color_usec        = 0;
    cfg.wired_sync_mode                   = K4A_WIRED_SYNC_MODE_STANDALONE;
    cfg.subordinate_delay_off_master_usec = 0;
    cfg.disable_streaming_indicator       = FALSE;

    if (K4A_FAILED(k4a_device_start_cameras(dev, &cfg))) {
        send_error("No se pudieron iniciar las camaras");
        k4a_device_close(dev); return FALSE;
    }

    // Cargar calibracion (necesaria para nube de puntos)
    if (K4A_SUCCEEDED(k4a_device_get_calibration(dev,
            cfg.depth_mode, cfg.color_resolution, &g_calib)))
        g_calib_ok = TRUE;
    else {
        g_calib_ok = FALSE;
        send_status("ADVERTENCIA:CALIB_NO_DISPONIBLE");
    }

    if (K4A_FAILED(k4a_device_start_imu(dev)))
        send_status("ADVERTENCIA:IMU_NO_DISPONIBLE");

    EnterCriticalSection(&g_cs);
    g_device   = dev;
    g_running  = TRUE;
    g_last_cfg = cfg;
    LeaveCriticalSection(&g_cs);

    send_status("CAMARAS_INICIADAS");
    return TRUE;
}

static void stop_recording_internal(void)
{
    if (g_recording && g_record) {
        k4a_record_flush(g_record);
        k4a_record_close(g_record);
        g_record    = NULL;
        g_recording = FALSE;
        send_status("REC_DETENIDA");
    }
}

static void stop_cameras(void)
{
    stop_recording_internal();

    EnterCriticalSection(&g_cs);
    g_running = FALSE;
    k4a_device_t dev = g_device;
    g_device = NULL;
    g_calib_ok = FALSE;
    LeaveCriticalSection(&g_cs);

    if (dev) {
        k4a_device_stop_imu(dev);
        k4a_device_stop_cameras(dev);
        k4a_device_close(dev);
    }
    send_status("CAMARAS_DETENIDAS");
}

// ─── Iniciar grabacion MKV ────────────────────────────────────────────────────
static void start_recording(const char* path)
{
    if (!g_running || !g_device) {
        send_error("REC_CAMARA_INACTIVA"); return;
    }
    if (g_recording) {
        send_error("REC_YA_EN_CURSO"); return;
    }
    if (K4A_FAILED(k4a_record_create(path, g_device, g_last_cfg, &g_record))) {
        send_error("REC_NO_SE_PUDO_CREAR"); return;
    }
    if (K4A_FAILED(k4a_record_add_imu_track(g_record))) {
        send_status("REC_SIN_IMU");  // no critico
    }
    if (K4A_FAILED(k4a_record_write_header(g_record))) {
        send_error("REC_HEADER_FALLO");
        k4a_record_close(g_record);
        g_record = NULL;
        return;
    }
    g_recording = TRUE;
    send_status("REC_INICIADA");
}

// ─── main ────────────────────────────────────────────────────────────────────
int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    _setmode(_fileno(stdout), _O_BINARY);

    InitializeCriticalSection(&g_out_cs);
    InitializeCriticalSection(&g_cs);

    HANDLE hThread = CreateThread(NULL, 0, capture_thread, NULL, 0, NULL);
    if (!hThread) { send_error("NO_HILO"); return 1; }

    send_status("LISTO");

    char line[512];
    while (!g_quit && fgets(line, sizeof(line), stdin)) {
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
            EnterCriticalSection(&g_cs); k4a_device_t dev = g_device; LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 13);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("EXPOSICION_OK");

        } else if (strncmp(line, "SET_GAIN ", 9) == 0) {
            EnterCriticalSection(&g_cs); k4a_device_t dev = g_device; LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 9);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_GAIN,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("GANANCIA_OK");

        } else if (strncmp(line, "SET_QUALITY ", 12) == 0) {
            int q = atoi(line + 12);
            if (q < 1) q = 1; if (q > 100) q = 100;
            g_jpeg_quality = q;
            send_status("CALIDAD_OK");

        } else if (strncmp(line, "REC_START ", 10) == 0) {
            start_recording(line + 10);

        } else if (strcmp(line, "REC_STOP") == 0) {
            stop_recording_internal();

        } else if (strncmp(line, "SNAPSHOT ", 9) == 0) {
            EnterCriticalSection(&g_cs);
            strncpy(g_snapshot_prefix, line + 9, sizeof(g_snapshot_prefix) - 1);
            g_snapshot_prefix[sizeof(g_snapshot_prefix)-1] = '\0';
            g_snapshot_pending = TRUE;
            LeaveCriticalSection(&g_cs);
            send_status("SNAPSHOT_PROGRAMADO");

        } else if (strcmp(line, "CLOUD_ON") == 0) {
            g_cloud_stream = TRUE;  send_status("CLOUD_ON");

        } else if (strcmp(line, "CLOUD_OFF") == 0) {
            g_cloud_stream = FALSE; send_status("CLOUD_OFF");

        } else if (strncmp(line, "CLOUD_STRIDE ", 13) == 0) {
            int s = atoi(line + 13);
            if (s < 1) s = 1; if (s > 32) s = 32;
            g_cloud_stride = s;
            send_status("CLOUD_STRIDE_OK");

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
