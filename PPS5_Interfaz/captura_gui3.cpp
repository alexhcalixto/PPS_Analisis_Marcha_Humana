/*
 * captura_gui3.cpp  v6  -  Backend con Body Tracking integrado
 *
 * Cambios vs v5:
 *  + Body Tracking SDK (k4abt) integrado en el hilo de captura.
 *  + Tag 'S' en protocolo binario: esqueletos detectados.
 *  + Comandos: BT_ON, BT_OFF, BT_BACKEND <n>, BT_CSV_START <ruta>, BT_CSV_STOP.
 *  + El esqueleto se proyecta a 2D (sobre imagen de color) y se envia tambien
 *    en coordenadas 3D crudas (para superposicion sobre nube de puntos).
 *
 * PROTOCOLO STDOUT (binario):
 *   tag 'C' : color JPEG
 *   tag 'D' : depth uint16
 *   tag 'P' : nube de puntos (XYZ float32 + RGB uint8 por punto)
 *   tag 'S' : esqueleto - payload:
 *               uint8 n_bodies
 *               por cada body:
 *                 uint32 body_id
 *                 32 joints, cada uno:
 *                   float32 x_3d, y_3d, z_3d        (mm, espacio depth)
 *                   float32 u_2d, v_2d              (pixel sobre color)
 *                   uint8   confidence              (0=none, 1=low, 2=med, 3=high)
 *   tag 'T' : texto (STATUS, ERROR, IMU)
 *
 * PROTOCOLO STDIN (texto):
 *   START <res> <fps>
 *   STOP
 *   SET_EXPOSURE <us> · SET_GAIN <val> · SET_QUALITY <0-100>
 *   REC_START <mkv> · REC_STOP
 *   SNAPSHOT <prefijo>
 *   CLOUD_ON / CLOUD_OFF / CLOUD_STRIDE <N>
 *   BT_ON / BT_OFF
 *   BT_BACKEND <0=CUDA, 1=DirectML, 2=CPU, 3=TensorRT>
 *   BT_CSV_START <ruta_csv> / BT_CSV_STOP
 *   QUIT
 *
 * COMPILACION (x64 Native Tools Command Prompt):
 *   cl /EHsc /I. captura_gui3.cpp /link k4a.lib k4arecord.lib k4abt.lib /out:captura_gui3.exe
 *
 * REQUIERE:
 *   - stb_image_write.h
 *   - SDK Body Tracking instalado, headers en k4abt/, libs y dlls accesibles
 *   - dnn_model_2_0_op11.onnx en la carpeta del .exe (o configurar variable de entorno)
 */

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#include "k4a/k4a.h"
#include "k4arecord/record.h"
#include "k4abt.h"

#pragma comment(lib, "k4a.lib")
#pragma comment(lib, "k4arecord.lib")
#pragma comment(lib, "k4abt.lib")

// ─── Nombres de joints ────────────────────────────────────────────────────────
#define NUM_JOINTS 32
static const char* JOINT_NAMES[NUM_JOINTS] = {
    "PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "NECK",
    "CLAVICLE_LEFT", "SHOULDER_LEFT", "ELBOW_LEFT", "WRIST_LEFT",
    "HAND_LEFT", "HANDTIP_LEFT", "THUMB_LEFT",
    "CLAVICLE_RIGHT", "SHOULDER_RIGHT", "ELBOW_RIGHT", "WRIST_RIGHT",
    "HAND_RIGHT", "HANDTIP_RIGHT", "THUMB_RIGHT",
    "HIP_LEFT", "KNEE_LEFT", "ANKLE_LEFT", "FOOT_LEFT",
    "HIP_RIGHT", "KNEE_RIGHT", "ANKLE_RIGHT", "FOOT_RIGHT",
    "HEAD", "NOSE", "EYE_LEFT", "EAR_LEFT", "EYE_RIGHT", "EAR_RIGHT"
};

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

// ─── Buffer dinamico ─────────────────────────────────────────────────────────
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

// Body Tracking
static k4abt_tracker_t   g_tracker      = NULL;
static volatile BOOL     g_bt_on        = FALSE;
static volatile int      g_bt_backend   = 1;     // 0=CUDA 1=DirectML 2=CPU 3=TensorRT
static FILE*             g_bt_csv       = NULL;
static volatile BOOL     g_bt_csv_on    = FALSE;
static char              g_bt_csv_path[260] = {0};

// Grabacion MKV
static k4a_record_t      g_record       = NULL;
static volatile BOOL     g_recording    = FALSE;

// Snapshot pendiente
static char              g_snapshot_prefix[260] = {0};
static volatile BOOL     g_snapshot_pending     = FALSE;

static k4a_device_configuration_t g_last_cfg;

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

// ─── Pinhole para nube de puntos ──────────────────────────────────────────────
static void depth_to_xyz(const k4a_calibration_intrinsic_parameters_t* p,
                         float u, float v, float depth_mm,
                         float* x, float* y, float* z) {
    float xn = (u - p->param.cx) / p->param.fx;
    float yn = (v - p->param.cy) / p->param.fy;
    *x = xn * depth_mm;
    *y = yn * depth_mm;
    *z = depth_mm;
}

static byte_buf_t generate_pointcloud(const uint16_t* depth, int dw, int dh, int stride) {
    byte_buf_t out = {0};
    const k4a_calibration_intrinsic_parameters_t* ip =
        &g_calib.depth_camera_calibration.intrinsics.parameters;
    size_t max_pts = ((size_t)dw / stride + 1) * ((size_t)dh / stride + 1);
    out.capacity = max_pts * 15;
    out.data = (uint8_t*)malloc(out.capacity);
    if (!out.data) { out.capacity = 0; return out; }

    const float D_MIN = 300.0f, D_MAX = 4000.0f;
    for (int v = 0; v < dh; v += stride) {
        for (int u = 0; u < dw; u += stride) {
            uint16_t d = depth[v * dw + u];
            if (d == 0) continue;
            float x, y, z;
            depth_to_xyz(ip, (float)u, (float)v, (float)d, &x, &y, &z);
            float t = (z - D_MIN) / (D_MAX - D_MIN);
            if (t < 0) t = 0; if (t > 1) t = 1;
            uint8_t r = (uint8_t)(255.0f * (1.0f - t));
            uint8_t g = 64;
            uint8_t b = (uint8_t)(255.0f * t);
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

// ─── PLY ──────────────────────────────────────────────────────────────────────
static BOOL save_pointcloud_ply(const char* path, const uint16_t* depth, int dw, int dh) {
    FILE* f = fopen(path, "wb");
    if (!f) return FALSE;
    size_t valid = 0;
    for (int i = 0; i < dw * dh; i++) if (depth[i] != 0) valid++;
    fprintf(f, "ply\nformat ascii 1.0\ncomment Generado por captura_gui3.exe\n"
               "element vertex %zu\nproperty float x\nproperty float y\nproperty float z\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
               valid);
    const k4a_calibration_intrinsic_parameters_t* ip =
        &g_calib.depth_camera_calibration.intrinsics.parameters;
    const float D_MIN = 300.0f, D_MAX = 4000.0f;
    for (int v = 0; v < dh; v++)
        for (int u = 0; u < dw; u++) {
            uint16_t d = depth[v * dw + u];
            if (d == 0) continue;
            float x, y, z;
            depth_to_xyz(ip, (float)u, (float)v, (float)d, &x, &y, &z);
            float t = (z - D_MIN) / (D_MAX - D_MIN);
            if (t < 0) t = 0; if (t > 1) t = 1;
            int r = (int)(255.0f * (1.0f - t));
            int g = 64, b = (int)(255.0f * t);
            fprintf(f, "%.2f %.2f %.2f %d %d %d\n", x, y, z, r, g, b);
        }
    fclose(f);
    return TRUE;
}

static void do_snapshot(const char* prefix,
                        const uint8_t* color_bgra, int cw, int ch,
                        const uint16_t* depth, int dw, int dh) {
    char png_path[300]; _snprintf(png_path, sizeof(png_path), "%s.png", prefix);
    uint8_t* rgb = (uint8_t*)malloc((size_t)cw * ch * 3);
    if (rgb) {
        bgra_to_rgb(color_bgra, rgb, cw, ch);
        if (stbi_write_png(png_path, cw, ch, 3, rgb, cw * 3))
            send_status("SNAPSHOT_PNG_OK");
        else send_error("SNAPSHOT_PNG_FALLO");
        free(rgb);
    }
    char ply_path[300]; _snprintf(ply_path, sizeof(ply_path), "%s.ply", prefix);
    if (save_pointcloud_ply(ply_path, depth, dw, dh))
        send_status("SNAPSHOT_PLY_OK");
    else send_error("SNAPSHOT_PLY_FALLO");
}

// ─── Body Tracking: inicializar / cerrar ─────────────────────────────────────
static BOOL bt_start(void) {
    if (g_tracker) return TRUE;
    if (!g_calib_ok) { send_error("BT_SIN_CALIBRACION"); return FALSE; }

    k4abt_tracker_configuration_t cfg = K4ABT_TRACKER_CONFIG_DEFAULT;
    switch (g_bt_backend) {
        case 0: cfg.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_GPU_CUDA;     break;
        case 1: cfg.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_GPU_DIRECTML; break;
        case 2: cfg.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_CPU;          break;
        case 3: cfg.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_GPU_TENSORRT; break;
        default: cfg.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_GPU_DIRECTML;
    }
    cfg.sensor_orientation = K4ABT_SENSOR_ORIENTATION_DEFAULT;

    if (K4A_FAILED(k4abt_tracker_create(&g_calib, cfg, &g_tracker))) {
        send_error("BT_NO_INICIO");
        g_tracker = NULL;
        return FALSE;
    }
    send_status("BT_INICIADO");
    return TRUE;
}

static void bt_stop(void) {
    if (g_tracker) {
        k4abt_tracker_shutdown(g_tracker);
        k4abt_tracker_destroy(g_tracker);
        g_tracker = NULL;
        send_status("BT_DETENIDO");
    }
}

// ─── Body Tracking: procesar un capture y emitir esqueleto ────────────────────
static void bt_process(k4a_capture_t cap, int color_w, int color_h)
{
    if (!g_tracker) return;

    // Enviar capture al tracker (timeout=0, no bloquea si lleno)
    // Encolar con timeout suficiente para que la cola interna acepte el frame.
    // K4A_WAIT_INFINITE bloquearia si el tracker se atasca, asi que usamos
    // un timeout razonable de 100ms.
    k4a_wait_result_t enq = k4abt_tracker_enqueue_capture(g_tracker, cap, 100);
    if (enq != K4A_WAIT_RESULT_SUCCEEDED) {
        if (enq == K4A_WAIT_RESULT_TIMEOUT)
            send_status("BT_ENQUEUE_TIMEOUT");
        else
            send_error("BT_ENQUEUE_FALLO");
        return;
    }

    // Recoger resultado. El tracker tarda ~30-50ms en procesar un frame,
    // asi que damos un timeout suficiente para recibir el resultado del
    // frame previo (el modelo trabaja con pipeline interno).
    k4abt_frame_t body_frame = NULL;
    k4a_wait_result_t wr = k4abt_tracker_pop_result(g_tracker, &body_frame, 100);
    if (wr != K4A_WAIT_RESULT_SUCCEEDED || !body_frame) {
        if (wr == K4A_WAIT_RESULT_TIMEOUT) {
            // Mensaje informativo, no error - es comun en los primeros frames
            // mientras el pipeline interno se llena.
        }
        return;
    }
    uint32_t n_bodies = k4abt_frame_get_num_bodies(body_frame);
    if (n_bodies > 6) n_bodies = 6;  // limite razonable

    // Tamaño del payload: 1 byte (n_bodies) + por body: 4 + 32*(3*4 + 2*4 + 1) = 4 + 32*21
    size_t per_body = 4 + (size_t)NUM_JOINTS * (3*4 + 2*4 + 1);
    size_t total    = 1 + (size_t)n_bodies * per_body;
    uint8_t* payload = (uint8_t*)malloc(total);
    if (!payload) { k4abt_frame_release(body_frame); return; }

    size_t off = 0;
    payload[off++] = (uint8_t)n_bodies;

    uint64_t ts_ms = (uint64_t)(k4abt_frame_get_device_timestamp_usec(body_frame) / 1000ULL);

    for (uint32_t i = 0; i < n_bodies; i++) {
        uint32_t body_id = k4abt_frame_get_body_id(body_frame, i);
        memcpy(payload + off, &body_id, 4); off += 4;

        k4abt_skeleton_t sk;
        if (K4A_FAILED(k4abt_frame_get_body_skeleton(body_frame, i, &sk))) {
            // Llenar con ceros y confianza NONE
            for (int j = 0; j < NUM_JOINTS; j++) {
                float zero = 0.0f;
                memcpy(payload + off, &zero, 4); off += 4;
                memcpy(payload + off, &zero, 4); off += 4;
                memcpy(payload + off, &zero, 4); off += 4;
                memcpy(payload + off, &zero, 4); off += 4;
                memcpy(payload + off, &zero, 4); off += 4;
                payload[off++] = 0;
            }
            continue;
        }

        for (int j = 0; j < NUM_JOINTS; j++) {
            float x3 = sk.joints[j].position.xyz.x;
            float y3 = sk.joints[j].position.xyz.y;
            float z3 = sk.joints[j].position.xyz.z;

            // Proyectar a 2D sobre la imagen de color
            float u2 = 0.0f, v2 = 0.0f;
            int valid = 0;
            k4a_float3_t src_3d = { { x3, y3, z3 } };
            k4a_float2_t dst_2d;
            if (K4A_SUCCEEDED(k4a_calibration_3d_to_2d(
                    &g_calib, &src_3d,
                    K4A_CALIBRATION_TYPE_DEPTH,
                    K4A_CALIBRATION_TYPE_COLOR,
                    &dst_2d, &valid)) && valid)
            {
                u2 = dst_2d.xy.x;
                v2 = dst_2d.xy.y;
            } else {
                u2 = -1.0f;  // invalido
                v2 = -1.0f;
            }

            uint8_t conf = (uint8_t)sk.joints[j].confidence_level;

            memcpy(payload + off, &x3, 4); off += 4;
            memcpy(payload + off, &y3, 4); off += 4;
            memcpy(payload + off, &z3, 4); off += 4;
            memcpy(payload + off, &u2, 4); off += 4;
            memcpy(payload + off, &v2, 4); off += 4;
            payload[off++] = conf;

            // Escribir CSV si esta activo
            if (g_bt_csv_on && g_bt_csv) {
                fprintf(g_bt_csv, "%llu,%u,%s,%.3f,%.3f,%.3f,%u\n",
                        (unsigned long long)ts_ms, body_id, JOINT_NAMES[j],
                        x3, y3, z3, conf);
            }
        }
    }
    if (g_bt_csv_on && g_bt_csv) fflush(g_bt_csv);

    write_message('S', (uint16_t)color_w, (uint16_t)color_h,
                  payload, (uint32_t)off);

    free(payload);
    k4abt_frame_release(body_frame);
}

// ─── CSV de Body Tracking ─────────────────────────────────────────────────────
static void bt_csv_start(const char* path) {
    if (g_bt_csv) { fclose(g_bt_csv); g_bt_csv = NULL; }
    g_bt_csv = fopen(path, "w");
    if (!g_bt_csv) { send_error("CSV_NO_SE_PUDO_CREAR"); return; }
    fprintf(g_bt_csv, "timestamp_ms,body_id,joint_name,x_mm,y_mm,z_mm,confidence\n");
    fflush(g_bt_csv);
    strncpy(g_bt_csv_path, path, sizeof(g_bt_csv_path)-1);
    g_bt_csv_on = TRUE;
    send_status("CSV_INICIADO");
}
static void bt_csv_stop(void) {
    g_bt_csv_on = FALSE;
    if (g_bt_csv) { fclose(g_bt_csv); g_bt_csv = NULL; }
    send_status("CSV_DETENIDO");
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
                s.temperature, s.acc_sample.xyz.x, s.acc_sample.xyz.y, s.acc_sample.xyz.z,
                s.gyro_sample.xyz.x, s.gyro_sample.xyz.y, s.gyro_sample.xyz.z);
            if (n > 0) write_message('T', 0, 0, (const uint8_t*)imu, (uint32_t)n);
        }

        k4a_capture_t cap = NULL;
        k4a_wait_result_t wr = k4a_device_get_capture(dev, &cap, 66);
        if (wr == K4A_WAIT_RESULT_FAILED) {
            send_error("ERROR_CAPTURA_CRITICO");
            EnterCriticalSection(&g_cs); g_running = FALSE; LeaveCriticalSection(&g_cs);
            continue;
        }
        if (wr != K4A_WAIT_RESULT_SUCCEEDED || !cap) continue;

        if (g_recording && g_record) {
            if (K4A_FAILED(k4a_record_write_capture(g_record, cap)))
                send_error("REC_WRITE_FALLO");
        }

        k4a_image_t img_c = k4a_capture_get_color_image(cap);
        k4a_image_t img_d = k4a_capture_get_depth_image(cap);

        int color_w = img_c ? k4a_image_get_width_pixels(img_c)  : 0;
        int color_h = img_c ? k4a_image_get_height_pixels(img_c) : 0;

        // Snapshot
        if (g_snapshot_pending && img_c && img_d && g_calib_ok) {
            int dw = k4a_image_get_width_pixels(img_d);
            int dh = k4a_image_get_height_pixels(img_d);
            char prefix_local[260];
            EnterCriticalSection(&g_cs);
            strncpy(prefix_local, g_snapshot_prefix, sizeof(prefix_local));
            g_snapshot_pending = FALSE;
            LeaveCriticalSection(&g_cs);
            do_snapshot(prefix_local,
                        k4a_image_get_buffer(img_c), color_w, color_h,
                        (const uint16_t*)k4a_image_get_buffer(img_d), dw, dh);
        }

        // Color JPEG
        if (img_c) {
            size_t need = (size_t)color_w * color_h * 3;
            if (need > rgb_cap) {
                uint8_t* p = (uint8_t*)realloc(rgb_buf, need);
                if (p) { rgb_buf = p; rgb_cap = need; }
            }
            if (rgb_buf && rgb_cap >= need) {
                bgra_to_rgb(k4a_image_get_buffer(img_c), rgb_buf, color_w, color_h);
                jpeg_buf.size = 0;
                if (stbi_write_jpg_to_func(buf_write_callback, &jpeg_buf,
                                           color_w, color_h, 3, rgb_buf, g_jpeg_quality)
                    && jpeg_buf.size > 0)
                {
                    write_message('C', (uint16_t)color_w, (uint16_t)color_h,
                                  jpeg_buf.data, (uint32_t)jpeg_buf.size);
                }
            }
        }

        // Depth + nube
        if (img_d) {
            int w = k4a_image_get_width_pixels(img_d);
            int h = k4a_image_get_height_pixels(img_d);
            size_t sz = k4a_image_get_size(img_d);
            write_message('D', (uint16_t)w, (uint16_t)h,
                          k4a_image_get_buffer(img_d), (uint32_t)sz);

            if (g_cloud_stream && g_calib_ok) {
                int stride = g_cloud_stride < 1 ? 1 : g_cloud_stride;
                byte_buf_t cloud = generate_pointcloud(
                    (const uint16_t*)k4a_image_get_buffer(img_d), w, h, stride);
                if (cloud.data && cloud.size > 0) {
                    uint32_t n_pts = (uint32_t)(cloud.size / 15);
                    write_message('P',
                                  (uint16_t)( n_pts        & 0xFFFF),
                                  (uint16_t)((n_pts >> 16) & 0xFFFF),
                                  cloud.data, (uint32_t)cloud.size);
                }
                if (cloud.data) free(cloud.data);
            }
        }

        // Body Tracking (necesita el capture completo)
        if (g_bt_on && g_tracker && img_c) {
            bt_process(cap, color_w, color_h);
        }

        if (img_c) k4a_image_release(img_c);
        if (img_d) k4a_image_release(img_d);
        k4a_capture_release(cap);
    }

    if (rgb_buf)       free(rgb_buf);
    if (jpeg_buf.data) free(jpeg_buf.data);
    return 0;
}

// ─── Arrancar / detener camara ───────────────────────────────────────────────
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
    cfg.synchronized_images_only          = TRUE;
    cfg.depth_delay_off_color_usec        = 0;
    cfg.wired_sync_mode                   = K4A_WIRED_SYNC_MODE_STANDALONE;
    cfg.subordinate_delay_off_master_usec = 0;
    cfg.disable_streaming_indicator       = FALSE;

    if (K4A_FAILED(k4a_device_start_cameras(dev, &cfg))) {
        send_error("No se pudieron iniciar las camaras");
        k4a_device_close(dev); return FALSE;
    }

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

static void stop_recording_internal(void) {
    if (g_recording && g_record) {
        k4a_record_flush(g_record);
        k4a_record_close(g_record);
        g_record = NULL; g_recording = FALSE;
        send_status("REC_DETENIDA");
    }
}

static void stop_cameras(void) {
    bt_csv_stop();
    bt_stop();
    g_bt_on = FALSE;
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

static void start_recording(const char* path) {
    if (!g_running || !g_device) { send_error("REC_CAMARA_INACTIVA"); return; }
    if (g_recording)              { send_error("REC_YA_EN_CURSO");     return; }
    if (K4A_FAILED(k4a_record_create(path, g_device, g_last_cfg, &g_record))) {
        send_error("REC_NO_SE_PUDO_CREAR"); return;
    }
    k4a_record_add_imu_track(g_record);
    if (K4A_FAILED(k4a_record_write_header(g_record))) {
        send_error("REC_HEADER_FALLO");
        k4a_record_close(g_record); g_record = NULL; return;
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

        if (strcmp(line, "QUIT") == 0) { g_quit = TRUE; }
        else if (strcmp(line, "STOP") == 0) { if (g_running) stop_cameras(); }
        else if (strncmp(line, "START", 5) == 0) {
            if (g_running) stop_cameras();
            int r = 720, f = 15;
            sscanf(line + 5, " %d %d", &r, &f);
            start_cameras(r, f);
        }
        else if (strncmp(line, "SET_EXPOSURE ", 13) == 0) {
            EnterCriticalSection(&g_cs); k4a_device_t dev = g_device; LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 13);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("EXPOSICION_OK");
        }
        else if (strncmp(line, "SET_GAIN ", 9) == 0) {
            EnterCriticalSection(&g_cs); k4a_device_t dev = g_device; LeaveCriticalSection(&g_cs);
            if (!dev) { send_error("Camara no abierta"); continue; }
            int val = atoi(line + 9);
            k4a_device_set_color_control(dev,
                K4A_COLOR_CONTROL_GAIN,
                val <= 0 ? K4A_COLOR_CONTROL_MODE_AUTO : K4A_COLOR_CONTROL_MODE_MANUAL, val);
            send_status("GANANCIA_OK");
        }
        else if (strncmp(line, "SET_QUALITY ", 12) == 0) {
            int q = atoi(line + 12);
            if (q < 1) q = 1; if (q > 100) q = 100;
            g_jpeg_quality = q;
            send_status("CALIDAD_OK");
        }
        else if (strncmp(line, "REC_START ", 10) == 0) { start_recording(line + 10); }
        else if (strcmp(line, "REC_STOP") == 0)         { stop_recording_internal(); }
        else if (strncmp(line, "SNAPSHOT ", 9) == 0) {
            EnterCriticalSection(&g_cs);
            strncpy(g_snapshot_prefix, line + 9, sizeof(g_snapshot_prefix)-1);
            g_snapshot_prefix[sizeof(g_snapshot_prefix)-1] = '\0';
            g_snapshot_pending = TRUE;
            LeaveCriticalSection(&g_cs);
            send_status("SNAPSHOT_PROGRAMADO");
        }
        else if (strcmp(line, "CLOUD_ON") == 0)  { g_cloud_stream = TRUE;  send_status("CLOUD_ON"); }
        else if (strcmp(line, "CLOUD_OFF") == 0) { g_cloud_stream = FALSE; send_status("CLOUD_OFF"); }
        else if (strncmp(line, "CLOUD_STRIDE ", 13) == 0) {
            int s = atoi(line + 13);
            if (s < 1) s = 1; if (s > 32) s = 32;
            g_cloud_stride = s;
            send_status("CLOUD_STRIDE_OK");
        }
        else if (strcmp(line, "BT_ON") == 0) {
            if (bt_start()) { g_bt_on = TRUE; send_status("BT_ON"); }
        }
        else if (strcmp(line, "BT_OFF") == 0) {
            g_bt_on = FALSE;
            bt_csv_stop();
            bt_stop();
            send_status("BT_OFF");
        }
        else if (strncmp(line, "BT_BACKEND ", 11) == 0) {
            int b = atoi(line + 11);
            if (b < 0 || b > 3) b = 1;
            BOOL was_on = g_bt_on;
            if (was_on) { g_bt_on = FALSE; bt_stop(); }
            g_bt_backend = b;
            if (was_on) { if (bt_start()) g_bt_on = TRUE; }
            send_status("BT_BACKEND_OK");
        }
        else if (strncmp(line, "BT_CSV_START ", 13) == 0) { bt_csv_start(line + 13); }
        else if (strcmp(line, "BT_CSV_STOP") == 0)        { bt_csv_stop(); }
        else { send_error("COMANDO_DESCONOCIDO"); }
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
