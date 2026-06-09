#include <stdio.h>
#include <stdlib.h>
#include "k4a/k4a.h"

#pragma comment(lib, "k4a.lib")

int main() {
    k4a_device_t device = NULL;

    // Intentamos abrir el dispositivo
    if (K4A_FAILED(k4a_device_open(K4A_DEVICE_DEFAULT, &device))) {
        printf("Error: No se pudo abrir la camara.\n");
        return 1;
    }

    // 1. CONFIGURACION LIGERA (720p)
    // Inicializamos la estructura manualmente para evitar errores de sintaxis
    k4a_device_configuration_t config;
    config.color_format = K4A_IMAGE_FORMAT_COLOR_BGRA32;
    config.color_resolution = K4A_COLOR_RESOLUTION_720P; 
    config.depth_mode = K4A_DEPTH_MODE_OFF; // Apagamos profundidad para esta prueba ligera
    config.camera_fps = K4A_FRAMES_PER_SECOND_30;
    config.synchronized_images_only = false;
    config.depth_delay_off_color_usec = 0;
    config.wired_sync_mode = K4A_WIRED_SYNC_MODE_STANDALONE;
    config.subordinate_delay_off_master_usec = 0;
    config.disable_streaming_indicator = false;

    // Iniciamos camaras
    if (K4A_FAILED(k4a_device_start_cameras(device, &config))) {
        printf("Error: No se pudieron iniciar las camaras.\n");
        k4a_device_close(device);
        return 1;
    }

    // 2. CAPTURA DEL PRIMER FRAME
    k4a_capture_t capture = NULL;
    printf("Esperando captura de datos en 720p...\n");

    // Esperamos hasta 2000ms (2 segundos) para dar tiempo al sensor
    k4a_wait_result_t result = k4a_device_get_capture(device, &capture, 2000);

    if (result == K4A_WAIT_RESULT_SUCCEEDED) {
        k4a_image_t image = k4a_capture_get_color_image(capture);
        if (image != NULL) {
            int width = k4a_image_get_width_pixels(image);
            int height = k4a_image_get_height_pixels(image);
            printf("¡Exito! Se capturo una imagen de: %d x %d pixeles.\n", width, height);
            uint8_t* buffer = k4a_image_get_buffer(image);
            size_t size = k4a_image_get_size(image);

            FILE* file = fopen("captura.raw", "wb");
            if (file) {
                fwrite(buffer, 1, size, file);
                fclose(file);
                printf("¡Archivo 'captura.raw' guardado en tu carpeta!\n");
                }
            k4a_image_release(image);
        }
        k4a_capture_release(capture);
    } else if (result == K4A_WAIT_RESULT_TIMEOUT) {
        printf("Error: Tiempo de espera agotado (Timeout). Verifique la conexion.\n");
    } else {
        printf("Error critico al obtener la captura.\n");
    }

    // 3. CIERRE
    k4a_device_stop_cameras(device);
    k4a_device_close(device);
    
    printf("Proceso finalizado. Presiona Enter para salir...");
    getchar();
    return 0;
}