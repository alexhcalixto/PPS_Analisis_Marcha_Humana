#include <stdio.h>
#include <stdlib.h>
#include "k4a/k4a.h"

// Usamos esta línea para que el compilador sepa qué librería usar automáticamente
#pragma comment(lib, "k4a.lib")

int main() {
    // 1. Detección y Apertura [cite: 48, 54, 129]
    uint32_t device_count = k4a_device_get_installed_count();
    if (device_count == 0) {
        printf("No se detectaron dispositivos.\n");
        return 1;
    }

    k4a_device_t device = NULL;
    if (K4A_FAILED(k4a_device_open(K4A_DEVICE_DEFAULT, &device))) {
        printf("Error al abrir el dispositivo.\n");
        return 1;
    }

    // 2. CONFIGURACIÓN DE LA CÁMARA [cite: 82-84]
    // Iniciamos con una configuración limpia (todo desactivado) [cite: 86]
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
    
    // Establecemos los parámetros que pide el manual [cite: 87-93]
    config.color_format = K4A_IMAGE_FORMAT_COLOR_BGRA32;
    config.color_resolution = K4A_COLOR_RESOLUTION_2160P; // Resolución 4K
    config.camera_fps = K4A_FRAMES_PER_SECOND_15;         // 15 cuadros por segundo

    // 3. INICIO DE LOS SENSORES 
    if (K4A_FAILED(k4a_device_start_cameras(device, &config))) {
        printf("Error al iniciar las cámaras con la configuración deseada.\n");
        k4a_device_close(device);
        return 1;
    }

    printf("¡Cámaras encendidas exitosamente!\n");
    printf("Resolución: 4K (2160p) a 15 FPS.\n");
    printf("Presiona Enter para apagar las cámaras y cerrar el programa...");
    
    getchar(); 

    // 4. CIERRE SEGURO [cite: 64-65, 99]
    k4a_device_stop_cameras(device); // Apaga los sensores físicamente 
    k4a_device_close(device);        // Libera la conexión USB [cite: 65]
    
    printf("\nDispositivo cerrado correctamente.\n");

    return 0;
}