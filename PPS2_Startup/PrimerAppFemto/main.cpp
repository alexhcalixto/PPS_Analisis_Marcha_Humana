#include <stdio.h>
#include <stdlib.h>
#include "k4a/k4a.h" // Usamos comillas porque el archivo está en la misma carpeta

int main() {
    // 1. Ver cuántas cámaras hay conectadas [cite: 101, 182]
    uint32_t device_count = k4a_device_get_installed_count();

    if (device_count == 0) {
        printf("Error: No se detectó ninguna Femto Bolt conectada.\n");
        return 1;
    }

    printf("Se detectaron %d dispositivos.\n", device_count);

    // 2. Abrir la primera cámara [cite: 110, 116, 196]
    k4a_device_t device = NULL;
    if (K4A_FAILED(k4a_device_open(K4A_DEVICE_DEFAULT, &device))) {
        printf("Error: No se pudo abrir la cámara.\n");
        return 1;
    }

    // 3. Obtener y mostrar el número de serie [cite: 120-128]
    size_t serial_size = 0;
    k4a_device_get_serialnum(device, NULL, &serial_size);
    char *serial = (char*)(malloc(serial_size));
    k4a_device_get_serialnum(device, serial, &serial_size);

    printf("¡Éxito! Cámara abierta. Número de Serie: %s\n", serial);

    // 4. Limpiar y cerrar [cite: 118-119, 129]
    free(serial);
    k4a_device_close(device);
    
    printf("Cámara cerrada correctamente. Presiona Enter para salir...");
    getchar(); 

    return 0;
}