#include <k4a/k4a.h>
#include <stdio.h>
#include <stdlib.h>

int main() {
    // 1. Descubrir cuántos dispositivos están conectados [cite: 239, 245]
    uint32_t device_count = k4a_device_get_installed_count(); // device_count es la variable
    printf("Dispositivos detectados: %d\n", device_count);

    if (device_count == 0) {
        printf("Error: No se encontro ninguna Femto Bolt conectada.\n");
        return 1;
    }

    // 2. Abrir el dispositivo por defecto (índice 0) [cite: 240, 247, 281]
    k4a_device_t device = NULL;         //device es la variable
    if (K4A_RESULT_SUCCEEDED != k4a_device_open(K4A_DEVICE_DEFAULT, &device)) {
        printf("Error: No se pudo abrir el dispositivo.\n");
        return 1;
    }

    // 3. Obtener el número de serie (Identificador único) [cite: 241, 286]
    size_t serial_number_length = 0; //serial_number_length es la variable
    // Primera llamada para saber cuánto espacio reservar en memoria [cite: 288, 292]
    k4a_device_get_serialnum(device, NULL, &serial_number_length);
    
    char* serial_number = (char*)malloc(serial_number_length); //serial_number es la variable
    if (serial_number != NULL) {
        // Segunda llamada para copiar el número de serie real [cite: 287, 304]
        k4a_device_get_serialnum(device, serial_number, &serial_number_length);
        printf("Conexion exitosa! S/N: %s\n", serial_number);
        free(serial_number);
    }

    // 4. Cerrar el dispositivo para liberar el bus USB [cite: 242, 282]
    printf("Cerrando dispositivo...\n");
    k4a_device_close(device);

    return 0;
}