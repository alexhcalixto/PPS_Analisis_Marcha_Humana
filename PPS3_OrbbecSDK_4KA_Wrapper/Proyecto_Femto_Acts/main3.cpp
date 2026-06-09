#include <k4a/k4a.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    k4a_device_t device = NULL; //device es una variable

    // 1. Abrir el dispositivo [cite: 39, 167]
    if (K4A_RESULT_SUCCEEDED != k4a_device_open(K4A_DEVICE_DEFAULT, &device))
    {
        printf("Error: No se pudo abrir la Femto Bolt.\n");
        return 1;
    }

    // 2. Configurar e iniciar cámaras (Requisito para iniciar la IMU) [cite: 184-186]
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
    config.camera_fps = K4A_FRAMES_PER_SECOND_30;
    config.depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED;
    
    if (K4A_RESULT_SUCCEEDED != k4a_device_start_cameras(device, &config))
    {
        printf("Error: Fallo al abrir las camaras.\n"); //[cite: 194]
        goto Exit;
    }

    // 3. Iniciar el sensor IMU [cite: 179, 201]
    if (K4A_RESULT_SUCCEEDED != k4a_device_start_imu(device))
    {
        printf("Error: Fallo al abrir el imu.\n"); // [cite: 204]
        goto Exit;
    }
    
    printf("Capturando datos combinados de la IMU...\n\n");

    // 4. Bucle de captura (10 muestras)
    for (int i = 0; i < 10; i++)
    {
        k4a_imu_sample_t imu_sample; // imu_sample es la variable donde se guardará toda la información del sensor en un microseg específico. 
        //(incluye la lectura del acelerómetro, el giroscopio y la temperatura interna)
        switch (k4a_device_get_imu_sample(device, &imu_sample, 1000)) //k4a_device_get_imu_sample es una funcion que indica el estado de la muestra.
        {
            case K4A_WAIT_RESULT_SUCCEEDED:
            //K4A_WAIT_RESULT_SUCCEEDED: Indica que el dato se obtuvo correctamente.
                // Combinación de Temperatura y Aceleración en un solo bloque de salida
                printf("[Muestra %d] Temp: %.2f C | Accel -> X: %.4f, Y: %.4f, Z: %.4f m/s^2\n",
                        i + 1,
                        imu_sample.temperature, //Accede al termómetro interno del sensor IMU
                        imu_sample.acc_sample.xyz.x, //Accede a los valores de aceleración en los tres ejes espaciales.
                        imu_sample.acc_sample.xyz.y,
                        imu_sample.acc_sample.xyz.z);
                break;
            case K4A_WAIT_RESULT_TIMEOUT:
                printf("Alerta: La IMU tardó demasiado en responder.\n"); //[cite: 243]
                break;
            case K4A_WAIT_RESULT_FAILED:
                printf("Error crítico: Se perdió la conexión con la IMU.\n");// [cite: 251]
                goto Exit;
        }        
    }

Exit:
    // 5. Limpieza [cite: 25, 98]
    printf("\nCerrando sensores...\n");
    k4a_device_stop_imu(device);
    k4a_device_stop_cameras(device);
    k4a_device_close(device);

    return 0;
}