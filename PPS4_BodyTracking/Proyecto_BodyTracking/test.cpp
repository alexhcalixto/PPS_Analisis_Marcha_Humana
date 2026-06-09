#include <k4a/k4a.h>
#include <k4abt.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    k4a_device_t device = NULL;
    k4a_capture_t capture = NULL;
    k4abt_tracker_t tracker = NULL;
    k4abt_frame_t body_frame = NULL;

    // 1. Abrir dispositivo
    if (K4A_RESULT_SUCCEEDED != k4a_device_open(K4A_DEVICE_DEFAULT, &device))
    {
        printf("Error: No se pudo abrir la Femto Bolt.\n");
        return 1;
    }

    // 2. Configurar e iniciar cámaras
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
    config.depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED;
    config.color_resolution = K4A_COLOR_RESOLUTION_OFF;

    if (K4A_RESULT_SUCCEEDED != k4a_device_start_cameras(device, &config))
    {
        printf("Error: Fallo al iniciar las camaras.\n");
        goto Exit;
    }

    // 3. OBTENER CALIBRACIÓN (Paso crítico corregido)
    k4a_calibration_t sensor_calibration;
    if (K4A_RESULT_SUCCEEDED != k4a_device_get_calibration(device, config.depth_mode, config.color_resolution, &sensor_calibration))
    {
        printf("Error: Fallo al obtener la calibracion del dispositivo.\n");
        goto Exit;
    }

    // 4. CREAR EL TRACKER
    k4abt_tracker_configuration_t tracker_config = K4ABT_TRACKER_CONFIG_DEFAULT;
    // Usamos DirectML para tu GPU AMD Radeon
    tracker_config.processing_mode = K4ABT_TRACKER_PROCESSING_MODE_GPU; 

    if (K4A_RESULT_SUCCEEDED != k4abt_tracker_create(&sensor_calibration, tracker_config, &tracker))
    {
        printf("Error: No se pudo crear el tracker (revisa que el modelo .onnx este presente).\n");
        goto Exit;
    }

    printf("\n--- Buscando cuerpos en 3D... ---\n\n");

    for (int i = 0; i < 10; i++)
    {
        switch (k4a_device_get_capture(device, &capture, 1000))
        {
            case K4A_WAIT_RESULT_SUCCEEDED:
                // Enviar captura al tracker
                k4abt_tracker_enqueue_capture(tracker, capture, 1000);
                k4a_capture_release(capture); // Liberar captura original

                // Intentar sacar el resultado procesado
                if (k4abt_tracker_pop_result(tracker, &body_frame, 1000) == K4A_WAIT_RESULT_SUCCEEDED)
                {
                    uint32_t num_bodies = k4abt_frame_get_num_bodies(body_frame);
                    printf("[Captura %d] Cuerpos detectados: %u\n", i + 1, num_bodies);
                    k4abt_frame_release(body_frame);
                }
                break;

            case K4A_WAIT_RESULT_TIMEOUT:
                printf("Timeout esperando captura.\n");
                break;

            case K4A_WAIT_RESULT_FAILED:
                goto Exit;
        }
    }

Exit:
    printf("\nCerrando sistemas...\n");
    if (tracker != NULL)
    {
        k4abt_tracker_shutdown(tracker);
        k4abt_tracker_destroy(tracker);
    }
    if (device != NULL)
    {
        k4a_device_stop_cameras(device);
        k4a_device_close(device);
    }

    return 0;
}