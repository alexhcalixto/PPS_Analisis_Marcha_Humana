#include <k4a/k4a.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    k4a_device_t device = NULL;
    
    // 1. Abrir la cámara
    if (K4A_RESULT_SUCCEEDED != k4a_device_open(K4A_DEVICE_DEFAULT, &device)) {
        printf("Error: No se pudo abrir la Femto Bolt.\n");
        return 1;
    }

    // 2. Configurar el sensor láser (Máxima resolución)
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
    config.depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED;
    config.color_resolution = K4A_COLOR_RESOLUTION_720P;

    k4a_device_start_cameras(device, &config);
    printf("Camara encendida. Calibrando luz...\n");

    // Obtener calibración para proyectar 2D a 3D
    k4a_calibration_t calibration;
    k4a_device_get_calibration(device, config.depth_mode, config.color_resolution, &calibration);
    k4a_transformation_t transformation = k4a_transformation_create(&calibration);

    k4a_capture_t capture = NULL;
    
    // Descartar los primeros 10 frames para estabilizar el sensor infrarrojo
    for (int i = 0; i < 10; i++) {
        k4a_device_get_capture(device, &capture, 1000);
        k4a_capture_release(capture);
    }

    // Tomar la fotografía final
    printf("Tomando escaneo espacial...\n");
    if (k4a_device_get_capture(device, &capture, 1000) == K4A_WAIT_RESULT_SUCCEEDED)
    {
        k4a_image_t depth_image = k4a_capture_get_depth_image(capture);
        int width = k4a_image_get_width_pixels(depth_image);
        int height = k4a_image_get_height_pixels(depth_image);

        // Crear una imagen de memoria para alojar la nube de puntos 3D
        k4a_image_t point_cloud_image = NULL;
        k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM, width, height, width * 3 * (int)sizeof(int16_t), &point_cloud_image);

        // LA MAGIA: Convertir los pixeles de profundidad en vectores 3D
        k4a_transformation_depth_image_to_point_cloud(transformation, depth_image, K4A_CALIBRATION_TYPE_DEPTH, point_cloud_image);

        // Leer la memoria
        int16_t *point_cloud_data = (int16_t *)(void *)k4a_image_get_buffer(point_cloud_image);
        
        // Contar puntos válidos (ignorar el ruido donde el láser no rebotó)
        int valid_points = 0;
        for (int i = 0; i < width * height; i++) {
            if (point_cloud_data[3 * i + 2] > 0) valid_points++;
        }

        // Guardar en formato .ply (Estándar de nubes de puntos)
        FILE *f = fopen("nube_espacial.ply", "w");
        fprintf(f, "ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n", valid_points);
        
        for (int i = 0; i < width * height; i++) {
            if (point_cloud_data[3 * i + 2] > 0) {
                // Guardamos X, Y, Z (en milímetros)
                fprintf(f, "%f %f %f\n", (float)point_cloud_data[3 * i], (float)point_cloud_data[3 * i + 1], (float)point_cloud_data[3 * i + 2]);
            }
        }
        fclose(f);
        
        printf("Exito! %d puntos guardados en 'nube_espacial.ply'.\n", valid_points);

        k4a_image_release(point_cloud_image);
        k4a_image_release(depth_image);
        k4a_capture_release(capture);
    }

    // Apagar todo correctamente
    k4a_transformation_destroy(transformation);
    k4a_device_stop_cameras(device);
    k4a_device_close(device);

    return 0;
}