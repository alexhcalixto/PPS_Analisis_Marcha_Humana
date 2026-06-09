#include <k4a/k4a.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    //k4a_device_t es un "handle". En C un handle es un un identificador abstracto, a menudo un entero (int) 
    //o puntero opaco, que utiliza una API o el sistema operativo para hacer referencia a un recurso interno (memoria, archivos, ventanas) sin exponer su dirección real.
    k4a_device_t device = NULL; //device es la variable (camara)

    // 1. Abrir el dispositivo
    if (K4A_RESULT_SUCCEEDED != k4a_device_open(K4A_DEVICE_DEFAULT, &device))
    {
        printf("Error: No se pudo abrir la Femto Bolt.\n");
        return 1;
    }

    // 2. Configurar la cámara [cite: 380]
    // Usamos la macro para limpiar toda la configuración previa [cite: 382]
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL; //config es la variable
    config.color_format = K4A_IMAGE_FORMAT_COLOR_MJPG; //[cite: 384]
    config.color_resolution = K4A_COLOR_RESOLUTION_720P; // Ajustado para balancear rendimiento
    config.depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED; //[cite: 386]
    config.camera_fps = K4A_FRAMES_PER_SECOND_30; //[cite: 381, 383]

    // 3. Iniciar los sensores [cite: 388]
    if (K4A_RESULT_SUCCEEDED != k4a_device_start_cameras(device, &config))
    {
        printf("Error: Fallo al iniciar las camaras.\n");
        k4a_device_close(device);
        return 1;
    }

    printf("Sensores iniciados. Capturando 10 frames para estabilizar...\n");

    // 4. Bucle de captura [cite: 412]
    k4a_capture_t capture = NULL; //k4a_capture_t es un handle que funje como un objeto contenedor que puede albergar simultáneamente una imagen de profundidad, una de color y una de infrarrojo tomadas en el mismo instante
    //capture es una variable
    int capture_count = 10;
    
    for (int i = 0; i < capture_count; i++)
    {
        // Esperamos por un "Capture" (Sobre con imágenes) [cite: 417]
        // Tiempo de espera: 1000ms
        switch (k4a_device_get_capture(device, &capture, 1000)) // Le pide a la Femto Bolt que le entregue el siguiente "paquete" de datos disponible. 
        //los parametros que recibe la funcion son: k4a_device_get_capture(dispositivo,objeto contenedor que alberga momentaneamente la imagen,tiempo en ms que el programa esperara)
        {
        case K4A_WAIT_RESULT_SUCCEEDED:
            break;
        //Si la cámara entregó los datos con éxito, simplemente salimos del switch y continuamos con el procesamiento
        //El código maneja el Timeout (si tardó demasiado) o el Failed (si hubo un error de hardware), 
        //lo cual es vital para que tu aplicación no se cierre de golpe si el cable USB se mueve un poco.
        case K4A_WAIT_RESULT_TIMEOUT:
            printf("Tiempo de espera agotado.\n");
            continue;
        case K4A_WAIT_RESULT_FAILED:
            printf("Fallo critico en la captura.\n");
            goto Exit; // go to 
        }

        // Extraemos la imagen de profundidad del sobre [cite: 444, 462]
        //depth_image es una variable
        //depth_image contiene el mapa de bits donde cada píxel es la distancia en milímetros
        k4a_image_t depth_image = k4a_capture_get_depth_image(capture);
        if (depth_image != NULL)
        //Esto lo hacemos para verificar que la imagen exista antes de pedirle sus datos, para evitar que el programa "truene".
        //Si depth_image == null pues no sucede esto:
        {
            // Imprimimos metadatos del frame capturado [cite: 463-466]
            printf("Frame %d -> Profundidad: %dx%d px | Stride: %d bytes\n", 
                i + 1,
                k4a_image_get_width_pixels(depth_image),
                k4a_image_get_height_pixels(depth_image),
                k4a_image_get_stride_bytes(depth_image));
                //width y height nos indican la resolución real.
                //stride es el ancho del frame en bytes.
            // ¡IMPORTANTE! Liberar la imagen para evitar fugas de memoria [cite: 468]
            k4a_image_release(depth_image);
        }

        // ¡IMPORTANTE! Liberar el sobre de captura [cite: 470]
        k4a_capture_release(capture);
    }

Exit:
    // 5. Limpieza final [cite: 362, 282]
    printf("Deteniendo camaras y cerrando...\n");
    k4a_device_stop_cameras(device); //[cite: 362]
    k4a_device_close(device); //[cite: 282]

    return 0;
}