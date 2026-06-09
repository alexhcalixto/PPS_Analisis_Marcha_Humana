import pyk4a
from pyk4a import Config, PyK4A
# Nota: Necesitarás instalar un wrapper de body tracking como pyk4abt
import pyk4abt 

def tracking_en_python():
    # 1. Configuración idéntica a tu C++
    config = Config(
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        color_resolution=pyk4a.ColorResolution.OFF,
    )

    device = PyK4A(config)
    device.open()

    # 2. Iniciar el Tracker (Equivalente a tu k4abt_tracker_create)
    # Se le pasa la calibración que el Wrapper de Orbbec ya gestiona
    tracker = pyk4abt.Tracker(device.calibration)

    print("--- Rastreando cuerpos en Python ---")
    
    while True:
        capture = device.get_capture()
        if capture.depth is not None:
            # 3. Procesar la captura
            body_frame = tracker.enqueue_capture(capture)
            
            # 4. Extraer datos (como lo hacías en C++)
            num_bodies = body_frame.num_bodies
            if num_bodies > 0:
                body = body_frame.get_body(0)
                # Obtenemos la Pelvis (Joint 0) como en el ejemplo de Física
                pelvis = body.skeleton.joints[0] 
                print(f"Cuerpo detectado en: {pelvis.position}")

    device.close()