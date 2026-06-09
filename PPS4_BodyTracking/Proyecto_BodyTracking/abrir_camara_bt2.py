import os
import ctypes
import pyk4a
from pyk4a import PyK4A, Config

# 1. Forzar rutas de DLLs (Usa tu búnker de confianza)
path = r"C:\Users\alex_\Desktop\PPS\PPS4_BodyTracking\Proyecto_BodyTracking"
os.add_dll_directory(path)

def main():
    config = Config(
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        color_resolution=pyk4a.ColorResolution.OFF,
    )
    
    device = PyK4A(config)
    
    try:
        # Intentamos abrir
        device.open()
        print("✅ ¡LOGRADO! Cámara abierta con pyk4a.")
        
        # Aquí es donde pondrás la lógica del Body Tracking después
        capture = device.get_capture()
        if capture.depth is not None:
            print("Captura de profundidad activa.")
            
        device.close() # Cerramos formalmente
        print("Puerto liberado con éxito.")

    except pyk4a.errors.K4AException as e:
        print(f"❌ ERROR DE HARDWARE: {e}")
        print("Causa probable: La cámara está siendo usada por otro programa o el cable USB 3.0 no da suficiente energía.")
    except Exception as e:
        print(f"❌ ERROR INESPERADO: {e}")

if __name__ == "__main__":
    main()