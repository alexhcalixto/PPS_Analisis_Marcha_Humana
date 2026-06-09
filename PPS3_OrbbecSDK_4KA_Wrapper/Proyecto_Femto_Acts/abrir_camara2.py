import os
import sys

# 1. FORZAR LA RUTA: Indica aquí la carpeta donde tienes el Wrapper de Orbbec
# Esto asegura que Python cargue la versión de Orbbec y no la de Microsoft
wrapper_path = r"C:\Users\alex_\Downloads\OrbbecSDK_K4A_Wrapper_v2.0.11_windows_202510221441\bin" # Ajusta a tu ruta real
os.add_dll_directory(wrapper_path)

import pyk4a

def main():
    # El Wrapper permite usar las funciones estándar de K4A con la Femto Bolt [cite: 15, 18]
    try:
        cantidad = pyk4a.connected_device_count()
        print(f"Dispositivos detectados (vía Wrapper): {cantidad}")

        if cantidad > 0:
            # Al abrir el dispositivo, el Wrapper traduce la petición para la Femto Bolt [cite: 28]
            camara = pyk4a.PyK4A()
            camara.open()
            print("¡Éxito! Python ha reconocido la Femto Bolt a través del Wrapper.")
            camara.close()
        else:
            print("No se detectó el hardware. Verifica que OrbbecSDK.dll esté en la carpeta bin.")
            
    except Exception as e:
        print(f"Error de conexión: {e}")

if __name__ == "__main__":
    main()