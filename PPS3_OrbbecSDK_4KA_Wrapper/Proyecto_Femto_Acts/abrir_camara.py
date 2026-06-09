import pyk4a

def main():
    # 1. Verificar cuántos dispositivos están conectados
    # Es el equivalente a k4a_device_get_installed_count()
    cantidad = pyk4a.connected_device_count()
    print(f"Dispositivos detectados: {cantidad}")

    if cantidad > 0:
        # 2. Inicializar el objeto de la cámara
        # Por defecto, PyK4A() apunta al primer dispositivo encontrado (índice 0)
        camara = pyk4a.PyK4A()

        try:
            # 3. Intentar abrir la conexión [cite: 28, 29]
            camara.open()
            print("¡Éxito! La Femto Bolt ha sido encontrada y abierta correctamente.")
            
        except Exception as e:
            print(f"No se pudo abrir la cámara. Error: {e}")
        
        finally:
            # 4. Cerrar la conexión (Equivalente a k4a_device_close)
            camara.close()
            print("Conexión cerrada de forma segura.")
    else:
        print("No se encontró ninguna Femto Bolt. Revisa el cable USB 3.0.")

if __name__ == "__main__":
    main()