import subprocess
import time

def iniciar_tracking():
    # Ruta al ejecutable que compilaste en C++
    ruta_ejecutable = r"test2.exe" 
    
    print("Iniciando motor de C++ desde Python...")
    
    # Abrimos el subproceso conectando la salida estándar (stdout)
    proceso = subprocess.Popen(
        ruta_ejecutable,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 # Lectura línea por línea
    )

    try:
        # Leemos la salida en tiempo real
        for linea in iter(proceso.stdout.readline, ''):
            linea = linea.strip()
            
            if linea.startswith("DATA:"):
                # Extraemos y limpiamos los datos
                datos = linea.replace("DATA:", "").split(",")
                id_cuerpo = int(datos[0])
                x = float(datos[1])
                y = float(datos[2])
                z = float(datos[3])
                
                # ¡Aquí ya tienes tus vectores listos para trabajar en Python!
                print(f"Vector Posición [Cuerpo {id_cuerpo}]: r = ({x}, {y}, {z}) mm")
                
            elif linea:
                # Imprimir otros mensajes del sistema (como "INICIANDO TRACKING")
                print(f"[C++] {linea}")
                
    except KeyboardInterrupt:
        print("\nDeteniendo captura...")
    finally:
        proceso.terminate()
        print("Proceso C++ cerrado correctamente.")

if __name__ == "__main__":
    iniciar_tracking()