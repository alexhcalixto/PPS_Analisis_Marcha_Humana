import subprocess
import time
import csv
import os

def iniciar_tracking():
    ruta_ejecutable = r"test2.exe" 
    archivo_salida = "datos_cinematicos.csv"
    
    print("Iniciando motor de C++ desde Python...")
    
    proceso = subprocess.Popen(
        ruta_ejecutable,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    try:
        # Abrimos el archivo CSV para guardar el experimento
        with open(archivo_salida, mode='w', newline='') as file:
            writer = csv.writer(file)
            # Encabezados del archivo
            writer.writerow(["Tiempo(s)", "ID_Cuerpo", "X(mm)", "Y(mm)", "Z(mm)"])
            
            tiempo_inicio = time.time()
            print(f"\n[🔴 GRABANDO DATOS EN: {archivo_salida}]\nPresiona Ctrl+C para detener...\n")

            for linea in iter(proceso.stdout.readline, ''):
                linea = linea.strip()
                
                if linea.startswith("DATA:"):
                    # Extraer datos numéricos
                    datos = linea.replace("DATA:", "").split(",")
                    id_cuerpo = int(datos[0])
                    x, y, z = float(datos[1]), float(datos[2]), float(datos[3])
                    
                    # Calcular tiempo transcurrido (t)
                    t_actual = time.time() - tiempo_inicio
                    
                    # Escribir en el CSV y mostrar en consola
                    writer.writerow([round(t_actual, 3), id_cuerpo, x, y, z])
                    print(f"t = {t_actual:.2f}s | r = ({x}, {y}, {z}) mm")
                    
                elif linea:
                    print(f"[C++] {linea}")
                    
    except KeyboardInterrupt:
        print("\nDeteniendo el experimento...")
    finally:
        # 1. Matar el proceso principal
        proceso.terminate()
        # 2. Exorcismo forzado para asegurar que se suelte la cámara y se apague el IR
        subprocess.run(["taskkill", "/F", "/IM", "test.exe", "/T"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("Proceso C++ cerrado. Revisa el archivo CSV.")

if __name__ == "__main__":
    iniciar_tracking()