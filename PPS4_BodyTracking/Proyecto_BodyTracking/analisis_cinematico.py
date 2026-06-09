import pandas as pd
import matplotlib.pyplot as plt

def graficar_trayectoria():
    # 1. Cargar el dataset que generaste
    try:
        df = pd.read_csv("datos_cinematicos.csv")
    except FileNotFoundError:
        print("Error: No se encontró el archivo CSV.")
        return

    # Opcional: Filtrar solo el cuerpo principal si detectó a más de una persona
    df = df[df["ID_Cuerpo"] == 0]

    # 2. Configurar el espacio 3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Extraer las coordenadas
    x = df["X(mm)"]
    y = df["Y(mm)"]
    z = df["Z(mm)"]

    # 3. Graficar la trayectoria continua
    ax.plot(x, y, z, label="Trayectoria (Pelvis)", color='blue', linewidth=2)

    # Marcar el punto de inicio (Verde) y el final (Rojo)
    ax.scatter(x.iloc[0], y.iloc[0], z.iloc[0], color='green', s=100, label='Inicio (t=0)')
    ax.scatter(x.iloc[-1], y.iloc[-1], z.iloc[-1], color='red', s=100, label='Fin')

    # 4. Etiquetas del sistema de referencia de la cámara
    # Nota: En Kinect, Z es la profundidad, Y es la altura (invertida), X es lateral
    ax.set_xlabel('Eje X (mm) - Lateral')
    ax.set_ylabel('Eje Y (mm) - Vertical')
    ax.set_zlabel('Eje Z (mm) - Profundidad')
    ax.set_title('Análisis Cinemático 3D de la Trayectoria')
    ax.legend()

    # Invertir el eje Y para que coincida con la gravedad visualmente 
    # (El origen de la Kinect está arriba)
    ax.invert_yaxis()

    # Mostrar la gráfica interactiva
    plt.show()

if __name__ == "__main__":
    graficar_trayectoria()