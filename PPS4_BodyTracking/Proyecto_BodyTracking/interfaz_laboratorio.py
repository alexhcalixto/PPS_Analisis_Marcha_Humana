import open3d as o3d
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt

class DashboardLaboratorio:
    def __init__(self, root):
        self.root = root
        self.root.title("PPS Lab - Panel de Control 3D")
        self.root.geometry("400x450")
        self.root.configure(padx=20, pady=20)
        
        # Archivo de datos
        self.archivo_ply = "nube_espacial.ply"
        self.num_puntos = 0
        
        self.crear_interfaz()
        self.analizar_datos_silenciosamente()

    def crear_interfaz(self):
        # Título
        ttk.Label(self.root, text="Práctica Profesional Supervisada", font=("Helvetica", 14, "bold")).pack(pady=(0, 5))
        ttk.Label(self.root, text="Visualizador de mapas de profundidad", font=("Helvetica", 10)).pack(pady=(0, 20))
        
        # Marco de Información
        frame_info = ttk.LabelFrame(self.root, text="Parámetros del Sistema")
        frame_info.pack(fill="x", pady=10, ipady=10)
        
        ttk.Label(frame_info, text="Hardware: Orbbec Femto Bolt").pack(anchor="w", padx=10, pady=2)
       # ttk.Label(frame_info, text="Modelo: Estenopeico (Pinhole)").pack(anchor="w", padx=10, pady=2)
        ttk.Label(frame_info, text="Resolución IR: NFOV_UNBINNED").pack(anchor="w", padx=10, pady=2)
        
        self.lbl_puntos = ttk.Label(frame_info, text="Vectores Espaciales (N): Calculando...", font=("Helvetica", 10, "bold"), foreground="blue")
        self.lbl_puntos.pack(anchor="w", padx=10, pady=10)

        # Botón Principal de Acción
        btn_visualizar = tk.Button(
            self.root, 
            text="ABRIR ENTORNO 3D", 
            font=("Helvetica", 12, "bold"), 
            bg="#0052cc", 
            fg="white", 
            command=self.lanzar_visualizador
        )
        btn_visualizar.pack(fill="x", pady=20, ipady=10)

    def analizar_datos_silenciosamente(self):
        # Leemos el archivo solo para saber cuántos puntos hay y mostrarlo en la UI
        try:
            pcd = o3d.io.read_point_cloud(self.archivo_ply)
            self.num_puntos = len(pcd.points)
            self.lbl_puntos.config(text=f"Vectores Espaciales (N): {self.num_puntos:,}")
        except Exception:
            self.lbl_puntos.config(text="Vectores Espaciales (N): Archivo no encontrado", foreground="red")

    def lanzar_visualizador(self):
        # ¡ESTE ES EL CÓDIGO QUE SABEMOS QUE FUNCIONA EN TU PC!
        try:
            print("Cargando motor 3D clásico...")
            pcd = o3d.io.read_point_cloud(self.archivo_ply)
            
            if not pcd.has_points():
                messagebox.showerror("Error", "La nube de puntos está vacía.")
                return

            # 1. Rotar gravedad
            pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
            
            # ... código anterior (rotar gravedad) ...

            # 2. INYECTAR FOTONES TÉRMICOS (Mapa de Calor basado en Z)
            # Extraemos los puntos matemáticos a una matriz de NumPy
            puntos = np.asarray(pcd.points)
            
            # Aislamos el eje Z (la profundidad respecto a la cámara)
            z = puntos[:, 2]
            
            # Normalizamos Z para que vaya de 0.0 a 1.0
            z_norm = (z - z.min()) / (z.max() - z.min())
            
            # Invertimos el array para que lo cercano (menor Z) sea cálido (rojo) 
            # y lo lejano (mayor Z) sea frío (azul)
            z_norm = 1.0 - z_norm
            
            # Aplicamos el mapa de color 'jet' (puedes usar 'viridis', 'plasma' o 'inferno')
            cmap = plt.get_cmap("jet")
            
            # Mapeamos los valores a RGB (descartamos la columna de transparencia Alpha)
            colores = cmap(z_norm)[:, :3] 
            
            # Asignamos los nuevos colores térmicos a la nube de puntos
            pcd.colors = o3d.utility.Vector3dVector(colores)
            
            # ... código siguiente (crear sistema de referencia) ...
            
            # 3. Crear Sistema de Referencia (Ejes)
            ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=500.0, origin=[0, 0, 0])
            
            # 4. Lanzar renderizado
            o3d.visualization.draw_geometries(
                [pcd, ejes], 
                window_name="Simulador Espacial - PPS",
                width=1000, 
                height=800
            )
        except Exception as e:
            messagebox.showerror("Error de Renderizado", f"No se pudo abrir el entorno 3D:\n{e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = DashboardLaboratorio(root)
    root.mainloop()