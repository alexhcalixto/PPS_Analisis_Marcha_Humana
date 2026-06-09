import open3d as o3d

def visualizar_nube():
    archivo_ply = "nube_espacial.ply"
    print(f"Cargando {archivo_ply}...")
    
    try:
        pcd = o3d.io.read_point_cloud(archivo_ply)
        
        if not pcd.has_points():
            print("El archivo está vacío o corrupto.")
            return

        # Rotar 180° en X para acomodar la gravedad visual
        pcd.transform([[1, 0, 0, 0], 
                       [0, -1, 0, 0], 
                       [0, 0, -1, 0], 
                       [0, 0, 0, 1]])

        print(f"¡Nube renderizada con {len(pcd.points)} puntos!")
        o3d.visualization.draw_geometries([pcd], window_name="Escáner 3D - Laboratorio de Física")
        
    except Exception as e:
        print(f"Error al visualizar: {e}")

if __name__ == "__main__":
    visualizar_nube()