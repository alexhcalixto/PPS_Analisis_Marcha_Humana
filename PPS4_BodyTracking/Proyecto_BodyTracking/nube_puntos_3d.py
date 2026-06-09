import os
import numpy as np
import open3d as o3d
import pyk4a
from pyk4a import Config, PyK4A, ColorResolution, DepthMode

# 1. Asegurar que Python cargue el Wrapper de Orbbec
path = r"C:\Users\alex_\Desktop\PPS\PPS4_BodyTracking\Proyecto_BodyTracking"
os.add_dll_directory(path)

def capturar_escaneo_3d():
    # 2. Configurar la cámara para alta precisión
    # Usamos NFOV_UNBINNED para tener la máxima resolución láser
    config = Config(
        color_resolution=ColorResolution.RES_720P,
        depth_mode=DepthMode.NFOV_UNBINNED,
        synchronized_images_only=True
    )
    
    device = PyK4A(config)
    
    try:
        device.open()
        print("✅ Cámara abierta. Ajustando sensores...")
        
        # Tomamos 10 capturas vacías para que la cámara ajuste la exposición de luz
        for _ in range(10):
            device.get_capture()
            
        print("📸 Tomando fotografía espacial...")
        capture = device.get_capture()
        
        if capture.depth is not None:
            # 3. Transformación Física: De 2D a 3D
            # pyk4a aplica la matriz de calibración automáticamente
            puntos_3d = capture.depth_point_cloud.reshape((-1, 3))
            
            # (Opcional) Obtener el color de cada punto
            colores = capture.transformed_color[..., (2, 1, 0)].reshape((-1, 3)) / 255.0
            
            # 4. Crear el objeto de Nube de Puntos (Point Cloud) de Open3D
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(puntos_3d)
            pcd.colors = o3d.utility.Vector3dVector(colores)
            
            # Limpiar el ruido (puntos en 0,0,0 que no rebotaron el láser)
            pcd = pcd.remove_non_finite_points(remove_nan=True, remove_infinite=True)
            
            # La cámara tiene el eje Y y Z invertidos respecto a Open3D, los rotamos 180°
            pcd.transform([[1, 0, 0, 0], 
                           [0, -1, 0, 0], 
                           [0, 0, -1, 0], 
                           [0, 0, 0, 1]])

            print(f"🌟 ¡Escaneo exitoso! Nube generada con {len(pcd.points)} puntos.")
            print("Abriendo visor 3D...")
            print("-> Usa el CLIC IZQUIERDO para rotar.")
            print("-> Usa la RUEDA DEL MOUSE para hacer zoom.")
            print("-> Presiona ESC o cierra la ventana para terminar.")
            
            # 5. Renderizar el espacio interactivo
            o3d.visualization.draw_geometries([pcd], window_name="Escáner 3D - Femto Bolt")
            
    except Exception as e:
        print(f"❌ Error durante el escaneo: {e}")
    finally:
        device.close()
        print("Cámara apagada y puerto liberado.")

if __name__ == "__main__":
    capturar_escaneo_3d()