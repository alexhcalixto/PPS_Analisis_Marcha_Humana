"""
femtobolt_gui3.py  v6  -  GUI con Body Tracking integrado

Pestañas:
  Color  ·  Profundidad  ·  Nube 3D (+esqueleto)  ·  Body Tracking (vista 2D+tabla)  ·  IMU

Body Tracking detecta los 32 joints del cuerpo humano usando el SDK de
Microsoft. Por GPU AMD se usa DirectML por defecto.

Requiere:
    pip install PyQt5 numpy opencv-python PyOpenGL
"""

import sys
import os
import struct
import subprocess
import time
from collections import deque
from datetime import datetime
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QSlider, QComboBox, QGroupBox,
    QCheckBox, QSizePolicy, QFrame, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor, QPainter, QPen

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from OpenGL.GL import (
        glClearColor, glClear, glEnable, glBegin, glEnd,
        glVertex3f, glColor3ub, glPointSize, glLineWidth,
        glMatrixMode, glLoadIdentity, glTranslatef, glRotatef, glViewport,
        GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST,
        GL_PROJECTION, GL_MODELVIEW, GL_POINTS, GL_LINES,
    )
    from OpenGL.GLU import gluPerspective
    from PyQt5.QtOpenGL import QGLWidget
    HAS_GL = True
except ImportError:
    HAS_GL = False


# ════════════════════════════════════════════════════════════════════════════
#   CONSTANTES DEL ESQUELETO K4ABT
# ════════════════════════════════════════════════════════════════════════════
JOINT_NAMES = [
    "PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "NECK",
    "CLAVICLE_LEFT", "SHOULDER_LEFT", "ELBOW_LEFT", "WRIST_LEFT",
    "HAND_LEFT", "HANDTIP_LEFT", "THUMB_LEFT",
    "CLAVICLE_RIGHT", "SHOULDER_RIGHT", "ELBOW_RIGHT", "WRIST_RIGHT",
    "HAND_RIGHT", "HANDTIP_RIGHT", "THUMB_RIGHT",
    "HIP_LEFT", "KNEE_LEFT", "ANKLE_LEFT", "FOOT_LEFT",
    "HIP_RIGHT", "KNEE_RIGHT", "ANKLE_RIGHT", "FOOT_RIGHT",
    "HEAD", "NOSE", "EYE_LEFT", "EAR_LEFT", "EYE_RIGHT", "EAR_RIGHT"
]

# Conexiones entre joints (huesos del esqueleto)
BONES = [
    (0,1), (1,2), (2,3), (3,26),         # columna y cabeza
    (26,27), (27,28), (28,29), (27,30), (30,31),  # cara
    (2,4), (4,5), (5,6), (6,7), (7,8), (8,9), (8,10),  # brazo izq
    (2,11), (11,12), (12,13), (13,14), (14,15), (15,16), (15,17),  # brazo der
    (0,18), (18,19), (19,20), (20,21),   # pierna izq
    (0,22), (22,23), (23,24), (24,25),   # pierna der
]

CONFIDENCE_NAMES = ["NONE", "LOW", "MEDIUM", "HIGH"]
CONFIDENCE_COLORS = [
    (100, 100, 100),   # NONE - gris
    (255, 100, 100),   # LOW - rojo
    (255, 200, 80),    # MEDIUM - ambar
    (80,  255, 130),   # HIGH - verde
]


# ════════════════════════════════════════════════════════════════════════════
#   PARSER DEL PAYLOAD DE ESQUELETO
# ════════════════════════════════════════════════════════════════════════════
def parse_skeleton_payload(payload):
    """Devuelve una lista de cuerpos. Cada cuerpo es un dict con:
       'id' (int), 'joints' (lista de 32 dicts con x,y,z,u,v,conf)."""
    if len(payload) < 1:
        return []
    n_bodies = payload[0]
    off = 1
    JOINT_SIZE = 3*4 + 2*4 + 1  # 12 + 8 + 1 = 21
    BODY_SIZE  = 4 + 32 * JOINT_SIZE
    bodies = []
    for b in range(n_bodies):
        if off + BODY_SIZE > len(payload): break
        body_id = struct.unpack_from('<I', payload, off)[0]
        off += 4
        joints = []
        for j in range(32):
            x, y, z, u, v = struct.unpack_from('<fffff', payload, off)
            off += 20
            conf = payload[off]; off += 1
            joints.append({
                'name': JOINT_NAMES[j],
                'x_mm': x, 'y_mm': y, 'z_mm': z,
                'u_2d': u, 'v_2d': v,
                'conf': conf,
            })
        bodies.append({'id': body_id, 'joints': joints})
    return bodies


# ════════════════════════════════════════════════════════════════════════════
#   HILO LECTOR
# ════════════════════════════════════════════════════════════════════════════
class ReaderThread(QThread):
    sig_color    = pyqtSignal(bytes)
    sig_depth    = pyqtSignal(int, int, bytes)
    sig_cloud    = pyqtSignal(bytes)
    sig_skeleton = pyqtSignal(int, int, bytes)   # color_w, color_h, payload
    sig_imu      = pyqtSignal(float, float, float, float, float, float, float)
    sig_status   = pyqtSignal(str)
    sig_error    = pyqtSignal(str)

    def __init__(self, process):
        super().__init__()
        self.process = process
        self._stop = False

    def stop(self): self._stop = True

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n and not self._stop:
            chunk = self.process.stdout.read(n - len(buf))
            if not chunk: return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == n else None

    def run(self):
        sync = bytearray()
        while not self._stop:
            try:
                while len(sync) < 4 and not self._stop:
                    b = self.process.stdout.read(1)
                    if not b: return
                    sync.extend(b)
                if bytes(sync[:4]) != b'FRMB':
                    sync = sync[1:]; continue

                rest = self._read_exact(12)
                if rest is None: return

                tag   = chr(rest[0])
                w_lo  = struct.unpack_from('<H', rest, 2)[0]
                w_hi  = struct.unpack_from('<H', rest, 4)[0]
                psize = struct.unpack_from('<I', rest, 6)[0]

                if psize > 100 * 1024 * 1024:
                    sync = bytearray(); continue

                payload = self._read_exact(psize) if psize > 0 else b''
                if payload is None: return
                sync = bytearray()

                if tag == 'C':
                    self.sig_color.emit(payload)
                elif tag == 'D':
                    if len(payload) == w_lo * w_hi * 2:
                        self.sig_depth.emit(w_lo, w_hi, payload)
                elif tag == 'P':
                    n_pts = w_lo | (w_hi << 16)
                    if len(payload) == n_pts * 15:
                        self.sig_cloud.emit(payload)
                elif tag == 'S':
                    self.sig_skeleton.emit(w_lo, w_hi, payload)
                elif tag == 'T':
                    line = payload.decode('utf-8', errors='replace')
                    if line.startswith('IMU:'):
                        vals = line[4:].split(':')
                        if len(vals) == 7:
                            try: self.sig_imu.emit(*[float(v) for v in vals])
                            except: pass
                    elif line.startswith('STATUS:'):
                        self.sig_status.emit(line[7:])
                    elif line.startswith('ERROR:'):
                        self.sig_error.emit(line[6:])
            except Exception:
                sync = bytearray(); continue


# ════════════════════════════════════════════════════════════════════════════
#   PREVIEW REUTILIZABLE
# ════════════════════════════════════════════════════════════════════════════
class PreviewLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setText("Sin señal"); self.setFont(QFont("Segoe UI", 12))
        self.setStyleSheet(
            "background-color: #0f0f1a; color: #555577;"
            "border-radius: 8px; border: 1px solid #222244;"
        )
    def set_pixmap_scaled(self, pix):
        self.setPixmap(pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA COLOR
# ════════════════════════════════════════════════════════════════════════════
class ColorTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8)
        self.preview = PreviewLabel()
        layout.addWidget(self.preview)
        self.lbl_info = QLabel("–"); self.lbl_info.setAlignment(Qt.AlignCenter)
        self.lbl_info.setStyleSheet("color: #8888aa; font-size: 11px;")
        layout.addWidget(self.lbl_info)
        self.frame_count = 0
        self.frame_times = deque(maxlen=30)

    def update_frame(self, jpeg_bytes):
        self.frame_count += 1
        if HAS_CV2:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None: return
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w*3, QImage.Format_RGB888)
        else:
            qimg = QImage()
            if not qimg.loadFromData(jpeg_bytes, "JPG"): return
            w, h = qimg.width(), qimg.height()
        self.preview.set_pixmap_scaled(QPixmap.fromImage(qimg))
        now = time.time(); self.frame_times.append(now)
        fps = 0
        if len(self.frame_times) >= 2:
            dt = self.frame_times[-1] - self.frame_times[0]
            fps = (len(self.frame_times)-1) / dt if dt > 0 else 0
        kb = len(jpeg_bytes) / 1024
        self.lbl_info.setText(f"{w}×{h} | Frame #{self.frame_count} | {fps:.1f} FPS | {kb:.1f} KB")


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA PROFUNDIDAD
# ════════════════════════════════════════════════════════════════════════════
class DepthTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8)
        self.preview = PreviewLabel()
        layout.addWidget(self.preview)
        info = QHBoxLayout()
        self.lbl_min = QLabel("Min: –"); self.lbl_max = QLabel("Max: –"); self.lbl_mean = QLabel("Media: –")
        for l in [self.lbl_min, self.lbl_max, self.lbl_mean]:
            l.setStyleSheet("color: #8888aa; font-size: 11px;"); l.setAlignment(Qt.AlignCenter)
            info.addWidget(l)
        layout.addLayout(info)
        leg = QLabel("Azul = lejos  ·  Rojo = cerca"); leg.setAlignment(Qt.AlignCenter)
        leg.setStyleSheet("color: #6666aa; font-size: 10px;")
        layout.addWidget(leg)

    def update_frame(self, w, h, data):
        arr = np.frombuffer(data, dtype=np.uint16).reshape(h, w)
        valid = arr[arr > 0]
        if len(valid) == 0: return
        d_min, d_max, d_mean = valid.min(), valid.max(), valid.mean()
        norm = np.zeros_like(arr, dtype=np.uint8); mask = arr > 0
        if d_max > d_min:
            norm[mask] = 255 - ((arr[mask].astype(np.float32) - d_min) / (d_max - d_min) * 255).astype(np.uint8)
        if HAS_CV2:
            colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
            rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w*3, QImage.Format_RGB888)
        else:
            qimg = QImage(norm.tobytes(), w, h, w, QImage.Format_Grayscale8)
        self.preview.set_pixmap_scaled(QPixmap.fromImage(qimg))
        self.lbl_min.setText(f"Min: {d_min} mm")
        self.lbl_max.setText(f"Max: {d_max} mm")
        self.lbl_mean.setText(f"Media: {d_mean:.0f} mm")


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA IMU
# ════════════════════════════════════════════════════════════════════════════
class IMUTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(16,16,16,16); layout.setSpacing(12)
        sv  = "color: #e0e0ff; font-size: 18px; font-weight: bold;"
        sl  = "color: #8888aa; font-size: 11px;"
        su  = "color: #6666aa; font-size: 11px;"
        gss = ("QGroupBox { color: #aaaacc; border: 1px solid #333355;"
               " border-radius: 6px; margin-top: 6px; padding: 6px; }"
               "QGroupBox::title { subcontrol-origin: margin; left: 8px; }")
        def row(title, unit):
            box = QGroupBox(title); box.setStyleSheet(gss)
            r = QHBoxLayout(box); lbls = []
            for ax in ["X","Y","Z"]:
                col = QVBoxLayout()
                a = QLabel(ax); a.setStyleSheet(sl); a.setAlignment(Qt.AlignCenter)
                v = QLabel("–"); v.setStyleSheet(sv); v.setAlignment(Qt.AlignCenter)
                u = QLabel(unit); u.setStyleSheet(su); u.setAlignment(Qt.AlignCenter)
                col.addWidget(a); col.addWidget(v); col.addWidget(u); r.addLayout(col); lbls.append(v)
            return box, lbls
        tbox = QGroupBox("Temperatura interna"); tbox.setStyleSheet(gss)
        tl = QHBoxLayout(tbox)
        self.lbl_temp = QLabel("–"); self.lbl_temp.setStyleSheet(sv); self.lbl_temp.setAlignment(Qt.AlignCenter)
        tl.addWidget(self.lbl_temp); tl.addWidget(QLabel("°C"))
        layout.addWidget(tbox)
        ab, self.acc_lbls = row("Acelerómetro", "m/s²")
        gb, self.gyr_lbls = row("Giroscopio", "rad/s")
        layout.addWidget(ab); layout.addWidget(gb); layout.addStretch()
        self.lbl_count = QLabel("Muestras: 0"); self.lbl_count.setAlignment(Qt.AlignRight)
        self.lbl_count.setStyleSheet("color: #555577; font-size: 10px;")
        layout.addWidget(self.lbl_count)
        self.count = 0

    def update_imu(self, t, ax, ay, az, gx, gy, gz):
        self.count += 1
        self.lbl_temp.setText(f"{t:.2f}")
        for l, v in zip(self.acc_lbls, [ax,ay,az]): l.setText(f"{v:.4f}")
        for l, v in zip(self.gyr_lbls, [gx,gy,gz]): l.setText(f"{v:.4f}")
        self.lbl_count.setText(f"Muestras: {self.count}")


# ════════════════════════════════════════════════════════════════════════════
#   VISOR 3D con superposicion de esqueleto
# ════════════════════════════════════════════════════════════════════════════
if HAS_GL:
    class CloudViewer(QGLWidget):
        def __init__(self):
            super().__init__()
            self.setMinimumSize(640, 360)
            self.points = None; self.colors = None
            self.bodies = []        # lista de cuerpos con joints 3D
            self.rot_x = -20.0; self.rot_y = 30.0
            self.zoom = 3.0; self.pan_x = 0.0; self.pan_y = 0.0
            self.last_mouse = None; self.mouse_btn = None

        def set_cloud(self, xyz_mm, rgb):
            self.points = xyz_mm.astype(np.float32) / 1000.0
            self.colors = rgb
            self.update()

        def set_skeleton(self, bodies):
            self.bodies = bodies
            self.update()

        def initializeGL(self):
            glClearColor(0.06, 0.06, 0.10, 1.0)
            glEnable(GL_DEPTH_TEST)
            glPointSize(2.0)

        def resizeGL(self, w, h):
            glViewport(0, 0, w, h)
            glMatrixMode(GL_PROJECTION); glLoadIdentity()
            gluPerspective(45.0, float(w)/max(h,1), 0.1, 100.0)
            glMatrixMode(GL_MODELVIEW)

        def paintGL(self):
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glLoadIdentity()
            glTranslatef(self.pan_x, self.pan_y, -self.zoom)
            glRotatef(self.rot_x, 1, 0, 0)
            glRotatef(self.rot_y, 0, 1, 0)

            # Ejes
            glLineWidth(1.5)
            glBegin(GL_LINES)
            glColor3ub(255,80,80); glVertex3f(0,0,0); glVertex3f(1,0,0)
            glColor3ub(80,255,80); glVertex3f(0,0,0); glVertex3f(0,1,0)
            glColor3ub(80,80,255); glVertex3f(0,0,0); glVertex3f(0,0,1)
            glEnd()

            # Nube
            if self.points is not None and len(self.points) > 0:
                glBegin(GL_POINTS)
                for i in range(len(self.points)):
                    c = self.colors[i]
                    glColor3ub(int(c[0]), int(c[1]), int(c[2]))
                    p = self.points[i]
                    glVertex3f(p[0], -p[1], -p[2])
                glEnd()

            # Esqueletos
            if self.bodies:
                glLineWidth(3.0)
                for body in self.bodies:
                    joints = body['joints']
                    # Huesos (lineas)
                    glBegin(GL_LINES)
                    for a, b in BONES:
                        ja, jb = joints[a], joints[b]
                        if ja['conf'] == 0 or jb['conf'] == 0: continue
                        glColor3ub(255, 255, 255)
                        glVertex3f(ja['x_mm']/1000, -ja['y_mm']/1000, -ja['z_mm']/1000)
                        glVertex3f(jb['x_mm']/1000, -jb['y_mm']/1000, -jb['z_mm']/1000)
                    glEnd()
                    # Joints (puntos coloreados por confianza)
                    glPointSize(8.0)
                    glBegin(GL_POINTS)
                    for j in joints:
                        if j['conf'] == 0: continue
                        col = CONFIDENCE_COLORS[j['conf']]
                        glColor3ub(*col)
                        glVertex3f(j['x_mm']/1000, -j['y_mm']/1000, -j['z_mm']/1000)
                    glEnd()
                    glPointSize(2.0)

        def mousePressEvent(self, e):
            self.last_mouse = (e.x(), e.y()); self.mouse_btn = e.button()
        def mouseMoveEvent(self, e):
            if self.last_mouse is None: return
            dx = e.x() - self.last_mouse[0]; dy = e.y() - self.last_mouse[1]
            if self.mouse_btn == Qt.LeftButton:
                self.rot_y += dx * 0.4; self.rot_x += dy * 0.4
            elif self.mouse_btn == Qt.RightButton:
                self.pan_x += dx * 0.005; self.pan_y -= dy * 0.005
            self.last_mouse = (e.x(), e.y()); self.update()
        def wheelEvent(self, e):
            d = e.angleDelta().y() / 120.0
            self.zoom *= (0.9 ** d)
            self.zoom = max(0.2, min(self.zoom, 50.0)); self.update()
        def reset_view(self):
            self.rot_x = -20.0; self.rot_y = 30.0
            self.zoom = 3.0; self.pan_x = 0.0; self.pan_y = 0.0
            self.update()


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA NUBE 3D
# ════════════════════════════════════════════════════════════════════════════
class CloudTab(QWidget):
    sig_save_ply = pyqtSignal()
    sig_toggle   = pyqtSignal(bool)
    sig_stride   = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(8)

        if HAS_GL:
            self.viewer = CloudViewer()
            layout.addWidget(self.viewer, 1)
        else:
            w = QLabel("PyOpenGL no instalado.\n\npip install PyOpenGL"); w.setAlignment(Qt.AlignCenter)
            w.setStyleSheet("color:#aaaacc; font-size:14px; padding:60px;")
            layout.addWidget(w, 1); self.viewer = None

        ctrl = QHBoxLayout()
        self.chk_stream = QCheckBox("Visualizar en vivo")
        self.chk_stream.toggled.connect(self.sig_toggle.emit)
        ctrl.addWidget(self.chk_stream)
        ctrl.addWidget(QLabel("Submuestreo:"))
        self.cmb_stride = QComboBox()
        self.cmb_stride.addItems(["1 (denso)", "2", "4 (rapido)", "8 (muy rapido)"])
        self.cmb_stride.setCurrentIndex(2)
        self.cmb_stride.currentIndexChanged.connect(self._on_stride)
        ctrl.addWidget(self.cmb_stride)
        ctrl.addStretch()
        self.btn_reset = QPushButton("Resetear vista")
        self.btn_reset.clicked.connect(lambda: self.viewer.reset_view() if self.viewer else None)
        ctrl.addWidget(self.btn_reset)
        self.btn_save = QPushButton("Guardar PLY")
        self.btn_save.setStyleSheet(
            "QPushButton { background:#22aa66; color:white; border-radius:4px; padding:6px 12px; }"
            "QPushButton:hover { background:#1a8850; }"
        )
        self.btn_save.clicked.connect(self.sig_save_ply.emit); ctrl.addWidget(self.btn_save)
        layout.addLayout(ctrl)

        self.lbl_stats = QLabel("–"); self.lbl_stats.setAlignment(Qt.AlignCenter)
        self.lbl_stats.setStyleSheet("color:#8888aa; font-size:11px;")
        layout.addWidget(self.lbl_stats)

        self.cloud_count = 0
        self.cloud_times = deque(maxlen=20)

    def _on_stride(self, idx):
        m = {0:1, 1:2, 2:4, 3:8}; self.sig_stride.emit(m.get(idx, 4))

    def update_cloud(self, payload):
        n = len(payload) // 15
        if n == 0: return
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(n, 15)
        xyz = np.frombuffer(arr[:, :12].tobytes(), dtype=np.float32).reshape(n, 3)
        rgb = arr[:, 12:15].copy()
        if self.viewer: self.viewer.set_cloud(xyz, rgb)
        self.cloud_count += 1
        self.cloud_times.append(time.time())
        fps = 0
        if len(self.cloud_times) >= 2:
            dt = self.cloud_times[-1] - self.cloud_times[0]
            fps = (len(self.cloud_times)-1) / dt if dt > 0 else 0
        self.lbl_stats.setText(f"{n:,} puntos | {fps:.1f} FPS | Click izq: rotar · Click der: panear · Rueda: zoom")

    def update_skeleton(self, bodies):
        if self.viewer:
            self.viewer.set_skeleton(bodies)


# ════════════════════════════════════════════════════════════════════════════
#   WIDGET: imagen de color + esqueleto 2D dibujado encima
# ════════════════════════════════════════════════════════════════════════════
class SkeletonOverlay(QLabel):
    """Dibuja la imagen de color con esqueleto superpuesto."""
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            "background-color: #0f0f1a; color: #555577;"
            "border-radius: 8px; border: 1px solid #222244;"
        )
        self.setText("Activa Body Tracking para ver el esqueleto")
        self.setFont(QFont("Segoe UI", 12))
        self.last_image = None    # QImage del frame mas reciente
        self.bodies = []

    def set_image(self, qimg):
        self.last_image = qimg
        self._redraw()

    def set_bodies(self, bodies):
        self.bodies = bodies
        self._redraw()

    def _redraw(self):
        if self.last_image is None: return
        # Trabajar sobre copia para no modificar la original
        img = self.last_image.copy()
        painter = QPainter(img)
        try:
            for body in self.bodies:
                joints = body['joints']
                # Huesos
                for a, b in BONES:
                    ja, jb = joints[a], joints[b]
                    if ja['conf'] == 0 or jb['conf'] == 0: continue
                    if ja['u_2d'] < 0 or jb['u_2d'] < 0:  continue
                    pen = QPen(QColor(80, 255, 200), 3)
                    painter.setPen(pen)
                    painter.drawLine(int(ja['u_2d']), int(ja['v_2d']),
                                     int(jb['u_2d']), int(jb['v_2d']))
                # Joints
                for j in joints:
                    if j['conf'] == 0 or j['u_2d'] < 0: continue
                    col = CONFIDENCE_COLORS[j['conf']]
                    painter.setPen(QPen(QColor(*col), 2))
                    painter.setBrush(QColor(*col))
                    painter.drawEllipse(int(j['u_2d']) - 4, int(j['v_2d']) - 4, 8, 8)
        finally:
            painter.end()
        pix = QPixmap.fromImage(img)
        self.setPixmap(pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA BODY TRACKING (overlay 2D + tabla de joints)
# ════════════════════════════════════════════════════════════════════════════
class BodyTrackingTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal)

        # Izquierda: overlay
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        self.overlay = SkeletonOverlay()
        ll.addWidget(self.overlay)
        self.lbl_stats = QLabel("–"); self.lbl_stats.setAlignment(Qt.AlignCenter)
        self.lbl_stats.setStyleSheet("color:#8888aa; font-size:11px;")
        ll.addWidget(self.lbl_stats)
        splitter.addWidget(left)

        # Derecha: tabla
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
        ttl = QLabel("Joints del primer cuerpo detectado")
        ttl.setStyleSheet("color:#aaaacc; font-size:12px; padding: 4px;")
        rl.addWidget(ttl)
        self.table = QTableWidget(32, 5)
        self.table.setHorizontalHeaderLabels(["Joint", "X (mm)", "Y (mm)", "Z (mm)", "Conf."])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for i in range(1, 5):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet(
            "QTableWidget { background-color: #15152a; color: #ccccdd; gridline-color: #2a2a44; }"
            "QHeaderView::section { background-color: #1a1a2e; color: #aaaacc; padding: 4px; border: none; }"
        )
        for r in range(32):
            self.table.setItem(r, 0, QTableWidgetItem(JOINT_NAMES[r]))
            for c in range(1, 5):
                self.table.setItem(r, c, QTableWidgetItem("–"))
        rl.addWidget(self.table)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self.bt_count = 0
        self.bt_times = deque(maxlen=20)

    def update_color(self, jpeg_bytes):
        if HAS_CV2:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None: return
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w*3, QImage.Format_RGB888).copy()
            self.overlay.set_image(qimg)

    def update_skeleton(self, bodies):
        self.bt_count += 1
        self.bt_times.append(time.time())
        fps = 0
        if len(self.bt_times) >= 2:
            dt = self.bt_times[-1] - self.bt_times[0]
            fps = (len(self.bt_times)-1) / dt if dt > 0 else 0

        self.overlay.set_bodies(bodies)
        n = len(bodies)
        self.lbl_stats.setText(f"Personas: {n} | Tracking FPS: {fps:.1f}")

        # Llenar tabla con el primer cuerpo
        if n > 0:
            joints = bodies[0]['joints']
            for r, j in enumerate(joints):
                self.table.item(r, 1).setText(f"{j['x_mm']:.1f}")
                self.table.item(r, 2).setText(f"{j['y_mm']:.1f}")
                self.table.item(r, 3).setText(f"{j['z_mm']:.1f}")
                conf_name = CONFIDENCE_NAMES[j['conf']]
                conf_item = self.table.item(r, 4)
                conf_item.setText(conf_name)
                col = CONFIDENCE_COLORS[j['conf']]
                conf_item.setForeground(QColor(*col))
        else:
            for r in range(32):
                for c in range(1, 5):
                    self.table.item(r, c).setText("–")


# ════════════════════════════════════════════════════════════════════════════
#   PANEL DE CONTROL
# ════════════════════════════════════════════════════════════════════════════
class ControlPanel(QWidget):
    cmd_start    = pyqtSignal(int, int)
    cmd_stop     = pyqtSignal()
    cmd_exposure = pyqtSignal(int)
    cmd_gain     = pyqtSignal(int)
    cmd_quality  = pyqtSignal(int)
    cmd_record   = pyqtSignal(bool)
    cmd_snapshot = pyqtSignal()
    cmd_bt       = pyqtSignal(bool)
    cmd_bt_backend = pyqtSignal(int)
    cmd_bt_csv   = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setFixedWidth(250)
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(8)

        title = QLabel("Femto Bolt"); title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #ccccff;"); layout.addWidget(title)
        sub = QLabel("Panel de control"); sub.setStyleSheet("color: #666688; font-size: 11px;")
        layout.addWidget(sub)
        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color: #333355;")
        layout.addWidget(sep)

        rb = QGroupBox("Resolución"); rb.setStyleSheet(self._gs())
        QVBoxLayout(rb).addWidget(self._mk_combo("cmb_res", ["720p","1080p","1440p","2160p (4K)"], 0))
        layout.addWidget(rb)
        fb = QGroupBox("FPS"); fb.setStyleSheet(self._gs())
        QVBoxLayout(fb).addWidget(self._mk_combo("cmb_fps", ["5 FPS","15 FPS","30 FPS"], 1))
        layout.addWidget(fb)

        self.btn_start = QPushButton("  Encender cámara"); self.btn_start.setCheckable(True)
        self.btn_start.setStyleSheet(self._bs("#22aa66", "#1a8850"))
        self.btn_start.clicked.connect(self._on_start_stop)
        layout.addWidget(self.btn_start)

        rec_row = QHBoxLayout()
        self.btn_rec = QPushButton("● REC"); self.btn_rec.setCheckable(True)
        self.btn_rec.setStyleSheet(self._bs("#cc5544", "#aa3322"))
        self.btn_rec.setEnabled(False)
        self.btn_rec.clicked.connect(self._on_rec)
        rec_row.addWidget(self.btn_rec)
        self.btn_snap = QPushButton("Captura")
        self.btn_snap.setStyleSheet(self._bs("#5577cc", "#3344aa"))
        self.btn_snap.setEnabled(False)
        self.btn_snap.clicked.connect(self.cmd_snapshot.emit)
        rec_row.addWidget(self.btn_snap)
        layout.addLayout(rec_row)

        sep2 = QFrame(); sep2.setFrameShape(QFrame.HLine); sep2.setStyleSheet("color: #333355;")
        layout.addWidget(sep2)

        # Body Tracking
        bt_box = QGroupBox("Body Tracking"); bt_box.setStyleSheet(self._gs())
        bl = QVBoxLayout(bt_box)
        self.chk_bt = QCheckBox("Activar"); self.chk_bt.setEnabled(False)
        self.chk_bt.toggled.connect(self.cmd_bt.emit)
        bl.addWidget(self.chk_bt)
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItems(["CUDA (NVIDIA)", "DirectML (AMD/Intel)", "CPU (lento)", "TensorRT"])
        self.cmb_backend.setCurrentIndex(1)
        self.cmb_backend.currentIndexChanged.connect(self.cmd_bt_backend.emit)
        bl.addWidget(self.cmb_backend)
        self.btn_bt_csv = QPushButton("● Grabar CSV"); self.btn_bt_csv.setCheckable(True)
        self.btn_bt_csv.setEnabled(False)
        self.btn_bt_csv.setStyleSheet(self._bs("#cc7744", "#aa5522"))
        self.btn_bt_csv.clicked.connect(self._on_bt_csv)
        bl.addWidget(self.btn_bt_csv)
        layout.addWidget(bt_box)

        sep3 = QFrame(); sep3.setFrameShape(QFrame.HLine); sep3.setStyleSheet("color: #333355;")
        layout.addWidget(sep3)

        # Exposicion
        eb = QGroupBox("Exposición"); eb.setStyleSheet(self._gs())
        el = QVBoxLayout(eb)
        self.chk_auto_exp = QCheckBox("Auto"); self.chk_auto_exp.setChecked(True)
        self.chk_auto_exp.stateChanged.connect(self._on_exp_auto); el.addWidget(self.chk_auto_exp)
        self.sld_exp = QSlider(Qt.Horizontal); self.sld_exp.setRange(488, 200000)
        self.sld_exp.setValue(15000); self.sld_exp.setEnabled(False)
        self.sld_exp.valueChanged.connect(self._on_exp_changed); el.addWidget(self.sld_exp)
        self.lbl_exp_val = QLabel("Auto"); self.lbl_exp_val.setStyleSheet("color:#8888aa; font-size:10px;")
        el.addWidget(self.lbl_exp_val); layout.addWidget(eb)

        # Ganancia
        gb = QGroupBox("Ganancia"); gb.setStyleSheet(self._gs())
        gl = QVBoxLayout(gb)
        self.chk_auto_gain = QCheckBox("Auto"); self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.stateChanged.connect(self._on_gain_auto); gl.addWidget(self.chk_auto_gain)
        self.sld_gain = QSlider(Qt.Horizontal); self.sld_gain.setRange(0, 255)
        self.sld_gain.setValue(128); self.sld_gain.setEnabled(False)
        self.sld_gain.valueChanged.connect(self._on_gain_changed); gl.addWidget(self.sld_gain)
        self.lbl_gain_val = QLabel("Auto"); self.lbl_gain_val.setStyleSheet("color:#8888aa; font-size:10px;")
        gl.addWidget(self.lbl_gain_val); layout.addWidget(gb)

        # Calidad JPEG
        qb = QGroupBox("Calidad JPEG"); qb.setStyleSheet(self._gs())
        ql = QVBoxLayout(qb)
        self.sld_qual = QSlider(Qt.Horizontal); self.sld_qual.setRange(10, 100); self.sld_qual.setValue(75)
        self.sld_qual.valueChanged.connect(self._on_qual_changed); ql.addWidget(self.sld_qual)
        self.lbl_qual_val = QLabel("75 %"); self.lbl_qual_val.setStyleSheet("color:#8888aa; font-size:10px;")
        ql.addWidget(self.lbl_qual_val); layout.addWidget(qb)

        layout.addStretch()
        self.lbl_estado = QLabel("● Desconectado"); self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
        layout.addWidget(self.lbl_estado)

    def _mk_combo(self, attr, items, idx):
        c = QComboBox(); c.addItems(items); c.setCurrentIndex(idx); setattr(self, attr, c); return c

    @staticmethod
    def _gs():
        return ("QGroupBox { color: #aaaacc; border: 1px solid #333355;"
                " border-radius: 6px; margin-top: 6px; padding-top: 4px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 8px; }")

    @staticmethod
    def _bs(c, h):
        return (f"QPushButton {{ background:{c}; color:white; border-radius:6px;"
                f" padding:8px; font-size:12px; }}"
                f"QPushButton:hover {{ background:{h}; }}"
                f"QPushButton:checked {{ background:#aa3333; }}"
                f"QPushButton:disabled {{ background:#333344; color:#666677; }}")

    def _on_start_stop(self, checked):
        if checked:
            self.btn_start.setText("  Detener cámara")
            rm = {0:720,1:1080,2:1440,3:2160}; fm = {0:5,1:15,2:30}
            self.cmd_start.emit(rm[self.cmb_res.currentIndex()], fm[self.cmb_fps.currentIndex()])
        else:
            self.btn_start.setText("  Encender cámara"); self.cmd_stop.emit()

    def _on_rec(self, c):
        self.btn_rec.setText("■ STOP REC" if c else "● REC")
        self.cmd_record.emit(c)

    def _on_bt_csv(self, c):
        self.btn_bt_csv.setText("■ STOP CSV" if c else "● Grabar CSV")
        self.cmd_bt_csv.emit(c)

    def _on_exp_auto(self, st):
        auto = (st == Qt.Checked); self.sld_exp.setEnabled(not auto)
        if auto: self.lbl_exp_val.setText("Auto"); self.cmd_exposure.emit(0)
        else: self._on_exp_changed(self.sld_exp.value())
    def _on_exp_changed(self, v): self.lbl_exp_val.setText(f"{v} µs"); self.cmd_exposure.emit(v)

    def _on_gain_auto(self, st):
        auto = (st == Qt.Checked); self.sld_gain.setEnabled(not auto)
        if auto: self.lbl_gain_val.setText("Auto"); self.cmd_gain.emit(0)
        else: self._on_gain_changed(self.sld_gain.value())
    def _on_gain_changed(self, v): self.lbl_gain_val.setText(str(v)); self.cmd_gain.emit(v)

    def _on_qual_changed(self, v): self.lbl_qual_val.setText(f"{v} %"); self.cmd_quality.emit(v)

    def set_connected(self, c):
        if c:
            self.lbl_estado.setText("● Transmitiendo")
            self.lbl_estado.setStyleSheet("color: #44cc88; font-size: 11px;")
            self.btn_rec.setEnabled(True); self.btn_snap.setEnabled(True)
            self.chk_bt.setEnabled(True)
        else:
            self.lbl_estado.setText("● Desconectado")
            self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
            self.btn_start.setChecked(False); self.btn_start.setText("  Encender cámara")
            self.btn_rec.setChecked(False); self.btn_rec.setText("● REC"); self.btn_rec.setEnabled(False)
            self.btn_snap.setEnabled(False)
            self.chk_bt.setChecked(False); self.chk_bt.setEnabled(False)
            self.btn_bt_csv.setChecked(False); self.btn_bt_csv.setEnabled(False)
            self.btn_bt_csv.setText("● Grabar CSV")

    def set_bt_active(self, on):
        self.btn_bt_csv.setEnabled(on)
        if not on:
            self.btn_bt_csv.setChecked(False); self.btn_bt_csv.setText("● Grabar CSV")


# ════════════════════════════════════════════════════════════════════════════
#   VENTANA PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Femto Bolt — Panel de control v6 (con Body Tracking)")
        self.setMinimumSize(1200, 680)
        self._apply_dark_theme()

        self.output_dir = os.path.join(os.path.dirname(__file__), "capturas")
        os.makedirs(self.output_dir, exist_ok=True)

        exe_path = os.path.join(os.path.dirname(__file__), "captura_gui3.exe")
        if not os.path.exists(exe_path):
            exe_path = "captura_gui3.exe"
        try:
            self.process = subprocess.Popen(
                [exe_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except FileNotFoundError:
            QMessageBox.critical(self, "Error",
                f"No se encontró captura_gui3.exe.\n\nRuta buscada: {exe_path}")
            sys.exit(1)

        self.reader = ReaderThread(self.process)
        self.reader.sig_color.connect(self._on_color)
        self.reader.sig_depth.connect(self._on_depth)
        self.reader.sig_cloud.connect(self._on_cloud)
        self.reader.sig_skeleton.connect(self._on_skeleton)
        self.reader.sig_imu.connect(self._on_imu)
        self.reader.sig_status.connect(self._on_status)
        self.reader.sig_error.connect(self._on_error)
        self.reader.start()

        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        self.ctrl = ControlPanel()
        self.ctrl.cmd_start.connect(self._cmd_start)
        self.ctrl.cmd_stop.connect(self._cmd_stop)
        self.ctrl.cmd_exposure.connect(self._cmd_exposure)
        self.ctrl.cmd_gain.connect(self._cmd_gain)
        self.ctrl.cmd_quality.connect(self._cmd_quality)
        self.ctrl.cmd_record.connect(self._cmd_record)
        self.ctrl.cmd_snapshot.connect(self._cmd_snapshot)
        self.ctrl.cmd_bt.connect(self._cmd_bt)
        self.ctrl.cmd_bt_backend.connect(self._cmd_bt_backend)
        self.ctrl.cmd_bt_csv.connect(self._cmd_bt_csv)
        root.addWidget(self.ctrl)

        line = QFrame(); line.setFrameShape(QFrame.VLine); line.setStyleSheet("color: #222244;")
        root.addWidget(line)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            "QTabWidget::pane { border: none; }"
            "QTabBar::tab { background: #1a1a2e; color: #8888aa;"
            " padding: 8px 20px; border-radius: 0; }"
            "QTabBar::tab:selected { background: #252540; color: #ccccff; }"
            "QTabBar::tab:hover { background: #222244; }"
        )
        self.tab_color = ColorTab()
        self.tab_depth = DepthTab()
        self.tab_cloud = CloudTab()
        self.tab_bt    = BodyTrackingTab()
        self.tab_imu   = IMUTab()
        self.tab_cloud.sig_save_ply.connect(self._save_ply)
        self.tab_cloud.sig_toggle.connect(self._cmd_cloud_toggle)
        self.tab_cloud.sig_stride.connect(self._cmd_cloud_stride)
        self.tabs.addTab(self.tab_color, "Color")
        self.tabs.addTab(self.tab_depth, "Profundidad")
        self.tabs.addTab(self.tab_cloud, "Nube 3D")
        self.tabs.addTab(self.tab_bt,    "Body Tracking")
        self.tabs.addTab(self.tab_imu,   "IMU")
        root.addWidget(self.tabs, 1)

        self.statusBar().setStyleSheet("color: #666688; font-size: 10px;")
        self.statusBar().showMessage(f"Listo. Salida: {self.output_dir}")

    def _apply_dark_theme(self):
        app = QApplication.instance()
        p = QPalette()
        dark, mid, light = QColor(15,15,26), QColor(26,26,46), QColor(37,37,64)
        text = QColor(200,200,230)
        p.setColor(QPalette.Window, dark); p.setColor(QPalette.WindowText, text)
        p.setColor(QPalette.Base, mid); p.setColor(QPalette.AlternateBase, light)
        p.setColor(QPalette.Text, text); p.setColor(QPalette.Button, mid)
        p.setColor(QPalette.ButtonText, text); p.setColor(QPalette.Highlight, QColor(60,60,120))
        p.setColor(QPalette.HighlightedText, QColor(230,230,255))
        app.setPalette(p); app.setStyle("Fusion")

    def _send(self, cmd):
        try:
            if self.process and self.process.poll() is None:
                self.process.stdin.write((cmd + "\n").encode("utf-8"))
                self.process.stdin.flush()
        except Exception as e:
            self.statusBar().showMessage(f"Error: {e}")

    def _cmd_start(self, r, f):       self._send(f"START {r} {f}")
    def _cmd_stop(self):              self._send("STOP"); self.ctrl.set_connected(False)
    def _cmd_exposure(self, v):       self._send(f"SET_EXPOSURE {v}")
    def _cmd_gain(self, v):           self._send(f"SET_GAIN {v}")
    def _cmd_quality(self, v):        self._send(f"SET_QUALITY {v}")
    def _cmd_cloud_toggle(self, on):  self._send("CLOUD_ON" if on else "CLOUD_OFF")
    def _cmd_cloud_stride(self, s):   self._send(f"CLOUD_STRIDE {s}")

    def _cmd_record(self, start):
        if start:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.output_dir, f"grabacion_{ts}.mkv")
            self._send(f"REC_START {path}")
        else:
            self._send("REC_STOP")

    def _cmd_snapshot(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.output_dir, f"snapshot_{ts}")
        self._send(f"SNAPSHOT {prefix}")

    def _save_ply(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.output_dir, f"nube_{ts}")
        self._send(f"SNAPSHOT {prefix}")
        self.statusBar().showMessage(f"Guardando nube en {prefix}.ply ...", 3000)

    def _cmd_bt(self, on):
        self._send("BT_ON" if on else "BT_OFF")
        self.ctrl.set_bt_active(on)
        if not on:
            self.tab_bt.update_skeleton([])
            self.tab_cloud.update_skeleton([])

    def _cmd_bt_backend(self, idx):
        self._send(f"BT_BACKEND {idx}")

    def _cmd_bt_csv(self, on):
        if on:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.output_dir, f"joints_{ts}.csv")
            self._send(f"BT_CSV_START {path}")
        else:
            self._send("BT_CSV_STOP")

    # ── Slots de datos ──
    def _on_color(self, jpeg):
        self.tab_color.update_frame(jpeg)
        # Pasar tambien a la pestaña BT para overlay
        self.tab_bt.update_color(jpeg)

    def _on_depth(self, w, h, d):
        self.tab_depth.update_frame(w, h, d)

    def _on_cloud(self, payload):
        self.tab_cloud.update_cloud(payload)

    def _on_skeleton(self, w, h, payload):
        bodies = parse_skeleton_payload(payload)
        self.tab_bt.update_skeleton(bodies)
        self.tab_cloud.update_skeleton(bodies)

    def _on_imu(self, t, ax, ay, az, gx, gy, gz):
        self.tab_imu.update_imu(t, ax, ay, az, gx, gy, gz)

    def _on_status(self, msg):
        self.statusBar().showMessage(f"[C++] {msg}", 4000)
        if msg == "CAMARAS_INICIADAS":
            self.ctrl.set_connected(True)
        elif msg in ("CAMARAS_DETENIDAS", "FIN"):
            self.ctrl.set_connected(False)

    def _on_error(self, msg):
        self.statusBar().showMessage(f"[ERROR] {msg}", 6000)

    def closeEvent(self, ev):
        self._send("QUIT")
        self.reader.stop(); self.reader.wait(2000)
        try:
            self.process.stdin.close(); self.process.wait(timeout=3)
        except Exception:
            self.process.kill()
        ev.accept()


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("FemtoBolt GUI v6")
    win = MainWindow(); win.show()
    sys.exit(app.exec_())
