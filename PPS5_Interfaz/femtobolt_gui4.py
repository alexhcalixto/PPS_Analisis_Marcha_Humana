"""
femtobolt_gui4.py  v7  -  GUI con cálculos biomecánicos en vivo

Nuevo en v7:
  • Lectura de timestamp_usec del dispositivo en el payload 'S' (cambio
    de protocolo: ahora 8 bytes al inicio antes de n_bodies).
  • Clase BiomechCalculator: velocidades por joint (mm/s), aceleraciones,
    ángulos articulares clave (codo, hombro, rodilla, cadera bilaterales).
    Suavizado EMA y manejo de joints inválidos.
  • Pestaña "Biomecánica" con:
      - Tabla de velocidades por joint (32 filas)
      - Detalle del joint seleccionado con mini-gráfica en vivo
      - Panel de ángulos articulares (8 articulaciones)
      - Grabación de CSV biomecánico independiente
  • Tabla de Body Tracking ampliada con columna |v| (mm/s).

Pestañas:
  Color  ·  Profundidad  ·  Nube 3D  ·  Body Tracking  ·  Biomecánica  ·  IMU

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
    QCheckBox, QSizePolicy, QFrame, QMessageBox, QGridLayout,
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
    (0,1), (1,2), (2,3), (3,26),
    (26,27), (27,28), (28,29), (27,30), (30,31),
    (2,4), (4,5), (5,6), (6,7), (7,8), (8,9), (8,10),
    (2,11), (11,12), (12,13), (13,14), (14,15), (15,16), (15,17),
    (0,18), (18,19), (19,20), (20,21),
    (0,22), (22,23), (23,24), (24,25),
]

CONFIDENCE_NAMES = ["NONE", "LOW", "MEDIUM", "HIGH"]
CONFIDENCE_COLORS = [
    (100, 100, 100),
    (255, 100, 100),
    (255, 200,  80),
    ( 80, 255, 130),
]


# ════════════════════════════════════════════════════════════════════════════
#   PARSER DEL PAYLOAD DE ESQUELETO  (v7: con timestamp)
# ════════════════════════════════════════════════════════════════════════════
def parse_skeleton_payload(payload):
    """Devuelve (ts_usec, bodies). bodies = lista de dicts con 'id' y 'joints'.
       payload v7:  uint64 ts_usec | uint8 n_bodies | bodies...
    """
    if len(payload) < 9:
        return 0, []
    ts_usec = struct.unpack_from('<Q', payload, 0)[0]
    n_bodies = payload[8]
    off = 9
    JOINT_SIZE = 3*4 + 2*4 + 1
    BODY_SIZE  = 4 + 32 * JOINT_SIZE
    bodies = []
    for b in range(n_bodies):
        if off + BODY_SIZE > len(payload):
            break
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
    return ts_usec, bodies


# ════════════════════════════════════════════════════════════════════════════
#   CALCULADORA BIOMECÁNICA
# ════════════════════════════════════════════════════════════════════════════
class BiomechCalculator:
    """Mantiene un historial corto por body_id y calcula:
       - Velocidades por joint (mm/s, vector y magnitud), suavizadas (EMA).
       - Aceleraciones por joint (mm/s², magnitud).
       - Ángulos articulares clave en grados.

       La validez por joint se controla por confianza: si la confianza es 0
       (NONE) en el frame actual o el previo, la velocidad de ese joint se
       conserva del valor anterior y no se actualiza (evita saltos).
    """

    # (a, b, c) → ángulo en el vértice b formado por los vectores b→a y b→c
    ANGLE_DEFINITIONS = {
        'Codo izq.':     ( 5,  6,  7),   # SHOULDER_L – ELBOW_L – WRIST_L
        'Codo der.':     (12, 13, 14),   # SHOULDER_R – ELBOW_R – WRIST_R
        'Hombro izq.':   ( 6,  5,  2),   # ELBOW_L – SHOULDER_L – SPINE_CHEST
        'Hombro der.':   (13, 12,  2),
        'Rodilla izq.':  (18, 19, 20),   # HIP_L – KNEE_L – ANKLE_L
        'Rodilla der.':  (22, 23, 24),
        'Cadera izq.':   (19, 18,  0),   # KNEE_L – HIP_L – PELVIS
        'Cadera der.':   (23, 22,  0),
    }

    def __init__(self, history_size=180, alpha_v=0.4, alpha_a=0.3):
        # body_id -> deque de (ts_usec, pos (32,3), conf (32,))
        self.history = {}
        self.history_size = history_size
        # body_id -> velocidad suavizada (32, 3) mm/s
        self.velocities = {}
        # body_id -> aceleración suavizada (32, 3) mm/s²
        self.accelerations = {}
        # body_id -> ángulos {name: grados o NaN}
        self.angles = {}
        self.alpha_v = alpha_v
        self.alpha_a = alpha_a

    def update(self, body_id, ts_usec, joints):
        """Añade una muestra y recalcula derivadas para este body_id."""
        pos = np.array([[j['x_mm'], j['y_mm'], j['z_mm']] for j in joints],
                       dtype=np.float64)
        conf = np.array([j['conf'] for j in joints], dtype=np.int32)

        hist = self.history.setdefault(body_id, deque(maxlen=self.history_size))
        prev_v = self.velocities.get(body_id)

        if hist:
            ts_prev, pos_prev, conf_prev = hist[-1]
            dt_s = (ts_usec - ts_prev) / 1e6
            # Filtro de gaps: si dt es ridículamente largo (>1s) o no positivo,
            # tratamos esta muestra como reinicio (no se calcula velocidad).
            if 0 < dt_s < 1.0:
                v_raw = (pos - pos_prev) / dt_s  # mm/s, (32,3)
                valid = (conf > 0) & (conf_prev > 0)
                valid_3 = valid[:, None]  # broadcast a (32,3)

                if prev_v is None:
                    v_smooth = np.where(valid_3, v_raw, 0.0)
                else:
                    v_smooth = np.where(
                        valid_3,
                        self.alpha_v * v_raw + (1.0 - self.alpha_v) * prev_v,
                        prev_v,
                    )
                self.velocities[body_id] = v_smooth

                if prev_v is not None:
                    a_raw = (v_smooth - prev_v) / dt_s
                    prev_a = self.accelerations.get(body_id)
                    if prev_a is None:
                        a_smooth = np.where(valid_3, a_raw, 0.0)
                    else:
                        a_smooth = np.where(
                            valid_3,
                            self.alpha_a * a_raw + (1.0 - self.alpha_a) * prev_a,
                            prev_a,
                        )
                    self.accelerations[body_id] = a_smooth

        hist.append((ts_usec, pos, conf))

        # Ángulos a partir de la posición actual
        self.angles[body_id] = self._compute_angles(pos, conf)

    def _compute_angles(self, pos, conf):
        out = {}
        for name, (a, b, c) in self.ANGLE_DEFINITIONS.items():
            if conf[a] == 0 or conf[b] == 0 or conf[c] == 0:
                out[name] = float('nan')
                continue
            v1 = pos[a] - pos[b]
            v2 = pos[c] - pos[b]
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < 1e-6 or n2 < 1e-6:
                out[name] = float('nan')
                continue
            cos_t = float(np.dot(v1, v2) / (n1 * n2))
            cos_t = max(-1.0, min(1.0, cos_t))
            out[name] = float(np.degrees(np.arccos(cos_t)))
        return out

    def get_velocity(self, body_id):
        """(32, 3) en mm/s, o None."""
        return self.velocities.get(body_id)

    def get_speed(self, body_id):
        """(32,) magnitudes en mm/s, o None."""
        v = self.velocities.get(body_id)
        return np.linalg.norm(v, axis=1) if v is not None else None

    def get_acceleration(self, body_id):
        return self.accelerations.get(body_id)

    def get_accel_magnitude(self, body_id):
        a = self.accelerations.get(body_id)
        return np.linalg.norm(a, axis=1) if a is not None else None

    def get_angles(self, body_id):
        return self.angles.get(body_id, {})

    def reset_body(self, body_id):
        for d in (self.history, self.velocities, self.accelerations, self.angles):
            d.pop(body_id, None)

    def clear(self):
        self.history.clear()
        self.velocities.clear()
        self.accelerations.clear()
        self.angles.clear()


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
#   VISOR 3D con superposición de esqueleto
# ════════════════════════════════════════════════════════════════════════════
if HAS_GL:
    class CloudViewer(QGLWidget):
        def __init__(self):
            super().__init__()
            self.setMinimumSize(640, 360)
            self.points = None; self.colors = None
            self.bodies = []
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

            glLineWidth(1.5)
            glBegin(GL_LINES)
            glColor3ub(255,80,80); glVertex3f(0,0,0); glVertex3f(1,0,0)
            glColor3ub(80,255,80); glVertex3f(0,0,0); glVertex3f(0,1,0)
            glColor3ub(80,80,255); glVertex3f(0,0,0); glVertex3f(0,0,1)
            glEnd()

            if self.points is not None and len(self.points) > 0:
                glBegin(GL_POINTS)
                for i in range(len(self.points)):
                    c = self.colors[i]
                    glColor3ub(int(c[0]), int(c[1]), int(c[2]))
                    p = self.points[i]
                    glVertex3f(p[0], -p[1], -p[2])
                glEnd()

            if self.bodies:
                glLineWidth(3.0)
                for body in self.bodies:
                    joints = body['joints']
                    glBegin(GL_LINES)
                    for a, b in BONES:
                        ja, jb = joints[a], joints[b]
                        if ja['conf'] == 0 or jb['conf'] == 0: continue
                        glColor3ub(255, 255, 255)
                        glVertex3f(ja['x_mm']/1000, -ja['y_mm']/1000, -ja['z_mm']/1000)
                        glVertex3f(jb['x_mm']/1000, -jb['y_mm']/1000, -jb['z_mm']/1000)
                    glEnd()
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
        self.last_image = None
        self.bodies = []

    def set_image(self, qimg):
        self.last_image = qimg
        self._redraw()

    def set_bodies(self, bodies):
        self.bodies = bodies
        self._redraw()

    def _redraw(self):
        if self.last_image is None: return
        img = self.last_image.copy()
        painter = QPainter(img)
        try:
            for body in self.bodies:
                joints = body['joints']
                for a, b in BONES:
                    ja, jb = joints[a], joints[b]
                    if ja['conf'] == 0 or jb['conf'] == 0: continue
                    if ja['u_2d'] < 0 or jb['u_2d'] < 0:  continue
                    pen = QPen(QColor(80, 255, 200), 3)
                    painter.setPen(pen)
                    painter.drawLine(int(ja['u_2d']), int(ja['v_2d']),
                                     int(jb['u_2d']), int(jb['v_2d']))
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
#   PESTAÑA BODY TRACKING (overlay 2D + tabla con velocidad)
# ════════════════════════════════════════════════════════════════════════════
class BodyTrackingTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        self.overlay = SkeletonOverlay()
        ll.addWidget(self.overlay)
        self.lbl_stats = QLabel("–"); self.lbl_stats.setAlignment(Qt.AlignCenter)
        self.lbl_stats.setStyleSheet("color:#8888aa; font-size:11px;")
        ll.addWidget(self.lbl_stats)
        splitter.addWidget(left)

        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
        ttl = QLabel("Joints del primer cuerpo detectado")
        ttl.setStyleSheet("color:#aaaacc; font-size:12px; padding: 4px;")
        rl.addWidget(ttl)
        # NUEVO: columna |v|
        self.table = QTableWidget(32, 6)
        self.table.setHorizontalHeaderLabels(
            ["Joint", "X (mm)", "Y (mm)", "Z (mm)", "|v| (mm/s)", "Conf."])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for i in range(1, 6):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet(
            "QTableWidget { background-color: #15152a; color: #ccccdd; gridline-color: #2a2a44; }"
            "QHeaderView::section { background-color: #1a1a2e; color: #aaaacc; padding: 4px; border: none; }"
        )
        for r in range(32):
            self.table.setItem(r, 0, QTableWidgetItem(JOINT_NAMES[r]))
            for c in range(1, 6):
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

    def update_skeleton(self, bodies, speed=None):
        """speed: (32,) en mm/s para el primer cuerpo, o None."""
        self.bt_count += 1
        self.bt_times.append(time.time())
        fps = 0
        if len(self.bt_times) >= 2:
            dt = self.bt_times[-1] - self.bt_times[0]
            fps = (len(self.bt_times)-1) / dt if dt > 0 else 0

        self.overlay.set_bodies(bodies)
        n = len(bodies)
        self.lbl_stats.setText(f"Personas: {n} | Tracking FPS: {fps:.1f}")

        if n > 0:
            joints = bodies[0]['joints']
            for r, j in enumerate(joints):
                self.table.item(r, 1).setText(f"{j['x_mm']:.1f}")
                self.table.item(r, 2).setText(f"{j['y_mm']:.1f}")
                self.table.item(r, 3).setText(f"{j['z_mm']:.1f}")
                if speed is not None and j['conf'] > 0:
                    self.table.item(r, 4).setText(f"{speed[r]:.1f}")
                else:
                    self.table.item(r, 4).setText("–")
                conf_name = CONFIDENCE_NAMES[j['conf']]
                conf_item = self.table.item(r, 5)
                conf_item.setText(conf_name)
                col = CONFIDENCE_COLORS[j['conf']]
                conf_item.setForeground(QColor(*col))
        else:
            for r in range(32):
                for c in range(1, 6):
                    self.table.item(r, c).setText("–")


# ════════════════════════════════════════════════════════════════════════════
#   MINI-GRÁFICA EN VIVO  (QPainter, sin matplotlib)
# ════════════════════════════════════════════════════════════════════════════
class MiniGraph(QWidget):
    """Gráfico de línea simple para una serie temporal de valores escalares."""
    def __init__(self, max_points=240, unit=""):
        super().__init__()
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.values = deque(maxlen=max_points)
        self.unit = unit
        self._y_min_smooth = 0.0
        self._y_max_smooth = 1.0

    def add_value(self, v):
        self.values.append(float(v))
        self.update()

    def clear(self):
        self.values.clear()
        self._y_min_smooth = 0.0
        self._y_max_smooth = 1.0
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        try:
            w, h = self.width(), self.height()
            margin_l, margin_r, margin_t, margin_b = 36, 10, 10, 18
            p.fillRect(self.rect(), QColor(21, 21, 42))

            # Marco
            p.setPen(QColor(50, 50, 80))
            p.drawRect(margin_l, margin_t, w - margin_l - margin_r, h - margin_t - margin_b)

            if len(self.values) < 2:
                p.setPen(QColor(120, 120, 160))
                p.setFont(QFont("Segoe UI", 9))
                p.drawText(self.rect(), Qt.AlignCenter, "Esperando datos…")
                return

            vals = list(self.values)
            vmax = max(vals); vmin = min(vals)
            if vmax - vmin < 1e-6:
                vmin -= 0.5; vmax += 0.5
            # Suavizado del eje Y para que no parpadee
            self._y_max_smooth = 0.7 * self._y_max_smooth + 0.3 * vmax
            self._y_min_smooth = 0.7 * self._y_min_smooth + 0.3 * vmin
            ymax = max(self._y_max_smooth, vmax) * 1.05
            ymin = min(self._y_min_smooth, vmin)
            if ymin > 0:
                ymin *= 0.95
            yrange = max(ymax - ymin, 1e-3)

            # Líneas de cuadrícula (3)
            p.setPen(QPen(QColor(40, 40, 70), 1, Qt.DotLine))
            p.setFont(QFont("Segoe UI", 8))
            for k in range(4):
                y_val = ymax - (ymax - ymin) * k / 3
                y_pix = margin_t + (h - margin_t - margin_b) * k / 3
                p.setPen(QPen(QColor(40, 40, 70), 1, Qt.DotLine))
                p.drawLine(margin_l, int(y_pix), w - margin_r, int(y_pix))
                p.setPen(QColor(110, 110, 150))
                p.drawText(2, int(y_pix) + 4, f"{y_val:.0f}")

            # Trazo principal
            n = len(vals)
            inner_w = w - margin_l - margin_r
            inner_h = h - margin_t - margin_b
            p.setPen(QPen(QColor(100, 220, 200), 2))
            prev = None
            for i, v in enumerate(vals):
                x = margin_l + inner_w * i / max(n - 1, 1)
                y = margin_t + inner_h - inner_h * (v - ymin) / yrange
                if prev is not None:
                    p.drawLine(int(prev[0]), int(prev[1]), int(x), int(y))
                prev = (x, y)

            # Valor actual
            cur = vals[-1]
            p.setPen(QColor(200, 230, 255))
            p.setFont(QFont("Segoe UI", 10, QFont.Bold))
            txt = f"{cur:.1f} {self.unit}".strip()
            p.drawText(w - margin_r - 100, margin_t + 14, txt)
        finally:
            p.end()


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA BIOMECÁNICA
# ════════════════════════════════════════════════════════════════════════════
class BiomechanicsTab(QWidget):
    sig_csv_status = pyqtSignal(str)

    def __init__(self, calc: BiomechCalculator, output_dir: str):
        super().__init__()
        self.calc = calc
        self.output_dir = output_dir
        self.csv_file = None
        self.csv_path = None
        self.csv_rows = 0
        self.selected_joint = 7   # WRIST_LEFT por defecto (movimiento de mano)
        self.current_body_id = None

        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(6)

        # ─── Splitter superior: tabla vs detalle ─────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        # Izquierda: tabla de velocidades
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); ll.setSpacing(4)
        ttl = QLabel("Velocidades por joint (1er cuerpo)")
        ttl.setStyleSheet("color:#aaaacc; font-size:12px; padding: 4px;")
        ll.addWidget(ttl)
        self.vel_table = QTableWidget(32, 5)
        self.vel_table.setHorizontalHeaderLabels(
            ["Joint", "|v| (mm/s)", "vx", "vy", "vz"])
        self.vel_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for i in range(1, 5):
            self.vel_table.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)
        self.vel_table.verticalHeader().setVisible(False)
        self.vel_table.setStyleSheet(
            "QTableWidget { background-color: #15152a; color: #ccccdd; gridline-color: #2a2a44; }"
            "QHeaderView::section { background-color: #1a1a2e; color: #aaaacc; padding: 4px; border: none; }"
        )
        for r in range(32):
            self.vel_table.setItem(r, 0, QTableWidgetItem(JOINT_NAMES[r]))
            for c in range(1, 5):
                self.vel_table.setItem(r, c, QTableWidgetItem("–"))
        self.vel_table.cellClicked.connect(self._on_table_click)
        ll.addWidget(self.vel_table)
        splitter.addWidget(left)

        # Derecha: detalle del joint seleccionado + mini-gráfica
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(8,0,0,0); rl.setSpacing(6)
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("<span style='color:#aaaacc;font-size:12px;'>Joint analizado:</span>"))
        self.cmb_joint = QComboBox()
        self.cmb_joint.addItems(JOINT_NAMES)
        self.cmb_joint.setCurrentIndex(self.selected_joint)
        self.cmb_joint.currentIndexChanged.connect(self._on_joint_changed)
        sel_row.addWidget(self.cmb_joint, 1)
        rl.addLayout(sel_row)

        self.lbl_speed = QLabel("—  mm/s")
        self.lbl_speed.setStyleSheet(
            "color: #88ffcc; font-size: 30px; font-weight: bold; padding: 8px;"
            "background-color: #15152a; border-radius: 6px;"
        )
        self.lbl_speed.setAlignment(Qt.AlignCenter)
        rl.addWidget(self.lbl_speed)

        comp_row = QHBoxLayout()
        sv = "color:#ccccdd; font-size:13px; font-family: 'Consolas';"
        self.lbl_vx = QLabel("vx: —"); self.lbl_vy = QLabel("vy: —"); self.lbl_vz = QLabel("vz: —")
        self.lbl_acc = QLabel("|a|: —  mm/s²")
        for l in (self.lbl_vx, self.lbl_vy, self.lbl_vz, self.lbl_acc):
            l.setStyleSheet(sv); l.setAlignment(Qt.AlignCenter)
        comp_row.addWidget(self.lbl_vx); comp_row.addWidget(self.lbl_vy)
        comp_row.addWidget(self.lbl_vz); comp_row.addWidget(self.lbl_acc)
        rl.addLayout(comp_row)

        # Estadísticas
        stats_row = QHBoxLayout()
        sl = "color:#8888aa; font-size:11px;"
        self.lbl_max  = QLabel("Max: —");  self.lbl_max.setStyleSheet(sl);  self.lbl_max.setAlignment(Qt.AlignCenter)
        self.lbl_mean = QLabel("Media: —");self.lbl_mean.setStyleSheet(sl); self.lbl_mean.setAlignment(Qt.AlignCenter)
        self.lbl_min  = QLabel("Min: —");  self.lbl_min.setStyleSheet(sl);  self.lbl_min.setAlignment(Qt.AlignCenter)
        stats_row.addWidget(self.lbl_min); stats_row.addWidget(self.lbl_mean); stats_row.addWidget(self.lbl_max)
        rl.addLayout(stats_row)

        # Mini-gráfica
        self.graph = MiniGraph(max_points=300, unit="mm/s")
        rl.addWidget(self.graph, 1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        # ─── Panel de ángulos articulares ─────────────────────────────────────
        ang_gss = ("QGroupBox { color: #aaaacc; border: 1px solid #333355;"
                   " border-radius: 6px; margin-top: 8px; padding-top: 6px; }"
                   "QGroupBox::title { subcontrol-origin: margin; left: 8px; }")
        ang_box = QGroupBox("Ángulos articulares (°)")
        ang_box.setStyleSheet(ang_gss)
        grid = QGridLayout(ang_box); grid.setHorizontalSpacing(14); grid.setVerticalSpacing(2)
        self.angle_labels = {}
        names = list(BiomechCalculator.ANGLE_DEFINITIONS.keys())
        for col, name in enumerate(names):
            row, c = divmod(col, 4)
            box = QVBoxLayout()
            t = QLabel(name); t.setStyleSheet("color:#8888aa; font-size:10px;"); t.setAlignment(Qt.AlignCenter)
            v = QLabel("—"); v.setStyleSheet("color:#cce0ff; font-size:18px; font-weight:bold;")
            v.setAlignment(Qt.AlignCenter)
            box.addWidget(t); box.addWidget(v)
            wrap = QWidget(); wrap.setLayout(box)
            grid.addWidget(wrap, row, c)
            self.angle_labels[name] = v
        layout.addWidget(ang_box)

        # ─── Barra inferior: grabación CSV + stats ───────────────────────────
        bottom = QHBoxLayout()
        self.btn_csv = QPushButton("● Grabar CSV biomecánico")
        self.btn_csv.setCheckable(True)
        self.btn_csv.setStyleSheet(
            "QPushButton { background:#cc7744; color:white; border-radius:6px;"
            " padding:8px 14px; font-size:12px; }"
            "QPushButton:hover { background:#aa5522; }"
            "QPushButton:checked { background:#aa3333; }"
            "QPushButton:disabled { background:#333344; color:#666677; }"
        )
        self.btn_csv.clicked.connect(self._on_csv_toggle)
        bottom.addWidget(self.btn_csv)
        bottom.addStretch()
        self.lbl_csv_info = QLabel("")
        self.lbl_csv_info.setStyleSheet("color:#8888aa; font-size:10px;")
        bottom.addWidget(self.lbl_csv_info)
        layout.addLayout(bottom)

    # ── Slots y helpers ─────────────────────────────────────────────────────
    def _on_table_click(self, row, _col):
        if 0 <= row < 32:
            self.cmb_joint.setCurrentIndex(row)

    def _on_joint_changed(self, idx):
        self.selected_joint = idx
        self.graph.clear()
        self.lbl_max.setText("Max: —"); self.lbl_min.setText("Min: —"); self.lbl_mean.setText("Media: —")

    def _on_csv_toggle(self, checked):
        if checked:
            self._csv_open()
            self.btn_csv.setText("■ Detener CSV biomec.")
        else:
            self._csv_close()
            self.btn_csv.setText("● Grabar CSV biomecánico")

    def _csv_open(self):
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.csv_path = os.path.join(self.output_dir, f"biomech_{ts}.csv")
            self.csv_file = open(self.csv_path, "w", encoding="utf-8", newline="")
            # Cabecera por-joint
            self.csv_file.write(
                "timestamp_ms,body_id,joint_name,"
                "x_mm,y_mm,z_mm,"
                "vx_mms,vy_mms,vz_mms,speed_mms,"
                "ax_mms2,ay_mms2,az_mms2,accel_mms2,"
                "confidence,"
                "angle_codo_izq_deg,angle_codo_der_deg,"
                "angle_hombro_izq_deg,angle_hombro_der_deg,"
                "angle_rodilla_izq_deg,angle_rodilla_der_deg,"
                "angle_cadera_izq_deg,angle_cadera_der_deg\n"
            )
            self.csv_file.flush()
            self.csv_rows = 0
            self.sig_csv_status.emit(f"CSV biomec. → {os.path.basename(self.csv_path)}")
        except Exception as e:
            self.csv_file = None
            self.sig_csv_status.emit(f"Error CSV: {e}")
            self.btn_csv.setChecked(False)
            self.btn_csv.setText("● Grabar CSV biomecánico")

    def _csv_close(self):
        if self.csv_file:
            try: self.csv_file.close()
            except Exception: pass
            self.sig_csv_status.emit(f"CSV biomec. cerrado ({self.csv_rows} filas)")
        self.csv_file = None
        self.csv_path = None

    def set_camera_active(self, active):
        """Llamado por MainWindow cuando la cámara arranca o se detiene."""
        if not active:
            # Cerrar CSV y limpiar visualización
            if self.btn_csv.isChecked():
                self.btn_csv.setChecked(False)
                self._csv_close()
                self.btn_csv.setText("● Grabar CSV biomecánico")
            self.graph.clear()
            for r in range(32):
                for c in range(1, 5):
                    self.vel_table.item(r, c).setText("–")
            self.lbl_speed.setText("—  mm/s")
            self.lbl_vx.setText("vx: —"); self.lbl_vy.setText("vy: —"); self.lbl_vz.setText("vz: —")
            self.lbl_acc.setText("|a|: —  mm/s²")
            self.lbl_max.setText("Max: —"); self.lbl_min.setText("Min: —"); self.lbl_mean.setText("Media: —")
            for lbl in self.angle_labels.values():
                lbl.setText("—")
            self.lbl_csv_info.setText("")

    def update_from_bodies(self, bodies, ts_usec):
        """Llamado tras cada frame de esqueleto (con el calc ya actualizado)."""
        if not bodies:
            self.current_body_id = None
            return
        body = bodies[0]
        body_id = body['id']
        self.current_body_id = body_id

        vel    = self.calc.get_velocity(body_id)        # (32, 3) o None
        speed  = self.calc.get_speed(body_id)            # (32,) o None
        accel  = self.calc.get_acceleration(body_id)     # (32, 3) o None
        accmag = self.calc.get_accel_magnitude(body_id)  # (32,) o None
        angles = self.calc.get_angles(body_id)

        # ── Tabla de velocidades ──
        for r in range(32):
            j = body['joints'][r]
            if speed is not None and vel is not None and j['conf'] > 0:
                self.vel_table.item(r, 1).setText(f"{speed[r]:.1f}")
                self.vel_table.item(r, 2).setText(f"{vel[r, 0]:+.1f}")
                self.vel_table.item(r, 3).setText(f"{vel[r, 1]:+.1f}")
                self.vel_table.item(r, 4).setText(f"{vel[r, 2]:+.1f}")
            else:
                for c in range(1, 5):
                    self.vel_table.item(r, c).setText("–")

        # ── Detalle del joint seleccionado ──
        j_idx = self.selected_joint
        if (speed is not None and vel is not None
                and body['joints'][j_idx]['conf'] > 0):
            s = float(speed[j_idx])
            self.lbl_speed.setText(f"{s:.1f}  mm/s   ({s/1000.0:.3f} m/s)")
            self.lbl_vx.setText(f"vx: {vel[j_idx, 0]:+.1f}")
            self.lbl_vy.setText(f"vy: {vel[j_idx, 1]:+.1f}")
            self.lbl_vz.setText(f"vz: {vel[j_idx, 2]:+.1f}")
            if accmag is not None:
                self.lbl_acc.setText(f"|a|: {accmag[j_idx]:.0f}  mm/s²")
            self.graph.add_value(s)

            if self.graph.values:
                vals = list(self.graph.values)
                self.lbl_max.setText(f"Max: {max(vals):.1f}")
                self.lbl_min.setText(f"Min: {min(vals):.1f}")
                self.lbl_mean.setText(f"Media: {sum(vals)/len(vals):.1f}")

        # ── Ángulos ──
        for name, lbl in self.angle_labels.items():
            v = angles.get(name, float('nan'))
            if v != v:  # NaN
                lbl.setText("—")
                lbl.setStyleSheet("color:#666688; font-size:18px; font-weight:bold;")
            else:
                lbl.setText(f"{v:.1f}°")
                lbl.setStyleSheet("color:#cce0ff; font-size:18px; font-weight:bold;")

        # ── CSV ──
        if self.csv_file is not None and vel is not None and speed is not None:
            ts_ms = ts_usec / 1000.0
            # Cachear ángulos para no consultar dict 32×
            a_codo_l = angles.get('Codo izq.',    float('nan'))
            a_codo_r = angles.get('Codo der.',    float('nan'))
            a_hom_l  = angles.get('Hombro izq.',  float('nan'))
            a_hom_r  = angles.get('Hombro der.',  float('nan'))
            a_rod_l  = angles.get('Rodilla izq.', float('nan'))
            a_rod_r  = angles.get('Rodilla der.', float('nan'))
            a_cad_l  = angles.get('Cadera izq.',  float('nan'))
            a_cad_r  = angles.get('Cadera der.',  float('nan'))
            try:
                for r in range(32):
                    j = body['joints'][r]
                    if j['conf'] == 0:
                        continue
                    ax = ay = az = am = float('nan')
                    if accel is not None and accmag is not None:
                        ax = accel[r, 0]; ay = accel[r, 1]; az = accel[r, 2]; am = accmag[r]
                    self.csv_file.write(
                        f"{ts_ms:.3f},{body_id},{JOINT_NAMES[r]},"
                        f"{j['x_mm']:.3f},{j['y_mm']:.3f},{j['z_mm']:.3f},"
                        f"{vel[r,0]:.3f},{vel[r,1]:.3f},{vel[r,2]:.3f},{speed[r]:.3f},"
                        f"{ax:.3f},{ay:.3f},{az:.3f},{am:.3f},"
                        f"{j['conf']},"
                        f"{a_codo_l:.2f},{a_codo_r:.2f},"
                        f"{a_hom_l:.2f},{a_hom_r:.2f},"
                        f"{a_rod_l:.2f},{a_rod_r:.2f},"
                        f"{a_cad_l:.2f},{a_cad_r:.2f}\n"
                    )
                    self.csv_rows += 1
                self.csv_file.flush()
                self.lbl_csv_info.setText(
                    f"{os.path.basename(self.csv_path)} · {self.csv_rows} filas")
            except Exception as e:
                self.sig_csv_status.emit(f"Error escribiendo CSV: {e}")
                self._csv_close()
                self.btn_csv.setChecked(False)
                self.btn_csv.setText("● Grabar CSV biomecánico")


# ════════════════════════════════════════════════════════════════════════════
#   PANEL DE CONTROL
# ════════════════════════════════════════════════════════════════════════════
class ControlPanel(QWidget):
    cmd_start      = pyqtSignal(int, int)
    cmd_stop       = pyqtSignal()
    cmd_exposure   = pyqtSignal(int)
    cmd_gain       = pyqtSignal(int)
    cmd_quality    = pyqtSignal(int)
    cmd_record     = pyqtSignal(bool)
    cmd_snapshot   = pyqtSignal()
    cmd_bt         = pyqtSignal(bool)
    cmd_bt_backend = pyqtSignal(int)
    cmd_bt_csv     = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setFixedWidth(250)
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(8)

        title = QLabel("Femto Bolt"); title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #ccccff;"); layout.addWidget(title)
        sub = QLabel("Panel de control v7"); sub.setStyleSheet("color: #666688; font-size: 11px;")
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
        self.btn_bt_csv = QPushButton("● Grabar CSV (joints)"); self.btn_bt_csv.setCheckable(True)
        self.btn_bt_csv.setEnabled(False)
        self.btn_bt_csv.setStyleSheet(self._bs("#cc7744", "#aa5522"))
        self.btn_bt_csv.clicked.connect(self._on_bt_csv)
        bl.addWidget(self.btn_bt_csv)
        layout.addWidget(bt_box)

        sep3 = QFrame(); sep3.setFrameShape(QFrame.HLine); sep3.setStyleSheet("color: #333355;")
        layout.addWidget(sep3)

        eb = QGroupBox("Exposición"); eb.setStyleSheet(self._gs())
        el = QVBoxLayout(eb)
        self.chk_auto_exp = QCheckBox("Auto"); self.chk_auto_exp.setChecked(True)
        self.chk_auto_exp.stateChanged.connect(self._on_exp_auto); el.addWidget(self.chk_auto_exp)
        self.sld_exp = QSlider(Qt.Horizontal); self.sld_exp.setRange(488, 200000)
        self.sld_exp.setValue(15000); self.sld_exp.setEnabled(False)
        self.sld_exp.valueChanged.connect(self._on_exp_changed); el.addWidget(self.sld_exp)
        self.lbl_exp_val = QLabel("Auto"); self.lbl_exp_val.setStyleSheet("color:#8888aa; font-size:10px;")
        el.addWidget(self.lbl_exp_val); layout.addWidget(eb)

        gb = QGroupBox("Ganancia"); gb.setStyleSheet(self._gs())
        gl = QVBoxLayout(gb)
        self.chk_auto_gain = QCheckBox("Auto"); self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.stateChanged.connect(self._on_gain_auto); gl.addWidget(self.chk_auto_gain)
        self.sld_gain = QSlider(Qt.Horizontal); self.sld_gain.setRange(0, 255)
        self.sld_gain.setValue(128); self.sld_gain.setEnabled(False)
        self.sld_gain.valueChanged.connect(self._on_gain_changed); gl.addWidget(self.sld_gain)
        self.lbl_gain_val = QLabel("Auto"); self.lbl_gain_val.setStyleSheet("color:#8888aa; font-size:10px;")
        gl.addWidget(self.lbl_gain_val); layout.addWidget(gb)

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
        self.btn_bt_csv.setText("■ STOP CSV" if c else "● Grabar CSV (joints)")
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
            self.btn_bt_csv.setText("● Grabar CSV (joints)")

    def set_bt_active(self, on):
        self.btn_bt_csv.setEnabled(on)
        if not on:
            self.btn_bt_csv.setChecked(False); self.btn_bt_csv.setText("● Grabar CSV (joints)")


# ════════════════════════════════════════════════════════════════════════════
#   VENTANA PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Femto Bolt — Panel de control v7 (Body Tracking + Biomecánica)")
        self.setMinimumSize(1280, 720)
        self._apply_dark_theme()

        self.output_dir = os.path.join(os.path.dirname(__file__), "capturas")
        os.makedirs(self.output_dir, exist_ok=True)

        # Calculadora biomecánica compartida (estado por body_id)
        self.biomech = BiomechCalculator()

        exe_path = os.path.join(os.path.dirname(__file__), "captura_gui4.exe")
        if not os.path.exists(exe_path):
            exe_path = "captura_gui4.exe"
        try:
            self.process = subprocess.Popen(
                [exe_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except FileNotFoundError:
            QMessageBox.critical(self, "Error",
                f"No se encontró captura_gui4.exe.\n\nRuta buscada: {exe_path}")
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
        self.tab_color   = ColorTab()
        self.tab_depth   = DepthTab()
        self.tab_cloud   = CloudTab()
        self.tab_bt      = BodyTrackingTab()
        self.tab_biomech = BiomechanicsTab(self.biomech, self.output_dir)
        self.tab_imu     = IMUTab()
        self.tab_cloud.sig_save_ply.connect(self._save_ply)
        self.tab_cloud.sig_toggle.connect(self._cmd_cloud_toggle)
        self.tab_cloud.sig_stride.connect(self._cmd_cloud_stride)
        self.tab_biomech.sig_csv_status.connect(
            lambda m: self.statusBar().showMessage(m, 4000))
        self.tabs.addTab(self.tab_color,   "Color")
        self.tabs.addTab(self.tab_depth,   "Profundidad")
        self.tabs.addTab(self.tab_cloud,   "Nube 3D")
        self.tabs.addTab(self.tab_bt,      "Body Tracking")
        self.tabs.addTab(self.tab_biomech, "Biomecánica")
        self.tabs.addTab(self.tab_imu,     "IMU")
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

    def _cmd_start(self, r, f):
        self.biomech.clear()
        self._send(f"START {r} {f}")
    def _cmd_stop(self):
        self._send("STOP"); self.ctrl.set_connected(False)
        self.tab_biomech.set_camera_active(False)
        self.biomech.clear()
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
            self.tab_biomech.update_from_bodies([], 0)
            self.biomech.clear()

    def _cmd_bt_backend(self, idx):
        self._send(f"BT_BACKEND {idx}")
        self.biomech.clear()  # reiniciar tras cambio de backend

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
        self.tab_bt.update_color(jpeg)

    def _on_depth(self, w, h, d):
        self.tab_depth.update_frame(w, h, d)

    def _on_cloud(self, payload):
        self.tab_cloud.update_cloud(payload)

    def _on_skeleton(self, w, h, payload):
        ts_usec, bodies = parse_skeleton_payload(payload)

        # 1) Actualizar calculadora biomecánica con todos los cuerpos
        for body in bodies:
            self.biomech.update(body['id'], ts_usec, body['joints'])

        # 2) Velocidad del primer cuerpo para la tabla de Body Tracking
        speed_first = None
        if bodies:
            speed_first = self.biomech.get_speed(bodies[0]['id'])

        # 3) Actualizar pestañas
        self.tab_bt.update_skeleton(bodies, speed_first)
        self.tab_cloud.update_skeleton(bodies)
        self.tab_biomech.update_from_bodies(bodies, ts_usec)

    def _on_imu(self, t, ax, ay, az, gx, gy, gz):
        self.tab_imu.update_imu(t, ax, ay, az, gx, gy, gz)

    def _on_status(self, msg):
        self.statusBar().showMessage(f"[C++] {msg}", 4000)
        if msg == "CAMARAS_INICIADAS":
            self.ctrl.set_connected(True)
        elif msg in ("CAMARAS_DETENIDAS", "FIN"):
            self.ctrl.set_connected(False)
            self.tab_biomech.set_camera_active(False)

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
    app.setApplicationName("FemtoBolt GUI v7")
    win = MainWindow(); win.show()
    sys.exit(app.exec_())
