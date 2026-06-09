"""
femtobolt_gui.py  v5

Cambios vs v4:
  + Pestaña "Nube 3D" con visualizacion en vivo (QOpenGLWidget).
  + Botones de Grabacion (REC) y Captura instantanea (SNAPSHOT).
  + Slider de submuestreo (stride) para nube de puntos.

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
    QCheckBox, QSizePolicy, QFrame, QFileDialog, QMessageBox
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QTimer
)
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QPalette, QColor
)
from PyQt5.QtOpenGL import QGLWidget

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from OpenGL.GL import (
        glClearColor, glClear, glEnable, glDisable,
        glBegin, glEnd, glVertex3f, glColor3ub, glPointSize,
        glMatrixMode, glLoadIdentity, glTranslatef, glRotatef,
        glViewport, glOrtho,
        GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST,
        GL_PROJECTION, GL_MODELVIEW, GL_POINTS, GL_LINES,
    )
    from OpenGL.GLU import gluPerspective
    HAS_GL = True
except ImportError:
    HAS_GL = False


# ════════════════════════════════════════════════════════════════════════════
#   HILO LECTOR — protocolo binario v5
# ════════════════════════════════════════════════════════════════════════════
class ReaderThread(QThread):
    """Lee mensajes binarios del proceso C++ y emite señales tipadas.

    Tags:  'C' color JPEG · 'D' depth uint16 · 'P' nube de puntos · 'T' texto
    """
    sig_color  = pyqtSignal(bytes)
    sig_depth  = pyqtSignal(int, int, bytes)
    sig_cloud  = pyqtSignal(bytes)              # buffer XYZ+RGB para OpenGL
    sig_imu    = pyqtSignal(float, float, float, float, float, float, float)
    sig_status = pyqtSignal(str)
    sig_error  = pyqtSignal(str)

    def __init__(self, process):
        super().__init__()
        self.process = process
        self._stop = False

    def stop(self):
        self._stop = True

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n and not self._stop:
            chunk = self.process.stdout.read(n - len(buf))
            if not chunk:
                return None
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
                    sync = sync[1:]
                    continue

                rest = self._read_exact(12)
                if rest is None: return

                tag      = chr(rest[0])
                w_lo     = struct.unpack_from('<H', rest, 2)[0]
                w_hi     = struct.unpack_from('<H', rest, 4)[0]
                psize    = struct.unpack_from('<I', rest, 6)[0]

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
                    # Nube: w_lo y w_hi codifican N_puntos como uint32
                    n_pts = w_lo | (w_hi << 16)
                    if len(payload) == n_pts * 15:
                        self.sig_cloud.emit(payload)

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
                sync = bytearray()
                continue


# ════════════════════════════════════════════════════════════════════════════
#   PREVIEW REUTILIZABLE
# ════════════════════════════════════════════════════════════════════════════
class PreviewLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setText("Sin señal")
        self.setFont(QFont("Segoe UI", 12))
        self.setStyleSheet(
            "background-color: #0f0f1a; color: #555577;"
            "border-radius: 8px; border: 1px solid #222244;"
        )

    def set_pixmap_scaled(self, pix):
        self.setPixmap(pix.scaled(self.size(), Qt.KeepAspectRatio,
                                  Qt.SmoothTransformation))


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
        self.last_frame_bgr = None  # ultimo frame (para snapshots locales)

    def update_frame(self, jpeg_bytes):
        self.frame_count += 1
        if HAS_CV2:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None: return
            h, w = img.shape[:2]
            self.last_frame_bgr = img
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w*3, QImage.Format_RGB888)
        else:
            qimg = QImage()
            if not qimg.loadFromData(jpeg_bytes, "JPG"): return
            w, h = qimg.width(), qimg.height()
        self.preview.set_pixmap_scaled(QPixmap.fromImage(qimg))

        now = time.time()
        self.frame_times.append(now)
        fps = 0
        if len(self.frame_times) >= 2:
            dt = self.frame_times[-1] - self.frame_times[0]
            fps = (len(self.frame_times) - 1) / dt if dt > 0 else 0
        kb = len(jpeg_bytes) / 1024
        self.lbl_info.setText(
            f"{w}×{h}  |  Frame #{self.frame_count}  |  {fps:.1f} FPS  |  {kb:.1f} KB"
        )


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA DEPTH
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
        norm = np.zeros_like(arr, dtype=np.uint8)
        mask = arr > 0
        if d_max > d_min:
            norm[mask] = 255 - ((arr[mask].astype(np.float32) - d_min)
                                / (d_max - d_min) * 255).astype(np.uint8)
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
                col.addWidget(a); col.addWidget(v); col.addWidget(u); r.addLayout(col)
                lbls.append(v)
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

    def update_imu(self, temp, ax, ay, az, gx, gy, gz):
        self.count += 1
        self.lbl_temp.setText(f"{temp:.2f}")
        for l, v in zip(self.acc_lbls, [ax,ay,az]): l.setText(f"{v:.4f}")
        for l, v in zip(self.gyr_lbls, [gx,gy,gz]): l.setText(f"{v:.4f}")
        self.lbl_count.setText(f"Muestras: {self.count}")


# ════════════════════════════════════════════════════════════════════════════
#   VISOR 3D — QGLWidget con rotacion / zoom / paneo
# ════════════════════════════════════════════════════════════════════════════
class CloudViewer(QGLWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 360)
        self.points = None      # numpy array (N, 3) float32 en metros
        self.colors = None      # numpy array (N, 3) uint8

        # Camara orbital
        self.rot_x = -20.0
        self.rot_y =  30.0
        self.zoom  =  3.0       # distancia en metros
        self.pan_x =  0.0
        self.pan_y =  0.0
        self.last_mouse = None
        self.mouse_btn = None

    def set_cloud(self, points_xyz_mm, colors_rgb):
        # Convertir mm -> m para la escala
        self.points = points_xyz_mm.astype(np.float32) / 1000.0
        self.colors = colors_rgb
        self.update()

    def initializeGL(self):
        glClearColor(0.06, 0.06, 0.10, 1.0)
        glEnable(GL_DEPTH_TEST)
        glPointSize(2.0)

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION); glLoadIdentity()
        gluPerspective(45.0, float(w) / max(h, 1), 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(self.pan_x, self.pan_y, -self.zoom)
        glRotatef(self.rot_x, 1, 0, 0)
        glRotatef(self.rot_y, 0, 1, 0)

        # Ejes XYZ de referencia (1 metro cada uno)
        glBegin(GL_LINES)
        glColor3ub(255, 80, 80);  glVertex3f(0,0,0); glVertex3f(1,0,0)  # X rojo
        glColor3ub(80, 255, 80);  glVertex3f(0,0,0); glVertex3f(0,1,0)  # Y verde
        glColor3ub(80, 80, 255);  glVertex3f(0,0,0); glVertex3f(0,0,1)  # Z azul
        glEnd()

        # Nube
        if self.points is not None and len(self.points) > 0:
            glBegin(GL_POINTS)
            for i in range(len(self.points)):
                c = self.colors[i]
                glColor3ub(int(c[0]), int(c[1]), int(c[2]))
                p = self.points[i]
                # OpenGL: Y arriba, Z hacia el observador. Femto Bolt:
                # X derecha, Y abajo, Z hacia adelante. Invertimos Y y Z.
                glVertex3f(p[0], -p[1], -p[2])
            glEnd()

    # ── Interaccion con raton ───────────────────────────────────────────
    def mousePressEvent(self, e):
        self.last_mouse = (e.x(), e.y())
        self.mouse_btn = e.button()

    def mouseMoveEvent(self, e):
        if self.last_mouse is None: return
        dx = e.x() - self.last_mouse[0]
        dy = e.y() - self.last_mouse[1]
        if self.mouse_btn == Qt.LeftButton:
            self.rot_y += dx * 0.4
            self.rot_x += dy * 0.4
        elif self.mouse_btn == Qt.RightButton:
            self.pan_x += dx * 0.005
            self.pan_y -= dy * 0.005
        self.last_mouse = (e.x(), e.y())
        self.update()

    def wheelEvent(self, e):
        delta = e.angleDelta().y() / 120.0
        self.zoom *= (0.9 ** delta)
        self.zoom = max(0.2, min(self.zoom, 50.0))
        self.update()

    def reset_view(self):
        self.rot_x, self.rot_y = -20.0, 30.0
        self.zoom = 3.0
        self.pan_x = self.pan_y = 0.0
        self.update()


# ════════════════════════════════════════════════════════════════════════════
#   PESTAÑA 3D
# ════════════════════════════════════════════════════════════════════════════
class CloudTab(QWidget):
    sig_save_ply = pyqtSignal()      # boton "Guardar PLY"
    sig_toggle   = pyqtSignal(bool)  # ON/OFF de stream
    sig_stride   = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(8)

        if HAS_GL:
            self.viewer = CloudViewer()
            layout.addWidget(self.viewer, 1)
        else:
            warn = QLabel("PyOpenGL no esta instalado.\n\npip install PyOpenGL")
            warn.setAlignment(Qt.AlignCenter)
            warn.setStyleSheet("color:#aaaacc; font-size: 14px; padding: 60px;")
            layout.addWidget(warn, 1)
            self.viewer = None

        # Controles
        ctrl = QHBoxLayout()
        self.chk_stream = QCheckBox("Visualizar en vivo")
        self.chk_stream.toggled.connect(self.sig_toggle.emit)
        ctrl.addWidget(self.chk_stream)

        ctrl.addWidget(QLabel("Submuestreo:"))
        self.cmb_stride = QComboBox()
        self.cmb_stride.addItems(["1 (denso)", "2", "4 (rapido)", "8 (muy rapido)"])
        self.cmb_stride.setCurrentIndex(2)
        self.cmb_stride.currentIndexChanged.connect(self._on_stride_changed)
        ctrl.addWidget(self.cmb_stride)

        ctrl.addStretch()

        self.btn_reset = QPushButton("Resetear vista")
        self.btn_reset.clicked.connect(lambda: self.viewer.reset_view() if self.viewer else None)
        ctrl.addWidget(self.btn_reset)

        self.btn_save = QPushButton("Guardar PLY")
        self.btn_save.setStyleSheet(
            "QPushButton { background:#22aa66; color:white; border-radius:4px;"
            " padding:6px 12px; }"
            "QPushButton:hover { background:#1a8850; }"
        )
        self.btn_save.clicked.connect(self.sig_save_ply.emit)
        ctrl.addWidget(self.btn_save)

        layout.addLayout(ctrl)

        self.lbl_stats = QLabel("–"); self.lbl_stats.setAlignment(Qt.AlignCenter)
        self.lbl_stats.setStyleSheet("color:#8888aa; font-size: 11px;")
        layout.addWidget(self.lbl_stats)

        self.cloud_count = 0
        self.cloud_times = deque(maxlen=20)

    def _on_stride_changed(self, idx):
        m = {0: 1, 1: 2, 2: 4, 3: 8}
        self.sig_stride.emit(m.get(idx, 4))

    def update_cloud(self, payload):
        # payload = N puntos · 15 bytes (12 XYZ float32 + 3 RGB uint8)
        n = len(payload) // 15
        if n == 0: return
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(n, 15)
        xyz = np.frombuffer(arr[:, :12].tobytes(), dtype=np.float32).reshape(n, 3)
        rgb = arr[:, 12:15].copy()

        if self.viewer:
            self.viewer.set_cloud(xyz, rgb)

        self.cloud_count += 1
        self.cloud_times.append(time.time())
        fps = 0
        if len(self.cloud_times) >= 2:
            dt = self.cloud_times[-1] - self.cloud_times[0]
            fps = (len(self.cloud_times) - 1) / dt if dt > 0 else 0
        self.lbl_stats.setText(
            f"{n:,} puntos  |  {fps:.1f} FPS  |  Click izq: rotar · Click der: panear · Rueda: zoom"
        )


# ════════════════════════════════════════════════════════════════════════════
#   PANEL DE CONTROL
# ════════════════════════════════════════════════════════════════════════════
class ControlPanel(QWidget):
    cmd_start    = pyqtSignal(int, int)
    cmd_stop     = pyqtSignal()
    cmd_exposure = pyqtSignal(int)
    cmd_gain     = pyqtSignal(int)
    cmd_quality  = pyqtSignal(int)
    cmd_record   = pyqtSignal(bool)        # True=iniciar, False=parar
    cmd_snapshot = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setFixedWidth(240)
        layout = QVBoxLayout(self); layout.setContentsMargins(8,8,8,8); layout.setSpacing(8)

        title = QLabel("Femto Bolt"); title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #ccccff;"); layout.addWidget(title)
        sub = QLabel("Panel de control"); sub.setStyleSheet("color: #666688; font-size: 11px;")
        layout.addWidget(sub)
        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color: #333355;")
        layout.addWidget(sep)

        # ── Resolucion / FPS ──
        rb = QGroupBox("Resolución"); rb.setStyleSheet(self._gs())
        QVBoxLayout(rb).addWidget(self._make_combo("cmb_res", ["720p","1080p","1440p","2160p (4K)"], 0))
        layout.addWidget(rb)

        fb = QGroupBox("FPS"); fb.setStyleSheet(self._gs())
        QVBoxLayout(fb).addWidget(self._make_combo("cmb_fps", ["5 FPS","15 FPS","30 FPS"], 1))
        layout.addWidget(fb)

        # ── Boton START ──
        self.btn_start = QPushButton("  Encender cámara"); self.btn_start.setCheckable(True)
        self.btn_start.setStyleSheet(self._bs("#22aa66", "#1a8850"))
        self.btn_start.clicked.connect(self._on_start_stop)
        layout.addWidget(self.btn_start)

        # ── Botones REC y SNAPSHOT ──
        rec_row = QHBoxLayout()
        self.btn_rec = QPushButton("● REC"); self.btn_rec.setCheckable(True)
        self.btn_rec.setStyleSheet(self._bs("#cc5544", "#aa3322"))
        self.btn_rec.setEnabled(False)
        self.btn_rec.clicked.connect(self._on_rec_clicked)
        rec_row.addWidget(self.btn_rec)

        self.btn_snap = QPushButton("Captura")
        self.btn_snap.setStyleSheet(self._bs("#5577cc", "#3344aa"))
        self.btn_snap.setEnabled(False)
        self.btn_snap.clicked.connect(self.cmd_snapshot.emit)
        rec_row.addWidget(self.btn_snap)
        layout.addLayout(rec_row)

        sep2 = QFrame(); sep2.setFrameShape(QFrame.HLine); sep2.setStyleSheet("color: #333355;")
        layout.addWidget(sep2)

        # ── Exposicion ──
        eb = QGroupBox("Exposición"); eb.setStyleSheet(self._gs())
        el = QVBoxLayout(eb)
        self.chk_auto_exp = QCheckBox("Auto"); self.chk_auto_exp.setChecked(True)
        self.chk_auto_exp.stateChanged.connect(self._on_exp_auto)
        el.addWidget(self.chk_auto_exp)
        self.sld_exp = QSlider(Qt.Horizontal); self.sld_exp.setRange(488, 200000)
        self.sld_exp.setValue(15000); self.sld_exp.setEnabled(False)
        self.sld_exp.valueChanged.connect(self._on_exp_changed); el.addWidget(self.sld_exp)
        self.lbl_exp_val = QLabel("Auto"); self.lbl_exp_val.setStyleSheet("color:#8888aa; font-size:10px;")
        el.addWidget(self.lbl_exp_val); layout.addWidget(eb)

        # ── Ganancia ──
        gb = QGroupBox("Ganancia"); gb.setStyleSheet(self._gs())
        gl = QVBoxLayout(gb)
        self.chk_auto_gain = QCheckBox("Auto"); self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.stateChanged.connect(self._on_gain_auto)
        gl.addWidget(self.chk_auto_gain)
        self.sld_gain = QSlider(Qt.Horizontal); self.sld_gain.setRange(0, 255)
        self.sld_gain.setValue(128); self.sld_gain.setEnabled(False)
        self.sld_gain.valueChanged.connect(self._on_gain_changed); gl.addWidget(self.sld_gain)
        self.lbl_gain_val = QLabel("Auto"); self.lbl_gain_val.setStyleSheet("color:#8888aa; font-size:10px;")
        gl.addWidget(self.lbl_gain_val); layout.addWidget(gb)

        # ── Calidad JPEG ──
        qb = QGroupBox("Calidad JPEG"); qb.setStyleSheet(self._gs())
        ql = QVBoxLayout(qb)
        self.sld_qual = QSlider(Qt.Horizontal); self.sld_qual.setRange(10, 100); self.sld_qual.setValue(75)
        self.sld_qual.valueChanged.connect(self._on_qual_changed); ql.addWidget(self.sld_qual)
        self.lbl_qual_val = QLabel("75 %"); self.lbl_qual_val.setStyleSheet("color:#8888aa; font-size:10px;")
        ql.addWidget(self.lbl_qual_val); layout.addWidget(qb)

        layout.addStretch()

        self.lbl_estado = QLabel("● Desconectado")
        self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
        layout.addWidget(self.lbl_estado)

    # ── helpers ──
    def _make_combo(self, attr, items, idx):
        c = QComboBox(); c.addItems(items); c.setCurrentIndex(idx)
        setattr(self, attr, c); return c

    @staticmethod
    def _gs():
        return ("QGroupBox { color: #aaaacc; border: 1px solid #333355;"
                " border-radius: 6px; margin-top: 6px; padding-top: 4px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 8px; }")

    @staticmethod
    def _bs(c, h):
        return (f"QPushButton {{ background: {c}; color: white;"
                f" border-radius: 6px; padding: 8px; font-size: 12px; }}"
                f"QPushButton:hover {{ background: {h}; }}"
                f"QPushButton:checked {{ background: #aa3333; }}"
                f"QPushButton:disabled {{ background: #333344; color: #666677; }}")

    # ── slots ──
    def _on_start_stop(self, checked):
        if checked:
            self.btn_start.setText("  Detener cámara")
            r_map = {0:720,1:1080,2:1440,3:2160}
            f_map = {0:5,1:15,2:30}
            self.cmd_start.emit(r_map[self.cmb_res.currentIndex()],
                                f_map[self.cmb_fps.currentIndex()])
        else:
            self.btn_start.setText("  Encender cámara")
            self.cmd_stop.emit()

    def _on_rec_clicked(self, checked):
        if checked:
            self.btn_rec.setText("■ STOP REC")
        else:
            self.btn_rec.setText("● REC")
        self.cmd_record.emit(checked)

    def _on_exp_auto(self, st):
        auto = (st == Qt.Checked); self.sld_exp.setEnabled(not auto)
        if auto: self.lbl_exp_val.setText("Auto"); self.cmd_exposure.emit(0)
        else:    self._on_exp_changed(self.sld_exp.value())

    def _on_exp_changed(self, v):
        self.lbl_exp_val.setText(f"{v} µs"); self.cmd_exposure.emit(v)

    def _on_gain_auto(self, st):
        auto = (st == Qt.Checked); self.sld_gain.setEnabled(not auto)
        if auto: self.lbl_gain_val.setText("Auto"); self.cmd_gain.emit(0)
        else:    self._on_gain_changed(self.sld_gain.value())

    def _on_gain_changed(self, v):
        self.lbl_gain_val.setText(str(v)); self.cmd_gain.emit(v)

    def _on_qual_changed(self, v):
        self.lbl_qual_val.setText(f"{v} %"); self.cmd_quality.emit(v)

    def set_connected(self, c):
        if c:
            self.lbl_estado.setText("● Transmitiendo")
            self.lbl_estado.setStyleSheet("color: #44cc88; font-size: 11px;")
            self.btn_rec.setEnabled(True)
            self.btn_snap.setEnabled(True)
        else:
            self.lbl_estado.setText("● Desconectado")
            self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
            self.btn_start.setChecked(False)
            self.btn_start.setText("  Encender cámara")
            self.btn_rec.setChecked(False); self.btn_rec.setText("● REC")
            self.btn_rec.setEnabled(False); self.btn_snap.setEnabled(False)


# ════════════════════════════════════════════════════════════════════════════
#   VENTANA PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Femto Bolt — Panel de control v5")
        self.setMinimumSize(1100, 650)
        self._apply_dark_theme()

        # Carpeta de salida (capturas/grabaciones)
        self.output_dir = os.path.join(os.path.dirname(__file__), "capturas")
        os.makedirs(self.output_dir, exist_ok=True)

        # Lanzar proceso C++
        exe_path = os.path.join(os.path.dirname(__file__), "captura_gui2.exe")
        if not os.path.exists(exe_path):
            exe_path = "captura_gui2.exe"
        try:
            self.process = subprocess.Popen(
                [exe_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except FileNotFoundError:
            QMessageBox.critical(self, "Error",
                f"No se encontró captura_gui.exe.\n\nRuta buscada: {exe_path}")
            sys.exit(1)

        # Hilo lector
        self.reader = ReaderThread(self.process)
        self.reader.sig_color.connect(self._on_color)
        self.reader.sig_depth.connect(self._on_depth)
        self.reader.sig_cloud.connect(self._on_cloud)
        self.reader.sig_imu.connect(self._on_imu)
        self.reader.sig_status.connect(self._on_status)
        self.reader.sig_error.connect(self._on_error)
        self.reader.start()

        # Layout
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
        self.tab_imu   = IMUTab()
        self.tab_cloud = CloudTab()
        self.tab_cloud.sig_save_ply.connect(self._save_ply_now)
        self.tab_cloud.sig_toggle.connect(self._cmd_cloud_toggle)
        self.tab_cloud.sig_stride.connect(self._cmd_cloud_stride)
        self.tabs.addTab(self.tab_color, "Color")
        self.tabs.addTab(self.tab_depth, "Profundidad")
        self.tabs.addTab(self.tab_cloud, "Nube 3D")
        self.tabs.addTab(self.tab_imu,   "IMU")
        root.addWidget(self.tabs, 1)

        self.statusBar().setStyleSheet("color: #666688; font-size: 10px;")
        self.statusBar().showMessage(f"Listo. Carpeta de salida: {self.output_dir}")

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

    # ── envio de comandos ────────────────────────────────────────────────
    def _send(self, cmd):
        try:
            if self.process and self.process.poll() is None:
                self.process.stdin.write((cmd + "\n").encode("utf-8"))
                self.process.stdin.flush()
        except Exception as e:
            self.statusBar().showMessage(f"Error: {e}")

    def _cmd_start(self, r, f):    self._send(f"START {r} {f}")
    def _cmd_stop(self):           self._send("STOP"); self.ctrl.set_connected(False)
    def _cmd_exposure(self, v):    self._send(f"SET_EXPOSURE {v}")
    def _cmd_gain(self, v):        self._send(f"SET_GAIN {v}")
    def _cmd_quality(self, v):     self._send(f"SET_QUALITY {v}")
    def _cmd_cloud_toggle(self, on): self._send("CLOUD_ON" if on else "CLOUD_OFF")
    def _cmd_cloud_stride(self, s): self._send(f"CLOUD_STRIDE {s}")

    def _cmd_record(self, start):
        if start:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.output_dir, f"grabacion_{ts}.mkv")
            # Reemplazar \\ por / para que el SDK no se confunda
            self._send(f"REC_START {path}")
        else:
            self._send("REC_STOP")

    def _cmd_snapshot(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.output_dir, f"snapshot_{ts}")
        self._send(f"SNAPSHOT {prefix}")

    def _save_ply_now(self):
        # Reutilizamos el mecanismo de SNAPSHOT (genera PNG+PLY).
        # El usuario puede borrar el PNG si solo quiere el PLY.
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.output_dir, f"nube_{ts}")
        self._send(f"SNAPSHOT {prefix}")
        self.statusBar().showMessage(f"Guardando nube en {prefix}.ply ...", 3000)

    # ── slots de datos ────────────────────────────────────────────────────
    def _on_color(self, jpeg): self.tab_color.update_frame(jpeg)
    def _on_depth(self, w, h, d): self.tab_depth.update_frame(w, h, d)
    def _on_cloud(self, payload): self.tab_cloud.update_cloud(payload)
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

    # ── cierre limpio ────────────────────────────────────────────────────
    def closeEvent(self, ev):
        self._send("QUIT")
        self.reader.stop()
        self.reader.wait(2000)
        try:
            self.process.stdin.close()
            self.process.wait(timeout=3)
        except Exception:
            self.process.kill()
        ev.accept()


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("FemtoBolt GUI")
    win = MainWindow(); win.show()
    sys.exit(app.exec_())
