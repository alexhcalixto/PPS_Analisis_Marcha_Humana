"""
femtobolt_gui.py
Interfaz grafica para la camara Orbbec Femto Bolt.

Requiere:
    pip install PyQt5 numpy opencv-python

Uso:
    1. Compilar captura_gui.cpp (ver instrucciones en ese archivo)
    2. Poner captura_gui.exe en la misma carpeta que este script
    3. python femtobolt_gui.py
"""

import sys
import os
import base64
import subprocess
import threading
import time
from collections import deque
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QPushButton, QSlider, QComboBox, QGroupBox,
    QGridLayout, QSpinBox, QCheckBox, QStatusBar, QSizePolicy,
    QFrame
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QMutex, QTimer
)
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QPalette, QColor
)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ─────────────────────────────────────────────────────────────────────────────
#  Hilo lector de stdout del proceso C++  (protocolo BINARIO v4)
# ─────────────────────────────────────────────────────────────────────────────
#
#  Cada mensaje desde C++ tiene un encabezado de 16 bytes seguido del payload:
#    bytes 0-3   : magic    "FRMB"
#    byte  4     : tag      'C' = color JPEG, 'D' = depth uint16, 'T' = texto
#    byte  5     : reservado
#    bytes 6-7   : width    (uint16 LE)
#    bytes 8-9   : height   (uint16 LE)
#    bytes 10-13 : payload_size (uint32 LE)
#    bytes 14-15 : reservado
#  Luego payload_size bytes de datos.
#
class ReaderThread(QThread):
    """Lee mensajes binarios del proceso C++ y emite señales tipadas."""

    sig_color  = pyqtSignal(bytes)              # JPEG bytes (decodifica el slot)
    sig_depth  = pyqtSignal(int, int, bytes)    # w, h, uint16 bytes
    sig_imu    = pyqtSignal(float, float, float, float,
                            float, float, float)
    sig_status = pyqtSignal(str)
    sig_error  = pyqtSignal(str)

    def __init__(self, process):
        super().__init__()
        self.process = process
        self._stop   = False

    def stop(self):
        self._stop = True

    def _read_exact(self, n):
        """Lee exactamente n bytes del pipe. Devuelve None si EOF."""
        buf = bytearray()
        while len(buf) < n and not self._stop:
            chunk = self.process.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == n else None

    def run(self):
        import struct
        # Bucle: leer 16 bytes de header, validar magic, leer payload exacto.
        # Si se pierde sincronizacion, descartamos byte por byte hasta encontrar
        # el siguiente "FRMB" - resincronizacion automatica.
        sync_buf = bytearray()
        while not self._stop:
            try:
                # Buscar magic "FRMB"
                while len(sync_buf) < 4 and not self._stop:
                    b = self.process.stdout.read(1)
                    if not b:
                        return
                    sync_buf.extend(b)

                if bytes(sync_buf[:4]) != b'FRMB':
                    # Desplazar un byte y seguir buscando
                    sync_buf = sync_buf[1:]
                    continue

                # Tenemos magic, leer resto del header (12 bytes mas)
                rest = self._read_exact(12)
                if rest is None:
                    return

                tag           = chr(rest[0])
                width         = struct.unpack_from('<H', rest, 2)[0]
                height        = struct.unpack_from('<H', rest, 4)[0]
                payload_size  = struct.unpack_from('<I', rest, 6)[0]

                # Validacion de cordura: payload no deberia exceder 50MB
                if payload_size > 50 * 1024 * 1024:
                    sync_buf = bytearray()
                    continue

                payload = self._read_exact(payload_size) if payload_size > 0 else b''
                if payload is None:
                    return

                sync_buf = bytearray()  # reset para proximo mensaje

                # Despachar segun tag
                if tag == 'C':
                    # Color: payload es JPEG completo
                    self.sig_color.emit(payload)

                elif tag == 'D':
                    # Depth: payload es uint16 raw, validar tamaño
                    if len(payload) == width * height * 2:
                        self.sig_depth.emit(width, height, payload)

                elif tag == 'T':
                    # Texto: STATUS, ERROR, IMU
                    try:
                        line = payload.decode('utf-8', errors='replace')
                    except Exception:
                        continue

                    if line.startswith('IMU:'):
                        vals = line[4:].split(':')
                        if len(vals) == 7:
                            try:
                                self.sig_imu.emit(*[float(v) for v in vals])
                            except Exception:
                                pass
                    elif line.startswith('STATUS:'):
                        self.sig_status.emit(line[7:])
                    elif line.startswith('ERROR:'):
                        self.sig_error.emit(line[6:])

            except Exception:
                # Cualquier error -> intentar resincronizar
                sync_buf = bytearray()
                continue


# ─────────────────────────────────────────────────────────────────────────────
#  Widget de preview de imagen (reutilizable para color y depth)
# ─────────────────────────────────────────────────────────────────────────────
class PreviewLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #1a1a2e; border-radius: 8px;")
        self.setText("Sin señal")
        self.setFont(QFont("Segoe UI", 12))
        self.setStyleSheet(
            "background-color: #0f0f1a;"
            "color: #555577;"
            "border-radius: 8px;"
            "border: 1px solid #222244;"
        )

    def set_pixmap_scaled(self, pixmap: QPixmap):
        self.setPixmap(
            pixmap.scaled(self.size(), Qt.KeepAspectRatio,
                          Qt.SmoothTransformation)
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Pestaña Color
# ─────────────────────────────────────────────────────────────────────────────
class ColorTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self.preview = PreviewLabel()
        layout.addWidget(self.preview)

        # Info
        self.lbl_info = QLabel("–")
        self.lbl_info.setAlignment(Qt.AlignCenter)
        self.lbl_info.setStyleSheet("color: #8888aa; font-size: 11px;")
        layout.addWidget(self.lbl_info)

        self.frame_count = 0
        self.frame_times = deque(maxlen=30)  # ultimos 30 frames para calcular FPS

    def update_frame(self, jpeg_bytes: bytes):
        # El payload viene como JPEG comprimido. Decodificamos con OpenCV
        # (mas rapido que QImage.loadFromData para JPEG grandes).
        self.frame_count += 1
        if HAS_CV2:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # devuelve BGR
            if img is None:
                return
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format_RGB888)
        else:
            # Fallback sin OpenCV: usar QImage para decodificar
            qimg = QImage()
            if not qimg.loadFromData(jpeg_bytes, "JPG"):
                return
            w, h = qimg.width(), qimg.height()
        self.preview.set_pixmap_scaled(QPixmap.fromImage(qimg))

        # Calculo de FPS basado en los ultimos 30 frames
        now = time.time()
        self.frame_times.append(now)
        if len(self.frame_times) >= 2:
            elapsed = self.frame_times[-1] - self.frame_times[0]
            fps = (len(self.frame_times) - 1) / elapsed if elapsed > 0 else 0
        else:
            fps = 0
        size_kb = len(jpeg_bytes) / 1024
        self.lbl_info.setText(
            f"Resolución: {w}×{h}  |  Frame #{self.frame_count}  "
            f"|  {fps:.1f} FPS  |  {size_kb:.1f} KB/frame"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Pestaña Depth
# ─────────────────────────────────────────────────────────────────────────────
class DepthTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self.preview = PreviewLabel()
        layout.addWidget(self.preview)

        info_row = QHBoxLayout()
        self.lbl_min  = QLabel("Min: –")
        self.lbl_max  = QLabel("Max: –")
        self.lbl_mean = QLabel("Media: –")
        for lbl in [self.lbl_min, self.lbl_max, self.lbl_mean]:
            lbl.setStyleSheet("color: #8888aa; font-size: 11px;")
            lbl.setAlignment(Qt.AlignCenter)
            info_row.addWidget(lbl)
        layout.addLayout(info_row)

        # Leyenda del heatmap
        legend = QLabel("Azul = lejos  ·  Rojo = cerca")
        legend.setAlignment(Qt.AlignCenter)
        legend.setStyleSheet("color: #6666aa; font-size: 10px;")
        layout.addWidget(legend)

    def update_frame(self, w: int, h: int, data: bytes):
        arr = np.frombuffer(data, dtype=np.uint16).reshape(h, w)
        # Filtrar ceros (sin lectura)
        valid = arr[arr > 0]
        if len(valid) == 0:
            return

        d_min, d_max = valid.min(), valid.max()
        d_mean = valid.mean()

        # Normalizar a 0-255
        norm = np.zeros_like(arr, dtype=np.uint8)
        mask = arr > 0
        if d_max > d_min:
            norm[mask] = (
                255 - ((arr[mask].astype(np.float32) - d_min)
                       / (d_max - d_min) * 255).astype(np.uint8)
            )

        # Heatmap COLORMAP_JET via OpenCV si disponible, si no escala de grises
        if HAS_CV2:
            colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
            rgb     = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format_RGB888)
        else:
            qimg = QImage(norm.tobytes(), w, h, w, QImage.Format_Grayscale8)

        self.preview.set_pixmap_scaled(QPixmap.fromImage(qimg))
        self.lbl_min.setText(f"Min: {d_min} mm")
        self.lbl_max.setText(f"Max: {d_max} mm")
        self.lbl_mean.setText(f"Media: {d_mean:.0f} mm")


# ─────────────────────────────────────────────────────────────────────────────
#  Pestaña IMU
# ─────────────────────────────────────────────────────────────────────────────
class IMUTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        style_val  = "color: #e0e0ff; font-size: 18px; font-weight: bold;"
        style_lbl  = "color: #8888aa; font-size: 11px;"
        style_unit = "color: #6666aa; font-size: 11px;"

        def make_row(label_text, unit_text):
            box = QGroupBox(label_text)
            box.setStyleSheet(
                "QGroupBox { color: #aaaacc; border: 1px solid #333355;"
                " border-radius: 6px; margin-top: 6px; padding: 6px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 8px; }"
            )
            row = QHBoxLayout(box)
            lbls = []
            for axis in ["X", "Y", "Z"]:
                col = QVBoxLayout()
                a = QLabel(axis)
                a.setStyleSheet(style_lbl)
                a.setAlignment(Qt.AlignCenter)
                v = QLabel("–")
                v.setStyleSheet(style_val)
                v.setAlignment(Qt.AlignCenter)
                u = QLabel(unit_text)
                u.setStyleSheet(style_unit)
                u.setAlignment(Qt.AlignCenter)
                col.addWidget(a)
                col.addWidget(v)
                col.addWidget(u)
                row.addLayout(col)
                lbls.append(v)
            return box, lbls

        # Temperatura
        temp_box = QGroupBox("Temperatura interna")
        temp_box.setStyleSheet(
            "QGroupBox { color: #aaaacc; border: 1px solid #333355;"
            " border-radius: 6px; margin-top: 6px; padding: 6px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; }"
        )
        tl = QHBoxLayout(temp_box)
        self.lbl_temp = QLabel("–")
        self.lbl_temp.setStyleSheet(style_val)
        self.lbl_temp.setAlignment(Qt.AlignCenter)
        tl.addWidget(self.lbl_temp)
        tl.addWidget(QLabel("°C"))
        layout.addWidget(temp_box)

        accel_box, self.acc_lbls = make_row("Acelerómetro", "m/s²")
        gyro_box,  self.gyr_lbls = make_row("Giroscopio",   "rad/s")
        layout.addWidget(accel_box)
        layout.addWidget(gyro_box)
        layout.addStretch()

        # Contador de muestras
        self.lbl_count = QLabel("Muestras recibidas: 0")
        self.lbl_count.setStyleSheet("color: #555577; font-size: 10px;")
        self.lbl_count.setAlignment(Qt.AlignRight)
        layout.addWidget(self.lbl_count)
        self.count = 0

    def update_imu(self, temp, ax, ay, az, gx, gy, gz):
        self.count += 1
        self.lbl_temp.setText(f"{temp:.2f}")
        for lbl, v in zip(self.acc_lbls, [ax, ay, az]):
            lbl.setText(f"{v:.4f}")
        for lbl, v in zip(self.gyr_lbls, [gx, gy, gz]):
            lbl.setText(f"{v:.4f}")
        self.lbl_count.setText(f"Muestras recibidas: {self.count}")


# ─────────────────────────────────────────────────────────────────────────────
#  Panel de control (lado izquierdo)
# ─────────────────────────────────────────────────────────────────────────────
class ControlPanel(QWidget):
    """Emite señales con los comandos que quiere enviar al proceso C++."""

    cmd_start    = pyqtSignal(int, int)   # res, fps
    cmd_stop     = pyqtSignal()
    cmd_exposure = pyqtSignal(int)        # us  (0 = auto)
    cmd_gain     = pyqtSignal(int)        # val (0 = auto)
    cmd_quality  = pyqtSignal(int)        # 1-100 calidad JPEG

    def __init__(self):
        super().__init__()
        self.setFixedWidth(220)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # ── Encabezado ──
        title = QLabel("Femto Bolt")
        title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #ccccff;")
        layout.addWidget(title)

        subtitle = QLabel("Panel de control")
        subtitle.setStyleSheet("color: #666688; font-size: 11px;")
        layout.addWidget(subtitle)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #333355;")
        layout.addWidget(sep)

        # ── Resolución ──
        res_box = QGroupBox("Resolución")
        res_box.setStyleSheet(self._grp_style())
        rl = QVBoxLayout(res_box)
        self.cmb_res = QComboBox()
        self.cmb_res.addItems(["720p", "1080p", "1440p", "2160p (4K)"])
        self.cmb_res.setCurrentIndex(0)
        rl.addWidget(self.cmb_res)
        layout.addWidget(res_box)

        # ── FPS ──
        fps_box = QGroupBox("Cuadros por segundo")
        fps_box.setStyleSheet(self._grp_style())
        fl = QVBoxLayout(fps_box)
        self.cmb_fps = QComboBox()
        self.cmb_fps.addItems(["5 FPS", "15 FPS", "30 FPS"])
        self.cmb_fps.setCurrentIndex(1)
        fl.addWidget(self.cmb_fps)
        layout.addWidget(fps_box)

        # ── Botones Inicio / Parada ──
        self.btn_start = QPushButton("  Encender cámara")
        self.btn_start.setCheckable(True)
        self.btn_start.setStyleSheet(self._btn_style("#22aa66", "#1a8850"))
        self.btn_start.clicked.connect(self._on_start_stop)
        layout.addWidget(self.btn_start)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #333355;")
        layout.addWidget(sep2)

        # ── Exposición ──
        exp_box = QGroupBox("Exposición")
        exp_box.setStyleSheet(self._grp_style())
        el = QVBoxLayout(exp_box)
        self.chk_auto_exp = QCheckBox("Auto")
        self.chk_auto_exp.setChecked(True)
        self.chk_auto_exp.stateChanged.connect(self._on_exp_auto)
        el.addWidget(self.chk_auto_exp)
        self.sld_exp = QSlider(Qt.Horizontal)
        self.sld_exp.setRange(488, 200000)   # microsegundos (rango K4A)
        self.sld_exp.setValue(15000)
        self.sld_exp.setEnabled(False)
        self.sld_exp.valueChanged.connect(self._on_exp_changed)
        el.addWidget(self.sld_exp)
        self.lbl_exp_val = QLabel("Auto")
        self.lbl_exp_val.setStyleSheet("color:#8888aa; font-size:10px;")
        el.addWidget(self.lbl_exp_val)
        layout.addWidget(exp_box)

        # ── Ganancia ──
        gain_box = QGroupBox("Ganancia")
        gain_box.setStyleSheet(self._grp_style())
        gl = QVBoxLayout(gain_box)
        self.chk_auto_gain = QCheckBox("Auto")
        self.chk_auto_gain.setChecked(True)
        self.chk_auto_gain.stateChanged.connect(self._on_gain_auto)
        gl.addWidget(self.chk_auto_gain)
        self.sld_gain = QSlider(Qt.Horizontal)
        self.sld_gain.setRange(0, 255)
        self.sld_gain.setValue(128)
        self.sld_gain.setEnabled(False)
        self.sld_gain.valueChanged.connect(self._on_gain_changed)
        gl.addWidget(self.sld_gain)
        self.lbl_gain_val = QLabel("Auto")
        self.lbl_gain_val.setStyleSheet("color:#8888aa; font-size:10px;")
        gl.addWidget(self.lbl_gain_val)
        layout.addWidget(gain_box)

        # ── Calidad JPEG ──
        qual_box = QGroupBox("Calidad JPEG")
        qual_box.setStyleSheet(self._grp_style())
        ql = QVBoxLayout(qual_box)
        self.sld_qual = QSlider(Qt.Horizontal)
        self.sld_qual.setRange(10, 100)
        self.sld_qual.setValue(75)
        self.sld_qual.valueChanged.connect(self._on_qual_changed)
        ql.addWidget(self.sld_qual)
        self.lbl_qual_val = QLabel("75 %")
        self.lbl_qual_val.setStyleSheet("color:#8888aa; font-size:10px;")
        ql.addWidget(self.lbl_qual_val)
        layout.addWidget(qual_box)

        layout.addStretch()

        # ── Indicador de estado ──
        self.lbl_estado = QLabel("● Desconectado")
        self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
        layout.addWidget(self.lbl_estado)

    # ── Helpers de estilo ──────────────────────────────────────────────────
    @staticmethod
    def _grp_style():
        return (
            "QGroupBox { color: #aaaacc; border: 1px solid #333355;"
            " border-radius: 6px; margin-top: 6px; padding-top: 4px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; }"
        )

    @staticmethod
    def _btn_style(color_on, color_hover):
        return (
            f"QPushButton {{ background: {color_on}; color: white;"
            f" border-radius: 6px; padding: 8px; font-size: 12px; }}"
            f"QPushButton:hover {{ background: {color_hover}; }}"
            f"QPushButton:checked {{ background: #aa3333; }}"
        )

    # ── Slots ──────────────────────────────────────────────────────────────
    def _on_start_stop(self, checked):
        if checked:
            self.btn_start.setText("  Detener cámara")
            res_map = {0: 720, 1: 1080, 2: 1440, 3: 2160}
            fps_map = {0: 5,   1: 15,   2: 30}
            r = res_map[self.cmb_res.currentIndex()]
            f = fps_map[self.cmb_fps.currentIndex()]
            self.cmd_start.emit(r, f)
        else:
            self.btn_start.setText("  Encender cámara")
            self.cmd_stop.emit()

    def _on_exp_auto(self, state):
        auto = (state == Qt.Checked)
        self.sld_exp.setEnabled(not auto)
        if auto:
            self.lbl_exp_val.setText("Auto")
            self.cmd_exposure.emit(0)
        else:
            self._on_exp_changed(self.sld_exp.value())

    def _on_exp_changed(self, value):
        self.lbl_exp_val.setText(f"{value} µs")
        self.cmd_exposure.emit(value)

    def _on_gain_auto(self, state):
        auto = (state == Qt.Checked)
        self.sld_gain.setEnabled(not auto)
        if auto:
            self.lbl_gain_val.setText("Auto")
            self.cmd_gain.emit(0)
        else:
            self._on_gain_changed(self.sld_gain.value())

    def _on_gain_changed(self, value):
        self.lbl_gain_val.setText(str(value))
        self.cmd_gain.emit(value)

    def _on_qual_changed(self, value):
        self.lbl_qual_val.setText(f"{value} %")
        self.cmd_quality.emit(value)

    def set_connected(self, connected: bool):
        if connected:
            self.lbl_estado.setText("● Transmitiendo")
            self.lbl_estado.setStyleSheet("color: #44cc88; font-size: 11px;")
        else:
            self.lbl_estado.setText("● Desconectado")
            self.lbl_estado.setStyleSheet("color: #884444; font-size: 11px;")
            self.btn_start.setChecked(False)
            self.btn_start.setText("  Encender cámara")


# ─────────────────────────────────────────────────────────────────────────────
#  Ventana principal
# ─────────────────────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Femto Bolt — Panel de control")
        self.setMinimumSize(1000, 600)
        self._apply_dark_theme()

        # ── Proceso C++ ──
        exe_path = os.path.join(os.path.dirname(__file__), "captura_gui.exe")
        if not os.path.exists(exe_path):
            # Intentar en carpeta actual
            exe_path = "captura_gui.exe"

        try:
            self.process = subprocess.Popen(
                [exe_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,          # sin buffer en el pipe
                creationflags=subprocess.CREATE_NO_WINDOW,  # sin ventana negra
            )
        except FileNotFoundError:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(
                self, "Error",
                f"No se encontró captura_gui.exe.\n"
                f"Compilalo y ponlo en la misma carpeta que este script.\n\n"
                f"Ruta buscada: {exe_path}"
            )
            sys.exit(1)

        # ── Hilo lector ──
        self.reader = ReaderThread(self.process)
        self.reader.sig_color.connect(self._on_color)
        self.reader.sig_depth.connect(self._on_depth)
        self.reader.sig_imu.connect(self._on_imu)
        self.reader.sig_status.connect(self._on_status)
        self.reader.sig_error.connect(self._on_error)
        self.reader.start()

        # ── Layout ──
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Panel de control (izquierda)
        self.ctrl = ControlPanel()
        self.ctrl.cmd_start.connect(self._cmd_start)
        self.ctrl.cmd_stop.connect(self._cmd_stop)
        self.ctrl.cmd_exposure.connect(self._cmd_exposure)
        self.ctrl.cmd_gain.connect(self._cmd_gain)
        self.ctrl.cmd_quality.connect(self._cmd_quality)
        root.addWidget(self.ctrl)

        # Separador vertical
        line = QFrame()
        line.setFrameShape(QFrame.VLine)
        line.setStyleSheet("color: #222244;")
        root.addWidget(line)

        # Pestañas (derecha)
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
        self.tabs.addTab(self.tab_color, "Color")
        self.tabs.addTab(self.tab_depth, "Profundidad")
        self.tabs.addTab(self.tab_imu,   "IMU")
        root.addWidget(self.tabs, 1)

        # Barra de estado
        self.statusBar().setStyleSheet("color: #666688; font-size: 10px;")
        self.statusBar().showMessage("Listo. Presiona 'Encender cámara' para comenzar.")

    # ── Aplicar tema oscuro ───────────────────────────────────────────────
    def _apply_dark_theme(self):
        app = QApplication.instance()
        p = QPalette()
        dark  = QColor(15, 15, 26)
        mid   = QColor(26, 26, 46)
        light = QColor(37, 37, 64)
        text  = QColor(200, 200, 230)
        p.setColor(QPalette.Window,          dark)
        p.setColor(QPalette.WindowText,      text)
        p.setColor(QPalette.Base,            mid)
        p.setColor(QPalette.AlternateBase,   light)
        p.setColor(QPalette.Text,            text)
        p.setColor(QPalette.Button,          mid)
        p.setColor(QPalette.ButtonText,      text)
        p.setColor(QPalette.Highlight,       QColor(60, 60, 120))
        p.setColor(QPalette.HighlightedText, QColor(230, 230, 255))
        app.setPalette(p)
        app.setStyle("Fusion")

    # ── Enviar comandos al proceso C++ ────────────────────────────────────
    def _send(self, cmd: str):
        try:
            if self.process and self.process.poll() is None:
                data = (cmd + "\n").encode("utf-8")
                self.process.stdin.write(data)
                self.process.stdin.flush()
        except Exception as e:
            self.statusBar().showMessage(f"Error al enviar comando: {e}")

    def _cmd_start(self, res: int, fps: int):
        self._send(f"START {res} {fps}")

    def _cmd_stop(self):
        self._send("STOP")
        self.ctrl.set_connected(False)

    def _cmd_exposure(self, val: int):
        self._send(f"SET_EXPOSURE {val}")

    def _cmd_gain(self, val: int):
        self._send(f"SET_GAIN {val}")

    def _cmd_quality(self, val: int):
        self._send(f"SET_QUALITY {val}")

    # ── Slots de datos ────────────────────────────────────────────────────
    def _on_color(self, jpeg_data):
        self.tab_color.update_frame(jpeg_data)

    def _on_depth(self, w, h, data):
        self.tab_depth.update_frame(w, h, data)

    def _on_imu(self, temp, ax, ay, az, gx, gy, gz):
        self.tab_imu.update_imu(temp, ax, ay, az, gx, gy, gz)

    def _on_status(self, msg):
        self.statusBar().showMessage(f"[C++] {msg}")
        if msg == "CAMARAS_INICIADAS":
            self.ctrl.set_connected(True)
        elif msg in ("CAMARAS_DETENIDAS", "FIN"):
            self.ctrl.set_connected(False)

    def _on_error(self, msg):
        self.statusBar().showMessage(f"[ERROR] {msg}", 5000)

    # ── Cierre limpio ─────────────────────────────────────────────────────
    def closeEvent(self, event):
        self._send("QUIT")
        self.reader.stop()
        self.reader.wait(2000)
        try:
            self.process.stdin.close()
            self.process.wait(timeout=3)
        except Exception:
            self.process.kill()
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("FemtoBolt GUI")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
