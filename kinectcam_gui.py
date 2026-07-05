import sys

import cv2
import numpy as np
import pyvirtualcam
import win32file
from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap, QPalette, QColor
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QPushButton,
    QGroupBox,
    QFormLayout,
    QCheckBox,
)

PIPE_NAME = r"\\.\pipe\kinectcam"
WIDTH = 640
HEIGHT = 480
CHANNELS = 4  # Kinect gives BGRX (32bpp)
FRAME_SIZE = WIDTH * HEIGHT * CHANNELS
FPS = 30
UPSCALE_FACTOR = 2
OUT_WIDTH = WIDTH * UPSCALE_FACTOR
OUT_HEIGHT = HEIGHT * UPSCALE_FACTOR


def read_exact(handle, size):
    buf = bytearray()
    while len(buf) < size:
        hr, chunk = win32file.ReadFile(handle, size - len(buf))
        if not chunk:
            raise ConnectionError("Pipe closed by server")
        buf.extend(chunk)
    return bytes(buf)


class KinectThread(QThread):
    frame_ready = Signal(np.ndarray)
    status = Signal(str)
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self._running = True
        # image adjustment parameters, tweaked live from the GUI
        self.brightness = 0  # -100..100, added after contrast
        self.contrast = 1.0  # 0.5..3.0, multiplicative
        self.gamma = 1.0  # 0.2..3.0, non-linear brightening for dark rooms
        self.saturation = 1.0  # 0..2.0
        self.clahe_enabled = False
        self.denoise_sharpen_enabled = False
        self.ai_upscale_enabled = False

        self._gamma_lut = None
        self._gamma_cached = None
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._upscaler = None  # lazily created Real-ESRGAN session, see _get_upscaler

    def stop(self):
        self._running = False

    def _apply_clahe(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _apply_denoise_sharpen(self, frame):
        denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)
        blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=3)
        sharpened = cv2.addWeighted(denoised, 1.5, blurred, -0.5, 0)
        return sharpened

    def _upscale(self, frame):
        if self.ai_upscale_enabled:
            upscaler = self._get_upscaler()
            if upscaler is not None:
                try:
                    return upscaler.run(frame)
                except Exception as e:
                    self.error.emit(f"AI-апскейл упал, переключаюсь на обычный: {e}")
                    self.ai_upscale_enabled = False
        return cv2.resize(
            frame, (OUT_WIDTH, OUT_HEIGHT), interpolation=cv2.INTER_LANCZOS4
        )

    def _get_upscaler(self):
        if self._upscaler is None:
            try:
                from ai_upscaler import RealESRGANUpscaler

                self.status.emit("Загружаю модель Real-ESRGAN...")
                self._upscaler = RealESRGANUpscaler()
                self.status.emit("Модель Real-ESRGAN готова.")
            except Exception as e:
                self.error.emit(f"Не удалось загрузить AI-апскейл: {e}")
                self.ai_upscale_enabled = False
                return None
        return self._upscaler

    def _gamma_table(self, gamma):
        if gamma != self._gamma_cached:
            inv = 1.0 / max(gamma, 0.01)
            self._gamma_lut = np.array(
                [((i / 255.0) ** inv) * 255 for i in range(256)]
            ).astype("uint8")
            self._gamma_cached = gamma
        return self._gamma_lut

    def run(self):
        self.status.emit("Подключение к Kinect capture pipe...")
        handle = None
        while self._running:
            try:
                handle = win32file.CreateFile(
                    PIPE_NAME,
                    win32file.GENERIC_READ,
                    0,
                    None,
                    win32file.OPEN_EXISTING,
                    0,
                    None,
                )
                break
            except Exception:
                self.msleep(500)
        if not self._running:
            return

        self.status.emit("Подключено. Запуск виртуальной камеры...")
        try:
            cam = pyvirtualcam.Camera(
                width=OUT_WIDTH,
                height=OUT_HEIGHT,
                fps=FPS,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
        except Exception as e:
            self.error.emit(f"Не удалось запустить виртуальную камеру: {e}")
            return

        self.status.emit(f"Стрим идёт: {cam.device}")

        try:
            while self._running:
                raw = read_exact(handle, FRAME_SIZE)
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    HEIGHT, WIDTH, CHANNELS
                )[:, :, :3]

                adjusted = cv2.convertScaleAbs(
                    frame, alpha=self.contrast, beta=self.brightness
                )

                if self.clahe_enabled:
                    adjusted = self._apply_clahe(adjusted)

                if self.denoise_sharpen_enabled:
                    adjusted = self._apply_denoise_sharpen(adjusted)

                if self.gamma != 1.0:
                    adjusted = cv2.LUT(adjusted, self._gamma_table(self.gamma))

                if self.saturation != 1.0:
                    hsv = cv2.cvtColor(adjusted, cv2.COLOR_BGR2HSV).astype(np.float32)
                    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * self.saturation, 0, 255)
                    adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                final = self._upscale(adjusted)

                cam.send(final)
                cam.sleep_until_next_frame()
                self.frame_ready.emit(final)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if handle:
                win32file.CloseHandle(handle)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KinnectCAM")
        self.resize(980, 620)

        self.video_label = QLabel("Ожидание Kinect...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "background-color: #101014; color: #777; font-size: 15px; border-radius: 8px;"
        )
        self.video_label.setMinimumSize(640, 480)

        self.status_label = QLabel("Запуск...")
        self.status_label.setStyleSheet("color: #9aa; padding: 4px;")

        controls = QGroupBox("Настройки изображения")
        form = QFormLayout()
        form.setSpacing(14)

        self.brightness_slider, self.brightness_value = self._make_slider(-100, 100, 0)
        self.contrast_slider, self.contrast_value = self._make_slider(50, 300, 100)
        self.gamma_slider, self.gamma_value = self._make_slider(20, 300, 100)
        self.saturation_slider, self.saturation_value = self._make_slider(0, 200, 100)

        form.addRow("Яркость", self._row(self.brightness_slider, self.brightness_value))
        form.addRow("Контраст", self._row(self.contrast_slider, self.contrast_value))
        form.addRow(
            "Гамма (тёмная комната)", self._row(self.gamma_slider, self.gamma_value)
        )
        form.addRow(
            "Насыщенность", self._row(self.saturation_slider, self.saturation_value)
        )

        reset_btn = QPushButton("Сбросить настройки")
        reset_btn.clicked.connect(self.reset_sliders)
        form.addRow(reset_btn)

        controls.setLayout(form)

        enhance_box = QGroupBox("Улучшения (x{})".format(UPSCALE_FACTOR))
        enhance_layout = QVBoxLayout()

        self.clahe_checkbox = QCheckBox("CLAHE (адаптивный контраст)")
        self.denoise_checkbox = QCheckBox("Шумоподавление + резкость")
        self.ai_upscale_checkbox = QCheckBox("AI-апскейл (Real-ESRGAN, GPU)")

        for cb in (self.clahe_checkbox, self.denoise_checkbox, self.ai_upscale_checkbox):
            enhance_layout.addWidget(cb)
            cb.stateChanged.connect(self.update_params)

        enhance_box.setLayout(enhance_layout)
        enhance_box.setFixedWidth(340)
        controls.setFixedWidth(340)

        right = QVBoxLayout()
        right.addWidget(controls)
        right.addWidget(enhance_box)
        right.addStretch(1)

        central = QWidget()
        layout = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(self.video_label)
        left.addWidget(self.status_label)
        layout.addLayout(left, stretch=1)
        layout.addLayout(right)
        central.setLayout(layout)
        self.setCentralWidget(central)

        for s in (
            self.brightness_slider,
            self.contrast_slider,
            self.gamma_slider,
            self.saturation_slider,
        ):
            s.valueChanged.connect(self.update_params)

        self.thread = KinectThread()
        self.thread.frame_ready.connect(self.on_frame)
        self.thread.status.connect(self.on_status)
        self.thread.error.connect(self.on_error)
        self.thread.start()
        self.update_params()

    def _make_slider(self, lo, hi, default):
        s = QSlider(Qt.Horizontal)
        s.setMinimum(lo)
        s.setMaximum(hi)
        s.setValue(default)
        value_label = QLabel(str(default))
        value_label.setFixedWidth(40)
        value_label.setAlignment(Qt.AlignRight)
        s.valueChanged.connect(lambda v, lbl=value_label: lbl.setText(str(v)))
        return s, value_label

    def _row(self, slider, value_label):
        w = QWidget()
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(slider)
        h.addWidget(value_label)
        w.setLayout(h)
        return w

    def reset_sliders(self):
        self.brightness_slider.setValue(0)
        self.contrast_slider.setValue(100)
        self.gamma_slider.setValue(100)
        self.saturation_slider.setValue(100)

    def update_params(self):
        self.thread.brightness = self.brightness_slider.value()
        self.thread.contrast = self.contrast_slider.value() / 100.0
        self.thread.gamma = self.gamma_slider.value() / 100.0
        self.thread.saturation = self.saturation_slider.value() / 100.0
        self.thread.clahe_enabled = self.clahe_checkbox.isChecked()
        self.thread.denoise_sharpen_enabled = self.denoise_checkbox.isChecked()
        self.thread.ai_upscale_enabled = self.ai_upscale_checkbox.isChecked()

    @Slot(str)
    def on_status(self, msg):
        self.status_label.setText(msg)

    @Slot(str)
    def on_error(self, msg):
        self.status_label.setText("Ошибка: " + msg)

    @Slot(np.ndarray)
    def on_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pix)

    def closeEvent(self, event):
        self.thread.stop()
        self.thread.wait(2000)
        event.accept()


def apply_dark_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 34))
    palette.setColor(QPalette.WindowText, QColor(220, 220, 220))
    palette.setColor(QPalette.Base, QColor(24, 24, 28))
    palette.setColor(QPalette.AlternateBase, QColor(40, 40, 44))
    palette.setColor(QPalette.Text, QColor(220, 220, 220))
    palette.setColor(QPalette.Button, QColor(45, 45, 50))
    palette.setColor(QPalette.ButtonText, QColor(220, 220, 220))
    palette.setColor(QPalette.Highlight, QColor(70, 130, 220))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def main():
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
