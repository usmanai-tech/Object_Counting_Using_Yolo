import sys
import os
import time
import logging
import re
import torch
import numpy as np
import pandas as pd
import cv2
from PIL import Image

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QVBoxLayout,
    QWidget, QLabel, QFileDialog, QHBoxLayout, QProgressBar, QMessageBox,
    QTableWidget, QTableWidgetItem
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QRect, QPoint
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor

# Ultralytics YOLO
from ultralytics import YOLO
from ultralytics.solutions.solutions import BaseSolution
from ultralytics.utils.plotting import Annotator, colors

# PaddleOCR
from paddleocr import PaddleOCR

from datetime import datetime, timedelta

# ESRGAN model
import RRDBNet_arch as arch
from shapely.geometry import MultiLineString

logging.disable(logging.CRITICAL)

SR_ENABLED = False  # Global variable to enable/disable super-resolution


def extract_start_time_from_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    success, first_frame = cap.read()
    if not success:
        raise ValueError("Failed to read the first frame of the video.")

    height, width, _ = first_frame.shape
    top_right_quadrant = first_frame[0:height // 2, width // 2:width]
    quadrant_height = top_right_quadrant.shape[0]
    top_part = top_right_quadrant[0:quadrant_height // 6, :]

    gray_top_part = cv2.cvtColor(top_part, cv2.COLOR_BGR2GRAY)
    inverted_top_part = cv2.bitwise_not(gray_top_part)
    ocr = PaddleOCR()
    results = ocr.ocr(inverted_top_part, cls=True)
    if not results or not results[0]:
        raise ValueError("No OCR results found for the video frame.")

    print("OCR Results:")
    for line in results[0]:
        print(line[1][0])

    recognized_text = "".join([line[1][0] for line in results[0]])
    numbers = re.findall(r"\d", recognized_text)
    if len(numbers) < 14:
        raise ValueError("Not enough valid digits found to form a timestamp.")

    year = "".join(numbers[0:4])
    month = "".join(numbers[4:6])
    day = "".join(numbers[6:8])
    hour_12 = "".join(numbers[8:10])
    minute = "".join(numbers[10:12])
    second = "".join(numbers[12:14])

    am_pm = None
    if "AM" in recognized_text.upper():
        am_pm = "AM"
    elif "PM" in recognized_text.upper():
        am_pm = "PM"

    hour_24 = int(hour_12)
    if am_pm == "PM" and hour_24 != 12:
        hour_24 += 12
    elif am_pm == "AM" and hour_24 == 12:
        hour_24 = 0

    hour_24_str = f"{hour_24:02d}"
    timestamp_24hr = f"{year}-{month}-{day} {hour_24_str}:{minute}:{second}"
    timestamp_12hr = f"{year}-{month}-{day} {hour_12}:{minute}:{second} {am_pm}" if am_pm else timestamp_24hr

    parsed_timestamp = datetime.strptime(timestamp_24hr, "%Y-%m-%d %H:%M:%S")
    print(f"Extracted Start Time (24-hour): {parsed_timestamp}")
    print(f"Extracted Start Time (12-hour): {timestamp_12hr}")

    return parsed_timestamp, timestamp_12hr


class ObjectCounter(BaseSolution):
    def __init__(self, start_time, fps, **kwargs):
        super().__init__(**kwargs)
        self.in_count = 0
        self.out_count = 0
        self.counted_ids = []
        self.classwise_counts = {}
        self.region_initialized = False
        self.hourly_counts = {}
        self.detailed_counts = {}
        self.countt = 0

        self.latest_sr_image = None
        self.latest_classification_label = ""

        self.classifier = YOLO(r"train6\weights\epoch220.pt")
        self.sr_model = arch.RRDBNet(3, 3, 64, 23, gc=32)
        self.sr_model.load_state_dict(torch.load('SR_Model/RRDB_ESRGAN_x4.pth'), strict=True)
        self.sr_model.eval()
        self.sr_model = self.sr_model.to(torch.device('cpu'))

        now = datetime.now().strftime("%Y-%m-%d_%I-%M-%S %p")
        self.csv_filename = f"counts_log_{now}.csv"
        self.current_timestamp = start_time
        self.start_time = start_time
        self.fps = fps

    def initialize_region(self):
        if isinstance(self.region, dict):
            lines = []
            for line_name, coords in self.region.items():
                lines.append(coords)
            self.r_s = MultiLineString(lines)
        else:
            if len(self.region) >= 3:
                self.r_s = self.Polygon(self.region)
            else:
                self.r_s = self.LineString(self.region)

        self.region_initialized = True

    def update_hourly_counts(self, timestamp, class_label):
        hour_key = timestamp.strftime("%Y-%m-%d %I:%M %p")
        if hour_key not in self.hourly_counts:
            self.hourly_counts[hour_key] = {}
        self.hourly_counts[hour_key][class_label] = self.hourly_counts[hour_key].get(class_label, 0) + 1

    def append_to_csv(self, class_label):
        timestamp_str = self.current_timestamp.strftime("%Y-%m-%d %I:%M:%S %p")
        data = [{'timestamp': timestamp_str, 'class': class_label, 'count': 1}]
        df = pd.DataFrame(data)
        file_exists = os.path.isfile(self.csv_filename)
        df.to_csv(self.csv_filename, mode='a', header=not file_exists, index=False)
        self.update_hourly_counts(self.current_timestamp, class_label)

    def update_timestamp(self, frame_count):
        elapsed_time = timedelta(seconds=frame_count / self.fps)
        self.current_timestamp = self.start_time + elapsed_time

    def store_classwise_counts(self, cls):
        if self.names[cls] not in self.classwise_counts:
            self.classwise_counts[self.names[cls]] = {"IN": 0, "OUT": 0}

    def count_objects(self, track_line, box, track_id, prev_position, cls):
        if prev_position is None or track_id in self.counted_ids:
            return

        centroid = self.r_s.centroid
        dx = (box[0] - prev_position[0]) * (centroid.x - prev_position[0])
        dy = (box[1] - prev_position[1]) * (centroid.y - prev_position[1])

        if isinstance(self.r_s, MultiLineString):
            from shapely.geometry import LineString
            movement_line = LineString([prev_position, (box[0], box[1])])
            if movement_line.intersects(self.r_s):
                self.counted_ids.append(track_id)
                self.handle_classification(box, dx, dy, cls)
        else:
            if len(self.region) >= 3 and self.r_s.contains(self.Point(track_line[-1])):
                self.counted_ids.append(track_id)
                if dx > 0:
                    self.in_count += 1
                    self.classwise_counts[self.names[cls]]["IN"] += 1
                    self.append_to_csv(self.names[cls])
                else:
                    self.out_count += 1
                    self.classwise_counts[self.names[cls]]["OUT"] += 1
                    self.append_to_csv(self.names[cls])
            elif len(self.region) < 3:
                from shapely.geometry import LineString
                movement_line = LineString([prev_position, (box[0], box[1])])
                if movement_line.intersects(self.r_s):
                    self.counted_ids.append(track_id)
                    self.handle_classification(box, dx, dy, cls)

    def handle_classification(self, box, dx, dy, cls):
        x1, y1, x2, y2 = map(int, box)
        obj_img = self.current_frame[y1:y2, x1:x2]
        if obj_img.size == 0:
            print("Warning: Empty object image for classification.")
            return

        try:
            obj_img_rgb = cv2.cvtColor(obj_img, cv2.COLOR_BGR2RGB)
            obj_img_pil = Image.fromarray(obj_img_rgb)
            obj_img_tensor = torch.from_numpy(np.array(obj_img_pil)).float().div(255).permute(2, 0, 1).unsqueeze(0).to(torch.device('cpu'))

            if SR_ENABLED:
                with torch.no_grad():
                    sr_img_tensor = self.sr_model(obj_img_tensor)
                sr_img = sr_img_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
                sr_img = (sr_img * 255).clip(0, 255).astype(np.uint8)
                sr_img_bgr = cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR)
                self.latest_sr_image = sr_img_bgr
            else:
                sr_img_bgr = obj_img
                self.latest_sr_image = sr_img_bgr

            cv2.imwrite(f'out/sr_obj_img{self.countt}.png', self.latest_sr_image)
            self.countt += 1

            results = self.classifier(self.latest_sr_image, verbose=False)
            if results and results[0].probs:
                detailed_class = results[0].probs.top1
                detailed_label = results[0].names[detailed_class]
                print('Classification result:', detailed_class, detailed_label)
                self.latest_classification_label = f"Classification result: {detailed_label}"

                if detailed_label not in self.detailed_counts:
                    self.detailed_counts[detailed_label] = {"IN": 0, "OUT": 0}

                if dx > 0 and dy > 0:
                    self.in_count += 1
                    self.classwise_counts[self.names[cls]]["IN"] += 1
                    self.detailed_counts[detailed_label]["IN"] += 1
                    self.append_to_csv(detailed_label)
                else:
                    self.out_count += 1
                    self.classwise_counts[self.names[cls]]["OUT"] += 1
                    self.detailed_counts[detailed_label]["OUT"] += 1
                    self.append_to_csv(detailed_label)
            else:
                print("Warning: No classification results.")
                self.latest_classification_label = "Classification result: None"
                self.append_to_csv(self.names[cls])
        except Exception as e:
            print(f"Classification error: {e}")
            self.latest_classification_label = "Classification failed"
            if dx > 0 and dy > 0:
                self.in_count += 1
                self.classwise_counts[self.names[cls]]["IN"] += 1
                self.append_to_csv(self.names[cls])
            else:
                self.out_count += 1
                self.classwise_counts[self.names[cls]]["OUT"] += 1
                self.append_to_csv(self.names[cls])

    def count(self, im0, frame_count):
        if not self.region_initialized:
            self.initialize_region()
            self.region_initialized = True

        self.update_timestamp(frame_count)
        self.current_frame = im0.copy()

        self.annotator = Annotator(im0, line_width=self.line_width)
        self.extract_tracks(im0)

        if isinstance(self.region, dict):
            import cv2
            import numpy as np
            for line_name, coords in self.region.items():
                arr = np.array(coords, dtype=np.int32)
                cv2.polylines(im0, [arr], isClosed=False,
                              color=(104, 0, 123),
                              thickness=self.line_width * 2)
        else:
            self.annotator.draw_region(
                reg_pts=self.region,
                color=(104, 0, 123),
                thickness=self.line_width * 2
            )

        for box, track_id, cls in zip(self.boxes, self.track_ids, self.clss):
            self.annotator.box_label(box, label=self.names[cls], color=colors(cls, True))
            self.store_tracking_history(track_id, box)
            self.store_classwise_counts(cls)

            self.annotator.draw_centroid_and_tracks(
                self.track_line, color=colors(int(cls), True), track_thickness=self.line_width
            )

            prev_position = None
            if len(self.track_history[track_id]) > 1:
                prev_position = self.track_history[track_id][-2]

            self.count_objects(self.track_line, box, track_id, prev_position, cls)

        return im0


class VideoProcessingThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    final_plots_generated = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    counts_updated_signal = pyqtSignal(dict)
    sr_preview_signal = pyqtSignal(np.ndarray, str)

    def __init__(self, video_path, region_points, start_time, fps, output_filename, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.region_points = region_points
        self.start_time = start_time
        self.fps = fps
        self.output_width = 1280
        self.output_height = 720
        self.running = True
        self.output_filename = output_filename
        self.stopped_early = False

        self.counter = ObjectCounter(
            start_time=self.start_time,
            fps=self.fps,
            show=True,
            region=self.region_points,
            model="yolo11s.pt",
            classes=[2,3,5,7],
            line_width=2,
            verbose=False
        )

        self.cap = cv2.VideoCapture(self.video_path)
        w, h, self.video_fps = (self.cap.get(x) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        w, h = int(w), int(h)
        if self.video_fps <= 0:
            self.video_fps = 30.0

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.total_frames <= 0:
            self.total_frames = 1

        self.video_writer = cv2.VideoWriter(
            self.output_filename,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.video_fps,
            (self.output_width, self.output_height)
        )

        self.frame_count = 0
        self.prev_time = time.time()

    def run(self):
        while self.running and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                break

            frame = cv2.resize(frame, (self.output_width, self.output_height))
            self.frame_count += 1

            processed_frame = self.counter.count(frame, self.frame_count)
            self.video_writer.write(processed_frame)

            if self.counter.latest_sr_image is not None:
                sr_img = self.counter.latest_sr_image
                classification_text = self.counter.latest_classification_label
                self.sr_preview_signal.emit(sr_img, classification_text)
                self.counter.latest_sr_image = None

            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            self.frame_ready.emit(rgb_frame)
            self.counts_updated_signal.emit(self.counter.detailed_counts)

            progress = int((self.frame_count / self.total_frames) * 100)
            self.progress_signal.emit(progress)

            if self.frame_count % 30 == 0:
                current_time = time.time()
                fps_estimated = 30 / (current_time - self.prev_time)
                self.prev_time = current_time
                print(f"Processing FPS: {fps_estimated:.2f}")

        self.cap.release()
        self.video_writer.release()

        if self.counter.detailed_counts:
            self.generate_logs_and_plots(self.counter)

        self.progress_signal.emit(100)
        self.final_plots_generated.emit(self.counter.csv_filename)

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.stopped_early = True

    def generate_logs_and_plots(self, counter):
        hourly_data = []
        total_data = []

        hourly_summary = {}
        for timestamp, class_counts in counter.hourly_counts.items():
            hour = datetime.strptime(timestamp, "%Y-%m-%d %I:%M %p").replace(minute=0, second=0)
            hour_key = hour.strftime("%Y-%m-%d %I:%M %p")
            if hour_key not in hourly_summary:
                hourly_summary[hour_key] = {}
            for class_label, count in class_counts.items():
                hourly_summary[hour_key][class_label] = hourly_summary[hour_key].get(class_label, 0) + count

        for hour_key, class_counts in hourly_summary.items():
            for class_label, total_count in class_counts.items():
                hourly_data.append({'timestamp': hour_key, 'class': class_label, 'count': total_count})

        for class_label, directions in counter.detailed_counts.items():
            total_count = directions['IN'] + directions['OUT']
            total_data.append({'timestamp': 'Total', 'class': class_label, 'count': total_count})

        with open(counter.csv_filename, 'a') as f:
            f.write('\n**Hourly Counts**\n')
            pd.DataFrame(hourly_data).to_csv(f, header=True, index=False)
            f.write('\n**Total Counts**\n')
            pd.DataFrame(total_data).to_csv(f, header=True, index=False)

        print("Detailed, hourly, and total summaries appended to CSV file:", counter.csv_filename)


class RegionSelectionLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.points = []
        self.drawing = False
        self.temp_pixmap = None

    def set_frame(self, frame: np.ndarray):
        height, width, channel = frame.shape
        bytesPerLine = channel * width
        qimg = QImage(frame.data, width, height, bytesPerLine, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.temp_pixmap = pixmap
        self.setPixmap(pixmap)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.points.append((event.x(), event.y()))
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False
            if len(self.points) % 2 == 0:
                self.update()
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.drawing and len(self.points) % 2 == 1:
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.temp_pixmap:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.temp_pixmap)
        pen = QPen(QColor(0, 255, 0), 2)
        painter.setPen(pen)

        # draw all complete lines
        for i in range(0, len(self.points), 2):
            if i+1 < len(self.points):
                p1 = QPoint(*self.points[i])
                p2 = QPoint(*self.points[i+1])
                painter.drawLine(p1, p2)

        if self.drawing and len(self.points) % 2 == 1:
            current_mouse_pos = self.mapFromGlobal(self.cursor().pos())
            p1 = QPoint(*self.points[-1])
            painter.drawLine(p1, current_mouse_pos)

    def reset_points(self):
        self.points = []
        self.update()


class RegionSelectionWindow(QWidget):
    region_confirmed = pyqtSignal(dict)

    def __init__(self, frame_rgb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Region Selection")
        self.resize(1300, 800)

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.region_label = RegionSelectionLabel()
        self.region_label.set_frame(frame_rgb)

        self.btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("Confirm Points")
        self.reset_btn = QPushButton("Reset Points")
        self.cancel_btn = QPushButton("Cancel")

        self.btn_layout.addWidget(self.confirm_btn)
        self.btn_layout.addWidget(self.reset_btn)
        self.btn_layout.addWidget(self.cancel_btn)

        self.layout.addWidget(self.region_label, stretch=1)
        self.layout.addLayout(self.btn_layout)

        self.confirm_btn.clicked.connect(self.confirm_points)
        self.reset_btn.clicked.connect(self.reset_points)
        self.cancel_btn.clicked.connect(self.close)

    def confirm_points(self):
        if len(self.region_label.points) < 2:
            QMessageBox.warning(self, "Warning", "Please draw at least one line.")
            return

        region_dict = {}
        line_index = 1
        for i in range(0, len(self.region_label.points), 2):
            if i+1 < len(self.region_label.points):
                p1 = self.region_label.points[i]
                p2 = self.region_label.points[i+1]
                line_name = f"line-{line_index:02d}"
                region_dict[line_name] = [p1, p2]
                line_index += 1

        self.region_confirmed.emit(region_dict)
        self.close()

    def reset_points(self):
        self.region_label.reset_points()

    def closeEvent(self, event):
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Counting")
        self.resize(1300, 800)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.main_layout = QVBoxLayout()
        central_widget.setLayout(self.main_layout)

        self.button_layout = QHBoxLayout()
        self.upload_btn = QPushButton("Upload Video")
        self.process_btn = QPushButton("Process Video")
        self.process_btn.setEnabled(False)

        self.selected_video_path_label = QLabel("No video selected")
        self.selected_video_path_label.setStyleSheet("background-color: #e9e9e9; border: 1px solid black;")
        self.selected_video_path_label.setHidden(True)

        self.button_layout.addWidget(self.upload_btn)
        self.button_layout.addWidget(self.process_btn)
        self.main_layout.addWidget(self.selected_video_path_label, stretch=0)
        self.main_layout.addLayout(self.button_layout)

        self.stop_btn = QPushButton("Stop Process")
        self.stop_btn.setHidden(True)
        self.stop_btn.clicked.connect(self.stop_processing)
        self.main_layout.addWidget(self.stop_btn)

        self.output_layout = QHBoxLayout()

        self.left_layout = QVBoxLayout()
        self.processed_video_label = QLabel("Processed Video")
        self.processed_video_label.setStyleSheet("background-color: #cccccc; border: 1px solid black;")
        self.processed_video_label.setHidden(True)
        self.left_layout.addWidget(self.processed_video_label, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("0%")
        self.progress_bar.setHidden(True)
        self.left_layout.addWidget(self.progress_bar, stretch=0)

        self.right_layout = QVBoxLayout()
        self.sr_preview_label = QLabel("Super-Resolved Object Preview")
        self.sr_preview_label.setStyleSheet("background-color: #eeeeee; border: 1px solid black;")
        self.sr_preview_label.setFixedHeight(200)
        self.sr_preview_label.setHidden(True)
        self.right_layout.addWidget(self.sr_preview_label)

        self.classification_label = QLabel("Classification result will appear here")
        self.classification_label.setStyleSheet("background-color: #fafafa; border: 1px solid black;")
        self.classification_label.setFixedHeight(40)
        self.classification_label.setHidden(True)
        self.right_layout.addWidget(self.classification_label)

        self.csv_table = QTableWidget()
        self.csv_table.setHidden(True)
        self.right_layout.addWidget(self.csv_table, stretch=1)

        self.logs_label = QLabel("Classification Details / Logs")
        self.logs_label.setStyleSheet("background-color: #cccccc; border: 1px solid black;")
        self.logs_label.setHidden(True)
        self.right_layout.addWidget(self.logs_label, stretch=0)

        self.output_layout.addLayout(self.left_layout, stretch=1)
        self.output_layout.addLayout(self.right_layout, stretch=1)
        self.main_layout.addLayout(self.output_layout)

        self.video_thread = None
        self.region_window = None

        self.video_path = None
        self.start_time = None
        self.start_time_12hr = None
        self.fps = 30
        self.region_points = {}
        self.first_csv_update = False

        self.upload_btn.clicked.connect(self.browse_video)
        self.process_btn.clicked.connect(self.process_video)

    ##########################
    # NEW METHOD: RESET THE UI
    ##########################
    def reset_ui(self):
        """Reset all windows and UI elements to their default state."""
        self.selected_video_path_label.setHidden(True)
        self.selected_video_path_label.setText("No video selected")

        self.processed_video_label.setHidden(True)
        self.processed_video_label.setText("Processed Video")

        self.progress_bar.setHidden(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0%")

        self.sr_preview_label.setHidden(True)
        self.sr_preview_label.setText("Super-Resolved Object Preview")

        self.classification_label.setHidden(True)
        self.classification_label.setText("Classification result will appear here")

        self.csv_table.setHidden(True)
        self.csv_table.clear()
        self.csv_table.setRowCount(0)
        self.csv_table.setColumnCount(0)

        self.logs_label.setHidden(True)
        self.logs_label.setText("Classification Details / Logs")

        self.stop_btn.setHidden(True)
        self.video_thread = None
        self.region_window = None
        self.first_csv_update = False
        # Note: We'll keep self.upload_btn enabled for user to pick a new video, and keep process_btn disabled until new video is uploaded.

    def browse_video(self):
        # RESET ALL WINDOWS before picking a new video
        self.reset_ui()

        file_dialog = QFileDialog()
        file_dialog.setNameFilters(["Video Files (*.mp4 *.avi *.mov *.mkv)"])
        if file_dialog.exec_():
            selected_file = file_dialog.selectedFiles()[0]
            self.video_path = selected_file
            print(f"Selected video: {self.video_path}")

            self.selected_video_path_label.setText(f"Selected Video: {self.video_path}")
            self.selected_video_path_label.setHidden(False)

            self.process_btn.setEnabled(True)

    def process_video(self):
        if not self.video_path:
            QMessageBox.warning(self, "Warning", "No video selected.")
            return
        try:
            self.start_time, self.start_time_12hr = extract_start_time_from_frame(self.video_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to extract start time: {e}")
            return

        self.selected_video_path_label.setHidden(True)

        cap = cv2.VideoCapture(self.video_path)
        success, frame = cap.read()
        if not success:
            QMessageBox.critical(self, "Error", "Could not read the first frame of the video.")
            cap.release()
            return

        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 30
        cap.release()

        frame = cv2.resize(frame, (1280, 720))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self.region_window = RegionSelectionWindow(frame_rgb)
        self.region_window.region_confirmed.connect(self.on_region_confirmed)
        self.region_window.show()

        # Disable the Process button until a new video is uploaded
        self.process_btn.setEnabled(False)

    def on_region_confirmed(self, region_dict):
        print("Region dictionary:", region_dict)
        self.region_points = region_dict

        self.processed_video_label.setHidden(False)
        self.progress_bar.setHidden(False)
        self.upload_btn.setEnabled(False)
        self.stop_btn.setHidden(False)

        unique_video_name = datetime.now().strftime("processed_%Y-%m-%d_%I-%M-%S_%p.mp4")
        self.video_thread = VideoProcessingThread(
            video_path=self.video_path,
            region_points=self.region_points,
            start_time=self.start_time,
            fps=self.fps,
            output_filename=unique_video_name
        )
        self.video_thread.frame_ready.connect(self.update_processed_frame)
        self.video_thread.progress_signal.connect(self.update_progress_bar)
        self.video_thread.final_plots_generated.connect(self.on_final_plots_generated)
        self.video_thread.sr_preview_signal.connect(self.show_sr_classification)
        self.video_thread.counts_updated_signal.connect(self.update_csv_preview)

        self.video_thread.start()

    def update_processed_frame(self, rgb_frame):
        if self.processed_video_label.isHidden():
            self.processed_video_label.setHidden(False)

        height, width, channel = rgb_frame.shape
        bytesPerLine = channel * width
        qimg = QImage(rgb_frame.data, width, height, bytesPerLine, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.processed_video_label.setPixmap(pixmap)

    def update_progress_bar(self, progress):
        self.progress_bar.setValue(progress)
        self.progress_bar.setFormat(f"{progress}%")

    def show_sr_classification(self, sr_image: np.ndarray, classification_text: str):
        if self.sr_preview_label.isHidden():
            self.sr_preview_label.setHidden(False)
        if self.classification_label.isHidden():
            self.classification_label.setHidden(False)

        sr_rgb = cv2.cvtColor(sr_image, cv2.COLOR_BGR2RGB)
        height, width, channel = sr_rgb.shape
        bytesPerLine = channel * width
        qimg = QImage(sr_rgb.data, width, height, bytesPerLine, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        self.sr_preview_label.setPixmap(pixmap.scaled(
            self.sr_preview_label.width(),
            self.sr_preview_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))
        self.classification_label.setText(classification_text)

    def update_csv_preview(self, counts_dict: dict):
        if not counts_dict:
            return

        csv_filename = None
        if self.video_thread:
            csv_filename = self.video_thread.counter.csv_filename

        if csv_filename and os.path.isfile(csv_filename):
            df = pd.read_csv(csv_filename)
            if df.empty:
                return

            if not self.first_csv_update:
                self.csv_table.setHidden(False)
                self.first_csv_update = True

            self.csv_table.clear()
            self.csv_table.setRowCount(df.shape[0])
            self.csv_table.setColumnCount(df.shape[1])
            self.csv_table.setHorizontalHeaderLabels(df.columns.tolist())

            for i in range(df.shape[0]):
                for j in range(df.shape[1]):
                    item = str(df.iat[i, j])
                    self.csv_table.setItem(i, j, QTableWidgetItem(item))

    def on_final_plots_generated(self, csv_filename):
        if self.video_thread.stopped_early:
            # Stopped early: no final logs_label updates
            pass
        else:
            if self.logs_label.isHidden():
                self.logs_label.setHidden(False)
            self.logs_label.setText(f"Processing complete. Logs and counts saved in file: {csv_filename}")
            self.progress_bar.setValue(100)
            self.progress_bar.setFormat("Processing complete")

        self.stop_btn.setHidden(True)
        self.upload_btn.setEnabled(True)
        # Keep the 'Process Video' button disabled until new video is uploaded

    def stop_processing(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            QMessageBox.information(self, "Process Stopped",
                                    "Video processing was stopped early. Partial data has been saved.")
            self.stop_btn.setHidden(True)
            self.upload_btn.setEnabled(True)
            self.process_btn.setEnabled(False)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
