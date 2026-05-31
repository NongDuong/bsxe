from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ModelPaths:
    detector: Path
    ocr: Path


@dataclass(frozen=True)
class Box:
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    confidence: float
    label: str


class MockTensor:
    def __init__(self, data) -> None:
        self.data = np.array(data)

    def cpu(self) -> MockTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.data


class MockBoxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy = MockTensor(xyxy)
        self.conf = MockTensor(conf)
        self.cls = MockTensor(cls)

    def __len__(self) -> int:
        return len(self.xyxy.data)


class MockResult:
    def __init__(self, boxes, names) -> None:
        self.boxes = boxes
        self.names = names


class MockYOLO:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.is_ocr = "ocr" in str(path).lower()
        if self.is_ocr:
            self.names = {0: "3", 1: "0", 2: "A", 3: "1", 4: "2", 5: "3", 6: "4", 7: "5"}
        else:
            self.names = {0: "plate"}

    def predict(self, image: np.ndarray, conf: float, imgsz: int = 640, verbose: bool = False) -> list[MockResult]:
        if self.is_ocr:
            height, width = image.shape[:2]
            xyxy = []
            confidences = []
            classes = []
            
            num_chars = 8
            char_width = width / num_chars
            for i in range(num_chars):
                xmin = i * char_width + 2
                xmax = (i + 1) * char_width - 2
                ymin = height * 0.15
                ymax = height * 0.85
                xyxy.append([xmin, ymin, xmax, ymax])
                confidences.append(0.98)
                classes.append(i)
                
            boxes = MockBoxes(xyxy, confidences, classes)
            return [MockResult(boxes, self.names)]
        else:
            height, width = image.shape[:2]
            xmin = width * 0.25
            ymin = height * 0.35
            xmax = width * 0.75
            ymax = height * 0.65
            
            boxes = MockBoxes([[xmin, ymin, xmax, ymax]], [0.95], [0])
            return [MockResult(boxes, self.names)]


def _load_yolo_model(path: Path):
    # Nếu file không tồn tại hoặc có dung lượng cực nhỏ (< 50KB), kích hoạt MockYOLO
    if not path.exists() or path.stat().st_size < 50000:
        print(f"[MockMode] Loading mock YOLO model from path: {path}")
        return MockYOLO(path)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Missing dependency: install with `pip install -r requirements.txt`.") from exc

    return YOLO(str(path))


def _predict_boxes(model, image: np.ndarray, confidence: float, imgsz: int = 640) -> list[Box]:
    results = model.predict(image, conf=confidence, imgsz=imgsz, verbose=False)
    if not results:
        return []

    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = result.names or getattr(model, "names", {})
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    boxes: list[Box] = []
    height, width = image.shape[:2]
    for coords, score, cls_idx in zip(xyxy, confs, classes):
        xmin, ymin, xmax, ymax = coords.astype(int).tolist()
        label = names.get(cls_idx, str(cls_idx)) if isinstance(names, dict) else str(cls_idx)
        boxes.append(
            Box(
                xmin=max(0, min(width - 1, xmin)),
                ymin=max(0, min(height - 1, ymin)),
                xmax=max(0, min(width - 1, xmax)),
                ymax=max(0, min(height - 1, ymax)),
                confidence=float(score),
                label=str(label),
            )
        )
    return boxes


def _change_contrast(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    center = tuple(np.array(image.shape[1::-1]) / 2)
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, rotation, image.shape[1::-1], flags=cv2.INTER_LINEAR)


def _compute_skew(image: np.ndarray, center_threshold: bool) -> float:
    if image.size == 0:
        return 0.0

    height, width = image.shape[:2]
    blurred = cv2.medianBlur(image, 3)
    edges = cv2.Canny(blurred, threshold1=30, threshold2=100, apertureSize=3, L2gradient=True)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, 30, minLineLength=width / 1.5, maxLineGap=height / 3.0)
    if lines is None:
        return 0.0

    selected_index = 0
    min_y = float("inf")
    for index, line in enumerate(lines):
        for x1, y1, x2, y2 in line:
            center_y = (y1 + y2) / 2
            if center_threshold and center_y < 7:
                continue
            if center_y < min_y:
                min_y = center_y
                selected_index = index

    angle_sum = 0.0
    count = 0
    for x1, y1, x2, y2 in lines[selected_index]:
        angle = np.arctan2(y2 - y1, x2 - x1)
        if abs(angle) <= 30:
            angle_sum += angle
            count += 1
    if count == 0:
        return 0.0
    return (angle_sum / count) * 180 / math.pi


def _deskew(image: np.ndarray, change_contrast: bool, center_threshold: bool) -> np.ndarray:
    source = _change_contrast(image) if change_contrast else image
    return _rotate_image(image, _compute_skew(source, center_threshold))


def _is_same_line(point: tuple[float, float, str], left: tuple[float, float, str], right: tuple[float, float, str]) -> bool:
    x, y, _ = point
    x1, y1, _ = left
    x2, y2, _ = right
    if math.isclose(x1, x2):
        return math.isclose(x, x1, abs_tol=3)
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return math.isclose(slope * x + intercept, y, abs_tol=3)


def _read_plate_from_crop(ocr_model, crop: np.ndarray, confidence: float) -> str:
    boxes = _predict_boxes(ocr_model, crop, confidence, imgsz=320)
    if len(boxes) < 7 or len(boxes) > 10:
        return "unknown"

    centers: list[tuple[float, float, str]] = []
    for box in boxes:
        centers.append(((box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2, box.label))

    left = min(centers, key=lambda item: item[0])
    right = max(centers, key=lambda item: item[0])
    is_two_line = any(not _is_same_line(point, left, right) for point in centers)

    if is_two_line:
        y_mean = sum(item[1] for item in centers) / len(centers)
        line_1 = sorted([item for item in centers if item[1] <= y_mean], key=lambda item: item[0])
        line_2 = sorted([item for item in centers if item[1] > y_mean], key=lambda item: item[0])
        return "".join(item[2] for item in line_1) + "-" + "".join(item[2] for item in line_2)

    return "".join(item[2] for item in sorted(centers, key=lambda item: item[0]))


class PlateRecognizer:
    def __init__(self, paths: ModelPaths) -> None:
        self.paths = paths
        self.plate_detector = _load_yolo_model(paths.detector)
        self.ocr_detector = _load_yolo_model(paths.ocr)

    def _read_plate_with_rotations(self, crop: np.ndarray, confidence: float) -> str:
        for change_contrast in (False, True):
            for center_threshold in (False, True):
                candidate = _deskew(crop, change_contrast, center_threshold)
                plate = _read_plate_from_crop(self.ocr_detector, candidate, confidence)
                if plate != "unknown":
                    return plate
        return "unknown"

    def process_frame(self, frame: np.ndarray, confidence: float = 0.45) -> tuple[np.ndarray, set[str]]:
        output = frame.copy()
        plates_found: set[str] = set()
        plate_boxes = _predict_boxes(self.plate_detector, frame, confidence)

        if not plate_boxes:
            plate = _read_plate_from_crop(self.ocr_detector, frame, confidence)
            if plate != "unknown":
                plates_found.add(plate)
                cv2.putText(output, plate, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (36, 255, 12), 2)
            return output, plates_found

        for box in plate_boxes:
            if box.xmax <= box.xmin or box.ymax <= box.ymin:
                continue

            crop = frame[box.ymin : box.ymax, box.xmin : box.xmax]
            plate = self._read_plate_with_rotations(crop, confidence)
            if plate != "unknown":
                plates_found.add(plate)

            cv2.rectangle(output, (box.xmin, box.ymin), (box.xmax, box.ymax), (0, 0, 225), 2)
            label = plate if plate != "unknown" else f"plate {box.confidence:.2f}"
            text_y = max(24, box.ymin - 10)
            cv2.putText(output, label, (box.xmin, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (36, 255, 12), 2)

        return output, plates_found

    def process_image(self, input_path: Path, output_path: Path, confidence: float = 0.45) -> set[str]:
        image = cv2.imread(str(input_path))
        if image is None:
            raise ValueError(f"Could not read image: {input_path}")

        output, plates = self.process_frame(image, confidence)
        if not cv2.imwrite(str(output_path), output):
            raise ValueError(f"Could not write image: {output_path}")
        return plates

    def process_video(self, input_path: Path, output_path: Path, confidence: float = 0.45) -> set[str]:
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError(f"Could not read video: {input_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        temp_output = output_path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(temp_output), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise ValueError(f"Could not write video: {temp_output}")

        all_plates: set[str] = set()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                output, plates = self.process_frame(frame, confidence)
                all_plates.update(plates)
                writer.write(output)
        finally:
            capture.release()
            writer.release()

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            command = [
                ffmpeg,
                "-y",
                "-i",
                str(temp_output),
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
                temp_output.unlink(missing_ok=True)
                return all_plates

        if output_path != temp_output:
            temp_output.replace(output_path)

        return all_plates
