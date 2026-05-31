# License Plate Recognition with YOLO11

Web app nhận diện biển số xe từ **ảnh** hoặc **video** bằng YOLO11. Dự án dùng
2 model riêng:

- `plate_detector.pt`: phát hiện vùng biển số.
- `plate_ocr.pt`: đọc ký tự/chữ số bên trong biển số.

Local app chỉ chạy inference. Phần training được tách sang Google Colab bằng
notebook [`colab_train_yolo11.ipynb`](colab_train_yolo11.ipynb).

![Final metrics](docs/images/final_metrics_bar_chart.png)

## Features

- Upload ảnh hoặc video qua web UI.
- Tự động load model từ `model/yolo11/`.
- Vẽ bounding box và text biển số trực tiếp lên ảnh/video.
- Video output được convert sang MP4 H.264 bằng `ffmpeg` nếu máy có sẵn.
- Có notebook Colab tự tải dataset, train, vẽ biểu đồ và lưu weight.

## Demo Results

### Plate Detector

![Detector predictions](docs/images/detector_predictions.jpg)

![Detector training curves](docs/images/detector_results.png)

### Character OCR

![OCR predictions](docs/images/ocr_predictions.jpg)

![OCR training curves](docs/images/ocr_results.png)

## Model Evaluation

| Model | Epochs | Best epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Plate detector | 60 | 59 | 0.99643 | 0.99520 | 0.99473 | 0.72673 |
| Character OCR | 80 | 69 | 0.97825 | 0.96458 | 0.98380 | 0.75341 |

![Metrics by epoch](docs/images/evaluation_metrics_by_epoch.png)

### Confusion Matrices

| Plate detector | Character OCR |
|---|---|
| ![Detector confusion matrix](docs/images/detector_confusion_matrix.png) | ![OCR confusion matrix](docs/images/ocr_confusion_matrix.png) |

Full metrics CSV: [`docs/model_metrics_summary.csv`](docs/model_metrics_summary.csv)

## Project Structure

```text
License-Plate-Recognition/
├── app.py
├── lpr/
│   ├── __init__.py
│   └── pipeline.py
├── templates/
│   └── index.html
├── model/
│   └── yolo11/
│       ├── plate_detector.pt
│       └── plate_ocr.pt
├── docs/
│   ├── images/
│   └── model_metrics_summary.csv
├── colab_train_yolo11.ipynb
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- `ffmpeg` nên có nếu muốn video output chạy ổn trên trình duyệt.
- 2 file weight YOLO11:
  - `model/yolo11/plate_detector.pt`
  - `model/yolo11/plate_ocr.pt`

## Installation

Clone project:

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

Tạo môi trường ảo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn activate:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Cài dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Add Trained Weights

Đặt 2 file `.pt` vào đúng thư mục:

```text
model/yolo11/plate_detector.pt
model/yolo11/plate_ocr.pt
```

Model weight không nên commit trực tiếp lên GitHub nếu file lớn. Có thể lưu ở
Google Drive, Hugging Face, Release assets, hoặc Git LFS.

## Run Web App

```powershell
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8010
```

Mở trình duyệt:

```text
http://127.0.0.1:8010
```

Nếu giao diện hiện:

```text
Detector ready
OCR ready
```

thì app đã thấy đủ model và có thể chạy nhận diện.

## Train on Google Colab

Mở notebook:

```text
colab_train_yolo11.ipynb
```

Trong Colab:

1. Chọn `Runtime > Change runtime type > GPU`.
2. Chạy từ trên xuống dưới.
3. Notebook sẽ tự tải dataset, giải nén, tạo YAML, train detector + OCR.
4. Sau khi train xong, weight được lưu vào:

```text
MyDrive/license_plate_yolo11/plate_detector.pt
MyDrive/license_plate_yolo11/plate_ocr.pt
```

Tải 2 file này về và đặt vào `model/yolo11/`.

## Notes

- Detector và OCR là 2 model khác nhau, cần đủ cả hai để app đọc được biển số.
- Nếu chỉ có detector, app có thể khoanh vùng biển số nhưng không đọc được text.
- Confidence mặc định là `0.45`; có thể chỉnh trên giao diện.
- Video dài sẽ xử lý lâu hơn vì app chạy từng frame.

## License

Use this project for learning, research, and personal experiments. Add your own
license file before publishing publicly if needed.
