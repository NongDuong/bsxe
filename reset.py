import argparse
import shutil
import sys
from pathlib import Path

# Khắc phục lỗi UnicodeEncodeError trên Windows console khi in tiếng Việt
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass
if sys.stderr.encoding != 'utf-8':
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# Thư mục gốc của dự án
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
YOLO_DIR = MODEL_DIR / "yolo11"
RESNET_DIR = MODEL_DIR / "resnet50"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

def clean_directories():
    """Dọn dẹp các thư mục uploads và outputs."""
    print("--- Bắt đầu dọn dẹp các tệp tạm thời ---")
    
    # Dọn dẹp uploads
    if UPLOAD_DIR.exists():
        count = 0
        for item in UPLOAD_DIR.iterdir():
            if item.is_file():
                item.unlink()
                count += 1
        print(f"Đã xóa {count} tệp trong {UPLOAD_DIR.relative_to(BASE_DIR)}")
    else:
        UPLOAD_DIR.mkdir(exist_ok=True)
        print(f"Đã tạo thư mục: {UPLOAD_DIR.relative_to(BASE_DIR)}")

    # Dọn dẹp outputs
    if OUTPUT_DIR.exists():
        count = 0
        for item in OUTPUT_DIR.iterdir():
            if item.is_file():
                item.unlink()
                count += 1
        print(f"Đã xóa {count} tệp trong {OUTPUT_DIR.relative_to(BASE_DIR)}")
    else:
        OUTPUT_DIR.mkdir(exist_ok=True)
        print(f"Đã tạo thư mục: {OUTPUT_DIR.relative_to(BASE_DIR)}")
    
    print("Dọn dẹp hoàn tất!\n")

def setup_fake_environment():
    """Tạo môi trường giả lập (Fake models và weights)."""
    print("--- Bắt đầu thiết lập môi trường giả lập (Fake environment) ---")
    
    # 1. Thiết lập thư mục và tệp weights giả lập cho ResNet50
    RESNET_DIR.mkdir(parents=True, exist_ok=True)
    fake_resnet_weights = RESNET_DIR / "fake_weights.pt"
    
    # Tạo tệp weights giả lập ResNet50 bằng PyTorch nếu có thể, không thì ghi nhị phân giả
    try:
        import torch
        from model.resnet50.model import get_resnet50_model
        model = get_resnet50_model()
        torch.save(model.state_dict(), fake_resnet_weights)
        print(f"Đã tạo weights ResNet50 thực tế (dung lượng nhỏ) tại: {fake_resnet_weights.relative_to(BASE_DIR)}")
    except Exception:
        # Fallback tạo file giả lập dạng text nhị phân đơn giản nếu không có torch
        fake_resnet_weights.write_text("MOCK_RESNET50_WEIGHTS_PLACEHOLDER")
        print(f"Đã tạo file weights ResNet50 giả lập (placeholder) tại: {fake_resnet_weights.relative_to(BASE_DIR)}")

    # 2. Thiết lập weights giả lập cho YOLOv11
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    detector_path = YOLO_DIR / "plate_detector.pt"
    ocr_path = YOLO_DIR / "plate_ocr.pt"
    
    # Tạo các file placeholder cực nhẹ để vượt qua hàm check .exists() của FastAPI Web App
    detector_path.write_text("MOCK_YOLOv11_PLATE_DETECTOR_WEIGHTS")
    ocr_path.write_text("MOCK_YOLOv11_PLATE_OCR_WEIGHTS")
    
    print(f"Đã tạo file detector YOLOv11 giả lập tại: {detector_path.relative_to(BASE_DIR)}")
    print(f"Đã tạo file OCR YOLOv11 giả lập tại: {ocr_path.relative_to(BASE_DIR)}")
    print("Thiết lập môi trường giả lập hoàn tất! Bây giờ bạn có thể chạy Web App không cần tải weights thật.\n")

def restore_environment():
    """Khôi phục môi trường về ban đầu (Xóa các file fake)."""
    print("--- Bắt đầu khôi phục môi trường (Restore original state) ---")
    
    # Danh sách các file fake
    detector_path = YOLO_DIR / "plate_detector.pt"
    ocr_path = YOLO_DIR / "plate_ocr.pt"
    resnet_weights = RESNET_DIR / "fake_weights.pt"
    
    files_removed = 0
    
    # Xóa file detector giả lập nếu dung lượng < 50KB (đúng là file fake)
    if detector_path.exists() and detector_path.stat().st_size < 50000:
        detector_path.unlink()
        print(f"Đã xóa file detector YOLOv11 giả lập: {detector_path.relative_to(BASE_DIR)}")
        files_removed += 1
        
    # Xóa file OCR giả lập nếu dung lượng < 50KB (đúng là file fake)
    if ocr_path.exists() and ocr_path.stat().st_size < 50000:
        ocr_path.unlink()
        print(f"Đã xóa file OCR YOLOv11 giả lập: {ocr_path.relative_to(BASE_DIR)}")
        files_removed += 1

    # Xóa file weights resnet50 giả lập
    if resnet_weights.exists() and resnet_weights.stat().st_size < 50000:
        resnet_weights.unlink()
        print(f"Đã xóa file weights ResNet50 giả lập: {resnet_weights.relative_to(BASE_DIR)}")
        files_removed += 1

    if files_removed == 0:
        print("Không tìm thấy tệp giả lập nào cần xóa. Môi trường đang ở trạng thái sạch.")
    else:
        print(f"Đã dọn sạch {files_removed} tệp giả lập thành công!")
    
    print("Khôi phục hoàn tất!\n")

def main():
    parser = argparse.ArgumentParser(description="Công cụ Reset và Quản lý môi trường License Plate Recognition.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fake", action="store_true", help="Thiết lập môi trường giả lập (fake YOLOv11 và ResNet50).")
    group.add_argument("--clean", action="store_true", help="Dọn dẹp các thư mục uploads/ và outputs/ chứa file tạm thời.")
    group.add_argument("--restore", action="store_true", help="Xóa các file giả lập để khôi phục trạng thái sạch ban đầu.")
    
    args = parser.parse_args()
    
    if args.fake:
        setup_fake_environment()
    elif args.clean:
        clean_directories()
    elif args.restore:
        restore_environment()

if __name__ == "__main__":
    main()
