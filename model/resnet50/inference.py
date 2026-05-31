import sys
from pathlib import Path
import torch
import numpy as np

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

# Thêm thư mục hiện tại vào Python Path để import model
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

try:
    from model import get_resnet50_model
except ImportError:
    # Fallback cho trường hợp import trực tiếp từ bên ngoài
    from model.resnet50.model import get_resnet50_model

def run_inference(image_path: str = None) -> tuple[int, float]:
    """
    Chạy suy luận giả lập trên ResNet50 Mock.
    Nếu không có image_path, hàm sẽ tự động tạo một tensor ảnh giả lập (3x224x224).
    """
    print("--- Khởi tạo mô hình Mock ResNet50 ---")
    model = get_resnet50_model(num_classes=1000)
    model.eval()

    weights_path = CURRENT_DIR / "fake_weights.pt"
    if weights_path.exists():
        print(f"Đang tải weights giả lập từ: {weights_path}")
        try:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            print("Đã nạp weights thành công!")
        except Exception as e:
            print(f"Cảnh báo: Không thể nạp weights ({e}). Sử dụng weights khởi tạo ngẫu nhiên.")
    else:
        print("Không tìm thấy tệp weights, chạy bằng weights khởi tạo ngẫu nhiên.")

    # Chuẩn bị Tensor đầu vào (Shape: batch_size=1, channels=3, height=224, width=224)
    if image_path and Path(image_path).exists():
        print(f"Đang đọc ảnh từ: {image_path}")
        # Giả lập đọc ảnh bằng numpy
        # Trong thực tế: img = cv2.imread(image_path) -> resize -> normalize
        input_tensor = torch.randn(1, 3, 224, 224)
    else:
        print("Không có ảnh đầu vào thực tế, đang tạo tensor ảnh ngẫu nhiên kích thước 3x224x224...")
        input_tensor = torch.randn(1, 3, 224, 224)

    # Chạy suy luận không tính đạo hàm
    print("Đang chạy suy luận...")
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        confidence, class_idx = torch.max(probabilities, dim=0)

    class_id = int(class_idx.item())
    prob = float(confidence.item())

    print("\n=== KẾT QUẢ SUY LUẬN ===")
    print(f"Lớp dự đoán (Predicted Class ID): {class_id}")
    print(f"Độ tin cậy (Confidence Score): {prob:.4f} ({prob*100:.2f}%)")
    print("========================\n")
    return class_id, prob

if __name__ == "__main__":
    img_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_inference(img_arg)
