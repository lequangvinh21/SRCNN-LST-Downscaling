import torch
import torch.nn as nn
import numpy as np
import os
import rasterio
from rasterio.enums import Resampling
import cv2


MODEL_PATH = r"C:\Users\ADMIN\Desktop\LSTSuperResolution\Models\model_final.pth"
IMAGE_PATH = r"C:\Users\ADMIN\Desktop\LSTSuperResolution\Data_Raw\test_image.tif"
OUTPUT_DIR = r"C:\Users\ADMIN\Desktop\LSTSuperResolution\Results"

# Tỉ lệ phóng đại (Phải khớp với lúc bạn Train, thường là 2, 3 hoặc 4. 
# Nếu bạn muốn nét hơn nữa thì để 8 nhưng coi chừng bị vỡ hạt nếu model không đủ mạnh)
SCALE = 8 

# --- KIẾN TRÚC MODEL SRCNN ---
class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x

def run_inference():
    # 1. KIỂM TRA FILE
    if not os.path.exists(MODEL_PATH):
        print(f"❌ LOI: Khong tim thay Model tai: {MODEL_PATH}")
        return
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ LOI: Khong tim thay anh dau vao tai: {IMAGE_PATH}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dang chay tren: {device}")

    # 2. LOAD MODEL
    print("1. Dang nap Model...")
    model = SRCNN().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    except Exception as e:
        print(f"❌ LOI LOAD MODEL: {e}")
        return

    # 3. ĐỌC ẢNH VÀ THÔNG TIN TỌA ĐỘ (RASTERIO)
    print(f"2. Dang doc file va toa do: {IMAGE_PATH}")
    try:
        with rasterio.open(IMAGE_PATH) as src:
            # Lấy thông tin hệ tọa độ gốc
            original_transform = src.transform
            original_crs = src.crs
            print(f"   -> He toa do: {original_crs}")
            
            # Đọc dữ liệu kênh đầu tiên (Band 1)
            img = src.read(1)
            
            # Xử lý giá trị lỗi (NaN)
            img = np.nan_to_num(img, nan=np.nanmin(img))
            
            # Lưu lại giải nhiệt độ thật (Min/Max) để tí nữa hồi phục
            original_min, original_max = img.min(), img.max()
            print(f"   -> Nhiet do Goc: Min={original_min:.2f}, Max={original_max:.2f}")

            # Chuẩn hóa về 0-1 để đưa vào AI
            if original_max - original_min > 0:
                img_norm = (img - original_min) / (original_max - original_min)
            else:
                img_norm = img
            img_norm = img_norm.astype(np.float32)

    except Exception as e:
        print(f"❌ LOI DOC FILE: {e}")
        return

    # 4. CHUẨN BỊ DỮ LIỆU ĐẦU VÀO
    h, w = img_norm.shape
    new_h, new_w = h * SCALE, w * SCALE
    
    # Phóng to ảnh gốc bằng Bicubic (Làm nền tảng cho AI vẽ lên)
    # Lưu ý: OpenCV resize theo (Width, Height)
    img_bicubic_input = cv2.resize(img_norm, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Chuyển sang Tensor
    input_tensor = torch.from_numpy(img_bicubic_input).unsqueeze(0).unsqueeze(0).to(device)

    # 5. CHẠY AI (SRCNN)
    print("3. AI dang xu ly (Lam net anh)...")
    with torch.no_grad():
        output_tensor = model(input_tensor)

    # Lấy kết quả 0-1
    result_norm = output_tensor.cpu().numpy().squeeze()
    result_norm = np.clip(result_norm, 0, 1)

    # 6. HỒI PHỤC NHIỆT ĐỘ THẬT (DENORMALIZE)
    # Biến đổi từ 0-1 quay về độ C hoặc độ K ban đầu
    result_real_temp = result_norm * (original_max - original_min) + original_min
    
    # Tạo cả file Bicubic chuẩn nhiệt độ để so sánh
    bicubic_real_temp = img_bicubic_input * (original_max - original_min) + original_min

    # 7. TÍNH TOÁN TỌA ĐỘ MỚI (CHÌA KHÓA ĐỂ KHỚP QGIS)
    # Ảnh to lên SCALE lần -> Kích thước Pixel bé đi SCALE lần
    new_transform = original_transform * original_transform.scale(1/SCALE, 1/SCALE)

    # 8. LƯU FILE GEOTIFF (CÓ TỌA ĐỘ)
    def save_geotiff(filename, data, transform, crs):
        path = os.path.join(OUTPUT_DIR, filename)
        with rasterio.open(
            path, 'w',
            driver='GTiff',
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype='float32', # Lưu dạng số thực
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(data.astype(np.float32), 1)
        print(f"✅ Da luu: {path}")

    print("4. Dang luu file ket qua...")
    # File 1: Kết quả AI xịn
    save_geotiff("Final_AI_SRCNN.tif", result_real_temp, new_transform, original_crs)
    
    # File 2: Kết quả Bicubic thường (để đối chứng)
    save_geotiff("Final_Bicubic_Ref.tif", bicubic_real_temp, new_transform, original_crs)

    

if __name__ == "__main__":
    run_inference()