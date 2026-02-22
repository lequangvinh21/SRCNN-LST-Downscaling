import os
import glob
import numpy as np
import rasterio
import cv2
from pathlib import Path

# --- CẤU HÌNH ---
# Đường dẫn chuẩn theo máy của bạn (Không có gạch dưới)
BASE_DIR = r"C:\Users\ADMIN\Desktop\LSTSuperResolution"

INPUT_DIR = os.path.join(BASE_DIR, "Data_Raw")
SAVE_DIR = os.path.join(BASE_DIR, "Data_Train")

# --- THÔNG SỐ ---
PATCH_SIZE = 64
STRIDE = 32
SCALE = 8

def normalize(array):
    # LST Landsat (độ C): 10-60
    min_val, max_val = 10, 60 
    array = (array - min_val) / (max_val - min_val)
    return np.clip(array, 0, 1)

def prepare_data_sisr():
    Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
    
    # SỬA LỖI TRÙNG LẶP: Chỉ tìm 1 lần (Windows tự hiểu hoa/thường)
    files = glob.glob(os.path.join(INPUT_DIR, "*.TIF"))

    # Kiểm tra xem có file không
    if not files:
        # Nếu không thấy .TIF thì thử tìm .tif thường
        files = glob.glob(os.path.join(INPUT_DIR, "*.tif"))
    
    if not files:
        print(f"LOI: Khong tim thay file TIF nao trong: {INPUT_DIR}")
        return

    print(f"Tim thay {len(files)} file Landsat (Khong trung lap). Bat dau...")
    
    count = 0
    for file_path in files:
        filename = os.path.basename(file_path)
        print(f" -> Xu ly: {filename}...")
        
        try:
            with rasterio.open(file_path) as src:
                hr_img = src.read(1).astype(np.float32)
                hr_img = np.nan_to_num(hr_img, nan=0)

            h, w = hr_img.shape
            
            # 1. Tạo ảnh mờ
            lr_small = cv2.resize(hr_img, (w // SCALE, h // SCALE), interpolation=cv2.INTER_CUBIC)
            lr_blur = cv2.resize(lr_small, (w, h), interpolation=cv2.INTER_CUBIC)

            # 2. Chuẩn hóa
            hr_norm = normalize(hr_img)
            lr_norm = normalize(lr_blur)

            # 3. Cắt nhỏ
            for r in range(0, h - PATCH_SIZE, STRIDE):
                for c in range(0, w - PATCH_SIZE, STRIDE):
                    patch_hr = hr_norm[r:r+PATCH_SIZE, c:c+PATCH_SIZE]
                    patch_lr = lr_norm[r:r+PATCH_SIZE, c:c+PATCH_SIZE]
                    
                    if patch_hr.shape != (PATCH_SIZE, PATCH_SIZE): continue
                    if np.mean(patch_hr) <= 0.01: continue # Lọc ảnh đen

                    # Lưu file
                    save_name = os.path.join(SAVE_DIR, f"patch_{count}.npy")
                    np.save(save_name, {'lr': patch_lr, 'hr': patch_hr})
                    count += 1
                    
        except Exception as e:
            print(f"   [LOI] {filename}: {e}")

    print(f"\n[XONG] Tao duoc {count} patch. Luu tai: {SAVE_DIR}")

if __name__ == "__main__":
    prepare_data_sisr()