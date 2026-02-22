import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import random

# --- CẤU HÌNH ---
# Đường dẫn đến thư mục chứa file .npy (Dữ liệu đã cắt)
DATA_DIR = r"C:\Users\ADMIN\Desktop\LSTSuperResolution\Data_Train"

def view_patch():
    # Tìm tất cả file .npy
    files = glob.glob(os.path.join(DATA_DIR, "*.npy"))
    
    if not files:
        print("LOI: Khong tim thay file .npy nao trong folder Data_Train!")
        print(f"Ban kiem tra lai duong dan nay nhe: {DATA_DIR}")
        return

    # Chọn ngẫu nhiên 1 file để xem
    random_file = random.choice(files)
    filename = os.path.basename(random_file)
    print(f"Dang xem file du lieu: {filename}")
    
    # Load dữ liệu
    data = np.load(random_file, allow_pickle=True).item()
    lr = data['lr'] # Ảnh mờ (Low Res)
    hr = data['hr'] # Ảnh nét (High Res)

    # Vẽ hình so sánh
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Dau vao (Low Res)")
    plt.imshow(lr, cmap='jet')
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.title("Nhan (High Res)")
    plt.imshow(hr, cmap='jet')
    plt.colorbar()

    plt.suptitle(f"Mau du lieu: {filename}")
    plt.show()

if __name__ == "__main__":
    view_patch()