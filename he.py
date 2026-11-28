# speech to text

'''
các bài toán mới:
- Phân loại giới tính qua giọng nói (Gender Classification): Dùng sóng âm để dự đoán nhãn trong trường gender (Nam/Nữ).
- Nhận diện người nói (Speaker Identification / Verification): Xác định danh tính đại biểu nào đang phát biểu dựa vào trường
- Phân đoạn tiếng nói (Speech Diarization / Segmentation): Tách ai nói đoạn nào trong một cuộc họp dựa trên các mốc thời gian bắt đầu/kết thúc.
'''

# Cài đặt các thư viện cần thiết (nếu chạy trên Kaggle/Colab)
!pip install -q datasets[audio] transformers soundfile librosa

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import torch
from IPython.display import Audio, display
from datasets import load_dataset
from transformers import pipeline

# Kiểm tra GPU trên Kaggle
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Thiết bị đang sử dụng: {device}")

# Sử dụng streaming=True để đọc dữ liệu dạng luồng, không tải file nặng về ổ cứng
voxpopuli_en = load_dataset(
    "facebook/voxpopuli",
    "en",
    split="train",
    streaming=True
)

print("Đã kết nối stream dataset thành công!")

# Lấy mẫu thứ 3 (index 2) bằng cách bỏ qua 2 mẫu đầu và lấy 1 mẫu tiếp theo
sample = next(iter(voxpopuli_en.skip(2).take(1)))

print("=== CÁC TRƯỜNG DỮ LIỆU CỦA MẪU ===")
for key, value in sample.items():
    if key == "audio":
        print(f"audio:")
        print(f"  - sampling_rate: {value['sampling_rate']} Hz")
        print(f"  - array shape: {value['array'].shape} (độ dài mẫu: {len(value['array']) / value['sampling_rate']:.2f} giây)")
    else:
        print(f"{key}: {value}")

# use array and sapling_rate to train
audio_array = sample["audio"]["array"]
sr = sample["audio"]["sampling_rate"]

# 1. Trình phát âm thanh trực tiếp trên notebook
print("Nghe mẫu âm thanh:")
display(Audio(audio_array, rate=sr))

# 2. Vẽ biểu đồ Waveform và Log-Mel Spectrogram
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Đồ thị Waveform (Miền thời gian)
librosa.display.waveshow(audio_array, sr=sr, ax=axes[0], color="#1f77b4")
axes[0].set_title("1. Waveform (Time Domain)")
axes[0].set_xlabel("Thời gian (giây)")
axes[0].set_ylabel("Biên độ")

# Đồ thị Log-Mel Spectrogram (Miền thời gian - tần số)
melspec = librosa.feature.melspectrogram(y=audio_array, sr=sr, n_mels=80)
log_melspec = librosa.power_to_db(melspec, ref=np.max)

img = librosa.display.specshow(
    log_melspec,
    x_axis="time",
    y_axis="mel",
    sr=sr,
    ax=axes[1],
    cmap="viridis"
)
axes[1].set_title("2. Log-Mel Spectrogram (Time-Frequency Domain)")
axes[1].set_xlabel("Thời gian (giây)")
axes[1].set_ylabel("Tần số (Mel)")
fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

plt.tight_layout()
plt.show()

# Chọn mô hình ASR (Whisper-tiny là mô hình Seq2Seq nhẹ, chạy cực nhanh)
model_id = "openai/whisper-tiny"

# Khởi tạo pipeline tận dụng GPU và float16 để tối ưu tốc độ
asr = pipeline(
    "automatic-speech-recognition",
    model=model_id,
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

# Chạy suy luận (Inference)
prediction = asr(audio_array)

print("=== SO SÁNH KẾT QUẢ DỰ ĐOÁN ===")
print(f"Model ID                  : {model_id}")
print(f"Dự đoán từ mô hình (Pred) : {prediction['text']}")
print(f"Ground Truth (Normalized) : {sample['normalized_text']}")
print(f"Ground Truth (Raw)        : {sample['raw_text']}")