import os
import torch
import numpy as np
import evaluate
from datasets import load_dataset, Audio
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)
from huggingface_hub import login

# Kiểm tra GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Thiết bị đang sử dụng: {device}")

# Tải tập dữ liệu GTZAN từ Hub (gồm 999 bài hát, 10 thể loại nhạc)
gtzan = load_dataset("marsyas/gtzan", "all")

# Chia 90% train (899 mẫu) và 10% test (100 mẫu) với seed cố định
gtzan = gtzan["train"].train_test_split(seed=42, shuffle=True, test_size=0.1)

model_id = "ntu-spml/distilhubert"

# 1. Khởi tạo Feature Extractor
feature_extractor = AutoFeatureExtractor.from_pretrained(
    model_id,
    do_normalize=True,           # Chuẩn hóa zero-mean, unit-variance
    return_attention_mask=True   # Trả về mask để phân biệt dữ liệu thật với padding
)

# 2. Resample dữ liệu từ 22.05 kHz về đúng 16 kHz của model
sampling_rate = feature_extractor.sampling_rate
gtzan = gtzan.cast_column("audio", Audio(sampling_rate=sampling_rate))

# 3. Tạo từ điển ánh xạ hai chiều: int <-> string tên thể loại
id2label_fn = gtzan["train"].features["genre"].int2str
id2label = {str(i): id2label_fn(i) for i in range(10)}
label2id = {v: k for k, v in id2label.items()}

print("Các thể loại nhạc:", list(label2id.keys()))