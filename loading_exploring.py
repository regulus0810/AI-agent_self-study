import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from datasets import load_dataset

# 1. Load dataset from Hugging Face 
minds = load_dataset("PolyAI/minds14", name="en-AU", split="train")
print(minds[0])
# Features: ['path', 'audio', 'transcription', 'english_transcription', 'intent_class', 'lang_id']

# 2. Drop unnecessary columns
minds = minds.remove_columns(["lang_id", "english_transcription"])

# 3. Inspect one example & decode class label
example = minds[0]
id2label = minds.features["intent_class"].int2str
print(f"Sampling rate: {example["audio"]["sampling_rate"]}")
print(f"Array shape: {example["audio"]["array"].shape}")
print(f"Array length: {len(example["audio"]["array"])}")
print(f"Label: {id2label(example["intent_class"])}")
print(f"Text: {example["transcription"]}")

# 4. Visualize waveform & Log-Mel spectrogram for EDA
y, sr = example["audio"]["array"], example["audio"]["sampling_rate"]
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
S_db = librosa.power_to_db(S, ref=np.max)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("Waveform")
librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1])
axes[1].set_title("Log-Mel Spectrogram")
plt.tight_layout()