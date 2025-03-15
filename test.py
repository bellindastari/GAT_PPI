import torch
import numpy as np
import pandas as pd
from metrics import get_metrics, get_mse
from data_prepare import testloader
from gat import AttGNN  # Sesuaikan jika model disimpan di `gat.py`
import os

# ✅ Tentukan path model
model_path = "./save_gat/GAT_best.pth"  # Sesuaikan dengan lokasi penyimpanan

# ✅ Pastikan model file ada sebelum memuat
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model file '{model_path}' tidak ditemukan. Pastikan model telah dilatih dan disimpan!")

# ✅ Gunakan GPU jika tersedia
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ✅ Inisialisasi model dan load bobot
model = AttGNN()
model.load_state_dict(torch.load(model_path, weights_only=False))  # ✅ Pastikan load dengan weights_only=False
model.to(device)
model.eval()

# ✅ Simpan prediksi & label
predictions = torch.Tensor()
labels = torch.Tensor()

# ✅ Evaluasi Model
with torch.no_grad():
    for prot_1, prot_2, label in testloader:
        prot_1, prot_2 = prot_1.to(device), prot_2.to(device)
        output = model(prot_1, prot_2)

        # Simpan hasil prediksi dan label
        predictions = torch.cat((predictions, output.cpu()), 0)
        labels = torch.cat((labels, label.view(-1, 1).cpu()), 0)

# ✅ Konversi ke NumPy
labels = labels.numpy().flatten()
predictions = predictions.numpy().flatten()

# ✅ Hitung Metrik Evaluasi
metrics = get_metrics(labels, predictions, threshold=0.5)

# ✅ Tampilkan Hasil Evaluasi
print("\n🎯 **Evaluasi Model pada Test Set** 🎯")
print(f"📉 Loss: {get_mse(labels, predictions):.4f}")
for metric, value in metrics.items():
    print(f"✅ {metric}: {value:.4f}")

