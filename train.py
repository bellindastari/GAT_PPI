import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import math
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.optim.lr_scheduler import MultiStepLR
from metrics import get_metrics, get_mse
from data_prepare import dataset, trainloader, testloader
from gat import AttGNN

# 🛠️ Gunakan GPU jika tersedia
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# 🛠️ Inisialisasi Model
model = AttGNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = MultiStepLR(optimizer, milestones=[1, 5], gamma=0.5)
loss_func = nn.MSELoss()

# 🛠️ Konfigurasi Early Stopping
n_epochs_stop = 6
epochs_no_improve = 0
early_stop = False

# 🛠️ Variabel untuk Menyimpan Performa Terbaik
best_metrics = {
    "Loss": float("inf"),
    "Accuracy": 0,
    "Sensitivity (Recall)": 0,
    "Specificity": 0,
    "F1-Score": 0,
    "AUROC": 0
}
best_model_path = "./save_gat/GAT_best.pth"
os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

# 🛠️ Logging Loss untuk Visualisasi
train_loss_list = []
val_loss_list = []

# 🛠️ Training Loop
num_epochs = 150
for epoch in range(num_epochs):
    # ✅ Training
    model.train()
    train_predictions = torch.Tensor()
    train_labels = torch.Tensor()

    for prot_1, prot_2, label in tqdm(trainloader, desc=f"Epoch {epoch+1}/{num_epochs} - Training"):
        prot_1, prot_2 = prot_1.to(device), prot_2.to(device)
        optimizer.zero_grad()
        output = model(prot_1, prot_2)

        # Simpan hasil prediksi dan label
        train_predictions = torch.cat((train_predictions, output.cpu()), 0)
        train_labels = torch.cat((train_labels, label.view(-1, 1).cpu()), 0)

        # Hitung loss
        loss = loss_func(output, label.view(-1, 1).float().to(device))
        loss.backward()
        optimizer.step()

    scheduler.step()
    train_loss_list.append(loss.item())

    # ✅ Evaluasi Model (Validation)
    model.eval()
    G, P = [], []
    with torch.no_grad():
        for prot_1, prot_2, label in tqdm(testloader, desc="Validation"):
            prot_1, prot_2 = prot_1.to(device), prot_2.to(device)
            output = model(prot_1, prot_2)
            G.extend(label.view(-1).cpu().numpy())  # Ground Truth
            P.extend(output.view(-1).cpu().numpy())  # Predicted

    G, P = np.array(G), np.array(P)
    val_loss = get_mse(G, P)
    val_loss_list.append(val_loss)

    # ✅ Menghitung Semua Metrik Evaluasi
    metrics = get_metrics(G, P, threshold=0.5)

    # ✅ Logging Hasil
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    print(f"  🟢 Train Loss: {loss:.4f}")
    print(f"  🔵 Validation Loss: {val_loss:.4f}")
    print(f"  ✅ Accuracy: {metrics['Accuracy']:.4f}")
    print(f"  ✅ Sensitivity: {metrics['Sensitivity (Recall)']:.4f}")
    print(f"  ✅ Specificity: {metrics['Specificity']:.4f}")
    print(f"  ✅ F1-Score: {metrics['F1-Score']:.4f}")
    print(f"  ✅ AUROC: {metrics['AUROC']:.4f}")

    # ✅ Simpan Model Jika Metrik Meningkat
    improved = False
    for key in best_metrics.keys():
        if key == "Loss":
            if val_loss < best_metrics[key]:  
                best_metrics[key] = val_loss
                improved = True
        else:
            if metrics[key] > best_metrics[key]:
                best_metrics[key] = metrics[key]
                improved = True

    if improved:
        torch.save(model.state_dict(), best_model_path)
        print(f"📌 Model terbaik disimpan dengan metrik terbaik yang diperbarui.")

    # ✅ Early Stopping
    if val_loss < best_metrics["Loss"]:
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epoch > 5 and epochs_no_improve == n_epochs_stop:
        print("⏹️ Early stopping! Model berhenti berlatih.")
        early_stop = True
        break

# ✅ Cetak Metrik Terbaik Setelah Pelatihan
print("\n🎯 Model selesai dilatih dengan hasil terbaik:")
for key, value in best_metrics.items():
    print(f"🏆 Best {key}: {value:.4f}")

# 🛠️ Plot Training & Validation Loss
plt.figure(figsize=(8,5))
plt.plot(range(len(train_loss_list)), train_loss_list, label="Train Loss")
plt.plot(range(len(val_loss_list)), val_loss_list, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.show()
