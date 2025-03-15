from imblearn.under_sampling import NearMiss
import numpy as np

# Load dataset HI saja (tanpa PSSM dan RSA)
data = np.load("./protein_features_HI.npy", allow_pickle=True)

# Tambahkan indeks ke dataset agar bisa dikembalikan ke format awal
indices = np.arange(data.shape[0]).reshape(-1, 1)  # Indeks asli

# Gabungkan indeks ke dalam dataset
data_with_index = np.hstack((indices, data))

# Pisahkan fitur dan label
X = data_with_index[:, :-1]  # Semua fitur kecuali label
y = data_with_index[:, -1]   # Label interaksi

# Terapkan NearMiss-2
near_miss = NearMiss(version=2)
X_resampled, y_resampled = near_miss.fit_resample(X, y)

# Ekstrak kembali indeks asli dari dataset hasil NearMiss
resampled_indices = X_resampled[:, 0].astype(int)  # Ambil indeks sebagai integer

# Simpan indeks yang dipilih oleh NearMiss
np.save("resampled_indices.npy", resampled_indices)

print(f"✅ Dataset berhasil diseimbangkan. Indeks yang dipilih oleh NearMiss disimpan.")



# Load dataset asli (protein, sequence, interaksi)
original_data = np.load("./protein_interactions.npy", allow_pickle=True)

# Load indeks hasil NearMiss
resampled_indices = np.load("resampled_indices.npy")

# Ambil kembali data asli berdasarkan indeks yang dipilih
balanced_data = original_data[resampled_indices]

# Simpan dataset yang telah dikembalikan ke format awal
np.save("balanced_protein_interactions_original.npy", balanced_data)

print(f"✅ Dataset berhasil dikembalikan ke format awal dan disimpan sebagai 'balanced_protein_interactions_original.npy'.")

