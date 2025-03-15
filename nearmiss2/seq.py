import numpy as np
from hi import extract_hydropathy  # Pastikan file hi.py ada dan berfungsi

# Load dataset dengan format (protein1, sequence1, protein2, sequence2, interaction)
data = np.load("./protein_interactions.npy", allow_pickle=True)

all_features = []

# Cari panjang maksimum dalam dataset agar semua fitur memiliki panjang yang sama
max_len = 0
for _, seq1, _, seq2, _ in data:
    max_len = max(max_len, len(seq1), len(seq2))

print(f"📏 Panjang fitur HI akan dipad ke: {max_len}")

for protein1, seq1, protein2, seq2, interaction in data:
    print(f"Processing {protein1} - {protein2}")

    # Ekstrak fitur HI untuk kedua protein
    try:
        hi1 = extract_hydropathy(seq1)
    except Exception as e:
        print(f"⚠️ HI gagal untuk {protein1}: {e}")
        hi1 = np.zeros(len(seq1))  # Jika gagal, isi dengan nol

    try:
        hi2 = extract_hydropathy(seq2)
    except Exception as e:
        print(f"⚠️ HI gagal untuk {protein2}: {e}")
        hi2 = np.zeros(len(seq2))  # Jika gagal, isi dengan nol

    # Pastikan semua fitur memiliki panjang yang sama dengan padding
    hi1 = np.pad(hi1, (0, max_len - len(seq1)), mode='constant')
    hi2 = np.pad(hi2, (0, max_len - len(seq2)), mode='constant')

    # Gabungkan fitur protein1 dan protein2 menjadi satu vektor
    final_feature_vector = np.hstack((hi1, hi2, interaction))  # Masukkan label interaksi di akhir

    # Simpan ke daftar fitur
    all_features.append(final_feature_vector)

# Konversi ke array NumPy dengan ukuran seragam
all_features = np.array(all_features, dtype=np.float32)

# Simpan sebagai .npy
np.save("protein_features_HI.npy", all_features)
print(f"✅ Ekstraksi fitur selesai. Data disimpan dalam 'protein_features_HI.npy' dengan shape {all_features.shape}.")
