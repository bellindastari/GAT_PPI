import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
import os

# 🟢 1. Load file fitur Word2Vec dari CSV
feature_df = pd.read_csv("./GAT-PPI/output/csv/amino_acid_vectors_size_20_window_32.csv")

# Mengonversi fitur dari string ke array numerik
word2vec_features = {}
for _, row in feature_df.iterrows():
    residue = row["Amino Acid"]  # Nama kolom untuk residu
    vector = np.array(eval(row["Vector (20, 32)"]))  # Konversi string ke array
    word2vec_features[residue] = vector

# 🟢 2. Load data protein dan interaksi dari file .npy
protein_data = np.load("./protein_interactions.npy", allow_pickle=True)

# 🟢 3. Buat direktori untuk menyimpan hasil
output_dir = "processed_graphs/"
os.makedirs(output_dir, exist_ok=True)

# 🟢 4. Fungsi untuk membangun graf dari protein sequence
def protein_to_graph(protein_id, sequence):
    num_residues = len(sequence)
    
    # 🟠 Periksa apakah semua residu memiliki fitur
    missing_residues = set(sequence) - set(word2vec_features.keys())
    if missing_residues:
        print(f"Warning: Residu yang tidak ada di fitur Word2Vec: {missing_residues}")

    # 🟠 Ekstrak fitur Word2Vec untuk setiap residu dalam sequence
    node_features = np.array([word2vec_features.get(res, np.zeros(20)) for res in sequence])
    node_features = torch.tensor(node_features, dtype=torch.float)

    # 🟠 Membentuk edge berdasarkan kedekatan linier dalam sekuens
    edge_index = []
    for i in range(num_residues - 1):
        edge_index.append([i, i + 1])  # Hubungan dari residu i ke i+1
        edge_index.append([i + 1, i])  # Hubungan dari residu i+1 ke i (bidirectional)
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    # 🟢 5. Membuat objek Data dari torch_geometric
    data = Data(x=node_features, edge_index=edge_index)

    # 🟢 6. Simpan hasil graf ke file .pt
    file_path = os.path.join(output_dir, f"{protein_id}.pt")
    torch.save(data, file_path)
    print(f"Graph saved: {file_path}")

# 🟢 7. Iterasi melalui dataset protein dan buat graf
for entry in protein_data:
    protein1, seq1, protein2, seq2, interaction = entry
    
    # Buat graf untuk setiap protein
    protein_to_graph(protein1, seq1)
    protein_to_graph(protein2, seq2)
