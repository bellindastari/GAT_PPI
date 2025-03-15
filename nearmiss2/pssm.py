import os
import numpy as np
from Bio.Blast.Applications import NcbipsiblastCommandline
from Bio import SeqIO

def get_pssm_from_sequence(sequence, output_folder, db="swissprot"):
    """Jalankan PSI-BLAST untuk menghasilkan fitur PSSM dari sequence protein."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    seq_file = os.path.join(output_folder, "temp_query.fasta")
    pssm_file = os.path.join(output_folder, "temp_query.pssm")

    # Simpan sequence dalam file sementara
    with open(seq_file, "w") as f:
        f.write(f">query\n{sequence}\n")

    # Jalankan PSI-BLAST
    psiblast_cline = NcbipsiblastCommandline(
        query=seq_file, db=db, num_iterations=3, out_ascii_pssm=pssm_file
    )
    psiblast_cline()

    # Load hasil PSSM
    pssm_matrix = np.loadtxt(pssm_file, skiprows=3, usecols=range(2, 22))  # Ambil kolom skor
    return pssm_matrix

# Contoh penggunaan
seq_example = "MKTLLILAVVVVTIVCLDLGYT"
pssm_features = get_pssm_from_sequence(seq_example, "pssm_output")
print(pssm_features.shape)  # Harus (N, 20)
