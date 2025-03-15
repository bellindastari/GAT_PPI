import subprocess
import numpy as np

def get_rsa_from_sequence(sequence):
    """Mendapatkan Relative Solvent Accessibility (RSA) dari sequence."""
    temp_fasta = "temp_sequence.fasta"
    output_rsa = "rsa_output.txt"

    with open(temp_fasta, "w") as f:
        f.write(f">query\n{sequence}\n")

    # Jalankan NetSurfP
    cmd = f"netsurfp -i {temp_fasta} -o {output_rsa}"
    subprocess.run(cmd, shell=True)

    # Load hasil RSA
    rsa_data = np.loadtxt(output_rsa, usecols=[1])  # Ambil kolom RSA
    return rsa_data

# Contoh penggunaan
seq_example = "MKTLLILAVVVVTIVCLDLGYT"
rsa_features = get_rsa_from_sequence(seq_example)
print(rsa_features.shape)  # (N,)
