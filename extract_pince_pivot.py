"""
Script pour extraire le centre et l'axe du moyeu dynamixel pince
"""
import pyvista as pv
import numpy as np
import json
import os

base_dir = os.path.join(
    "assets",
    "solidworks",
    "maquette_g10",
    "Maquette G10 avec modif fabrication fait avec baba",
    "stl awdi"
)

moyeu_path = os.path.join(base_dir, "Assemblage final - assemblage bras-1 moyeu dynamixel pince-1.STL")

print(f"Analyse du moyeu: {os.path.basename(moyeu_path)}")

# Charger le moyeu
mesh = pv.read(moyeu_path)
points = mesh.points

# Centre de masse du moyeu
centroid = points.mean(axis=0)

# PCA pour trouver l'axe principal
centered = points - centroid
cov = np.cov(centered.T)
eigenvalues, eigenvectors = np.linalg.eig(cov)

# Axe principal
main_axis = eigenvectors[:, np.argmax(eigenvalues.real)]
main_axis = main_axis.real / np.linalg.norm(main_axis.real)

print(f"Centre du moyeu: [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
print(f"Axe du moyeu: [{main_axis[0]:.3f}, {main_axis[1]:.3f}, {main_axis[2]:.3f}]")

# Sauvegarder
pivot_data = {
    "pince_pivot": {
        "center": centroid.tolist(),
        "axis": main_axis.tolist()
    }
}

with open("pince_pivot.json", "w") as f:
    json.dump(pivot_data, f, indent=2)

print("\n[OK] Pivot de la pince sauvegarde dans pince_pivot.json")
