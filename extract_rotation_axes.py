"""
Script pour extraire les axes de rotation des joints depuis les pièces STL
"""
import pyvista as pv
import numpy as np
import json
import os


def extract_hole_axis(stl_path: str):
    """Extrait l'axe d'un trou cylindrique depuis un STL"""
    try:
        mesh = pv.read(stl_path).triangulate()
        
        # Extraire les arêtes ouvertes (bords des trous)
        edges = mesh.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False
        )
        
        if edges.n_points == 0:
            # Pas de bords, utiliser PCA sur toute la pièce
            return extract_axis_pca(stl_path)
        
        # Découper en boucles
        loops = edges.connectivity()
        region_ids = np.unique(loops["RegionId"])
        
        # Choisir la boucle la plus grande (trou principal)
        best_id = None
        best_n = -1
        for rid in region_ids:
            part = loops.threshold([rid, rid], scalars="RegionId")
            npts = part.n_points
            if npts > best_n:
                best_n = npts
                best_id = rid
        
        hole_loop = loops.threshold([best_id, best_id], scalars="RegionId")
        P = hole_loop.points
        
        # PCA sur les points de la boucle
        C = P.mean(axis=0)
        X = P - C
        cov = np.cov(X.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, np.argmin(eigvals)]  # normale du plan
        normal = normal / np.linalg.norm(normal)
        
        return normal, C
    except Exception as e:
        print(f"  Erreur extraction trou: {e}, utilisation PCA simple")
        return extract_axis_pca(stl_path)


def extract_axis_pca(stl_path: str):
    """Extrait l'axe principal d'une pièce par PCA"""
    mesh = pv.read(stl_path)
    points = mesh.points
    
    # Centre de masse
    centroid = points.mean(axis=0)
    
    # Centrer les points
    centered = points - centroid
    
    # PCA : trouver l'axe d'inertie maximum
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    
    # Axe principal = direction de plus grande variance
    main_axis = eigenvectors[:, np.argmax(eigenvalues.real)]
    
    return main_axis.real / np.linalg.norm(main_axis.real), centroid


def extract_hole_axis_farthest(stl_path: str):
    """Extrait l'axe du trou le plus éloigné du centre de la pièce."""
    try:
        mesh = pv.read(stl_path).triangulate()

        edges = mesh.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False
        )

        if edges.n_points == 0:
            return extract_axis_pca(stl_path)

        loops = edges.connectivity()
        region_ids = np.unique(loops["RegionId"])
        mesh_center = mesh.points.mean(axis=0)

        best_center = None
        best_points = None
        best_dist = -1.0

        for rid in region_ids:
            part = loops.threshold([rid, rid], scalars="RegionId")
            if part.n_points == 0:
                continue
            pts = part.points
            center = pts.mean(axis=0)
            dist = np.linalg.norm(center - mesh_center)
            if dist > best_dist:
                best_dist = dist
                best_center = center
                best_points = pts

        if best_points is None:
            return extract_axis_pca(stl_path)

        X = best_points - best_center
        if X.shape[0] < 3:
            return extract_axis_pca(stl_path)
        cov = np.cov(X.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, np.argmin(eigvals)]
        normal = normal / np.linalg.norm(normal)

        return normal, best_center
    except Exception as e:
        print(f"  Erreur extraction trou (farthest): {e}, utilisation PCA simple")
        return extract_axis_pca(stl_path)


def extract_hole_loops(stl_path: str):
    """Return list of (axis, center) for each hole loop."""
    try:
        mesh = pv.read(stl_path).triangulate()

        edges = mesh.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False
        )

        if edges.n_points == 0:
            axis, center = extract_axis_pca(stl_path)
            return [(axis, center)]

        loops = edges.connectivity()
        region_ids = np.unique(loops["RegionId"])
        out = []

        for rid in region_ids:
            part = loops.threshold([rid, rid], scalars="RegionId")
            if part.n_points < 3:
                continue
            pts = part.points
            center = pts.mean(axis=0)
            X = pts - center
            cov = np.cov(X.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            normal = eigvecs[:, np.argmin(eigvals)]
            normal = normal / np.linalg.norm(normal)
            out.append((normal, center))

        if not out:
            axis, center = extract_axis_pca(stl_path)
            return [(axis, center)]
        return out
    except Exception as e:
        print(f"  Erreur extraction trous: {e}, utilisation PCA simple")
        axis, center = extract_axis_pca(stl_path)
        return [(axis, center)]


def extract_hole_axis_closest(stl_path: str, target_center: np.ndarray):
    """Extrait l'axe du trou dont le centre est le plus proche de target_center."""
    loops = extract_hole_loops(stl_path)
    best_axis, best_center = loops[0]
    best_dist = np.linalg.norm(best_center - target_center)
    for axis, center in loops[1:]:
        dist = np.linalg.norm(center - target_center)
        if dist < best_dist:
            best_dist = dist
            best_axis, best_center = axis, center
    return best_axis, best_center


def main():
    """Extrait les axes de rotation des 3 joints"""
    base_dir = os.path.join(
        "assets",
        "solidworks",
        "maquette_g10",
        "Maquette G10 avec modif fabrication fait avec baba",
        "stl awdi"
    )
    
    pieces = {
        "joint1": (os.path.join(base_dir, "Assemblage final - arbre bras 1-1.STL"), extract_hole_axis),
        "joint2": (os.path.join(base_dir, "Assemblage final - assemblage bras-1 axe_bra2-2.STL"), extract_hole_axis),
        "joint3": (os.path.join(base_dir, "Assemblage final - pincccee-1.STL"), extract_hole_axis),
    }
    
    axes = {}
    print("Extraction des axes de rotation...\n")
    
    for nom, item in pieces.items():
        if isinstance(item, tuple):
            chemin, extractor = item
        else:
            chemin, extractor = item, extract_hole_axis
        if not os.path.exists(chemin):
            print(f"[X] {nom}: fichier non trouve: {chemin}")
            continue
        
        print(f"Analyse {nom}...")
        try:
            axe, centre = extractor(chemin)
            axes[nom] = {
                "axis": axe.tolist(),
                "center": centre.tolist()
            }
            print(f"  [OK] Axe: [{axe[0]:.3f}, {axe[1]:.3f}, {axe[2]:.3f}]")
            print(f"  [OK] Centre: [{centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f}]")
        except Exception as e:
            print(f"  [ERR] Erreur: {e}")
    
    # Axe pivot manivelle <-> sfik_6_f-2 (trous coaxiaux)
    mani_path = os.path.join(base_dir, "Assemblage final - assemblage bras-1 manivelle ayman-1.STL")
    sfik_path = os.path.join(base_dir, "Assemblage final - assemblage bras-1 sfik_6_f-2 sfik_6_f_01-1.STL")

    if os.path.exists(mani_path) and os.path.exists(sfik_path):
        print("Analyse crank_pivot...")
        try:
            mani_loops = extract_hole_loops(mani_path)
            sfik_loops = extract_hole_loops(sfik_path)

            best = None
            for mani_axis, mani_center in mani_loops:
                for sfik_axis, sfik_center in sfik_loops:
                    dist = np.linalg.norm(mani_center - sfik_center)
                    if best is None or dist < best[0]:
                        best = (dist, mani_axis, mani_center, sfik_axis, sfik_center)

            if best is None:
                raise RuntimeError("Aucun trou detecte pour crank_pivot")

            _, mani_axis, mani_center, sfik_axis, sfik_center = best

            axis_vec = mani_axis
            if np.linalg.norm(axis_vec) == 0:
                axis_vec = sfik_axis

            if np.linalg.norm(sfik_axis) != 0 and np.linalg.norm(axis_vec) != 0:
                if np.dot(axis_vec, sfik_axis) < 0:
                    sfik_axis = -sfik_axis
                axis_vec = axis_vec + sfik_axis

            axis_norm = np.linalg.norm(axis_vec)
            if axis_norm != 0:
                axis_vec = axis_vec / axis_norm

            axes["crank_pivot"] = {
                "axis": axis_vec.tolist(),
                "center": mani_center.tolist()
            }
            axes["rod_sfik2_axis"] = {
                "axis": sfik_axis.tolist(),
                "center": sfik_center.tolist()
            }
            print(f"  [OK] Axe: [{axis_vec[0]:.3f}, {axis_vec[1]:.3f}, {axis_vec[2]:.3f}]")
            print(f"  [OK] Centre: [{mani_center[0]:.1f}, {mani_center[1]:.1f}, {mani_center[2]:.1f}]")
        except Exception as e:
            print(f"  [ERR] Erreur crank_pivot: {e}")
    else:
        if not os.path.exists(mani_path):
            print(f"[X] crank_pivot: fichier manivelle introuvable: {mani_path}")
        if not os.path.exists(sfik_path):
            print(f"[X] crank_pivot: fichier sfik_6_f-2 introuvable: {sfik_path}")

    # Pivot du rod sur le bras 2 (sfik_6_f-1)
    sfik_arm2_path = os.path.join(base_dir, "Assemblage final - assemblage bras-1 sfik_6_f-1 sfik_6_f_01-1.STL")
    if os.path.exists(sfik_arm2_path):
        print("Analyse rod_pivot_arm2...")
        try:
            axis, center = extract_hole_axis(sfik_arm2_path)
            axes["rod_pivot_arm2"] = {
                "axis": axis.tolist(),
                "center": center.tolist()
            }
            print(f"  [OK] Axe: [{axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}]")
            print(f"  [OK] Centre: [{center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}]")
        except Exception as e:
            print(f"  [ERR] Erreur rod_pivot_arm2: {e}")
    else:
        print(f"[X] rod_pivot_arm2: fichier sfik_6_f-1 introuvable: {sfik_arm2_path}")

    # Sauvegarder dans un JSON
    output_path = "axes_rotation.json"
    with open(output_path, "w") as f:
        json.dump(axes, f, indent=2)
    
    print(f"\n[OK] Axes sauvegardes dans {output_path}")
    
    # Afficher un résumé
    print("\nResume:")
    for nom, data in axes.items():
        axe = data["axis"]
        print(f"  {nom}: axe = [{axe[0]:.2f}, {axe[1]:.2f}, {axe[2]:.2f}]")


if __name__ == "__main__":
    main()
