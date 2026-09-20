"""
Kinematics: Lois cinématiques du robot SCARA à 3 joints
Implémentation basée sur les équations géométriques du projet
"""
import numpy as np
from typing import Tuple, List
import json
import os


class Kinematics:
    """Classe pour les calculs cinématiques (forward/inverse)"""
    
    def __init__(self, robot_model):
        self.robot_model = robot_model
        
        # Charger les axes de rotation extraits des pièces STL
        self.rotation_axes = self._load_rotation_axes()
    
    def _load_rotation_axes(self) -> dict:
        """Charge les axes de rotation depuis le fichier JSON"""
        json_path = os.path.join(os.path.dirname(__file__), "axes_rotation.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                return json.load(f)
        # Axes par défaut (Z pour tous)
        return {
            "joint1": {"axis": [0, 0, 1], "center": [0, 0, 0]},
            "joint2": {"axis": [0, 0, 1], "center": [0, 0, 0]},
            "joint3": {"axis": [0, 0, 1], "center": [0, 0, 0]},
        }
    
    def deg_to_rad(self, angle_deg: float) -> float:
        """Convertit un angle de degrés en radians"""
        return np.deg2rad(angle_deg)
    
    def rad_to_deg(self, angle_rad: float) -> float:
        """Convertit un angle de radians en degrés"""
        return np.rad2deg(angle_rad)
    
    def compute_fk(self, theta1: float, theta2: float, theta3: float) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Forward Kinematics pour la visualisation.

        Convention UI:
        - theta1 = Ltarget, donc angle reel bras 1 = theta1 + 25 deg.
        - theta2 est absolu pour le bras 2: theta2 = 0 => bras 2 horizontal.
        """
        t0 = self.deg_to_rad(getattr(self.robot_model, "theta0", 0.0))
        theta1_offset = float(self.robot_model.geometry.get('theta1_offset_deg', 25.0))
        t1 = self.deg_to_rad(theta1 + theta1_offset)
        t2 = self.deg_to_rad(theta2)
        t3 = self.deg_to_rad(theta3)

        # Paramètres géométriques
        L1 = self.robot_model.geometry['link1_length']
        L2 = self.robot_model.geometry['link2_length']
        L3 = self.robot_model.geometry['link3_length']
        c = float(self.robot_model.geometry.get('x_offset', 0.0))

        # Position dans le plan (x, rho)
        x1 = L1 * np.cos(t1)
        r1 = L1 * np.sin(t1)
        # Bras 2 absolu: a theta2=0, il est horizontal dans le plan affiche.
        x2 = x1 + L2 * np.cos(t2)
        r2 = r1 + L2 * np.sin(t2)
        x3 = x2 + L3 * np.cos(t2 + t3)
        r3 = r2 + L3 * np.sin(t2 + t3)

        # Rotation par q0 autour de l'axe X (Y/Z changent)
        y1 = r1 * np.cos(t0)
        z1 = r1 * np.sin(t0)
        y2 = r2 * np.cos(t0)
        z2 = r2 * np.sin(t0)
        y3 = r3 * np.cos(t0)
        z3 = r3 * np.sin(t0)

        # Positions en repère utilisateur (décentrage X par c)
        joint1_pos = np.array([c, 0.0, 0.0])
        joint2_pos = np.array([x1 + c, y1, z1])
        joint3_pos = np.array([x2 + c, y2, z2])
        effector_pos = np.array([x3 + c, y3, z3])

        return effector_pos, [joint1_pos, joint2_pos, joint3_pos, effector_pos]
    
    def compute_ik(self, target_pos: np.ndarray, phi_deg: float = 180.0, elbow_up: bool = True) -> Tuple[float, float, float]:
        """
        Inverse Kinematics (plan x/rho du robot réel).

        target_pos est en repère utilisateur (X,Y,Z).
        """
        L1 = self.robot_model.geometry['link1_length']
        L2 = self.robot_model.geometry['link2_length']
        L3 = self.robot_model.geometry['link3_length']
        c = float(self.robot_model.geometry.get('x_offset', 0.0))

        xm, ym, zm = target_pos
        x_robot = xm - c
        rho = np.sqrt(ym**2 + zm**2)

        phi = self.deg_to_rad(phi_deg)

        # Point de poignet
        x0 = x_robot - L3 * np.cos(phi)
        r0 = rho - L3 * np.sin(phi)

        d = np.sqrt(x0**2 + r0**2)
        if d == 0 or d > (L1 + L2) or d < abs(L1 - L2):
            return (0.0, 0.0, 0.0)

        cos_t2 = (d**2 - L1**2 - L2**2) / (2 * L1 * L2)
        cos_t2 = np.clip(cos_t2, -1.0, 1.0)
        theta2_rad = np.arccos(cos_t2)
        if not elbow_up:
            theta2_rad = -theta2_rad

        k1 = L1 + L2 * np.cos(theta2_rad)
        k2 = L2 * np.sin(theta2_rad)
        theta1_rad = np.arctan2(r0, x0) - np.arctan2(k2, k1)

        theta3_rad = phi - theta1_rad - theta2_rad

        return (
            self.rad_to_deg(theta1_rad),
            self.rad_to_deg(theta2_rad),
            self.rad_to_deg(theta3_rad)
        )

    def get_absolute_angles(self, theta1: float, theta2: float, theta3: float) -> Tuple[float, float, float]:
        """
        Retourne les angles absolus (rad) selon le mode theta3.
        
        Returns:
            (a1, a2, theta_o) où:
            - a1 = θ1 (angle absolu du bras 1)
            - a2 = θ2 (angle absolu du bras 2)
            - theta_o = orientation de l'effecteur
        """
        t1 = self.deg_to_rad(theta1)
        t2 = self.deg_to_rad(theta2)
        t3 = self.deg_to_rad(theta3)
        theta3_mode = getattr(self.robot_model, "theta3_mode", "relative")
        
        theta1_offset = float(self.robot_model.geometry.get('theta1_offset_deg', 25.0))
        a1 = self.deg_to_rad(theta1 + theta1_offset)
        a2 = t2
        
        if theta3_mode == "horizontal":
            # Pince horizontale : θo = π/2
            theta_o = np.pi / 2
        else:
            # Mode relatif : θo = θ1 + θ2 + θ3
            theta_o = a2 + t3
        
        return a1, a2, theta_o
    
    def get_joint_transforms(self, theta1: float, theta2: float, theta3: float) -> List[np.ndarray]:
        """
        Retourne les matrices de transformation pour chaque joint
        
        Returns:
            Liste de matrices 4x4 (homogènes) pour chaque joint
        """
        theta1_offset = float(self.robot_model.geometry.get('theta1_offset_deg', 25.0))
        t1 = self.deg_to_rad(theta1 + theta1_offset)
        t2 = self.deg_to_rad(theta2)
        t3 = self.deg_to_rad(theta3)
        
        L1 = self.robot_model.geometry['link1_length']
        L2 = self.robot_model.geometry['link2_length']
        base_h = self.robot_model.geometry['base_height']

        def rot_axis(t, axis):
            """Rotation autour d'un axe arbitraire (formule de Rodrigues)"""
            ux, uy, uz = axis / np.linalg.norm(axis)
            c = np.cos(t)
            s = np.sin(t)
            return np.array([
                [c + ux*ux*(1-c),     ux*uy*(1-c) - uz*s,  ux*uz*(1-c) + uy*s,  0],
                [uy*ux*(1-c) + uz*s,  c + uy*uy*(1-c),     uy*uz*(1-c) - ux*s,  0],
                [uz*ux*(1-c) - uy*s,  uz*uy*(1-c) + ux*s,  c + uz*uz*(1-c),     0],
                [0,                   0,                   0,                   1]
            ])

        def trans(x, y, z):
            """Translation"""
            return np.array([
                [1, 0, 0, x],
                [0, 1, 0, y],
                [0, 0, 1, z],
                [0, 0, 0, 1]
            ])

        # Pour un SCARA classique : toutes les rotations autour de Z (vertical)
        axe_z = np.array([0, 0, 1])
        
        # Chaîne cinématique dans le plan X-Y.
        # T1: rotation theta1 + offset autour de Z.
        # T2: theta2 absolu; theta2=0 garde le bras 2 horizontal.
        # T3: theta3 relatif au bras 2.
        theta3_mode = getattr(self.robot_model, "theta3_mode", "relative")
        
        T1 = trans(0, 0, base_h) @ rot_axis(t1, axe_z)
        # Bras 2 absolu: ne pas additionner theta1. theta2=0 garde le bras 2 horizontal.
        T2 = T1 @ trans(L1, 0, 0) @ rot_axis(-t1, axe_z) @ rot_axis(t2, axe_z)
        
        if theta3_mode == "horizontal":
            # θ3 définit directement l'orientation absolue (pince horizontale)
            a2 = t2
            theta_o = np.pi / 2  # pince horizontale
            T3 = T2 @ trans(L2, 0, 0) @ rot_axis(theta_o - a2, axe_z)
        else:
            # θ3 est relatif au bras 2
            T3 = T2 @ trans(L2, 0, 0) @ rot_axis(t3, axe_z)

        return [T1, T2, T3]
