"""
RobotModel: Stockage des angles et paramètres du robot SCARA
"""
import json
from typing import List, Tuple, Dict, Any


class RobotModel:
    """Modèle du robot SCARA avec gestion des angles et limites"""
    
    def __init__(self):
        # Angles en degrés
        # Les valeurs UI suivent les consignes du sketch Arduino:
        # theta1 = Ltarget, theta2 = Rtarget, theta3 = MX2, theta0 = MX1.
        self.zero_offsets = {
            'theta1': 0.0,
            'theta2': 0.0,
            'theta3': 0.0,
            'theta0': 0.0,
            'pick': 0.0,
        }
        self.theta1 = self.zero_offsets['theta1']  # Ltarget stepper gauche
        self.theta2 = -10.0  # Rtarget stepper droit; affiche 0 deg dans l'UI
        self.theta3 = 0.0  # MX2 pince [-90, 90]
        self.theta0 = 0.0  # MX1 rotation systeme [-180, 180]
        self.pick = 0.0  # Pince/prise [%] [0, 100]
        
        # Limites des angles (en degrés)
        self.limits = {
            'theta1': (0.0, 140.0),
            'theta2': (-10.0, 180.0),
            'theta3': (-90.0, 90.0),
            'theta0': (-180.0, 180.0),
            'pick': (0.0, 100.0),
        }
        self._apply_zero_offset_limits()
        
        # Paramètres géométriques (mesures réelles de la maquette)
        self.geometry = {
            'link1_length': 232.0,    # mm - L1 (bras 1 - bleu)
            'link2_length': 152.5,    # mm - L2 (bras 2 - rouge)
            'link3_length': 140.0,    # mm - L3 (pince + objet - vert)
            'base_height': 50.0,      # mm
            'x_offset': 55.0,         # mm - c du sketch Arduino
            'theta1_offset_deg': 25.0 # Ltarget -> angle reel bras 1
        }
        
        # Posture par défaut (Home)
        self.home_pose = (self.theta1, -10.0, 0.0, 0.0, 0.0)
        
        # Fixer θ3 temporairement pour tester θ1 et θ2
        self.theta3_fixed = False  # θ3 est maintenant libre
        self.theta3_fixed_value = 0.0  # Valeur fixe de θ3 (si fixé)

        # Mode de definition de theta3: "relative" ou "horizontal"
        self.theta3_mode = "relative"
        
        # Liste des poses enregistrées
        self.saved_poses: List[Tuple[float, float, float, float, float]] = []
        
        # Callbacks pour les mises à jour
        self.update_callbacks: List[callable] = []
    
    def set_angles(
        self,
        theta1: float,
        theta2: float,
        theta3: float,
        theta0: float | None = None,
        pick: float | None = None,
    ):
        """Définit les angles avec validation des limites"""
        self.theta1 = self._clamp(theta1, *self.limits['theta1'])
        self.theta2 = self._clamp(theta2, *self.limits['theta2'])
        
        # Si θ3 est fixé, utiliser la valeur fixe
        if getattr(self, 'theta3_fixed', False):
            self.theta3 = getattr(self, 'theta3_fixed_value', 0.0)
        else:
            self.theta3 = self._clamp(theta3, *self.limits['theta3'])

        if theta0 is not None:
            self.theta0 = self._clamp(theta0, *self.limits['theta0'])
        if pick is not None:
            self.pick = self._clamp(pick, *self.limits['pick'])
        
        self._notify_update()
    
    def get_angles(self) -> Tuple[float, float, float]:
        """Retourne les angles actuels (theta1, theta2, theta3)"""
        return (self.theta1, self.theta2, self.theta3)

    def get_pose(self) -> Tuple[float, float, float, float, float]:
        """Retourne l'Ã©tat complet (theta1, theta2, theta3, theta0, pick)"""
        return (self.theta1, self.theta2, self.theta3, self.theta0, self.pick)
    
    def set_angle(self, joint: str, value: float):
        """Définit un angle spécifique"""
        if joint == 'theta1':
            self.theta1 = self._clamp(value, *self.limits['theta1'])
        elif joint == 'theta2':
            self.theta2 = self._clamp(value, *self.limits['theta2'])
        elif joint == 'theta3':
            self.theta3 = self._clamp(value, *self.limits['theta3'])
        elif joint == 'theta0':
            self.theta0 = self._clamp(value, *self.limits['theta0'])
        elif joint == 'pick':
            self.pick = self._clamp(value, *self.limits['pick'])
        self._notify_update()
    
    def _clamp(self, value: float, min_val: float, max_val: float) -> float:
        """Limite une valeur entre min et max"""
        return max(min_val, min(max_val, value))

    def _apply_zero_offset_limits(self):
        for joint in ("theta1",):
            if joint not in self.limits:
                continue
            offset = float(self.zero_offsets.get(joint, 0.0))
            min_val, max_val = self.limits[joint]
            if offset > max_val:
                offset = max_val
            if offset > min_val:
                min_val = offset
            self.limits[joint] = (min_val, max_val)
    
    def home(self):
        """Remet le robot à la posture Home"""
        self.set_angles(*self.home_pose)
    
    def save_pose(self):
        """Enregistre la pose actuelle"""
        pose = (self.theta1, self.theta2, self.theta3, self.theta0, self.pick)
        self.saved_poses.append(pose)
        return len(self.saved_poses) - 1
    
    def get_saved_poses(self) -> List[Tuple[float, float, float, float, float]]:
        """Retourne la liste des poses enregistrées"""
        return self.saved_poses.copy()
    
    def clear_poses(self):
        """Efface toutes les poses enregistrées"""
        self.saved_poses.clear()
    
    def register_update_callback(self, callback: callable):
        """Enregistre un callback appelé lors des mises à jour"""
        if callback not in self.update_callbacks:
            self.update_callbacks.append(callback)
    
    def _notify_update(self):
        """Notifie tous les callbacks enregistrés"""
        for callback in self.update_callbacks:
            callback(self.theta1, self.theta2, self.theta3, self.theta0, self.pick)
    
    def export_config(self, filepath: str):
        """Exporte la configuration dans un fichier JSON"""
        config = {
            'current_pose': {
                'theta1': self.theta1,
                'theta2': self.theta2,
                'theta3': self.theta3,
                'theta0': self.theta0,
                'pick': self.pick,
            },
            'theta3_mode': self.theta3_mode,
            'limits': self.limits,
            'geometry': self.geometry,
            'home_pose': self.home_pose,
            'saved_poses': self.saved_poses
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
    
    def import_config(self, filepath: str):
        """Importe une configuration depuis un fichier JSON"""
        with open(filepath, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        if 'limits' in config:
            self.limits.update(config['limits'])
            self._apply_zero_offset_limits()

        if 'current_pose' in config:
            current_pose = config['current_pose']
            self.set_angles(
                current_pose['theta1'],
                current_pose['theta2'],
                current_pose['theta3'],
                theta0=current_pose.get('theta0', 0.0),
                pick=current_pose.get('pick', 0.0),
            )
        
        if 'geometry' in config:
            self.geometry.update(config['geometry'])
        
        if 'home_pose' in config:
            pose = config['home_pose']
            if len(pose) >= 5:
                self.home_pose = tuple(pose[:5])
            elif len(pose) == 4:
                self.home_pose = (pose[0], pose[1], pose[2], pose[3], 0.0)
            else:
                self.home_pose = (pose[0], pose[1], pose[2], 0.0, 0.0)

        if 'theta3_mode' in config:
            self.theta3_mode = config['theta3_mode']
        
        if 'saved_poses' in config:
            self.saved_poses = []
            for pose in config['saved_poses']:
                if len(pose) >= 5:
                    normalized = tuple(pose[:5])
                elif len(pose) == 4:
                    normalized = (pose[0], pose[1], pose[2], pose[3], 0.0)
                else:
                    normalized = (pose[0], pose[1], pose[2], 0.0, 0.0)
                self.saved_poses.append(normalized)
