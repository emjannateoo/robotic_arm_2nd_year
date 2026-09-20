"""
Viewer3D: Visualisation 3D interactive du robot SCARA avec PyVista
"""
import numpy as np
import pyvista as pv
from pyvista import _vtk as vtk
from pyvistaqt import QtInteractor
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import Qt, QTimer, QEvent, pyqtSignal
from typing import Optional, List, Tuple
import os

CRANK_JOINT_INDEX = 4
ROD_JOINT_INDEX = 5


class Viewer3D(QWidget):
    """Widget de visualisation 3D avec PyVista"""

    manipulation_status = pyqtSignal(str, str)
    pose_changed = pyqtSignal(float, float, float, float, float)
    
    def __init__(self, robot_model, kinematics):
        super().__init__()
        self.robot_model = robot_model
        self.kinematics = kinematics
        
        # Créer le plotter PyVista intégré à Qt
        self.plotter = QtInteractor(self)
        self.plotter.set_background('lightgray')
        # Note: l'EDL (eye-dome lighting) peut déclencher des warnings FBO au tout début
        # (quand le widget a une taille 0). On l'active donc juste après l'affichage.
        QTimer.singleShot(0, self._post_init_render_setup)
        
        # Acteurs pour les liens du robot
        self.link_actors: List[pv.Actor] = []
        self.joint_actors: List[pv.Actor] = []
        self.imported_actors: List[pv.Actor] = []
        self.stl_actors: List[pv.Actor] = []
        self.stl_actor_info: List[dict] = []
        self.stl_rest_mats: dict = {}
        self.use_stl_model = False
        self.pince_pivot: dict = self._load_pince_pivot()
        self.replacement_pince_active = False
        self.collision_enabled = True
        self.collision_clearance = 0.0
        self._last_safe_pose: Optional[Tuple[float, float, float, float, float]] = None
        self._collision_reentry = False
        self._collision_rod_infos: List[dict] = []
        self._collision_spacer_infos: List[dict] = []
        self._last_collision_pair: Optional[Tuple[str, str]] = None
        self._vtk_collision_available = hasattr(vtk, "vtkCollisionDetectionFilter")

        # 3D manipulation state
        self.manipulation_enabled = False
        self.active_joint = None
        self.joint_step_deg = 1.0
        self.dragging = False
        self.last_mouse_pos = None
        self.mouse_deg_per_pixel = 0.2
        self._prop_picker = vtk.vtkCellPicker()
        try:
            self._prop_picker.SetTolerance(0.0005)
        except Exception:
            pass
        self._mouse_move_obs = None
        self._left_press_obs = None
        self._left_release_obs = None
        self._mouse_tracking_prev = None
        self._mouse_tracking_prev_interactor = None
        self._qt_event_filter_installed = False
        self._prev_interactor_style = None
        self._show_manip_status = True
        
        # Modèles importés (STL/OBJ)
        self.imported_meshes: List[pv.PolyData] = []
        self.imported_mapping: dict = {}  # Mapping mesh -> joint
        self.theta0_center_stl: Optional[np.ndarray] = None
        
        # Paramètres de visualisation
        self.link_radius = 10.0  # mm
        self.joint_radius = 15.0  # mm
        
        # Layout
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)
        self.setLayout(layout)
        
        # Initialiser la scène
        self._load_default_stl_assembly()
        if not self.use_stl_model:
            self._create_simple_robot()
        self._setup_camera()

        # Pivot pince (si présent) : doit exister avant update_pose()
        
        # S'abonner aux mises à jour du modèle
        self.robot_model.register_update_callback(self.update_pose)
        self._register_manipulation_keys()

    def _setup_axes(self):
        """Axes overlay disabled."""
        return

    def _post_init_render_setup(self):
        """Active des options de rendu après l'initialisation Qt."""
        try:
            self.plotter.enable_eye_dome_lighting()
        except Exception:
            # Si VTK/OpenGL ne supporte pas, on ignore (le rendu reste fonctionnel).
            pass
    
    def _register_manipulation_keys(self):
        """Register key events for 3D manipulation."""
        self.plotter.add_key_event("q", lambda: self._nudge_active_joint(-self.joint_step_deg))
        self.plotter.add_key_event("e", lambda: self._nudge_active_joint(self.joint_step_deg))
        self.plotter.add_key_event("1", lambda: self._select_active_joint("theta1"))
        self.plotter.add_key_event("2", lambda: self._select_active_joint("theta2"))
        self.plotter.add_key_event("3", lambda: self._select_active_joint("theta3"))
        self.plotter.add_key_event("Escape", lambda: self._select_active_joint(None))

    def set_manipulation_enabled(self, enabled: bool):
        """Enable/disable mouse-based joint manipulation."""
        enabled = bool(enabled)
        if enabled == self.manipulation_enabled:
            return
        self.manipulation_enabled = enabled
        if enabled:
            # Bloquer la camera et capter les evenements souris Qt
            try:
                self.plotter.disable()
            except Exception:
                pass
            try:
                if not self._qt_event_filter_installed:
                    self.plotter.interactor.installEventFilter(self)
                    self._qt_event_filter_installed = True
                self.plotter.interactor.setMouseTracking(True)
            except Exception:
                pass
        else:
            self.dragging = False
            self.last_mouse_pos = None
            self._select_active_joint(None)
            try:
                self.plotter.enable()
            except Exception:
                pass
            if self._qt_event_filter_installed:
                try:
                    self.plotter.interactor.removeEventFilter(self)
                except Exception:
                    pass
                self._qt_event_filter_installed = False
        self._update_manip_status_text()

    def _on_mesh_picked(self, actor):
        if not self.manipulation_enabled:
            return
        joint = self._actor_to_joint(actor)
        self._select_active_joint(joint)

    def _select_active_joint(self, joint: str | None):
        self.active_joint = joint
        self._update_manip_status_text()

    def _update_manip_status_text(self):
        if not self._show_manip_status:
            return
        status = "OFF"
        joint = "None"
        if self.manipulation_enabled:
            status = "ON"
            if self.active_joint is not None:
                joint = self.active_joint
        try:
            self.manipulation_status.emit(status, joint)
        except Exception:
            pass
        try:
            self.plotter.add_text(
                f"Manip {status} | joint={joint}",
                position="upper_left",
                font_size=10,
                color="black",
                name="manip_status",
            )
            self.plotter.render()
        except Exception:
            pass

    def _add_mouse_observers(self):
        if self._mouse_move_obs is None:
            self._mouse_move_obs = self.plotter.iren.AddObserver("MouseMoveEvent", self._on_mouse_move)
        if self._left_press_obs is None:
            self._left_press_obs = self.plotter.iren.AddObserver("LeftButtonPressEvent", self._on_left_press)
        if self._left_release_obs is None:
            self._left_release_obs = self.plotter.iren.AddObserver("LeftButtonReleaseEvent", self._on_left_release)

    def _remove_mouse_observers(self):
        if self._mouse_move_obs is not None:
            self.plotter.iren.RemoveObserver(self._mouse_move_obs)
            self._mouse_move_obs = None
        if self._left_press_obs is not None:
            self.plotter.iren.RemoveObserver(self._left_press_obs)
            self._left_press_obs = None
        if self._left_release_obs is not None:
            self.plotter.iren.RemoveObserver(self._left_release_obs)
            self._left_release_obs = None
        self.dragging = False
        self.last_mouse_pos = None

    def _pick_actor_at(self, x: int | None = None, y: int | None = None):
        if x is None or y is None:
            x, y = self.plotter.iren.GetEventPosition()
        try:
            self._prop_picker.Pick(x, y, 0, self.plotter.renderer)
            return self._prop_picker.GetActor()
        except Exception:
            return None

    def _pick_actor_at_qt(self, x: float, y: float):
        try:
            w_vtk, h_vtk = self.plotter.iren.GetSize()
        except Exception:
            w_vtk, h_vtk = (0, 0)
        try:
            w_qt = float(self.plotter.interactor.width())
            h_qt = float(self.plotter.interactor.height())
        except Exception:
            w_qt, h_qt = (0.0, 0.0)
        if w_qt and h_qt and w_vtk and h_vtk:
            x_vtk = x * (float(w_vtk) / w_qt)
            y_vtk = (h_qt - y) * (float(h_vtk) / h_qt)
        else:
            try:
                dpr = float(self.plotter.interactor.devicePixelRatioF())
            except Exception:
                dpr = 1.0
            h = float(self.plotter.interactor.height()) * dpr
            x_vtk = x * dpr
            y_vtk = h - (y * dpr)
        try:
            self._prop_picker.Pick(x_vtk, y_vtk, 0, self.plotter.renderer)
            return self._prop_picker.GetActor()
        except Exception:
            return None

    def _update_active_joint_from_cursor(self, x: int | None = None, y: int | None = None):
        actor = self._pick_actor_at(x, y)
        joint = self._actor_to_joint(actor)
        if joint is not None:
            self._select_active_joint(joint)
        return joint

    def _update_active_joint_from_cursor_qt(self, x: float, y: float):
        actor = self._pick_actor_at_qt(x, y)
        joint = self._actor_to_joint(actor)
        if joint is not None:
            self._select_active_joint(joint)
        return joint

    def _actor_id(self, actor) -> str | None:
        if actor is None:
            return None
        try:
            return actor.GetAddressAsString("")
        except Exception:
            return None

    def _actor_matches(self, actor_a, actor_b, actor_b_id: str | None = None) -> bool:
        if actor_a is None or actor_b is None:
            return False
        if actor_a is actor_b:
            return True
        a_id = self._actor_id(actor_a)
        b_id = actor_b_id if actor_b_id is not None else self._actor_id(actor_b)
        return a_id is not None and b_id is not None and a_id == b_id

    def _on_left_press(self, obj, event):
        if not self.manipulation_enabled:
            return
        x, y = self.plotter.iren.GetEventPosition()
        joint = self._update_active_joint_from_cursor(x, y)
        if joint is None:
            return
        self.dragging = True
        self.last_mouse_pos = (x, y)

    def _on_left_release(self, obj, event):
        if not self.manipulation_enabled:
            return
        self.dragging = False
        self.last_mouse_pos = None

    def _on_mouse_move(self, obj, event):
        if not self.manipulation_enabled:
            return
        x, y = self.plotter.iren.GetEventPosition()
        if not self.dragging:
            # Hover: select joint under cursor
            self._update_active_joint_from_cursor(x, y)
            return
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (x, y)
            return
        dx = x - self.last_mouse_pos[0]
        if dx != 0 and self.active_joint is not None:
            delta = dx * self.mouse_deg_per_pixel
            self._nudge_active_joint(delta)
        self.last_mouse_pos = (x, y)

    def _on_qt_mouse_move(self, event):
        if not self.manipulation_enabled:
            return
        pos = event.position()
        x = float(pos.x())
        y = float(pos.y())
        if not self.dragging:
            self._update_active_joint_from_cursor_qt(x, y)
            return
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (x, y)
            return
        dx = x - self.last_mouse_pos[0]
        if dx != 0 and self.active_joint is not None:
            delta = dx * self.mouse_deg_per_pixel
            self._nudge_active_joint(delta)
        self.last_mouse_pos = (x, y)

    def _on_qt_mouse_press(self, event):
        if not self.manipulation_enabled:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        x = float(pos.x())
        y = float(pos.y())
        joint = self._update_active_joint_from_cursor_qt(x, y)
        if joint is None:
            return
        self.dragging = True
        self.last_mouse_pos = (x, y)

    def _on_qt_mouse_release(self, event):
        if not self.manipulation_enabled:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.dragging = False
        self.last_mouse_pos = None

    def eventFilter(self, obj, event):
        if obj is self.plotter.interactor and self.manipulation_enabled:
            etype = event.type()
            if etype == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.LeftButton:
                    pos = event.position()
                    x = float(pos.x())
                    y = float(pos.y())
                    joint = self._update_active_joint_from_cursor_qt(x, y)
                    if joint is not None:
                        self.dragging = True
                        self.last_mouse_pos = (x, y)
                return True
            if etype == QEvent.Type.MouseMove:
                if self.dragging and self.last_mouse_pos is not None and self.active_joint is not None:
                    pos = event.position()
                    x = float(pos.x())
                    y = float(pos.y())
                    dx = x - self.last_mouse_pos[0]
                    if dx != 0:
                        delta = dx * self.mouse_deg_per_pixel
                        self._nudge_active_joint(delta)
                    self.last_mouse_pos = (x, y)
                return True
            if etype == QEvent.Type.MouseButtonRelease:
                if event.button() == Qt.MouseButton.LeftButton:
                    self.dragging = False
                    self.last_mouse_pos = None
                return True
        return super().eventFilter(obj, event)

    def _actor_to_joint(self, actor):
        if actor is None:
            return None
        actor_id = self._actor_id(actor)
        for info in self.stl_actor_info:
            if self._actor_matches(info.get("actor"), actor, actor_id):
                joint_index = info.get("joint_index")
                if joint_index == 1:
                    return "theta1"
                if joint_index in (2, CRANK_JOINT_INDEX, ROD_JOINT_INDEX):
                    return "theta2"
                if joint_index == 3:
                    return "theta3"
                return None
        for idx, link_actor in enumerate(self.link_actors):
            if self._actor_matches(link_actor, actor, actor_id):
                if idx == 0:
                    return "theta1"
                if idx == 1:
                    return "theta2"
                if idx == 2:
                    return "theta3"
        for idx, joint_actor in enumerate(self.joint_actors):
            if self._actor_matches(joint_actor, actor, actor_id):
                if idx <= 1:
                    return "theta1"
                if idx == 2:
                    return "theta2"
                if idx >= 3:
                    return "theta3"
        return None

    def _nudge_active_joint(self, delta_deg: float):
        if not self.manipulation_enabled or self.active_joint is None:
            return
        theta1, theta2, theta3 = self.robot_model.get_angles()
        if self.active_joint == "theta1":
            theta1 += delta_deg
        elif self.active_joint == "theta2":
            theta2 += delta_deg
        elif self.active_joint == "theta3":
            theta3 += delta_deg
        else:
            return
        self.robot_model.set_angles(theta1, theta2, theta3)
        try:
            t1, t2, t3, t0, pick = self.robot_model.get_pose()
            self.pose_changed.emit(t1, t2, t3, t0, pick)
        except Exception:
            pass

    def _create_simple_robot(self, theta0: float | None = None):
        """Crée le modèle simplifié du robot (3 liens)"""
        if self.use_stl_model:
            return

        if theta0 is None:
            theta0 = getattr(self.robot_model, "theta0", 0.0)

        # Nettoyer les acteurs existants
        self._clear_robot_actors()
        
        # Obtenir les positions des joints
        _, positions = self.kinematics.compute_fk(
            self.robot_model.theta1,
            self.robot_model.theta2,
            self.robot_model.theta3
        )

        # theta0 est déjà appliqué dans la cinématique (compute_fk).
        
        # Créer les liens (tubes entre joints)
        if len(positions) >= 4:
            # Link 1: base -> joint2
            start1, end1 = positions[0], positions[1]
            link1 = pv.Tube(pointa=start1, pointb=end1, radius=self.link_radius, n_sides=16)
            actor1 = self.plotter.add_mesh(link1, color='blue', show_edges=True)
            try:
                actor1.SetPickable(True)
            except Exception:
                pass
            self.link_actors.append(actor1)

            # Link 2: joint2 -> joint3
            start2, end2 = positions[1], positions[2]
            link2 = pv.Tube(pointa=start2, pointb=end2, radius=self.link_radius, n_sides=16)
            actor2 = self.plotter.add_mesh(link2, color='green', show_edges=True)
            try:
                actor2.SetPickable(True)
            except Exception:
                pass
            self.link_actors.append(actor2)

            # Link 3: joint3 -> effector
            start3, end3 = positions[2], positions[3]
            link3 = pv.Tube(pointa=start3, pointb=end3, radius=self.link_radius, n_sides=16)
            actor3 = self.plotter.add_mesh(link3, color='red', show_edges=True)
            try:
                actor3.SetPickable(True)
            except Exception:
                pass
            self.link_actors.append(actor3)
        
        # Créer les joints (sphères)
        for i, pos in enumerate(positions[:3]):  # 3 joints (pas l'effecteur)
            joint = pv.Sphere(radius=self.joint_radius, center=pos)
            color = 'darkblue' if i == 0 else 'darkgreen' if i == 1 else 'darkred'
            actor = self.plotter.add_mesh(joint, color=color)
            try:
                actor.SetPickable(True)
            except Exception:
                pass
            self.joint_actors.append(actor)
        
        # Effecteur (petite sphère)
        if len(positions) >= 4:
            effector = pv.Sphere(radius=self.joint_radius * 0.7, center=positions[3])
            actor_eff = self.plotter.add_mesh(effector, color='yellow')
            try:
                actor_eff.SetPickable(True)
            except Exception:
                pass
            self.joint_actors.append(actor_eff)

    def _apply_zero_offsets(self, theta1: float, theta2: float, theta3: float) -> Tuple[float, float, float]:
        """Applique les offsets zero du modele (angles UI)."""
        offsets = getattr(self.robot_model, "zero_offsets", {}) or {}
        try:
            t1 = theta1 - float(offsets.get("theta1", 0.0))
        except Exception:
            t1 = theta1
        try:
            t2 = theta2 - float(offsets.get("theta2", 0.0))
        except Exception:
            t2 = theta2
        try:
            t3 = theta3 - float(offsets.get("theta3", 0.0))
        except Exception:
            t3 = theta3
        return t1, t2, t3

    def _load_default_stl_assembly(self):
        """Charge automatiquement la maquette STL si disponible."""
        base_dir = os.path.join(
            os.path.dirname(__file__),
            "assets",
            "solidworks",
            "maquette_g10",
            "Maquette G10 avec modif fabrication fait avec baba",
            "stl awdi",
        )
        if not os.path.isdir(base_dir):
            return

        replacement_dir = os.path.join(
            os.path.dirname(__file__),
            "assets",
            "solidworks",
            "pince_du_bras",
        )
        replacement_files = []
        if os.path.isdir(replacement_dir):
            replacement_files = sorted(
                os.path.join(replacement_dir, name)
                for name in os.listdir(replacement_dir)
                if name.lower().endswith(".stl")
            )
        replacement_transform = self._load_replacement_pince_transform(replacement_dir)
        self.replacement_pince_active = bool(
            replacement_files and replacement_transform is not None
        )

        stl_files = []
        for root, _, files in os.walk(base_dir):
            for name in files:
                if name.lower().endswith(".stl"):
                    if self.replacement_pince_active and self._is_legacy_pince_mesh(name):
                        continue
                    stl_files.append((os.path.join(root, name), False))

        if self.replacement_pince_active:
            stl_files.extend((path, True) for path in replacement_files)
        stl_files.sort(key=lambda entry: entry[0].lower())

        if not stl_files:
            return

        # Nettoyer les acteurs existants et afficher le modèle
        self._clear_robot_actors()

        # Palette inspirée de l'esthétique SolidWorks
        palette = [
            "#4a4a4a",  # gris foncé
            "#7a7a7a",  # gris
            "#a8a8a8",  # gris clair
            "#8b5a2b",  # bronze
            "#d96a8a",  # rose
            "#1f4f6a",  # bleu foncé
            "#5c5c5c",  # gris moyen
            "#2f6f3b",  # vert foncé
            "#c0c0c0",  # métal clair
            "#c24b3b",  # rouge chaud
            "#6c8b3b",  # vert olive
            "#b38b2e",  # jaune doré
        ]

        def pick_color(filename: str, idx: int) -> str:
            name = filename.lower()
            if name.startswith("pince - first parts"):
                return "#2563eb"
            if name.startswith("pince - second parts"):
                return "#dc2626"
            if name.startswith("pince - base pince") or name.startswith(
                "pince - piece dans les cote"
            ):
                return "#eab308"
            if name.startswith("pince - hexagonal spacer"):
                return "#a3a3a3"
            if "moteureducteur-1" in name:
                return "#9a9a9a"  # motoréducteur gris
            if "moteureducteur-2" in name:
                return "#9a9a9a"  # motoréducteur gris
            if "mx-28" in name or "mx 28" in name:
                return "#9a9a9a"  # partie grise du moteur
            if "moteur" in name or "servo" in name:
                return "#1f1f1f"  # moteur courant continu noir
            if "support reducteur" in name:
                return "#8b5a2b"  # support bronze
            if "mx-28" in name or "mx 28" in name:
                return "#1c1c1c"
            if "bras" in name or "bra" in name:
                # Différentes nuances de gris pour chaque bras
                shades = ["#2f2f2f", "#4a4a4a", "#6b6b6b", "#8a8a8a"]
                return shades[hash(name) % len(shades)]
            if "support" in name or "chassis" in name or "plaque" in name:
                return "#d96a8a"  # plateaux rose
            if "axe" in name or "arbre" in name:
                return "#b0b0b0"  # axes métalliques
            if "roulement" in name or "rond" in name or "palier" in name:
                return "#c0c0c0"
            if "pince" in name or "pincc" in name or "machoire" in name:
                return "#6e6e6e"
            if "bielle" in name or "manivelle" in name:
                return "#7a4f2a"  # bronze foncé
            if "nacelle" in name:
                return "#6c8b3b"  # vert olive
            if "accouplement" in name or "coupleur" in name or "moyeu" in name:
                return "#2f6f3b"  # vert coupleur
            if "sfik" in name or "palonnier" in name:
                return "#c24b3b"  # rouge chaud
            if "circlips" in name:
                return "#b38b2e"  # jaune doré
            if "axe" in name or "arbre" in name:
                return "#b0b0b0"  # axes métalliques
            if "roulement" in name:
                return "#8a8a8a"  # roulement gris moyen
            if "rond" in name or "bague" in name:
                return "#a0a0a0"  # bagues gris clair
            if "support" in name and "moteur" not in name:
                return "#d96a8a"  # support rose
            if "fixation" in name:
                return "#c24b3b"  # fixation rouge
            if "coupleur" in name or "accouplement" in name or "moyeu" in name:
                return "#2f6f3b"  # vert coupleur
            if "vis" in name or "ecrou" in name or "hex" in name or "nut" in name:
                return "#9a9a9a"
            return palette[idx % len(palette)]

        for idx, (path, is_replacement_pince) in enumerate(stl_files):
            try:
                mesh = pv.read(path)
                if is_replacement_pince:
                    mesh.transform(replacement_transform, inplace=True)
            except Exception:
                continue
            color = pick_color(os.path.basename(path), idx)
            actor = self.plotter.add_mesh(
                mesh,
                color=color,
                opacity=1.0,
                smooth_shading=True,
                specular=0.4,
                specular_power=20,
                ambient=0.2,
                diffuse=0.7,
            )
            try:
                actor.SetPickable(True)
            except Exception:
                pass
            self.stl_actors.append(actor)
            self.stl_actor_info.append(
                {
                    "actor": actor,
                    "name": os.path.basename(path),
                    "joint_index": (
                        3
                        if is_replacement_pince
                        else self._assign_joint_index(os.path.basename(path))
                    ),
                    "replacement_pince": is_replacement_pince,
                    "rest_actor_mat": self._vtk_matrix_to_numpy(actor.GetMatrix()),
                }
            )

        if self.stl_actors:
            self.use_stl_model = True
            # Matrices de repos pour les joints (pose 0,0,0)
            rest = self.kinematics.get_joint_transforms(0.0, 0.0, 0.0)
            self.stl_rest_mats = {1: rest[0], 2: rest[1], 3: rest[2]}
            self.theta0_center_stl = self._compute_theta0_axis_center()
            self._tag_theta0_active_parts()
            self._cache_collision_parts()

    @staticmethod
    def _is_legacy_pince_mesh(filename: str) -> bool:
        """Pièces visuelles remplacées par le nouvel assemblage de pince."""
        name = filename.lower()
        return "pincccee" in name

    @staticmethod
    def _load_replacement_pince_transform(replacement_dir: str) -> Optional[np.ndarray]:
        """Charge la matrice qui place la nouvelle pince sur le moyeu existant."""
        import json

        config_path = os.path.join(replacement_dir, "placement.json")
        if not os.path.isfile(config_path):
            return None
        try:
            with open(config_path, "r", encoding="utf-8") as config_file:
                data = json.load(config_file)
            transform = np.asarray(data["transform"], dtype=float)
        except (OSError, KeyError, TypeError, ValueError):
            return None
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            return None
        return transform

    def _load_pince_pivot(self) -> dict:
        """Charge le pivot personnalisé de la pince"""
        import json
        pivot_path = os.path.join(os.path.dirname(__file__), "pince_pivot.json")
        if os.path.exists(pivot_path):
            with open(pivot_path, 'r') as f:
                data = json.load(f)
                return data.get("pince_pivot", {})
        return {}
    
    def _vtk_matrix_to_numpy(self, matrix: vtk.vtkMatrix4x4) -> np.ndarray:
        """Convertit une matrice VTK 4x4 en numpy."""
        out = np.eye(4)
        for r in range(4):
            for c in range(4):
                out[r, c] = matrix.GetElement(r, c)
        return out

    def _compute_stl_system_center(self) -> np.ndarray:
        """Calcule le centre du systeme a partir des pieces fixes (base)."""
        base_h = float(self.robot_model.geometry.get("base_height", 0.0))
        default_center = np.array([0.0, 0.0, base_h], dtype=float)
        if not self.stl_actor_info:
            return default_center

        candidates = [info for info in self.stl_actor_info if info.get("joint_index") == 0]
        if not candidates:
            candidates = self.stl_actor_info

        mins = np.array([np.inf, np.inf, np.inf], dtype=float)
        maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
        for info in candidates:
            actor = info.get("actor")
            if actor is None:
                continue
            bounds = actor.GetBounds()
            if bounds is None:
                continue
            xmin, xmax, ymin, ymax, zmin, zmax = bounds
            mins = np.minimum(mins, [xmin, ymin, zmin])
            maxs = np.maximum(maxs, [xmax, ymax, zmax])

        if not np.all(np.isfinite(mins)) or not np.all(np.isfinite(maxs)):
            return default_center

        center = (mins + maxs) / 2.0
        return center

    def _compute_theta0_axis_center(self) -> np.ndarray:
        axes = getattr(self.kinematics, "rotation_axes", {})
        axis_data = axes.get("joint1") if axes else None
        if axis_data and "center" in axis_data:
            return np.array(axis_data.get("center", [0.0, 0.0, 0.0]), dtype=float)
        return self._compute_stl_system_center()

    def _tag_theta0_active_parts(self):
        if not self.stl_actor_info or self.theta0_center_stl is None:
            return
        support_motor_info = None
        for info in self.stl_actor_info:
            name = info.get("name", "").lower()
            if "support moteurs" in name or "support moteur" in name:
                support_motor_info = info
                break

        if support_motor_info is None:
            for info in self.stl_actor_info:
                info["theta0_active"] = True
            return

        support_actor = support_motor_info.get("actor")
        if support_actor is None:
            for info in self.stl_actor_info:
                info["theta0_active"] = True
            return

        bounds = support_actor.GetBounds()
        if bounds is None:
            for info in self.stl_actor_info:
                info["theta0_active"] = True
            return

        _, _, _, _, zmin, _ = bounds
        plane_z = float(zmin)
        eps = 1e-3

        for info in self.stl_actor_info:
            actor = info.get("actor")
            name = info.get("name", "").lower()
            active = False
            if "assemblage nacelle" in name:
                info["theta0_active"] = False
                continue
            if (
                "moteur" in name
                or "moteureducteur" in name
                or "mx 28" in name
                or "mx-28" in name
                or "mx28" in name
                or "servo" in name
            ):
                active = True
            if "arbre bras 1" in name or "arbre bras-1" in name or "arbre_bras_1" in name:
                active = True
            if actor is not None and not active:
                bounds = actor.GetBounds()
                if bounds is not None:
                    _, _, _, _, zmin_part, zmax_part = bounds
                    z_center = (zmin_part + zmax_part) / 2.0
                    if z_center >= plane_z - eps:
                        active = True
            info["theta0_active"] = active

    def _cache_collision_parts(self):
        self._collision_rod_infos = []
        self._collision_spacer_infos = []
        self._last_collision_pair = None
        if not self.stl_actor_info:
            return
        for info in self.stl_actor_info:
            name = info.get("name", "").lower()
            if info.get("joint_index") == ROD_JOINT_INDEX:
                self._collision_rod_infos.append(info)
            if (
                "hexagonal spacer" in name
                or "hexagonal_spacer" in name
                or "hex spacer" in name
                or "hex_spacer" in name
            ):
                self._collision_spacer_infos.append(info)

    def _should_check_collisions(self) -> bool:
        return (
            self.collision_enabled
            and self.use_stl_model
            and bool(self._collision_rod_infos)
            and bool(self._collision_spacer_infos)
        )

    def _bounds_overlap(self, bounds_a, bounds_b, clearance: float = 0.0) -> bool:
        if bounds_a is None or bounds_b is None:
            return False
        ax0, ax1, ay0, ay1, az0, az1 = bounds_a
        bx0, bx1, by0, by1, bz0, bz1 = bounds_b
        if ax1 + clearance < bx0 or bx1 + clearance < ax0:
            return False
        if ay1 + clearance < by0 or by1 + clearance < ay0:
            return False
        if az1 + clearance < bz0 or bz1 + clearance < az0:
            return False
        return True

    def _actors_collide(self, actor_a, actor_b) -> bool:
        if actor_a is None or actor_b is None:
            return False
        clearance = float(self.collision_clearance or 0.0)
        bounds_a = actor_a.GetBounds()
        bounds_b = actor_b.GetBounds()
        if not self._bounds_overlap(bounds_a, bounds_b, clearance):
            return False
        if not self._vtk_collision_available:
            return True
        try:
            return self._vtk_collision(actor_a, actor_b)
        except Exception:
            return True

    def _vtk_collision(self, actor_a, actor_b) -> bool:
        mapper_a = actor_a.GetMapper() if actor_a is not None else None
        mapper_b = actor_b.GetMapper() if actor_b is not None else None
        if mapper_a is None or mapper_b is None:
            return False
        data_a = mapper_a.GetInput()
        data_b = mapper_b.GetInput()
        if data_a is None or data_b is None:
            return False
        matrix_a = actor_a.GetMatrix()
        matrix_b = actor_b.GetMatrix()
        if matrix_a is None or matrix_b is None:
            return False
        collision = vtk.vtkCollisionDetectionFilter()
        collision.SetInputData(0, data_a)
        collision.SetInputData(1, data_b)
        collision.SetMatrix(0, matrix_a)
        collision.SetMatrix(1, matrix_b)
        collision.SetCollisionModeToFirstContact()
        collision.SetBoxTolerance(0.0)
        collision.SetCellTolerance(0.0)
        collision.Update()
        return collision.GetNumberOfContacts() > 0

    def _detect_forbidden_overlap(self) -> Optional[Tuple[str, str]]:
        for rod_info in self._collision_rod_infos:
            rod_actor = rod_info.get("actor")
            if rod_actor is None:
                continue
            for spacer_info in self._collision_spacer_infos:
                spacer_actor = spacer_info.get("actor")
                if spacer_actor is None:
                    continue
                if self._actors_collide(rod_actor, spacer_actor):
                    rod_name = rod_info.get("name", "rod")
                    spacer_name = spacer_info.get("name", "spacer")
                    return (rod_name, spacer_name)
        return None

    def _get_theta0_axis(self, use_stl_center: bool) -> Tuple[np.ndarray, np.ndarray]:
        axis = np.array([1.0, 0.0, 0.0], dtype=float)
        base_h = float(self.robot_model.geometry.get("base_height", 0.0))
        center = np.array([0.0, 0.0, base_h], dtype=float)
        if use_stl_center:
            if self.theta0_center_stl is not None:
                center = np.array(self.theta0_center_stl, dtype=float)
        n = np.linalg.norm(axis)
        if n != 0:
            axis = axis / n
        # Utiliser un axe perpendiculaire à l'axe actuel pour theta0.
        ref = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(np.dot(axis, ref)) > 0.95:
            ref = np.array([0.0, 1.0, 0.0], dtype=float)
        perp = np.cross(axis, ref)
        n_perp = np.linalg.norm(perp)
        if n_perp != 0:
            perp = perp / n_perp
        else:
            perp = axis
        return perp, center

    @staticmethod
    def _rotation_matrix_about_axis(
        center: np.ndarray, axis: np.ndarray, angle_rad: float
    ) -> np.ndarray:
        axis = np.asarray(axis, dtype=float)
        n = np.linalg.norm(axis)
        if n == 0:
            return np.eye(4)
        axis = axis / n
        ux, uy, uz = axis
        c = np.cos(angle_rad)
        s = np.sin(angle_rad)
        R = np.array(
            [
                [c + ux * ux * (1 - c), ux * uy * (1 - c) - uz * s, ux * uz * (1 - c) + uy * s],
                [uy * ux * (1 - c) + uz * s, c + uy * uy * (1 - c), uy * uz * (1 - c) - ux * s],
                [uz * ux * (1 - c) - uy * s, uz * uy * (1 - c) + ux * s, c + uz * uz * (1 - c)],
            ],
            dtype=float,
        )
        center = np.asarray(center, dtype=float)
        out = np.eye(4)
        out[:3, :3] = R
        out[:3, 3] = center - R @ center
        return out

    @staticmethod
    def _rotate_point_around_axis(
        point: np.ndarray, axis: np.ndarray, center: np.ndarray, angle_rad: float
    ) -> np.ndarray:
        p_h = np.array([point[0], point[1], point[2], 1.0], dtype=float)
        rot = Viewer3D._rotation_matrix_about_axis(center, axis, angle_rad)
        return (rot @ p_h)[:3]
#je map map map




    def _assign_joint_index(self, filename: str) -> int:
        """Associe un STL a un joint (0=fixe, 1=bras1, 2=bras2, 3=bras3/pince, 4=manivelle/bielle, 5=tige+sfik)."""
        name = filename.lower()

        # Base / chassis (fixe)
        if "chassis" in name or "base" in name or "plaque" in name or "support chassis" in name:
            return 0
        if "moteureducteur" in name:
            return 0
        # Fixed base parts for theta1 axis
        if "arbre bras 1" in name or "arbre bras-1" in name or "arbre_bras_1" in name:
            return 0
        if "support mx 28" in name or "support mx-28" in name or "support mx28" in name:
            return 0
        if "assemblage nacelle" in name and ("mx-28" in name or "mx 28" in name):
            return 0

        # Axe bra2: fixe par rapport au bras 1
        if "axe_bra2" in name or "axe_bras2" in name:
            return 1

        # Tige + Sfik F1: une seule piece (liaison rigide)
        if "sfik_6_f-1" in name or "sfik 6 f-1" in name:
            return ROD_JOINT_INDEX

        if "manivelle(tige)" in name or "manivelle tige" in name:
            return ROD_JOINT_INDEX

        # Sfik F2 est encastre sur la tige; pivot avec la manivelle ayman.
        if "sfik_6_f-2" in name or "sfik 6 f-2" in name:
            return ROD_JOINT_INDEX

        # SHF10 is fixed to support moteur 1 (no rotation).
        if "shf10" in name:
            return 0

        # Pieces ayman-1/2: fixes au chassis (pas de rotation theta1/2/3).
        if (
            "piece ayman-1" in name
            or "piece ayman 1" in name
            or "piece ayman-2" in name
            or "piece ayman 2" in name
        ):
            return 0

        # Manivelle / bielle: driven by theta2 around the joint1 axis
        if any(k in name for k in ["manivelle", "bielle", "piece ayman"]):
            return CRANK_JOINT_INDEX

        # Hexagonal spacers: 50mm stays with arm 1, others follow arm 2
        if "hexagonal spacer" in name:
            if "50mm" in name or "50 mm" in name:
                return 1
            return 2

        # Bras 1 (partie bleue + elements associes)
        if "assemblage bras-1" in name:
            # Exception: parts that belong to joint2 or joint3 are handled later
            if (
                "moyeu" in name
                or "shf" in name
                or "corni" in name
                or "pincccee" in name
                or "bra2" in name
                or "bras 2" in name
                or "bras-2" in name
                or "axe_bras 2" in name
                or "mx-28" in name
                or "mx 28" in name
                or "mx28" in name
                or "pince" in name
                or "palier" in name
            ):
                pass  # Continuer pour que ces pieces soient detectees plus bas
            else:
                return 1
        if ("bras 1" in name or "bras-1" in name or "bra1" in name) and not any(
            k in name
            for k in [
                "bra2",
                "bras 2",
                "bras-2",
                "axe_bras 2",
                "mx-28",
                "mx 28",
                "mx28",
                "moyeu",
                "shf",
                "corni",
                "pincccee",
                "pince",
                "palier",
            ]
        ):
            return 1

        # Bras 2
        # ----------------------------
# Bras 2 (tout ce qui tourne autour de axe_bra2)
# ----------------------------
        if any(k in name for k in [
            "bras 2", "bras-2", "bra2",
            "bra2_gauche", "bra2_droite", "bra2 gauche", "bra2 droite",
            "axe_bra2", "axe_bras2", "axe_bras 2"
        ]):
            return 2

# MX-28 / servo du cote pince (attache au bras 2 - tourne avec theta2)
        if any(k in name for k in ["mx-28", "mx 28", "mx28"]):
            # Le MX-28 a cote de la pince doit tourner avec theta2
            return 2

        # Moyeu dynamixel pince: solidaire du moteur sur le bras 2 (pas de rotation theta3).
        if "moyeu" in name and "dynamixel" in name and "pince" in name:
            return 2

        # Blocks that must stay rigid with arm 2 (no theta3 rotation).
        if "shf8" in name:
            return 2
        if (
            "sld_p3_palier_8mm-2" in name
            or "sld_p3_palier_8mm 2" in name
            or "palier_8mm-2" in name
            or "palier 8mm-2" in name
        ):
            return 1
        if "sld_p3_palier_8mm" in name or "palier_8mm" in name or "palier 8mm" in name:
            return 2

        # Arbre/moyeu de la pince : FIXE (ne tourne pas avec theta3)
        if ("moyeu" in name and "pince" in name) or ("arbre" in name and "moyeu" in name and "pince" in name):
            # Il doit rester lie au bras 2 (translation + theta1/theta2) mais NE PAS tourner avec theta3.
            # On le traite comme une piece "joint 3" avec un override (theta3=0) dans _update_stl_pose.
            return 3

        # Pieces qui tournent avec theta3 autour du moyeu (joint 3)
        # Inclut: pincccee, corniere pince, shf de la pince
        if "pincccee" in name or "pincc" in name or "machoire" in name:
            return 3
        if "corni" in name and "pince" in name:  # Detecte "corniere"
            return 3
        # SHF uniquement si dans assemblage bras-1 (ceux de la pince)
        if ("shf8" in name or "shf10" in name) and "assemblage bras-1" in name:
            return 3

        # Moteurs/servo attaches aux bras
        if "mx-28" in name or "mx 28" in name or "mx28" in name or "servo" in name or "moteur" in name:
            if "bras-1" in name or "bras 1" in name:
                return 1
            if "bras-2" in name or "bras 2" in name:
                return 2
            return 0

        # Par defaut, fixe
        return 0
    def _update_stl_pose(self, theta1: float, theta2: float, theta3: float, theta0: float = 0.0):
        """Anime la maquette STL en appliquant une rotation relative par articulation."""
        if not self.use_stl_model or not self.stl_actor_info:
            return

        def trans(x: float, y: float, z: float) -> np.ndarray:
            return np.array(
                [
                    [1, 0, 0, x],
                    [0, 1, 0, y],
                    [0, 0, 1, z],
                    [0, 0, 0, 1],
                ],
                dtype=float,
            )

        def rot_axis(t: float, axis: np.ndarray) -> np.ndarray:
            axis = np.asarray(axis, dtype=float)
            n = np.linalg.norm(axis)
            if n == 0:
                return np.eye(4)
            ux, uy, uz = axis / n
            c = np.cos(t)
            s = np.sin(t)
            return np.array(
                [
                    [c + ux * ux * (1 - c), ux * uy * (1 - c) - uz * s, ux * uz * (1 - c) + uy * s, 0],
                    [uy * ux * (1 - c) + uz * s, c + uy * uy * (1 - c), uy * uz * (1 - c) - ux * s, 0],
                    [uz * ux * (1 - c) - uy * s, uz * uy * (1 - c) + ux * s, c + uz * uz * (1 - c), 0],
                    [0, 0, 0, 1],
                ],
                dtype=float,
            )

        def rot_about(center: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
            axis = np.asarray(axis, dtype=float)
            n = np.linalg.norm(axis)
            if n == 0:
                return np.eye(4)
            axis = axis / n
            return (
                trans(center[0], center[1], center[2])
                @ rot_axis(angle_rad, axis)
                @ trans(-center[0], -center[1], -center[2])
            )

        def rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            u_norm = np.linalg.norm(u)
            v_norm = np.linalg.norm(v)
            if u_norm == 0 or v_norm == 0:
                return np.eye(4)
            u = u / u_norm
            v = v / v_norm
            c = float(np.clip(np.dot(u, v), -1.0, 1.0))
            if c > 0.999999:
                return np.eye(4)
            if c < -0.999999:
                axis = np.array([1.0, 0.0, 0.0])
                if abs(u[0]) > 0.9:
                    axis = np.array([0.0, 1.0, 0.0])
                axis = axis - u * np.dot(u, axis)
                axis = axis / np.linalg.norm(axis)
                return rot_axis(np.pi, axis)
            axis = np.cross(u, v)
            s = np.linalg.norm(axis)
            if s == 0:
                return np.eye(4)
            axis = axis / s
            angle = np.arctan2(s, c)
            return rot_axis(angle, axis)

        theta0_delta = None
        if theta0:
            axis, center = self._get_theta0_axis(use_stl_center=True)
            theta0_delta = self._rotation_matrix_about_axis(center, axis, np.deg2rad(-theta0))

        # Transformations absolues des joints (monde)
        # - current_full: inclut theta3 (utile si certaines pieces joint3 doivent suivre la rotation)
        # - current_no_t3: theta3 force a 0 (utile pour le moyeu qui ne doit PAS tourner avec theta3)
        mats_full = self.kinematics.get_joint_transforms(theta1, theta2, theta3)
        mats_no_t3 = self.kinematics.get_joint_transforms(theta1, theta2, 0.0)
        current_full = {1: mats_full[0], 2: mats_full[1], 3: mats_full[2]}
        current_no_t3 = {1: mats_no_t3[0], 2: mats_no_t3[1], 3: mats_no_t3[2]}
        rest = self.stl_rest_mats or {1: np.eye(4), 2: np.eye(4), 3: np.eye(4)}

        # Override theta1/theta2 rotation axes using extracted STL axes
        theta1_correction = np.eye(4)
        theta2_correction = np.eye(4)
        axes_path = os.path.join(os.path.dirname(__file__), "axes_rotation.json")
        axes_data = {}
        axis1_data = None
        axis2_data = None
        if os.path.exists(axes_path):
            axes_data = getattr(self.kinematics, "rotation_axes", {})
            axis1_data = axes_data.get("joint1")
            axis2_data = axes_data.get("joint2")

        crank_axis = None
        crank_center = None
        crank_delta = np.eye(4)
        t_crank_rad = np.deg2rad(theta1 + theta2)
        if axis1_data and "axis" in axis1_data and "center" in axis1_data:
            crank_axis = np.array(axis1_data.get("axis", [0.0, 0.0, 1.0]), dtype=float)
            crank_center = np.array(axis1_data.get("center", [0.0, 0.0, 0.0]), dtype=float)
        if crank_axis is None or crank_center is None or np.linalg.norm(crank_axis) == 0:
            crank_axis = np.array([0.0, 0.0, 1.0], dtype=float)
            crank_center = np.array([0.0, 0.0, 0.0], dtype=float)
        else:
            crank_axis = crank_axis / np.linalg.norm(crank_axis)

        rod_arm2_center = None
        rod_pivot_data = axes_data.get("rod_pivot_arm2") if axes_data else None
        if rod_pivot_data and "center" in rod_pivot_data:
            rod_arm2_center = np.array(rod_pivot_data.get("center", [0.0, 0.0, 0.0]), dtype=float)

        rod_sfik2_axis = None
        rod_sfik2_center = None
        rod_sfik2_data = axes_data.get("rod_sfik2_axis") if axes_data else None
        if rod_sfik2_data and "axis" in rod_sfik2_data:
            rod_sfik2_axis = np.array(rod_sfik2_data.get("axis", [0.0, 0.0, 1.0]), dtype=float)
            if "center" in rod_sfik2_data:
                rod_sfik2_center = np.array(rod_sfik2_data.get("center", [0.0, 0.0, 0.0]), dtype=float)

        base_t1 = rest.get(1)
        cur_t1 = current_full.get(1)
        t1_default = None
        if base_t1 is not None and cur_t1 is not None:
            t1_default = cur_t1 @ np.linalg.inv(base_t1)
        t1_custom = t1_default if t1_default is not None else np.eye(4)

        if axis1_data and "axis" in axis1_data and "center" in axis1_data:
            axis = np.array(axis1_data.get("axis", [0.0, 0.0, 1.0]), dtype=float)
            center = np.array(axis1_data.get("center", [0.0, 0.0, 0.0]), dtype=float)
            if np.linalg.norm(axis) != 0:
                axis = axis / np.linalg.norm(axis)
                t1_rad = np.deg2rad(theta1)
                delta_t1_custom = (
                    trans(center[0], center[1], center[2])
                    @ rot_axis(t1_rad, axis)
                    @ trans(-center[0], -center[1], -center[2])
                )
                t1_custom = delta_t1_custom
                if t1_default is not None:
                    theta1_correction = delta_t1_custom @ np.linalg.inv(t1_default)

        delta_t2_custom = None
        if axis2_data and "axis" in axis2_data and "center" in axis2_data:
            axis2 = np.array(axis2_data.get("axis", [0.0, 0.0, 1.0]), dtype=float)
            center2 = np.array(axis2_data.get("center", [0.0, 0.0, 0.0]), dtype=float)
            if np.linalg.norm(axis2) != 0:
                axis2 = axis2 / np.linalg.norm(axis2)
                center2_world = (t1_custom @ np.array([center2[0], center2[1], center2[2], 1.0]))[:3]
                axis2_world = t1_custom[:3, :3] @ axis2
                n2 = np.linalg.norm(axis2_world)
                if n2 != 0:
                    axis2_world = axis2_world / n2
                t2_rad = np.deg2rad(theta2)
                delta_t2_custom = (
                    trans(center2_world[0], center2_world[1], center2_world[2])
                    @ rot_axis(t2_rad, axis2_world)
                    @ trans(-center2_world[0], -center2_world[1], -center2_world[2])
                )
                cur_t2 = current_full.get(2)
                mats_t2_zero = self.kinematics.get_joint_transforms(theta1, 0.0, 0.0)
                base_t2 = mats_t2_zero[1] if len(mats_t2_zero) > 1 else None
                if cur_t2 is not None and base_t2 is not None:
                    delta_t2_default = cur_t2 @ np.linalg.inv(base_t2)
                    theta2_correction = delta_t2_custom @ np.linalg.inv(delta_t2_default)

        delta_joint1 = t1_custom
        delta_joint2 = None
        if delta_t2_custom is not None:
            delta_joint2 = delta_t2_custom @ delta_joint1

        arm2_delta = None
        if delta_joint2 is not None:
            arm2_delta = delta_joint2
        else:
            cur_t2 = current_full.get(2)
            base_t2 = rest.get(2)
            if cur_t2 is not None and base_t2 is not None:
                arm2_delta = cur_t2 @ np.linalg.inv(base_t2)
                arm2_delta = theta1_correction @ arm2_delta
                arm2_delta = theta2_correction @ arm2_delta

        # Adjust crank angle to keep rod length consistent.
        crank_angle = t_crank_rad
        if (
            arm2_delta is not None
            and rod_arm2_center is not None
            and rod_sfik2_center is not None
        ):
            rest_a = rod_arm2_center
            rest_b = rod_sfik2_center
            rod_len = np.linalg.norm(rest_b - rest_a)
            if rod_len != 0:
                cur_a = (arm2_delta @ np.array([rest_a[0], rest_a[1], rest_a[2], 1.0]))[:3]
                d = crank_axis
                proj = crank_center + d * np.dot(rest_b - crank_center, d)
                r0 = rest_b - proj
                r = np.linalg.norm(r0)
                if r != 0:
                    u = r0 / r
                    v = np.cross(d, u)
                    v_norm = np.linalg.norm(v)
                    if v_norm != 0:
                        v = v / v_norm
                        p = proj - cur_a
                        a = float(np.dot(p, u))
                        b = float(np.dot(p, v))
                        d_off = float(np.dot(p, d))
                        l2 = rod_len * rod_len - d_off * d_off
                        if l2 >= 0:
                            c = (l2 - a * a - b * b - r * r) / (2.0 * r)
                            r_ab = np.hypot(a, b)
                            if r_ab != 0 and abs(c) <= r_ab:
                                phi0 = np.arctan2(b, a)
                                delta = np.arccos(np.clip(c / r_ab, -1.0, 1.0))
                                cand1 = phi0 + delta
                                cand2 = phi0 - delta
                                d1 = np.arctan2(np.sin(cand1 - t_crank_rad), np.cos(cand1 - t_crank_rad))
                                d2 = np.arctan2(np.sin(cand2 - t_crank_rad), np.cos(cand2 - t_crank_rad))
                                crank_angle = cand1 if abs(d1) <= abs(d2) else cand2

        crank_delta = rot_about(crank_center, crank_axis, crank_angle)

        crank_pivot_axis = None
        crank_pivot_data = axes_data.get("crank_pivot") if axes_data else None
        if crank_pivot_data and "axis" in crank_pivot_data:
            pivot_axis = np.array(crank_pivot_data.get("axis", [0.0, 0.0, 1.0]), dtype=float)
            if np.linalg.norm(pivot_axis) != 0:
                pivot_axis = pivot_axis / np.linalg.norm(pivot_axis)
                crank_pivot_axis = crank_delta[:3, :3] @ pivot_axis
                n_pivot = np.linalg.norm(crank_pivot_axis)
                if n_pivot != 0:
                    crank_pivot_axis = crank_pivot_axis / n_pivot

        rod_delta = None
        if (
            rod_arm2_center is not None
            and rod_sfik2_center is not None
            and arm2_delta is not None
        ):
            rest_a = rod_arm2_center
            rest_b = rod_sfik2_center
            cur_a = (arm2_delta @ np.array([rest_a[0], rest_a[1], rest_a[2], 1.0]))[:3]
            cur_b = (crank_delta @ np.array([rest_b[0], rest_b[1], rest_b[2], 1.0]))[:3]
            v0 = rest_b - rest_a
            v1 = cur_b - cur_a
            R_align = rot_between(v0, v1)
            R_total = R_align
            v1_norm = np.linalg.norm(v1)
            if (
                rod_sfik2_axis is not None
                and crank_pivot_axis is not None
                and v1_norm != 0
            ):
                rod_axis_world = v1 / v1_norm
                sfik_axis_world = R_align[:3, :3] @ rod_sfik2_axis
                u = sfik_axis_world - rod_axis_world * np.dot(sfik_axis_world, rod_axis_world)
                v = crank_pivot_axis - rod_axis_world * np.dot(crank_pivot_axis, rod_axis_world)
                u_norm = np.linalg.norm(u)
                v_norm = np.linalg.norm(v)
                if u_norm != 0 and v_norm != 0:
                    u = u / u_norm
                    v = v / v_norm
                    angle = np.arctan2(
                        np.dot(rod_axis_world, np.cross(u, v)),
                        np.dot(u, v),
                    )
                    R_twist = rot_axis(angle, rod_axis_world)
                    R_total = R_twist @ R_align
            rod_delta = (
                trans(cur_a[0], cur_a[1], cur_a[2])
                @ R_total
                @ trans(-rest_a[0], -rest_a[1], -rest_a[2])
            )

        # Pivot personnalise pour la pince (centre du moyeu)
        pince_pivot_center = None
        pince_pivot_axis = None
        if getattr(self, "pince_pivot", None) and "center" in self.pince_pivot:
            pince_pivot_center = np.array(self.pince_pivot["center"])
            pince_pivot_axis = np.array(self.pince_pivot.get("axis", [0, 0, 1]))

        for info in self.stl_actor_info:
            actor = info["actor"]
            joint_index = info["joint_index"]
            name = info["name"].lower()
            theta0_active = info.get("theta0_active", True)

            if joint_index == 0:
                # Pieces fixes : conserver leur pose initiale (sinon elles reviennent a l'origine)
                rest_actor = info.get("rest_actor_mat")
                if rest_actor is None:
                    continue
                final = rest_actor
                if theta0_delta is not None and theta0_active:
                    final = theta0_delta @ final
                matrix = vtk.vtkMatrix4x4()
                for r in range(4):
                    for c in range(4):
                        matrix.SetElement(r, c, float(final[r, c]))
                actor.SetUserMatrix(matrix)
                continue

            if joint_index == CRANK_JOINT_INDEX:
                rest_actor = info.get("rest_actor_mat")
                if rest_actor is None:
                    continue
                final = crank_delta @ rest_actor
                if theta0_delta is not None and theta0_active:
                    final = theta0_delta @ final
                matrix = vtk.vtkMatrix4x4()
                for r in range(4):
                    for c in range(4):
                        matrix.SetElement(r, c, float(final[r, c]))
                actor.SetUserMatrix(matrix)
                continue

            if joint_index == ROD_JOINT_INDEX:
                rest_actor = info.get("rest_actor_mat")
                if rest_actor is None:
                    continue
                if rod_delta is None:
                    continue
                final = rod_delta @ rest_actor
                if theta0_delta is not None and theta0_active:
                    final = theta0_delta @ final
                matrix = vtk.vtkMatrix4x4()
                for r in range(4):
                    for c in range(4):
                        matrix.SetElement(r, c, float(final[r, c]))
                actor.SetUserMatrix(matrix)
                continue

            # Autres joints : transformation normale
            # Pour les pieces "joint 3" (pince):
            # - Elles heritent de theta2 via la transformation du joint 2
            # - Puis theta3 s'applique autour du pivot (moyeu) pour la rotation propre de la pince
            # On utilise current_full[2] comme base pour joint 3 afin que theta2 fasse tourner le bras 2 ET la pince
            rest_actor = info.get("rest_actor_mat")
            if rest_actor is None:
                continue

            delta = None
            if joint_index == 1 and delta_joint1 is not None:
                delta = delta_joint1
            elif joint_index in (2, 3) and delta_joint2 is not None:
                delta = delta_joint2
            else:
                if joint_index == 3:
                    # La pince herite de la transformation du bras 2 (inclut theta1 et theta2)
                    cur = current_full.get(2)
                    base = rest.get(2)
                else:
                    cur = current_full.get(joint_index)
                    base = rest.get(joint_index)
                if cur is None or base is None:
                    continue

                # Appliquer la transformation relative du joint a la pose initiale de la piece
                delta = cur @ np.linalg.inv(base)
                if joint_index != 0:
                    delta = theta1_correction @ delta
                if joint_index >= 2:
                    delta = theta2_correction @ delta

            if delta is None:
                continue
            final = delta @ rest_actor

            # Joint 3: appliquer une rotation autour du pivot (moyeu) uniquement pour les pieces qui tournent
            # Exclusions: moyeu, arbre (car ils sont le pivot fixe)
            # Inclusions: pincccee, corniere pince, shf8
            is_rotating_part = ("moyeu" not in name) and ("arbre" not in name or ("corniere" in name or "shf" in name))
            if joint_index == 3 and pince_pivot_center is not None and is_rotating_part:
                # Transformer le pivot (centre + axe) dans le repere monde courant
                pivot_h = np.array([pince_pivot_center[0], pince_pivot_center[1], pince_pivot_center[2], 1.0])
                pivot_world = (delta @ pivot_h)[:3]
                axis_world = (delta[:3, :3] @ pince_pivot_axis.astype(float))
                n = np.linalg.norm(axis_world)
                if n != 0:
                    axis_world = axis_world / n

                t3_rad = np.deg2rad(theta3)
                Tp = trans(pivot_world[0], pivot_world[1], pivot_world[2]) @ rot_axis(t3_rad, axis_world) @ trans(
                    -pivot_world[0], -pivot_world[1], -pivot_world[2]
                )
                final = Tp @ final

            if theta0_delta is not None and theta0_active:
                final = theta0_delta @ final

            matrix = vtk.vtkMatrix4x4()
            for r in range(4):
                for c in range(4):
                    matrix.SetElement(r, c, float(final[r, c]))
            actor.SetUserMatrix(matrix)
    def _clear_robot_actors(self):
        """Supprime les acteurs du robot simplifié"""
        for actor in self.link_actors + self.joint_actors:
            self.plotter.remove_actor(actor)
        self.link_actors.clear()
        self.joint_actors.clear()
        if self.stl_actors:
            for actor in self.stl_actors:
                self.plotter.remove_actor(actor)
            self.stl_actors.clear()
            self.stl_actor_info.clear()
            self.stl_rest_mats.clear()
            self.use_stl_model = False
            self.theta0_center_stl = None
        self._collision_rod_infos = []
        self._collision_spacer_infos = []
        self._last_collision_pair = None
    
    def _setup_camera(self):
        """Configure la caméra pour une vue optimale"""
        # Vue de profil: Z vers l'intérieur, Y vers le haut
        self.plotter.camera_position = [(0, 0, -1), (0, 0, 0), (0, 1, 0)]
        self.plotter.camera.parallel_projection = True
        self.plotter.camera.zoom(1.5)
        self.plotter.reset_camera()
    
    def update_pose(self, theta1: float, theta2: float, theta3: float, theta0: float = 0.0, pick: float = 0.0):
        """Met à jour la pose du robot dans la scène 3D"""
        # Mettre à jour le robot simplifié
        self._create_simple_robot(theta0)

        # Mettre à jour la maquette STL si chargée
        if self.use_stl_model:
            t1_vis, t2_vis, t3_vis = self._apply_zero_offsets(theta1, theta2, theta3)
            self._update_stl_pose(t1_vis, t2_vis, t3_vis, theta0)
        else:
            self._update_stl_pose(theta1, theta2, theta3, theta0)
        
        # Mettre à jour les modèles importés si présents
        if self.use_stl_model:
            t1_vis, t2_vis, t3_vis = self._apply_zero_offsets(theta1, theta2, theta3)
            self._update_imported_meshes(t1_vis, t2_vis, t3_vis)
        else:
            self._update_imported_meshes(theta1, theta2, theta3)

        collision_check = self._should_check_collisions() and not self._collision_reentry
        if self._last_safe_pose is None:
            self._last_safe_pose = (theta1, theta2, theta3, theta0, pick)
        if collision_check:
            collision_pair = self._detect_forbidden_overlap()
            if collision_pair is not None and self._last_safe_pose is not None:
                if collision_pair != self._last_collision_pair:
                    print(f"[collision] Mouvement bloqué: {collision_pair[0]} <-> {collision_pair[1]}")
                    self._last_collision_pair = collision_pair
                safe_pose = self._last_safe_pose
                self._collision_reentry = True
                try:
                    self.robot_model.set_angles(
                        safe_pose[0],
                        safe_pose[1],
                        safe_pose[2],
                        theta0=safe_pose[3],
                        pick=safe_pose[4],
                    )
                finally:
                    self._collision_reentry = False
                return
            self._last_collision_pair = None

        self._last_safe_pose = (theta1, theta2, theta3, theta0, pick)

        # Forcer le rafraîchissement
        self.plotter.render()
    
    def _update_imported_meshes(self, theta1: float, theta2: float, theta3: float):
        """Met à jour la position/orientation des modèles importés"""
        if not self.imported_meshes:
            return
        
        # Obtenir les transformations des joints
        transforms = self.kinematics.get_joint_transforms(theta1, theta2, theta3)
        
        # Appliquer les transformations aux meshes importés
        for i, mesh in enumerate(self.imported_meshes):
            joint_idx = self.imported_mapping.get(i, 0)
            if joint_idx < len(transforms):
                # Appliquer la transformation
                T = transforms[joint_idx]
                # PyVista utilise des transformations 4x4
                # Note: Cette partie nécessitera une implémentation plus précise
                # selon la structure exacte du modèle importé
                pass
    
    def import_mesh(self, filepath: str, joint_assignment: int = 0) -> bool:
        """
        Importe un fichier mesh (STL/OBJ) dans la scène
        
        Args:
            filepath: Chemin vers le fichier STL/OBJ
            joint_assignment: Index du joint auquel associer ce mesh (0=base, 1=link1, 2=link2)
        
        Returns:
            True si l'import a réussi
        """
        try:
            # Charger le mesh
            if filepath.lower().endswith('.stl'):
                mesh = pv.read(filepath)
            elif filepath.lower().endswith('.obj'):
                mesh = pv.read(filepath)
            elif filepath.lower().endswith('.stp') or filepath.lower().endswith('.step'):
                mesh = pv.read(filepath)
            else:
                print(f"Format non supporté: {filepath}")
                return False
            
            # Ajouter à la scène
            actor = self.plotter.add_mesh(mesh, color='gray', opacity=0.8)
            self.imported_actors.append(actor)
            self.imported_meshes.append(mesh)
            self.imported_mapping[len(self.imported_meshes) - 1] = joint_assignment
            
            # Centrer et ajuster la vue
            self.plotter.reset_camera()
            return True
            
        except Exception as e:
            print(f"Erreur lors de l'import du mesh: {e}")
            return False
    
    def clear_imported_meshes(self):
        """Supprime tous les meshes importés"""
        for actor in self.imported_actors:
            self.plotter.remove_actor(actor)
        self.imported_actors.clear()
        self.imported_meshes.clear()
        self.imported_mapping.clear()
    
    def reset_view(self):
        """Réinitialise la vue de la caméra"""
        self._setup_camera()
