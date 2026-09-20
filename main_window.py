"""
MainWindow: Interface graphique principale avec PyQt6
"""
import sys
import os
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QSlider, QDoubleSpinBox, QLineEdit, QPushButton, QLabel, QFileDialog,
    QMessageBox, QListWidget, QListWidgetItem, QToolButton,
    QScrollArea, QSplitter, QFrame, QComboBox, QPlainTextEdit
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QDoubleValidator
import numpy as np
import json
import math
import time

from robot_model import RobotModel
from kinematics import Kinematics
from viewer3d import Viewer3D
from jotim_window import JotimDialog
from game_window import GameVisionWindow

try:
    import serial
    from serial.tools import list_ports
    SERIAL_AVAILABLE = True
except Exception:
    serial = None
    list_ports = None
    SERIAL_AVAILABLE = False


class MainWindow(QMainWindow):
    """Fenêtre principale de l'application"""
    
    def __init__(self):
        super().__init__()
        
        # Modèle et cinématique
        self.robot_model = RobotModel()
        self.kinematics = Kinematics(self.robot_model)
        self.user_frame_offset = (0.0, 0.0, 0.0)
        self.chassis_plane_x_mm = 0.0
        self.display_scale = 0.5
        self.display_transform = (1.0, 0.0, 1.0, 0.0)  # ax, bx, ay, by
        self.display_z_bias = 0.0
        self._jotim_dialog = None
        self._game_window = None
        self.arduino_l1_cm = 23.2
        self.arduino_l2_cm = 15.25
        self.arduino_c_cm = 5.5
        self.arduino_left_offset_deg = 25.0
        self.ui_zero_offsets = {
            "theta2": -10.0,
        }
        self.serial_conn = None
        self.serial_connected = False
        self.serial_baudrate = 9600
        self.serial_rx_timer = QTimer()
        self.serial_rx_timer.timeout.connect(self._poll_serial)
        self.serial_live_timer = QTimer()
        self.serial_live_timer.timeout.connect(self._on_serial_live_tick)
        self.serial_live_interval_ms = 180
        self.serial_live_max_step = (2.0, 2.0, 4.0, 4.0, 100.0)
        self.serial_live_last_pose = None
        self.serial_live_target_dirty = False
        self.serial_live_sending = False
        self.serial_live_pick_closed = None
        
        # État de l'animation
        self.is_playing = False
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self._animation_step)
        self.current_pose_index = 0
        self.animation_speed = 30  # ms entre chaque étape
        self.animation_progress = 0.0  # Progression entre 0 et 1
        self.animation_start_pose = None
        self.animation_target_pose = None
        
        # Initialiser l'UI
        self._init_ui()
        self._calibrate_user_offset_from_home()
        self._update_target_limits()
        self._calibrate_display_transform()
        
        # Mettre à jour la vue initiale
        self._update_view()
    
    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        self.setWindowTitle("SCARA Robot Control - 3 Joints")
        self.setGeometry(100, 100, 1400, 800)
        self.setFont(QFont("Segoe UI", 10))
        self.setStyleSheet(
            """
            QWidget { background: #1d1f23; color: #e6e6e6; }
            QGroupBox {
                border: 1px solid #353a43;
                border-radius: 10px;
                margin-top: 12px;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #cfd3da;
            }
            QLabel#headerLabel {
                font-size: 16px;
                font-weight: 700;
                color: #f5f5f5;
            }
            QLabel { color: #e2e2e2; }
            QSlider::groove:horizontal {
                height: 6px;
                background: #2b2f36;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                width: 14px;
                margin: -6px 0;
                border-radius: 7px;
                background: #4da3ff;
            }
            QSlider::sub-page:horizontal {
                background: #3c7dd9;
                border-radius: 3px;
            }
            QDoubleSpinBox, QSpinBox {
                background: #262a31;
                border: 1px solid #3a3f47;
                border-radius: 6px;
                padding: 2px 6px;
                color: #eaeaea;
            }
            QLineEdit {
                background: #262a31;
                border: 1px solid #3a3f47;
                border-radius: 6px;
                padding: 4px 8px;
                color: #eaeaea;
            }
            QPushButton {
                background: #2b6cb0;
                border: none;
                border-radius: 8px;
                padding: 6px 10px;
                color: #ffffff;
            }
            QPushButton:hover { background: #3b82f6; }
            QPushButton:pressed { background: #245f9e; }
            QPushButton:checked { background: #1f7a3a; }
            QToolButton {
                background: #262a31;
                border: 1px solid #3a3f47;
                border-radius: 9px;
                width: 18px;
                height: 18px;
                color: #cfd3da;
                font-weight: 700;
            }
            QToolButton:checked { background: #3b82f6; color: #ffffff; }
            QScrollArea { border: none; background: #1d1f23; }
            QScrollBar:vertical {
                background: #1d1f23;
                width: 10px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #2f3640;
                border-radius: 5px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
            """
        )
        
        # Widget central
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
                # Layout principal (horizontal)
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        central_widget.setLayout(main_layout)

        # Panneau de contr?le ? gauche (scrollable)
        control_panel = self._create_control_panel()
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QFrame.Shape.NoFrame)
        control_scroll.setWidget(control_panel)

        # Vue 3D ? droite
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_panel.setLayout(right_layout)

        toolbar = QWidget()
        toolbar_layout = QHBoxLayout()
        toolbar_layout.setContentsMargins(8, 4, 8, 0)
        toolbar_layout.setSpacing(6)
        toolbar.setLayout(toolbar_layout)

        self.btn_manip_3d = QPushButton("Manipulation 3D")
        self.btn_manip_3d.setCheckable(True)
        self.btn_manip_3d.setChecked(False)
        self.btn_manip_3d.toggled.connect(self._on_toggle_3d_manip)

        self.btn_manip_help = QToolButton()
        self.btn_manip_help.setText("?")
        self.btn_manip_help.setCheckable(False)
        self.btn_manip_help.clicked.connect(self._show_manip_help)
        self.btn_manip_help.setToolTip("Afficher les instructions")

        self.btn_jotim = QPushButton("Espace de travail")
        self.btn_jotim.clicked.connect(self._show_jotim_dialog)

        self.btn_game = QPushButton("Jeu X/O")
        self.btn_game.clicked.connect(self._show_game_window)

        toolbar_layout.addStretch()
        toolbar_layout.addWidget(self.btn_jotim)
        toolbar_layout.addWidget(self.btn_game)
        toolbar_layout.addWidget(self.btn_manip_3d)
        toolbar_layout.addWidget(self.btn_manip_help)
        toolbar_layout.addStretch()
        right_layout.addWidget(toolbar)

        self.manip_status_label = QLabel("Manip: OFF | joint: None")
        self.manip_status_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        right_layout.addWidget(self.manip_status_label)

        self.viewer3d = Viewer3D(self.robot_model, self.kinematics)
        self.viewer3d.manipulation_status.connect(self._on_manip_status_changed)
        self.viewer3d.pose_changed.connect(self._on_viewer_pose_changed)
        right_layout.addWidget(self.viewer3d)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(control_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([520, 880])
        main_layout.addWidget(splitter)


        
        # Synchroniser les sliders avec le modèle
        self._sync_controls()
        self._apply_limits_to_controls()
        
        # S'abonner aux mises à jour du modèle pour synchroniser les sliders
        self.robot_model.register_update_callback(self._on_model_updated)
    
    def _create_control_panel(self) -> QWidget:
        """Crée le panneau de contrôle"""
        panel = QWidget()
        panel.setObjectName("controlPanel")
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        panel.setLayout(layout)

        self.header_label = QLabel("Interface graphique GR.7")
        self.header_label.setObjectName("headerLabel")
        layout.addWidget(self.header_label, alignment=Qt.AlignmentFlag.AlignHCenter)

        
        # GroupBox: Angles
        angles_group = QGroupBox("Angles (degrés)")
        angles_layout = QVBoxLayout()

        theta1_min, theta1_max = self._get_joint_limits("theta1", (-180, 180))
        theta2_min, theta2_max = self._get_joint_limits("theta2", (-150, 150))
        theta3_min, theta3_max = self._get_joint_limits("theta3", (-90, 90))
        theta0_min, theta0_max = self._get_joint_limits("theta0", (-180, 180))
        pick_min, pick_max = self._get_joint_limits("pick", (0, 100))
        
        # Theta1
        self.slider1, self.spinbox1, label1 = self._create_angle_control(
            "θ₁ / Ltarget (bras 1)", theta1_min, theta1_max, 0
        )
        angles_layout.addWidget(label1)
        angles_layout.addWidget(self.slider1)
        angles_layout.addWidget(self.spinbox1)
        
        # Theta2
        self.slider2, self.spinbox2, label2 = self._create_angle_control(
            "θ₂ / Rtarget (tige manivelle)", theta2_min, theta2_max, 0
        )
        angles_layout.addWidget(label2)
        angles_layout.addWidget(self.slider2)
        angles_layout.addWidget(self.spinbox2)
        
        # Theta3
        self.slider3, self.spinbox3, label3 = self._create_angle_control(
            "θ₃ / MX2 (mouvement de la pince)", theta3_min, theta3_max, 0
        )
        angles_layout.addWidget(label3)
        angles_layout.addWidget(self.slider3)
        angles_layout.addWidget(self.spinbox3)
        
        # Option: désactiver θ3 temporairement pour tester θ1 et θ2
        # self.slider3.setEnabled(False)
        # self.spinbox3.setEnabled(False)
        
        angles_group.setLayout(angles_layout)
        layout.addWidget(angles_group)
        # GroupBox: Coordonnees
        coords_group = QGroupBox("Coordonnees absolues (mm)")
        coords_layout = QVBoxLayout()
        self.coord_x_label = QLabel("X = 0.0 mm")
        self.coord_y_label = QLabel("Y = 0.0 mm")
        self.coord_z_label = QLabel("Z = 0.0 mm")
        coords_layout.addWidget(self.coord_x_label)
        coords_layout.addWidget(self.coord_y_label)
        coords_layout.addWidget(self.coord_z_label)
        coords_group.setLayout(coords_layout)
        layout.addWidget(coords_group)

        # GroupBox: Coordonnees cibles
        target_group = QGroupBox("Coordonnees cibles (mm)")
        target_layout = QVBoxLayout()

        self.input_x = self._create_coord_input("X cible", -600.0, 600.0, 0.0)
        target_layout.addLayout(self.input_x["layout"])

        self.input_y = self._create_coord_input("Y cible", -600.0, 600.0, 0.0)
        target_layout.addLayout(self.input_y["layout"])

        self.input_z = self._create_coord_input("Z cible", -600.0, 600.0, 0.0)
        target_layout.addLayout(self.input_z["layout"])

        for coord_input in (self.input_x, self.input_y, self.input_z):
            coord_input["edit"].returnPressed.connect(self._on_apply_target)

        self.btn_apply_target = QPushButton("Calculer θ depuis XYZ")
        self.btn_apply_target.clicked.connect(self._on_apply_target)
        target_layout.addWidget(self.btn_apply_target)

        target_group.setLayout(target_layout)
        layout.addWidget(target_group)


        # GroupBox: Ã¨meSyst
        system_group = QGroupBox("Système")
        system_layout = QVBoxLayout()

        self.slider0, self.spinbox0, label0 = self._create_angle_control(
            "θ₀ / MX1 (rotation système)", theta0_min, theta0_max, 0
        )
        system_layout.addWidget(label0)
        system_layout.addWidget(self.slider0)
        system_layout.addWidget(self.spinbox0)

        self.slider_pick, self.spinbox_pick, label_pick = self._create_pick_control(
            "Pick (%)", pick_min, pick_max, 0
        )
        system_layout.addWidget(label_pick)
        system_layout.addWidget(self.slider_pick)
        system_layout.addWidget(self.spinbox_pick)

        system_group.setLayout(system_layout)
        layout.addWidget(system_group)
        
        
        # GroupBox: Contrôles
        controls_group = QGroupBox("Contrôles")
        controls_layout = QVBoxLayout()
        
        self.btn_home = QPushButton("Home")
        self.btn_home.clicked.connect(self._on_home)
        controls_layout.addWidget(self.btn_home)
        
        self.btn_apply = QPushButton("Appliquer")
        self.btn_apply.clicked.connect(self._on_apply)
        controls_layout.addWidget(self.btn_apply)
        
        controls_group.setLayout(controls_layout)
        layout.addWidget(controls_group)

        # GroupBox: Serial (Arduino)
        serial_group = QGroupBox("Serial (Arduino)")
        serial_layout = QVBoxLayout()

        port_layout = QHBoxLayout()
        port_layout.addWidget(QLabel("Port:"))
        self.combo_com_port = QComboBox()
        self.combo_com_port.setEditable(True)
        self.combo_com_port.setMinimumWidth(140)
        port_layout.addWidget(self.combo_com_port)
        self.btn_refresh_ports = QPushButton("Refresh")
        self.btn_refresh_ports.clicked.connect(self._refresh_serial_ports)
        port_layout.addWidget(self.btn_refresh_ports)
        serial_layout.addLayout(port_layout)

        self.btn_serial_connect = QPushButton("Connect")
        self.btn_serial_connect.clicked.connect(self._toggle_serial_connection)
        serial_layout.addWidget(self.btn_serial_connect)

        self.label_serial_status = QLabel("Serial: Disconnected")
        serial_layout.addWidget(self.label_serial_status)

        self.serial_log = QPlainTextEdit()
        self.serial_log.setReadOnly(True)
        self.serial_log.setMaximumHeight(120)
        self.serial_log.setPlaceholderText("Journal Arduino RX/TX")
        serial_layout.addWidget(self.serial_log)

        self.btn_serial_run_xyz = QPushButton("Run XYZ sur Arduino")
        self.btn_serial_run_xyz.clicked.connect(self._on_send_target_to_arduino)
        serial_layout.addWidget(self.btn_serial_run_xyz)

        self.btn_serial_send_xyz_only = QPushButton("Send XYZ seul")
        self.btn_serial_send_xyz_only.clicked.connect(self._on_send_xyz_only_to_arduino)
        serial_layout.addWidget(self.btn_serial_send_xyz_only)

        self.btn_serial_run_angles = QPushButton("Run angles sur Arduino")
        self.btn_serial_run_angles.clicked.connect(self._on_send_angles_to_arduino)
        serial_layout.addWidget(self.btn_serial_run_angles)

        self.btn_serial_live = QPushButton("Envoi live: OFF")
        self.btn_serial_live.setCheckable(True)
        self.btn_serial_live.setToolTip(
            "Envoie automatiquement les angles par petits pas pendant que vous modifiez les sliders/spinboxes."
        )
        self.btn_serial_live.toggled.connect(self._on_serial_live_toggled)
        serial_layout.addWidget(self.btn_serial_live)

        serial_actions_layout = QHBoxLayout()
        self.btn_serial_home = QPushButton("Home Arduino")
        self.btn_serial_home.clicked.connect(self._on_serial_home)
        serial_actions_layout.addWidget(self.btn_serial_home)

        self.btn_serial_setpos = QPushButton("Déclarer pos θ1/θ2")
        self.btn_serial_setpos.setToolTip(
            "Envoie setpos;θ1;θ2 sans bouger. A utiliser seulement si le robot est deja physiquement dans cette pose."
        )
        self.btn_serial_setpos.clicked.connect(self._on_serial_setpos_current)
        serial_actions_layout.addWidget(self.btn_serial_setpos)

        self.btn_serial_release = QPushButton("Release")
        self.btn_serial_release.clicked.connect(self._on_serial_release)
        serial_actions_layout.addWidget(self.btn_serial_release)

        self.btn_serial_grab = QPushButton("Grab")
        self.btn_serial_grab.clicked.connect(self._on_serial_grab)
        serial_actions_layout.addWidget(self.btn_serial_grab)
        serial_layout.addLayout(serial_actions_layout)

        raw_layout = QHBoxLayout()
        raw_layout.addWidget(QLabel("Cmd:"))
        self.input_serial_command = QLineEdit()
        self.input_serial_command.setPlaceholderText("ex: setpos;0;0 ou sim;10;10")
        self.input_serial_command.returnPressed.connect(self._send_raw_serial_command)
        raw_layout.addWidget(self.input_serial_command, 1)

        self.btn_serial_send_raw = QPushButton("Send")
        self.btn_serial_send_raw.clicked.connect(self._send_raw_serial_command)
        raw_layout.addWidget(self.btn_serial_send_raw)
        serial_layout.addLayout(raw_layout)

        serial_group.setLayout(serial_layout)
        layout.addWidget(serial_group)

        self._refresh_serial_ports()
        
        # GroupBox: Animation
        anim_group = QGroupBox("Animation")
        anim_layout = QVBoxLayout()
        
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.clicked.connect(self._on_play_pause)
        anim_layout.addWidget(self.btn_play)
        
        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.clicked.connect(self._on_stop)
        anim_layout.addWidget(self.btn_stop)
        
        self.btn_save_pose = QPushButton("Enregistrer pose")
        self.btn_save_pose.clicked.connect(self._on_save_pose)
        anim_layout.addWidget(self.btn_save_pose)
        
        self.pose_list = QListWidget()
        self.pose_list.setMaximumHeight(150)
        anim_layout.addWidget(QLabel("Poses enregistrées:"))
        anim_layout.addWidget(self.pose_list)
        
        self.btn_play_sequence = QPushButton("Lire séquence")
        self.btn_play_sequence.clicked.connect(self._on_play_sequence)
        anim_layout.addWidget(self.btn_play_sequence)
        
        anim_group.setLayout(anim_layout)
        layout.addWidget(anim_group)
        
        layout.addStretch()
        
        return panel
    
    def _create_angle_control(self, label_text: str, min_val: int, max_val: int, init_val: int):
        """Crée un contrôle d'angle (slider + spinbox)"""
        label = QLabel(label_text)
        label.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(min_val * 10)  # Multiplier par 10 pour précision décimale
        slider.setMaximum(max_val * 10)
        slider.setValue(init_val * 10)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(30)
        
        spinbox = QDoubleSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(init_val)
        spinbox.setDecimals(1)
        spinbox.setSingleStep(0.1)
        
        # Synchronisation slider <-> spinbox
        def slider_changed(value):
            spinbox.setValue(value / 10.0)
            self._on_angle_changed()
        
        def spinbox_changed(value):
            slider.setValue(int(value * 10))
            self._on_angle_changed()
        
        slider.valueChanged.connect(slider_changed)
        spinbox.valueChanged.connect(spinbox_changed)
        
        return slider, spinbox, label

    def _create_pick_control(self, label_text: str, min_val: int, max_val: int, init_val: int):
        """CrÃ©e un contrÃ´le pour le pick (slider + spinbox)"""
        label = QLabel(label_text)
        label.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(init_val)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(10)

        spinbox = QDoubleSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(init_val)
        spinbox.setDecimals(0)
        spinbox.setSingleStep(1)

        def slider_changed(value):
            spinbox.setValue(float(value))
            self._on_angle_changed()

        def spinbox_changed(value):
            slider.setValue(int(value))
            self._on_angle_changed()

        slider.valueChanged.connect(slider_changed)
        spinbox.valueChanged.connect(spinbox_changed)

        return slider, spinbox, label

    def _create_coord_control(self, label_text: str, min_val: int, max_val: int, init_val: int):
        """Cr?e un contr?le pour une coordonn?e (slider + spinbox)."""
        label = QLabel(label_text)
        label.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(min_val * 10)
        slider.setMaximum(max_val * 10)
        slider.setValue(init_val * 10)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(50)

        spinbox = QDoubleSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(init_val)
        spinbox.setDecimals(1)
        spinbox.setSingleStep(0.1)

        def slider_changed(value):
            spinbox.setValue(value / 10.0)

        def spinbox_changed(value):
            slider.setValue(int(value * 10))

        slider.valueChanged.connect(slider_changed)
        spinbox.valueChanged.connect(spinbox_changed)

        return slider, spinbox, label

    def _create_coord_input(self, label_text: str, min_val: float, max_val: float, init_val: float):
        """Crée une saisie texte pour X/Y/Z (sans curseur)."""
        label = QLabel(label_text)
        label.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        edit = QLineEdit()
        edit.setText(f"{init_val:.1f}")
        edit.setPlaceholderText("0.0")
        validator = QDoubleValidator(min_val, max_val, 1, edit)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        edit.setValidator(validator)

        row = QHBoxLayout()
        row.addWidget(label, 0)
        row.addWidget(edit, 1)

        return {"label": label, "edit": edit, "validator": validator, "layout": row}

    def _normalize_pose(self, pose):
        if len(pose) >= 5:
            return tuple(pose[:5])
        if len(pose) == 4:
            return (pose[0], pose[1], pose[2], pose[3], self.robot_model.pick)
        return (pose[0], pose[1], pose[2], self.robot_model.theta0, self.robot_model.pick)

    def _get_zero_offset(self, joint: str) -> float:
        offsets = getattr(self, "ui_zero_offsets", {}) or {}
        if joint in offsets:
            try:
                return float(offsets.get(joint, 0.0))
            except Exception:
                return 0.0
        offsets = getattr(self.robot_model, "zero_offsets", {}) or {}
        try:
            return float(offsets.get(joint, 0.0))
        except Exception:
            return 0.0

    def _apply_zero_offsets(self, theta1: float, theta2: float, theta3: float, theta0: float, pick: float):
        t1 = theta1 - self._get_zero_offset("theta1")
        t2 = theta2 - self._get_zero_offset("theta2")
        t3 = theta3 - self._get_zero_offset("theta3")
        return (t1, t2, t3, theta0, pick)

    def _remove_zero_offsets(self, theta1: float, theta2: float, theta3: float, theta0: float, pick: float):
        t1 = theta1 + self._get_zero_offset("theta1")
        t2 = theta2 + self._get_zero_offset("theta2")
        t3 = theta3 + self._get_zero_offset("theta3")
        return (t1, t2, t3, theta0, pick)

    def _offset_limits(self, joint: str, raw_limits):
        try:
            min_val, max_val = raw_limits
        except Exception:
            return raw_limits
        offset = self._get_zero_offset(joint)
        min_val = min_val - offset
        max_val = max_val - offset
        if joint == "theta1" and min_val < 0:
            min_val = 0.0
        return (min_val, max_val)

    def _get_joint_limits(self, joint: str, fallback: tuple[int, int]) -> tuple[int, int]:
        raw = self.robot_model.limits.get(joint, fallback)
        if raw is None:
            return fallback
        try:
            min_val, max_val = raw
        except Exception:
            return fallback
        if min_val > max_val:
            min_val, max_val = max_val, min_val
        return int(min_val), int(max_val)

    def _apply_limits_to_controls(self):
        limits = self.robot_model.limits
        t1_limits = self._offset_limits("theta1", limits.get("theta1", (-180, 180)))
        t2_limits = self._offset_limits("theta2", limits.get("theta2", (-150, 150)))
        t3_limits = self._offset_limits("theta3", limits.get("theta3", (-90, 90)))
        self._set_angle_control_limits(self.slider1, self.spinbox1, t1_limits)
        self._set_angle_control_limits(self.slider2, self.spinbox2, t2_limits)
        self._set_angle_control_limits(self.slider3, self.spinbox3, t3_limits)
        self._set_angle_control_limits(self.slider0, self.spinbox0, limits.get("theta0", (-180, 180)))
        self._set_angle_control_limits(self.slider_pick, self.spinbox_pick, limits.get("pick", (0, 100)), scale=1)

    def _update_target_limits(self):
        """Ajuste les limites des saisies X/Y/Z selon la geometrie Arduino."""
        if not hasattr(self, "input_x"):
            return
        reach_mm = (self.arduino_l1_cm + self.arduino_l2_cm) * 10.0
        c_mm = self.arduino_c_cm * 10.0

        self._set_coord_input_limits(self.input_x, c_mm - reach_mm, c_mm + reach_mm)
        self._set_coord_input_limits(self.input_y, -reach_mm, reach_mm)
        self._set_coord_input_limits(self.input_z, -reach_mm, reach_mm)

    def _set_angle_control_limits(self, slider, spinbox, raw_limits, scale: int = 10):
        try:
            min_val, max_val = raw_limits
        except Exception:
            return
        if min_val > max_val:
            min_val, max_val = max_val, min_val
        slider.setMinimum(int(min_val * scale))
        slider.setMaximum(int(max_val * scale))
        spinbox.setMinimum(float(min_val))
        spinbox.setMaximum(float(max_val))

    def _set_coord_input_limits(self, input_info, min_val: float, max_val: float):
        if min_val > max_val:
            min_val, max_val = max_val, min_val
        validator = input_info.get("validator")
        if isinstance(validator, QDoubleValidator):
            validator.setRange(min_val, max_val, 1)
        edit = input_info.get("edit")
        if edit is None:
            return
        try:
            value = float(edit.text().replace(",", "."))
        except Exception:
            value = min_val
        value = max(min_val, min(max_val, value))
        edit.setText(f"{value:.1f}")
    
    def _sync_controls(self):
        """Synchronise les contrôles avec le modèle"""
        theta1, theta2, theta3, theta0, pick = self.robot_model.get_pose()
        theta1, theta2, theta3, theta0, pick = self._apply_zero_offsets(
            theta1, theta2, theta3, theta0, pick
        )
        self.spinbox1.setValue(theta1)
        self.spinbox2.setValue(theta2)
        self.spinbox3.setValue(theta3)
        self.spinbox0.setValue(theta0)
        self.spinbox_pick.setValue(pick)
    
    def _on_angle_changed(self):
        """Appelé quand un angle change"""
        theta1 = self.spinbox1.value()
        theta2 = self.spinbox2.value()
        theta3 = self.spinbox3.value()
        theta0 = self.spinbox0.value()
        pick = self.spinbox_pick.value()

        theta1, theta2, theta3, theta0, pick = self._remove_zero_offsets(
            theta1, theta2, theta3, theta0, pick
        )
        self.robot_model.set_angles(theta1, theta2, theta3, theta0=theta0, pick=pick)
        self._update_view()
        self._mark_serial_live_target_dirty()

    def _calibrate_user_offset_from_home(self):
        """Calage: plan X=0 sur theta1=50.8, Y/Z calés sur home (theta1=0)."""
        t1_ref, t2_ref, t3_ref, _, _ = self._remove_zero_offsets(50.8, 0.0, 0.0, 0.0, 0.0)
        t1_home, t2_home, t3_home, _, _ = self._remove_zero_offsets(0.0, 0.0, 0.0, 0.0, 0.0)
        prev_theta0 = getattr(self.robot_model, "theta0", 0.0)
        self.robot_model.theta0 = 0.0
        try:
            eff_ref, _ = self.kinematics.compute_fk(t1_ref, t2_ref, t3_ref)
            eff_home, _ = self.kinematics.compute_fk(t1_home, t2_home, t3_home)
        finally:
            self.robot_model.theta0 = prev_theta0

        xr, yr, zr = self._apply_orientation_robot_to_user(*eff_ref)
        xh, yh, zh = self._apply_orientation_robot_to_user(*eff_home)

        # Plan chassis fixe: X=0 au niveau du chassis.
        self.chassis_plane_x_mm = xr

        # Conserver X=0 au plan chassis; ajuster seulement Y/Z pour le home.
        desired_y = 42.0 * 10.0  # mm
        desired_z = 0.0
        self.user_frame_offset = (
            0.0,
            desired_y - yh,
            desired_z - zh,
        )

    def _on_home(self):
        """Remet le robot à la posture Home"""
        if self.serial_connected:
            self._send_serial_command("home")
        self.robot_model.home()
        self._sync_controls()
        self._update_view()
        self._reset_serial_live_baseline()
    
    def _on_apply(self):
        """Force une mise à jour de la vue"""
        self._update_view()

    def _arduino_inverse_mm(self, x_mm: float, y_mm: float, z_mm: float) -> dict:
        """Equivalent Python de convert(X, y, z) du sketch Arduino."""
        x_cm = x_mm / 10.0
        y_cm = y_mm / 10.0
        z_cm = z_mm / 10.0
        x_eff = x_cm - self.arduino_c_cm
        radius = math.sqrt(y_cm * y_cm + z_cm * z_cm)
        dist = math.sqrt(x_eff * x_eff + radius * radius)

        min_reach = abs(self.arduino_l1_cm - self.arduino_l2_cm)
        max_reach = self.arduino_l1_cm + self.arduino_l2_cm
        if dist < min_reach or dist > max_reach:
            raise ValueError(
                f"Point hors d'atteinte: distance={dist:.2f} cm "
                f"(autorise {min_reach:.2f}..{max_reach:.2f} cm)."
            )

        angle_goal3 = math.degrees(math.atan2(z_cm, y_cm))
        cos_theta2 = (
            (x_eff * x_eff + radius * radius)
            - self.arduino_l1_cm * self.arduino_l1_cm
            - self.arduino_l2_cm * self.arduino_l2_cm
        ) / (2.0 * self.arduino_l1_cm * self.arduino_l2_cm)
        cos_theta2 = max(-1.0, min(1.0, cos_theta2))
        theta2 = math.acos(cos_theta2)
        theta1 = math.atan2(radius, x_eff) - math.atan2(
            self.arduino_l2_cm * math.sin(theta2),
            self.arduino_l1_cm + self.arduino_l2_cm * math.cos(theta2),
        )

        angle_goal1 = math.degrees(theta1)
        angle_goal2 = math.degrees(theta1 + theta2 - math.pi / 2.0)
        angle_goal4 = 90.0 - angle_goal2
        left_target = angle_goal1 - self.arduino_left_offset_deg
        right_target = angle_goal2

        lt_ok = left_target > 0.0 and left_target < right_target + 45.0
        rt_ok = right_target > 0.0 and right_target < left_target + 80.0
        if not (lt_ok and rt_ok):
            raise ValueError(
                f"Cible hors limites Arduino: Ltarget={left_target:.2f}, "
                f"Rtarget={right_target:.2f}."
            )

        return {
            "left_target": left_target,
            "right_target": right_target,
            "mx1": angle_goal3,
            "mx2": angle_goal4,
            "angle_goal1": angle_goal1,
            "angle_goal2": angle_goal2,
        }

    def _arduino_forward_mm(self, left_target: float, right_target: float, mx1: float):
        """Cinématique directe inverse des conventions du sketch Arduino."""
        angle_goal1 = math.radians(left_target + self.arduino_left_offset_deg)
        angle_goal2 = math.radians(right_target)
        mx1_rad = math.radians(mx1)

        x_eff = (
            self.arduino_l1_cm * math.cos(angle_goal1)
            - self.arduino_l2_cm * math.sin(angle_goal2)
        )
        radius = (
            self.arduino_l1_cm * math.sin(angle_goal1)
            + self.arduino_l2_cm * math.cos(angle_goal2)
        )
        x_cm = x_eff + self.arduino_c_cm
        y_cm = radius * math.cos(mx1_rad)
        z_cm = radius * math.sin(mx1_rad)
        return (x_cm * 10.0, y_cm * 10.0, z_cm * 10.0)

    def _set_pose_from_arduino_angles(self, angles: dict):
        self.robot_model.set_angles(
            angles["left_target"],
            angles["right_target"],
            angles["mx2"],
            theta0=angles["mx1"],
            pick=self.robot_model.pick,
        )
        self._sync_controls()
        self._update_view()

    def _apply_target_with_arduino_laws(self):
        x, y, z = self._read_target_inputs_mm()
        angles = self._arduino_inverse_mm(x, y, z)
        self._set_pose_from_arduino_angles(angles)
        self._update_serial_status(
            "Arduino law: "
            f"L={angles['left_target']:.2f}, "
            f"R={angles['right_target']:.2f}, "
            f"MX1={angles['mx1']:.2f}, "
            f"MX2={angles['mx2']:.2f}",
            ok=True,
        )
        return angles

    def _on_apply_target(self):
        try:
            self._apply_target_with_arduino_laws()
        except ValueError as exc:
            QMessageBox.warning(self, "Entree invalide", str(exc))
            return

    def _on_play_pause(self):
        """Démarre ou met en pause l'animation"""
        if not self.robot_model.saved_poses:
            QMessageBox.warning(self, "Aucune pose", "Veuillez d'abord enregistrer des poses.")
            return
        
        self.is_playing = not self.is_playing
        
        if self.is_playing:
            self.btn_play.setText("⏸ Pause")
            self.animation_timer.start(self.animation_speed)
        else:
            self.btn_play.setText("▶ Play")
            self.animation_timer.stop()
    
    def _on_stop(self):
        """Arrête l'animation et remet à zéro"""
        self.is_playing = False
        self.animation_timer.stop()
        self.current_pose_index = 0
        self.animation_progress = 0.0
        self.animation_start_pose = None
        self.animation_target_pose = None
        self.btn_play.setText("▶ Play")
        
        # Remettre à la première pose
        if self.robot_model.saved_poses:
            pose = self._normalize_pose(self.robot_model.saved_poses[0])
            self.robot_model.set_angles(*pose)
            self._sync_controls()
            self._update_view()
    
    def _animation_step(self):
        """Étape d'animation (appelée par le timer)"""
        if not self.robot_model.saved_poses:
            self._on_stop()
            return
        
        # Initialiser les poses de départ et cible si nécessaire
        if self.animation_start_pose is None:
            self.animation_start_pose = self.robot_model.get_pose()
            self.animation_target_pose = self._normalize_pose(self.robot_model.saved_poses[0])
            self.animation_progress = 0.0
        
        # Avancer la progression
        self.animation_progress += 0.05  # Incrément de 5% par étape
        
        # Si on a atteint la pose cible, passer à la suivante
        if self.animation_progress >= 1.0:
            self.animation_progress = 0.0
            self.current_pose_index = (self.current_pose_index + 1) % len(self.robot_model.saved_poses)
            self.animation_start_pose = self.animation_target_pose
            self.animation_target_pose = self._normalize_pose(
                self.robot_model.saved_poses[self.current_pose_index]
            )
        
        # Interpolation linéaire entre start et target
        t = self.animation_progress
        new_theta1 = self.animation_start_pose[0] + (self.animation_target_pose[0] - self.animation_start_pose[0]) * t
        new_theta2 = self.animation_start_pose[1] + (self.animation_target_pose[1] - self.animation_start_pose[1]) * t
        new_theta3 = self.animation_start_pose[2] + (self.animation_target_pose[2] - self.animation_start_pose[2]) * t
        new_theta0 = self.animation_start_pose[3] + (self.animation_target_pose[3] - self.animation_start_pose[3]) * t
        new_pick = self.animation_start_pose[4] + (self.animation_target_pose[4] - self.animation_start_pose[4]) * t
        
        self.robot_model.set_angles(new_theta1, new_theta2, new_theta3, theta0=new_theta0, pick=new_pick)
        self._sync_controls()
        self._update_view()
    
    def _on_save_pose(self):
        """Enregistre la pose actuelle"""
        index = self.robot_model.save_pose()
        theta1, theta2, theta3, theta0, pick = self.robot_model.get_pose()
        theta1, theta2, theta3, theta0, pick = self._apply_zero_offsets(
            theta1, theta2, theta3, theta0, pick
        )
        
        item_text = (
            f"Pose {index + 1}: θ₁={theta1:.1f}°, "
            f"θ₂={theta2:.1f}°, θ₃={theta3:.1f}°, "
            f"θ₀={theta0:.1f}°, pick={pick:.0f}%"
        )
        self.pose_list.addItem(item_text)
    
    def _on_play_sequence(self):
        """Joue la séquence de poses enregistrées"""
        if not self.robot_model.saved_poses:
            QMessageBox.warning(self, "Aucune pose", "Veuillez d'abord enregistrer des poses.")
            return
        
        self.current_pose_index = 0
        self.animation_progress = 0.0
        self.animation_start_pose = self.robot_model.get_pose()
        self.animation_target_pose = self._normalize_pose(self.robot_model.saved_poses[0])
        self._on_play_pause()
    
    def _on_import_mesh(self):
        """Importe un fichier mesh (STL/OBJ)"""
        default_dir = ""
        assets_dir = os.path.join(os.path.dirname(__file__), "assets", "solidworks", "maquette_g10")
        if os.path.isdir(assets_dir):
            default_dir = assets_dir

        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Importer modèle 3D",
            default_dir,
            "Fichiers 3D (*.stl *.obj *.stp *.step);;Tous les fichiers (*)"
        )
        
        if filepath:
            # Demander à quel joint associer le mesh
            from PyQt6.QtWidgets import QInputDialog
            joint, ok = QInputDialog.getInt(
                self,
                "Assignation du joint",
                "À quel joint associer ce modèle?\n(0=Base, 1=Link1, 2=Link2)",
                0, 0, 2, 1
            )
            
            if ok:
                success = self.viewer3d.import_mesh(filepath, joint)
                if success:
                    QMessageBox.information(self, "Succès", f"Modèle importé: {filepath}")
                else:
                    QMessageBox.warning(
                        self,
                        "Erreur",
                        "Impossible d'importer le fichier.\n"
                        "Si c'est un fichier STEP, exportez-le en STL/OBJ depuis SolidWorks."
                    )
    
    def _on_export_config(self):
        """Exporte la configuration dans un fichier JSON"""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Exporter configuration",
            "",
            "Fichiers JSON (*.json);;Tous les fichiers (*)"
        )
        
        if filepath:
            try:
                self.robot_model.export_config(filepath)
                QMessageBox.information(self, "Succès", f"Configuration exportée: {filepath}")
            except Exception as e:
                QMessageBox.critical(self, "Erreur", f"Erreur lors de l'export: {e}")
    
    def _on_import_config(self):
        """Importe une configuration depuis un fichier JSON"""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Importer configuration",
            "",
            "Fichiers JSON (*.json);;Tous les fichiers (*)"
        )
        
        if filepath:
            try:
                self.robot_model.import_config(filepath)
                self._apply_limits_to_controls()
                self._update_target_limits()
                self._sync_controls()
                self._update_view()
                
                # Mettre à jour la liste des poses
                self.pose_list.clear()
                for i, pose in enumerate(self.robot_model.saved_poses):
                    normalized = self._normalize_pose(pose)
                    normalized = self._apply_zero_offsets(
                        normalized[0],
                        normalized[1],
                        normalized[2],
                        normalized[3],
                        normalized[4],
                    )
                    item_text = (
                        f"Pose {i + 1}: θ₁={normalized[0]:.1f}°, "
                        f"θ₂={normalized[1]:.1f}°, θ₃={normalized[2]:.1f}°, "
                        f"θ₀={normalized[3]:.1f}°, pick={normalized[4]:.0f}%"
                    )
                    self.pose_list.addItem(item_text)
                
                QMessageBox.information(self, "Succès", f"Configuration importée: {filepath}")
            except Exception as e:
                QMessageBox.critical(self, "Erreur", f"Erreur lors de l'import: {e}")

    def _update_serial_status(self, text: str, ok: bool = False):
        if not hasattr(self, "label_serial_status"):
            return
        self.label_serial_status.setText(text)
        if ok:
            self.label_serial_status.setStyleSheet(
                "background-color: #c8e6c9; border: 1px solid #4caf50; padding: 4px; border-radius: 4px;"
            )
        else:
            self.label_serial_status.setStyleSheet(
                "background-color: #ffcdd2; border: 1px solid #f44336; padding: 4px; border-radius: 4px;"
            )

    def _append_serial_log(self, text: str):
        if not hasattr(self, "serial_log"):
            return
        self.serial_log.appendPlainText(text)
        scrollbar = self.serial_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _get_selected_port(self) -> str:
        if not hasattr(self, "combo_com_port"):
            return ""
        port = self.combo_com_port.currentData()
        if port:
            return str(port).strip()
        text = self.combo_com_port.currentText().strip()
        if " - " in text:
            text = text.split(" - ", 1)[0].strip()
        if " " in text:
            text = text.split(" ", 1)[0].strip()
        return text

    def _is_likely_arduino_port(self, port_info) -> bool:
        haystack = " ".join(
            str(value).lower()
            for value in (
                getattr(port_info, "device", ""),
                getattr(port_info, "description", ""),
                getattr(port_info, "manufacturer", ""),
                getattr(port_info, "hwid", ""),
            )
        )
        if "bluetooth" in haystack or "bthenum" in haystack:
            return False
        return any(
            marker in haystack
            for marker in (
                "arduino",
                "ch340",
                "wch",
                "usb",
                "cp210",
                "ftdi",
                "usb-serial",
                "usb serial",
            )
        )

    def _refresh_serial_ports(self):
        if not hasattr(self, "combo_com_port"):
            return
        if not SERIAL_AVAILABLE:
            self.combo_com_port.clear()
            self.combo_com_port.setEditText("COM3")
            return
        ports = list_ports.comports()
        current = self.combo_com_port.currentData()
        current_text = self.combo_com_port.currentText().strip()
        self.combo_com_port.clear()
        for p in ports:
            label = f"{p.device} - {p.description}"
            self.combo_com_port.addItem(label, p.device)
        if current:
            idx = self.combo_com_port.findData(current)
            if idx >= 0:
                self.combo_com_port.setCurrentIndex(idx)
                return
        preferred = next((p.device for p in ports if self._is_likely_arduino_port(p)), "")
        if preferred:
            idx = self.combo_com_port.findData(preferred)
            if idx >= 0:
                self.combo_com_port.setCurrentIndex(idx)
            self._update_serial_status(f"Arduino port probable: {preferred}", ok=True)
        elif current_text:
            self.combo_com_port.setEditText(current_text)
        else:
            self.combo_com_port.setCurrentIndex(-1)
            self.combo_com_port.setEditText("")
            if ports:
                self._update_serial_status("Aucun port USB Arduino detecte", ok=False)
            else:
                self._update_serial_status("Aucun port serie detecte", ok=False)

    def _toggle_serial_connection(self):
        if self.serial_connected:
            self._disconnect_serial()
        else:
            self._connect_serial()

    def _connect_serial(self):
        if self.serial_connected:
            return
        if not SERIAL_AVAILABLE:
            self._update_serial_status("Serial: pyserial not installed", ok=False)
            return
        port = self._get_selected_port()
        if not port:
            self._update_serial_status("Serial: missing port (e.g. COM3)", ok=False)
            return
        try:
            self.serial_conn = serial.Serial(
                port,
                self.serial_baudrate,
                timeout=0.05,
                write_timeout=1,
            )
            self.serial_conn.reset_input_buffer()
            self.serial_conn.reset_output_buffer()
            time.sleep(2.0)
        except Exception as exc:
            self.serial_conn = None
            self.serial_connected = False
            self._update_serial_status(f"Serial: connect failed ({exc})", ok=False)
            return
        self.serial_connected = True
        if hasattr(self, "btn_serial_connect"):
            self.btn_serial_connect.setText("Disconnect")
        if hasattr(self, "combo_com_port"):
            self.combo_com_port.setEditText(port)
        self._update_serial_status(
            f"Arduino: connected to {port} @ {self.serial_baudrate}",
            ok=True,
        )
        self._append_serial_log(f"[CONNECT] {port} @ {self.serial_baudrate}")
        self.serial_rx_timer.start(100)
        self._poll_serial()

    def _disconnect_serial(self):
        if getattr(self, "serial_live_timer", None) is not None and self.serial_live_timer.isActive():
            self._stop_serial_live("Envoi live arrete: serial deconnecte.", ok=False)
        if hasattr(self, "serial_rx_timer"):
            self.serial_rx_timer.stop()
        try:
            if self.serial_conn is not None and self.serial_conn.is_open:
                self.serial_conn.close()
        except Exception:
            pass
        self.serial_conn = None
        self.serial_connected = False
        if hasattr(self, "btn_serial_connect"):
            self.btn_serial_connect.setText("Connect")
        self._update_serial_status("Serial: Disconnected", ok=False)
        self._append_serial_log("[DISCONNECT]")

    def _poll_serial(self):
        if not self.serial_connected or self.serial_conn is None:
            return
        try:
            for _ in range(20):
                waiting = self.serial_conn.in_waiting
                if waiting <= 0:
                    break
                raw = self.serial_conn.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                self._append_serial_log(f"< {text}")
                self._update_serial_status(f"Arduino: {text}", ok=not text.startswith("ERR"))
        except Exception as exc:
            self._update_serial_status(f"Serial: read failed ({exc})", ok=False)
            self._disconnect_serial()

    def _send_serial_command(self, command: str) -> bool:
        command = command.strip().replace("\r", "").replace("\n", "")
        if not command:
            self._update_serial_status("Arduino: empty command", ok=False)
            return False
        if not self.serial_connected or self.serial_conn is None:
            self._connect_serial()
            if not self.serial_connected or self.serial_conn is None:
                self._update_serial_status("Arduino: not connected", ok=False)
                return False
        try:
            self._append_serial_log(f"> {command}")
            self.serial_conn.write((command + "\n").encode("ascii", errors="replace"))
            self.serial_conn.flush()
            self._update_serial_status(f"Arduino: sent {command}", ok=True)
            return True
        except Exception as exc:
            self._update_serial_status(f"Arduino: send failed ({exc})", ok=False)
            return False

    def _send_serial_commands_batch(self, commands) -> bool:
        clean_commands = [
            command.strip().replace("\r", "").replace("\n", "")
            for command in commands
        ]
        clean_commands = [command for command in clean_commands if command]
        if not clean_commands:
            self._update_serial_status("Arduino: empty command batch", ok=False)
            return False
        if not self.serial_connected or self.serial_conn is None:
            self._connect_serial()
            if not self.serial_connected or self.serial_conn is None:
                self._update_serial_status("Arduino: not connected", ok=False)
                return False
        try:
            for command in clean_commands:
                self._append_serial_log(f"> {command}")
            payload = ("\n".join(clean_commands) + "\n").encode(
                "ascii",
                errors="replace",
            )
            self.serial_conn.write(payload)
            self.serial_conn.flush()
            self._update_serial_status(
                f"Arduino: sent {len(clean_commands)} commands in parallel",
                ok=True,
            )
            return True
        except Exception as exc:
            self._update_serial_status(f"Arduino: send failed ({exc})", ok=False)
            return False

    def _read_target_inputs_mm(self):
        if not hasattr(self, "input_x"):
            raise ValueError("Champs X/Y/Z indisponibles.")
        try:
            x = float(self.input_x["edit"].text().replace(",", "."))
            y = float(self.input_y["edit"].text().replace(",", "."))
            z = float(self.input_z["edit"].text().replace(",", "."))
        except Exception as exc:
            raise ValueError("Veuillez saisir des valeurs numeriques pour X/Y/Z.") from exc
        return x, y, z

    def _target_to_arduino_command(self) -> str:
        x_mm, y_mm, z_mm = self._read_target_inputs_mm()
        self._arduino_inverse_mm(x_mm, y_mm, z_mm)
        return f"p;{x_mm / 10.0:.2f};{y_mm / 10.0:.2f};{z_mm / 10.0:.2f}"

    def _on_send_target_to_arduino(self):
        try:
            self._apply_target_with_arduino_laws()
            command = self._target_to_arduino_command()
        except ValueError as exc:
            QMessageBox.warning(self, "Entree invalide", str(exc))
            return
        self._send_serial_command(command)

    def _on_send_xyz_only_to_arduino(self):
        try:
            command = self._target_to_arduino_command()
        except ValueError as exc:
            QMessageBox.warning(self, "Entree invalide", str(exc))
            return
        self._send_serial_command(command)

    def _on_serial_live_toggled(self, checked: bool):
        if checked:
            if not self.serial_connected or self.serial_conn is None:
                self._connect_serial()
            if not self.serial_connected or self.serial_conn is None:
                self._set_serial_live_button_state(False)
                self._update_serial_status("Envoi live: connexion Arduino impossible", ok=False)
                return

            self._reset_serial_live_baseline()
            self.serial_live_timer.start(self.serial_live_interval_ms)
            self._set_serial_live_button_text(True)
            self._update_serial_status(
                "Envoi live actif: "
                f"{self.serial_live_interval_ms} ms, "
                f"pas max L/R={self.serial_live_max_step[0]:.1f} deg, "
                f"MX={self.serial_live_max_step[2]:.1f} deg",
                ok=True,
            )
            return

        self._stop_serial_live("Envoi live arrete.", ok=True)

    def _set_serial_live_button_state(self, checked: bool):
        if not hasattr(self, "btn_serial_live"):
            return
        self.btn_serial_live.blockSignals(True)
        self.btn_serial_live.setChecked(checked)
        self.btn_serial_live.blockSignals(False)
        self._set_serial_live_button_text(checked)

    def _set_serial_live_button_text(self, enabled: bool):
        if hasattr(self, "btn_serial_live"):
            self.btn_serial_live.setText("Envoi live: ON" if enabled else "Envoi live: OFF")

    def _stop_serial_live(self, status_text: str | None = None, ok: bool = False):
        if hasattr(self, "serial_live_timer"):
            self.serial_live_timer.stop()
        self.serial_live_last_pose = None
        self.serial_live_target_dirty = False
        self.serial_live_sending = False
        self.serial_live_pick_closed = None
        self._set_serial_live_button_state(False)
        if status_text:
            self._update_serial_status(status_text, ok=ok)

    def _reset_serial_live_baseline(self):
        pose = self.robot_model.get_pose()
        self.serial_live_last_pose = pose
        self.serial_live_target_dirty = False
        self.serial_live_pick_closed = pose[4] >= 50.0

    def _mark_serial_live_target_dirty(self):
        if not hasattr(self, "btn_serial_live") or not self.btn_serial_live.isChecked():
            return
        self.serial_live_target_dirty = True
        if not self.serial_live_timer.isActive():
            self.serial_live_timer.start(self.serial_live_interval_ms)

    def _on_serial_live_tick(self):
        if self.serial_live_sending:
            return
        if not hasattr(self, "btn_serial_live") or not self.btn_serial_live.isChecked():
            return
        if not self.serial_live_target_dirty:
            return
        if not self.serial_connected or self.serial_conn is None:
            self._stop_serial_live("Envoi live arrete: Arduino deconnecte.", ok=False)
            return

        target_pose = self.robot_model.get_pose()
        if self.serial_live_last_pose is None:
            self._reset_serial_live_baseline()
            return

        next_pose, reached = self._next_serial_live_pose(self.serial_live_last_pose, target_pose)
        commands = self._serial_live_commands_for_pose(next_pose)

        self.serial_live_sending = True
        try:
            if not self._send_serial_commands_batch(commands):
                self._stop_serial_live("Envoi live arrete: envoi impossible.", ok=False)
                return
        finally:
            self.serial_live_sending = False

        self.serial_live_last_pose = next_pose
        self.serial_live_target_dirty = not reached
        theta1, theta2, theta3, theta0, _pick = next_pose
        self._update_serial_status(
            f"Live: L={theta1:.2f}, R={theta2:.2f}, MX1={theta0:.0f}, MX2={theta3:.0f}",
            ok=True,
        )

    def _next_serial_live_pose(self, current_pose, target_pose):
        next_values = []
        reached = True
        for current, target, max_step in zip(current_pose, target_pose, self.serial_live_max_step):
            delta = target - current
            if abs(delta) > max_step:
                reached = False
                next_values.append(current + max_step if delta > 0 else current - max_step)
            else:
                next_values.append(target)
        return tuple(next_values), reached

    def _serial_live_commands_for_pose(self, pose):
        theta1, theta2, theta3, theta0, pick = pose
        commands = [
            f"MX1;a;{int(round(theta0))}",
            f"MX2;a;{int(round(theta3))}",
            f"sim;{theta1:.2f};{theta2:.2f}",
        ]
        pick_closed = pick >= 50.0
        if self.serial_live_pick_closed is None:
            self.serial_live_pick_closed = pick_closed
        elif pick_closed != self.serial_live_pick_closed:
            commands.append("grab" if pick_closed else "release")
            self.serial_live_pick_closed = pick_closed
        return commands

    def _on_send_angles_to_arduino(self):
        theta1, theta2, theta3, theta0, pick = self.robot_model.get_pose()
        commands = [
            "release",
            f"MX1;a;{int(round(theta0))}",
            f"MX2;a;{int(round(theta3))}",
            f"sim;{theta1:.2f};{theta2:.2f}",
        ]
        if pick >= 50.0:
            commands.append("grab")

        if not self._send_serial_commands_batch(commands):
            return
        self._reset_serial_live_baseline()
        self._update_serial_status(
            f"Arduino: sent parallel angles L={theta1:.2f}, R={theta2:.2f}, "
            f"MX1={theta0:.0f}, MX2={theta3:.0f}",
            ok=True,
        )

    def _on_serial_home(self):
        if self._send_serial_command("home"):
            self.robot_model.home()
            self._sync_controls()
            self._update_view()
            self._reset_serial_live_baseline()

    def _on_serial_setpos_current(self):
        theta1, theta2, _theta3, _theta0, _pick = self.robot_model.get_pose()
        self._send_serial_command(f"setpos;{theta1:.2f};{theta2:.2f}")

    def _on_serial_release(self):
        if self._send_serial_command("release"):
            self.robot_model.set_angle("pick", 0.0)
            self._sync_controls()
            self._update_view()
            self._reset_serial_live_baseline()

    def _on_serial_grab(self):
        if self._send_serial_command("grab"):
            self.robot_model.set_angle("pick", 100.0)
            self._sync_controls()
            self._update_view()
            self._reset_serial_live_baseline()

    def _send_raw_serial_command(self):
        if not hasattr(self, "input_serial_command"):
            return
        command = self.input_serial_command.text().strip()
        if self._send_serial_command(command):
            self.input_serial_command.clear()

    def _update_view(self):
        """Met à jour la vue 3D"""
        self._update_coordinates()
        self.viewer3d.update_pose(
            self.robot_model.theta1,
            self.robot_model.theta2,
            self.robot_model.theta3,
            self.robot_model.theta0,
            self.robot_model.pick,
        )
    
    def _update_coordinates(self):
        """Met a jour les coordonnees absolues de l'effecteur"""
        theta1, theta2, theta3, _, _ = self.robot_model.get_pose()
        x_disp, y_disp, z_disp = self._compute_display_values(theta1, theta2, theta3)

        self.coord_x_label.setText(f"X = {x_disp:.1f} mm")
        self.coord_y_label.setText(f"Y = {y_disp:.1f} mm")
        self.coord_z_label.setText(f"Z = {z_disp:.1f} mm")

    def _compute_display_values(self, theta1: float, theta2: float, theta3: float):
        """Calcule X/Y/Z avec les memes conventions que le sketch Arduino."""
        return self._arduino_forward_mm(theta1, theta2, self.robot_model.theta0)

    def _get_display_base_coords(self, theta1: float, theta2: float, theta3: float):
        """Coordonnees utilisateur avant transformation d'affichage."""
        if getattr(self.viewer3d, "use_stl_model", False):
            theta1, theta2, theta3, _, _ = self._apply_zero_offsets(
                theta1, theta2, theta3, 0.0, 0.0
            )
        effector_pos, _ = self.kinematics.compute_fk(theta1, theta2, theta3)
        x, y, z = effector_pos
        return self._robot_to_user_frame(x, y, z)

    def _calibrate_display_transform(self):
        """Force l'affichage avec deux poses de reference."""
        # Pose A: theta1=0, theta2=0, theta3=0 -> X=42, Y=38
        a_x, a_y, a_z = self._get_display_base_coords(0.0, 0.0, 0.0)
        # Pose B: theta1=45, theta2=0, theta3=0 -> X=0, Y=42
        b_x, b_y, b_z = self._get_display_base_coords(45.0, 0.0, 0.0)

        scale = float(getattr(self, "display_scale", 1.0))
        ax = 1.0
        bx = 0.0
        ay = 1.0
        by = 0.0

        xa = a_x * scale
        xb = b_x * scale
        ya = a_y * scale
        yb = b_y * scale

        if xb != xa:
            ax = (0.0 - 42.0) / (xb - xa)
            bx = 42.0 - ax * xa
        if yb != ya:
            ay = (42.0 - 38.0) / (yb - ya)
            by = 38.0 - ay * ya

        self.display_transform = (ax, bx, ay, by)
        self.display_z_bias = -a_z * scale

    def _apply_orientation_robot_to_user(self, x: float, y: float, z: float):
        """Repere utilisateur: X = hauteur (robot X), Y inverse (robot -Y), Z inchangé."""
        return (x, -y, z)

    def _apply_orientation_user_to_robot(self, x: float, y: float, z: float):
        """Inverse orientation (inversion Y)."""
        return (x, -y, z)

    def _robot_to_user_frame(self, x: float, y: float, z: float):
        """Applique orientation + plan chassis + offset utilisateur."""
        x, y, z = self._apply_orientation_robot_to_user(x, y, z)
        x -= float(getattr(self, "chassis_plane_x_mm", 0.0))
        dx, dy, dz = self.user_frame_offset
        return (x + dx, y + dy, z + dz)

    def _user_to_robot_frame(self, x: float, y: float, z: float):
        """Retire l'offset/plan chassis puis inverse l'orientation."""
        dx, dy, dz = self.user_frame_offset
        x, y, z = (x - dx, y - dy, z - dz)
        x += float(getattr(self, "chassis_plane_x_mm", 0.0))
        return self._apply_orientation_user_to_robot(x, y, z)

    def _on_model_updated(self, theta1: float, theta2: float, theta3: float, theta0: float, pick: float):
        """Appelé quand le modèle est modifié (par interaction 3D par exemple)"""
        # Bloquer temporairement les signaux pour éviter la boucle infinie
        self.spinbox1.blockSignals(True)
        self.spinbox2.blockSignals(True)
        self.spinbox3.blockSignals(True)
        self.spinbox0.blockSignals(True)
        self.spinbox_pick.blockSignals(True)
        self.slider1.blockSignals(True)
        self.slider2.blockSignals(True)
        self.slider3.blockSignals(True)
        self.slider0.blockSignals(True)
        self.slider_pick.blockSignals(True)
        
        theta1, theta2, theta3, theta0, pick = self._apply_zero_offsets(
            theta1, theta2, theta3, theta0, pick
        )
        self.spinbox1.setValue(theta1)
        self.spinbox2.setValue(theta2)
        self.spinbox3.setValue(theta3)
        self.spinbox0.setValue(theta0)
        self.spinbox_pick.setValue(pick)
        self.slider1.setValue(int(theta1 * 10))
        self.slider2.setValue(int(theta2 * 10))
        self.slider3.setValue(int(theta3 * 10))
        self.slider0.setValue(int(theta0 * 10))
        self.slider_pick.setValue(int(pick))
        
        self.spinbox1.blockSignals(False)
        self.spinbox2.blockSignals(False)
        self.spinbox3.blockSignals(False)
        self.spinbox0.blockSignals(False)
        self.spinbox_pick.blockSignals(False)
        self.slider1.blockSignals(False)
        self.slider2.blockSignals(False)
        self.slider3.blockSignals(False)
        self.slider0.blockSignals(False)
        self.slider_pick.blockSignals(False)

        self._update_coordinates()

    def _on_toggle_3d_manip(self, checked: bool):
        """Active ou desactive la manipulation dans la vue 3D"""
        enabled = bool(checked)
        self.viewer3d.set_manipulation_enabled(enabled)
        if hasattr(self, "manip_status_label"):
            status = "ON" if enabled else "OFF"
            self.manip_status_label.setText(f"Manip: {status} | joint: None")

    def _show_manip_help(self):
        """Affiche une fenêtre popup avec les instructions de manipulation 3D"""
        help_text = (
            "Clique pour selectionner le joint\\n"
            "Glisser souris = bouger angle\\n"
            "- Bras 1 -> theta1\\n"
            "- Tige/manivelle -> theta2\\n"
            "- Pince -> theta3"
        )
        QMessageBox.information(self, "Manipulation 3D", help_text)

    def _show_jotim_dialog(self):
        """Ouvre la fenêtre popup Espace de travail (matplotlib)."""
        dialog = getattr(self, "_jotim_dialog", None)
        if dialog is None or not isinstance(dialog, JotimDialog):
            dialog = JotimDialog(self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.destroyed.connect(lambda: setattr(self, "_jotim_dialog", None))
            self._jotim_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _show_game_window(self):
        """Ouvre la fenetre camera + jeu X/O."""
        window = getattr(self, "_game_window", None)
        if window is None or not isinstance(window, GameVisionWindow):
            window = GameVisionWindow(self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.destroyed.connect(lambda: setattr(self, "_game_window", None))
            self._game_window = window
        window.show()
        window.raise_()
        window.activateWindow()

    def _on_manip_status_changed(self, status: str, joint: str):
        if hasattr(self, "manip_status_label"):
            self.manip_status_label.setText(f"Manip: {status} | joint: {joint}")

    def _on_viewer_pose_changed(
        self, theta1: float, theta2: float, theta3: float, theta0: float, pick: float
    ):
        """Met Ã  jour les champs X/Y/Z cibles depuis la manipulation 3D."""
        if not hasattr(self, "input_x"):
            return
        x_disp, y_disp, z_disp = self._compute_display_values(theta1, theta2, theta3)

        edits = [self.input_x.get("edit"), self.input_y.get("edit"), self.input_z.get("edit")]
        for edit in edits:
            if edit is not None:
                edit.blockSignals(True)
        try:
            if self.input_x.get("edit") is not None:
                self.input_x["edit"].setText(f"{x_disp:.1f}")
            if self.input_y.get("edit") is not None:
                self.input_y["edit"].setText(f"{y_disp:.1f}")
            if self.input_z.get("edit") is not None:
                self.input_z["edit"].setText(f"{z_disp:.1f}")
        finally:
            for edit in edits:
                if edit is not None:
                    edit.blockSignals(False)
        self._mark_serial_live_target_dirty()
