"""
Fenetre jeu X/O avec detection camera et pilotage robot.
"""

from __future__ import annotations

import os
import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

try:
    import cv2
    import numpy as np

    CV_AVAILABLE = True
except Exception:
    cv2 = None
    np = None
    CV_AVAILABLE = False

try:
    import onnxruntime as ort

    ORT_AVAILABLE = True
except Exception:
    ort = None
    ORT_AVAILABLE = False


URL_CAMERA_DEFAUT = "http://192.168.137.178:8080/video"

ROBOT_JOUEUR = 2
HUMAIN_JOUEUR = 1

ROTATION_CAMERA = 90

LOWER_BLACK = np.array([0, 0, 0]) if CV_AVAILABLE else None
UPPER_BLACK = np.array([180, 255, 80]) if CV_AVAILABLE else None

LOWER_YELLOW = np.array([18, 90, 90]) if CV_AVAILABLE else None
UPPER_YELLOW = np.array([40, 255, 255]) if CV_AVAILABLE else None

LOWER_BLUE = np.array([90, 80, 50]) if CV_AVAILABLE else None
UPPER_BLUE = np.array([130, 255, 255]) if CV_AVAILABLE else None

PIXEL_THRESHOLD = 150
MIN_BLOB_AREA = 180
MIN_BLOB_DENSITY = 0.25

PALM_SCORE_THRESHOLD = 0.75
MAIN_FRAMES_CONFIRM = 4

MOUVEMENT_SEUIL = 800
MOUVEMENT_FRAMES_STOP = 6
MOUVEMENT_FRAMES_LIBRE = 10

STABLE_SECONDS = 6.0

CASES_XYZ = {
    (0, 2): (2, 18, 13),
    (0, 1): (2, 18, -1.5),
    (0, 0): (2, 18, -13),
    (1, 2): (1.5, 28, 13),
    (1, 1): (2, 27, -1),
    (1, 0): (1.5, 28, -13),
    (2, 2): (-4, 35, 13),
    (2, 1): (1, 36, 0),
    (2, 0): (-3.5, 34, -14),
}

SOURCE_CASES_XYZ = {
    HUMAIN_JOUEUR: (2, 0, 25),
    ROBOT_JOUEUR: (2, 0, -25),
}

POS_SURVOL = "p;20;30;0"
POS_HOME_FINAL1 = "v;4;-8;-25"
POS_HOME_FINAL2 = "v;1;-8;-25"


def appliquer_rotation(frame):
    if not CV_AVAILABLE:
        return frame
    if ROTATION_CAMERA == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if ROTATION_CAMERA == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if ROTATION_CAMERA == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def corriger_board(board):
    if ROTATION_CAMERA == 90:
        return [[board[2 - j][i] for j in range(3)] for i in range(3)]
    if ROTATION_CAMERA == 180:
        return [list(reversed(row)) for row in reversed(board)]
    if ROTATION_CAMERA == 270:
        return [[board[j][2 - i] for j in range(3)] for i in range(3)]
    return board


def cluster_lines(values, gap=40):
    if not values:
        return []
    values = sorted(values)
    clusters = []
    current = [values[0]]
    for value in values[1:]:
        if value - current[-1] < gap:
            current.append(value)
        else:
            clusters.append(int(np.median(current)))
            current = [value]
    clusters.append(int(np.median(current)))
    return clusters


def trouver_separateurs(mask):
    proj_h = cv2.GaussianBlur(
        np.sum(mask, axis=1).astype(float).reshape(-1, 1),
        (1, 21),
        0,
    ).flatten()
    proj_v = cv2.GaussianBlur(
        np.sum(mask, axis=0).astype(float).reshape(-1, 1),
        (1, 21),
        0,
    ).flatten()
    if np.max(proj_h) <= 0 or np.max(proj_v) <= 0:
        return [], []
    h_candidates = np.where(proj_h > np.max(proj_h) * 0.3)[0].tolist()
    v_candidates = np.where(proj_v > np.max(proj_v) * 0.3)[0].tolist()
    return cluster_lines(h_candidates, gap=15), cluster_lines(v_candidates, gap=15)


def detecter_plateau(frame):
    if not CV_AVAILABLE:
        return None, None, None

    size = 600
    kernel = np.ones((5, 5), np.uint8)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_black = cv2.morphologyEx(
        cv2.inRange(hsv, LOWER_BLACK, UPPER_BLACK),
        cv2.MORPH_CLOSE,
        kernel,
    )
    contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    plateau_rect = None
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(contour) < 10000:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) >= 4:
            plateau_rect = cv2.boundingRect(contour)
            break
    if plateau_rect is None:
        return None, None, None

    x, y, w, h = plateau_rect
    x1 = max(0, x - 5)
    y1 = max(0, y - 5)
    x2 = min(frame.shape[1], x + w + 5)
    y2 = min(frame.shape[0], y + h + 5)

    matrix = cv2.getPerspectiveTransform(
        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype="float32"),
        np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype="float32"),
    )
    warped = cv2.warpPerspective(frame, matrix, (size, size))

    hsv_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    mask_bw = cv2.morphologyEx(
        cv2.inRange(hsv_warped, LOWER_BLACK, UPPER_BLACK),
        cv2.MORPH_CLOSE,
        kernel,
    )
    h_lines, v_lines = trouver_separateurs(mask_bw)
    margin = size * 0.12
    h_int = [value for value in h_lines if margin < value < size - margin]
    v_int = [value for value in v_lines if margin < value < size - margin]
    row_splits = [0, h_int[0], h_int[1], size] if len(h_int) >= 2 else [0, size // 3, 2 * size // 3, size]
    col_splits = [0, v_int[0], v_int[1], size] if len(v_int) >= 2 else [0, size // 3, 2 * size // 3, size]

    def blob_present(mask):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours_blob, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours_blob:
            return False
        contour = max(contours_blob, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < MIN_BLOB_AREA:
            return False
        _bx, _by, bw, bh = cv2.boundingRect(contour)
        return (area / float(max(bw * bh, 1))) >= MIN_BLOB_DENSITY

    def centre_crop(mask):
        height, width = mask.shape[:2]
        if height < 4 or width < 4:
            return mask
        return mask[int(height * 0.2) : int(height * 0.8), int(width * 0.2) : int(width * 0.8)]

    result = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    debug = warped.copy()
    pad = 8
    for row in range(3):
        for col in range(3):
            roi = hsv_warped[
                row_splits[row] + pad : row_splits[row + 1] - pad,
                col_splits[col] + pad : col_splits[col + 1] - pad,
            ]
            if roi.size == 0:
                continue

            yellow_mask = centre_crop(cv2.inRange(roi, LOWER_YELLOW, UPPER_YELLOW))
            blue_mask = centre_crop(cv2.inRange(roi, LOWER_BLUE, UPPER_BLUE))
            center_x = (col_splits[col] + col_splits[col + 1]) // 2
            center_y = (row_splits[row] + row_splits[row + 1]) // 2

            if cv2.countNonZero(yellow_mask) > PIXEL_THRESHOLD and blob_present(yellow_mask):
                result[row][col] = HUMAIN_JOUEUR
                cv2.putText(
                    debug,
                    "X",
                    (center_x - 20, center_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8,
                    (0, 255, 255),
                    3,
                )
            elif cv2.countNonZero(blue_mask) > PIXEL_THRESHOLD and blob_present(blue_mask):
                result[row][col] = ROBOT_JOUEUR
                cv2.putText(
                    debug,
                    "O",
                    (center_x - 20, center_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8,
                    (255, 0, 0),
                    3,
                )

            cv2.rectangle(
                debug,
                (col_splits[col] + pad, row_splits[row] + pad),
                (col_splits[col + 1] - pad, row_splits[row + 1] - pad),
                (200, 200, 200),
                1,
            )

    for index in range(1, 3):
        cv2.line(debug, (col_splits[index], 0), (col_splits[index], size), (0, 255, 255), 2)
        cv2.line(debug, (0, row_splits[index]), (size, row_splits[index]), (0, 255, 255), 2)

    return result, appliquer_rotation(debug), plateau_rect


def verifier_gagnant(board, joueur):
    for row in range(3):
        if all(board[row][col] == joueur for col in range(3)):
            return True
    for col in range(3):
        if all(board[row][col] == joueur for row in range(3)):
            return True
    if all(board[index][index] == joueur for index in range(3)):
        return True
    if all(board[index][2 - index] == joueur for index in range(3)):
        return True
    return False


def plateau_plein(board):
    return all(board[row][col] != 0 for row in range(3) for col in range(3))


def cases_libres(board):
    return [(row, col) for row in range(3) for col in range(3) if board[row][col] == 0]


def minimax(board, profondeur, est_maximisant):
    if verifier_gagnant(board, ROBOT_JOUEUR):
        return 10 - profondeur
    if verifier_gagnant(board, HUMAIN_JOUEUR):
        return profondeur - 10
    if plateau_plein(board):
        return 0

    if est_maximisant:
        best_score = -999
        for row, col in cases_libres(board):
            board[row][col] = ROBOT_JOUEUR
            best_score = max(best_score, minimax(board, profondeur + 1, False))
            board[row][col] = 0
        return best_score

    best_score = 999
    for row, col in cases_libres(board):
        board[row][col] = HUMAIN_JOUEUR
        best_score = min(best_score, minimax(board, profondeur + 1, True))
        board[row][col] = 0
    return best_score


def choisir_coup(board):
    best_score = -999
    best_move = None
    priority = {
        (1, 1): 0,
        (0, 0): 1,
        (0, 2): 1,
        (2, 0): 1,
        (2, 2): 1,
        (0, 1): 2,
        (1, 0): 2,
        (1, 2): 2,
        (2, 1): 2,
    }
    for row, col in cases_libres(board):
        board[row][col] = ROBOT_JOUEUR
        score = minimax(board, 0, False)
        board[row][col] = 0
        if score > best_score or (
            score == best_score
            and best_move is not None
            and priority[(row, col)] < priority[best_move]
        ):
            best_score = score
            best_move = (row, col)
    return best_move, best_score


def etat_jeu(board):
    if verifier_gagnant(board, ROBOT_JOUEUR):
        return "robot_gagne"
    if verifier_gagnant(board, HUMAIN_JOUEUR):
        return "humain_gagne"
    if plateau_plein(board):
        return "nul"
    return "en_cours"


def board_to_signature(board):
    return tuple(tuple(row) for row in board)


def board_is_empty(board):
    return all(board[row][col] == 0 for row in range(3) for col in range(3))


def count_player(board, player):
    return sum(board[row][col] == player for row in range(3) for col in range(3))


def keep_aspect_resize_and_pad(image, resize_width, resize_height):
    image_height, image_width = image.shape[:2]
    padded_image = np.zeros((resize_height, resize_width, 3), np.uint8)
    scale_h = resize_height / image_height
    scale_w = resize_width / image_width
    if scale_w < scale_h:
        resized_size = (int(image_width * scale_w), int(image_height * scale_w))
    else:
        resized_size = (int(image_width * scale_h), int(image_height * scale_h))
    resized_image = cv2.resize(image, dsize=resized_size)
    sh = int(resize_height / 2 - resized_size[1] / 2)
    eh = int(resize_height / 2 + resized_size[1] / 2)
    sw = int(resize_width / 2 - resized_size[0] / 2)
    ew = int(resize_width / 2 + resized_size[0] / 2)
    padded_image[sh:eh, sw:ew, :] = resized_image.copy()
    return padded_image


class PalmDetectorIA:
    def __init__(self, model_path, score_threshold=0.60):
        self.score_threshold = score_threshold
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def __call__(self, image):
        input_height = int(self.input_shape[2])
        input_width = int(self.input_shape[3])
        padded = keep_aspect_resize_and_pad(image, input_width, input_height)
        padded = np.divide(padded, 255.0)[..., ::-1].transpose(2, 0, 1)
        padded = np.ascontiguousarray(padded, dtype=np.float32)
        boxes = self.session.run(None, {self.input_name: np.asarray([padded], dtype=np.float32)})[0]
        if boxes.size == 0:
            return np.asarray([])
        return boxes[boxes[:, 0] > self.score_threshold]


class DetecteurMouvement:
    """Detecte les mouvements hors du plateau pour eviter les faux coups."""

    def __init__(self):
        self.prev_gray = None
        self.streak_stop = 0
        self.streak_libre = 0
        self.perturbe = False

    def reset(self):
        self.prev_gray = None
        self.streak_stop = 0
        self.streak_libre = 0
        self.perturbe = False

    def update(self, frame_brut, plateau_rect):
        gray = cv2.cvtColor(frame_brut, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return False, 0

        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray

        mask = np.ones(diff.shape, dtype=np.uint8) * 255
        if plateau_rect is not None:
            x, y, w, h = plateau_rect
            margin = 30
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(diff.shape[1], x + w + margin)
            y2 = min(diff.shape[0], y + h + margin)
            mask[y1:y2, x1:x2] = 0

        diff_ext = cv2.bitwise_and(diff, diff, mask=mask)
        _, threshold = cv2.threshold(diff_ext, 25, 255, cv2.THRESH_BINARY)
        moving_pixels = cv2.countNonZero(threshold)

        if moving_pixels > MOUVEMENT_SEUIL:
            self.streak_stop += 1
            self.streak_libre = 0
        else:
            self.streak_libre += 1
            self.streak_stop = 0

        if self.streak_stop >= MOUVEMENT_FRAMES_STOP:
            self.perturbe = True
        if self.streak_libre >= MOUVEMENT_FRAMES_LIBRE:
            self.perturbe = False

        return self.perturbe, moving_pixels


class GameVisionWindow(QWidget):
    """Fenetre camera + jeu X/O + commande robot."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Jeu X/O - Camera Robot")
        self.setMinimumSize(1160, 680)
        self.setFont(QFont("Segoe UI", 10))
        self.setStyleSheet(
            """
            QWidget { background: #1d1f23; color: #e6e6e6; }
            QGroupBox {
                border: 1px solid #353a43;
                border-radius: 8px;
                margin-top: 12px;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #cfd3da;
            }
            QPushButton, QComboBox, QLineEdit {
                background: #2f3540;
                border: 1px solid #4b5564;
                border-radius: 6px;
                padding: 7px 10px;
                color: #f0f0f0;
            }
            QPushButton:hover { background: #384151; }
            QPushButton:checked { background: #1f7a3a; }
            QLabel#videoLabel {
                background: #111318;
                border: 1px solid #3b414c;
                border-radius: 8px;
                color: #8f98a6;
            }
            QLabel#statusLabel { color: #b7bec9; }
            QLabel#modeLabel { color: #f4d35e; font-weight: 700; }
            QLabel[cell="true"] {
                background: #242932;
                border: 2px solid #4b5564;
                border-radius: 6px;
                color: #f1f4f8;
                font-size: 52px;
                font-weight: 800;
            }
            QLabel[cell="true"][state="X"] { color: #ffcf66; }
            QLabel[cell="true"][state="O"] { color: #65b5ff; }
            """
        )

        self.capture = None
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self._read_camera_frame)
        self.robot_step_timer = QTimer(self)
        self.robot_step_timer.setSingleShot(True)
        self.robot_step_timer.timeout.connect(self._run_next_robot_step)

        self.board = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.dernier_plateau_joue = None
        self.signature_candidat = None
        self.debut_candidat = None
        self.coups_joues = set()
        self.partie_terminee = False
        self.systeme_actif = False
        self.premier_joueur = HUMAIN_JOUEUR

        self.robot_en_cours = False
        self.robot_abort = False
        self.robot_steps = []
        self.robot_step_index = 0

        self.det_mouvement = DetecteurMouvement() if CV_AVAILABLE else None
        self.main_streak = 0
        self.plateau_rect_cache = None
        self.last_frame = None
        self.palm_detector = self._create_palm_detector()

        self._init_ui()
        self._set_status(
            "OpenCV non installe. Installer opencv-python pour utiliser la camera."
            if not CV_AVAILABLE
            else "Camera arretee"
        )
        self._refresh_mode_label()

    def _init_ui(self):
        root = QHBoxLayout()
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        self.setLayout(root)

        camera_group = QGroupBox("Camera")
        camera_layout = QVBoxLayout()
        camera_group.setLayout(camera_layout)

        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Source:"))
        self.combo_camera = QComboBox()
        self.combo_camera.addItem("Telephone IP", "url")
        self.combo_camera.addItem("Camera 0", 0)
        self.combo_camera.addItem("Camera 1", 1)
        self.combo_camera.addItem("Camera 2", 2)
        source_layout.addWidget(self.combo_camera)

        self.input_url = QLineEdit(URL_CAMERA_DEFAUT)
        source_layout.addWidget(self.input_url, 1)

        self.btn_start = QPushButton("Demarrer camera")
        self.btn_start.clicked.connect(self._toggle_camera)
        source_layout.addWidget(self.btn_start)
        camera_layout.addLayout(source_layout)

        game_controls = QHBoxLayout()
        self.btn_system = QPushButton("Demarrer analyse")
        self.btn_system.setCheckable(True)
        self.btn_system.clicked.connect(self._toggle_system)
        game_controls.addWidget(self.btn_system)

        self.btn_human_first = QPushButton("Humain commence")
        self.btn_human_first.clicked.connect(lambda: self._set_first_player(HUMAIN_JOUEUR))
        game_controls.addWidget(self.btn_human_first)

        self.btn_robot_first = QPushButton("Robot commence")
        self.btn_robot_first.clicked.connect(lambda: self._set_first_player(ROBOT_JOUEUR))
        game_controls.addWidget(self.btn_robot_first)

        self.btn_stop_robot = QPushButton("Stop robot")
        self.btn_stop_robot.clicked.connect(self._stop_robot)
        game_controls.addWidget(self.btn_stop_robot)

        camera_layout.addLayout(game_controls)

        robot_controls = QHBoxLayout()
        self.btn_home = QPushButton("Home")
        self.btn_home.clicked.connect(lambda: self._send_robot_command("home"))
        robot_controls.addWidget(self.btn_home)

        self.btn_grab = QPushButton("Grab")
        self.btn_grab.clicked.connect(lambda: self._send_robot_command("grab"))
        robot_controls.addWidget(self.btn_grab)

        self.btn_release = QPushButton("Release")
        self.btn_release.clicked.connect(lambda: self._send_robot_command("release"))
        robot_controls.addWidget(self.btn_release)

        self.btn_analyze = QPushButton("Analyser image")
        self.btn_analyze.clicked.connect(self._analyze_current_frame)
        robot_controls.addWidget(self.btn_analyze)

        camera_layout.addLayout(robot_controls)

        self.video_label = QLabel("Camera")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(680, 500)
        camera_layout.addWidget(self.video_label, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        camera_layout.addWidget(self.status_label)

        board_group = QGroupBox("Tableau X/O detecte")
        board_layout = QVBoxLayout()
        board_group.setLayout(board_layout)

        self.mode_label = QLabel("")
        self.mode_label.setObjectName("modeLabel")
        self.mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        board_layout.addWidget(self.mode_label)

        self.cell_labels = []
        grid = QGridLayout()
        grid.setSpacing(8)
        for row in range(3):
            row_labels = []
            for col in range(3):
                cell = QLabel("")
                cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cell.setProperty("cell", "true")
                cell.setProperty("state", "")
                cell.setMinimumSize(125, 125)
                cell.setMaximumSize(170, 170)
                grid.addWidget(cell, row, col)
                row_labels.append(cell)
            self.cell_labels.append(row_labels)
        board_layout.addLayout(grid)

        self.current_player_label = QLabel("Tour detecte: -")
        self.current_player_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        board_layout.addWidget(self.current_player_label)

        self.game_state_label = QLabel("Etat: en attente")
        self.game_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        board_layout.addWidget(self.game_state_label)

        self.btn_clear = QPushButton("Nouvelle partie")
        self.btn_clear.clicked.connect(self._clear_board)
        board_layout.addWidget(self.btn_clear)

        root.addWidget(camera_group, 2)
        root.addWidget(board_group, 1)

    def _create_palm_detector(self):
        if not CV_AVAILABLE or not ORT_AVAILABLE:
            return None
        model_path = os.path.join(
            os.path.dirname(__file__),
            "models",
            "palm_detection_full_inf_post_192x192.onnx",
        )
        if not os.path.exists(model_path):
            return None
        try:
            return PalmDetectorIA(model_path, score_threshold=PALM_SCORE_THRESHOLD)
        except Exception:
            return None

    def _toggle_camera(self):
        if self.capture is not None:
            self._stop_camera()
            return
        self._start_camera()

    def _start_camera(self):
        if not CV_AVAILABLE:
            self._set_status("OpenCV indisponible: impossible d'ouvrir la camera.")
            return

        source = self.combo_camera.currentData()
        if source == "url":
            camera_source = self.input_url.text().strip() or URL_CAMERA_DEFAUT
            capture = cv2.VideoCapture(camera_source)
        else:
            camera_source = int(source)
            capture = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(camera_source)

        if not capture.isOpened():
            capture.release()
            self._set_status(f"Impossible d'ouvrir la camera: {camera_source}")
            return

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture = capture
        self.btn_start.setText("Arreter camera")
        self.det_mouvement.reset()
        self.frame_timer.start(50)
        palm_status = "main IA active" if self.palm_detector is not None else "main IA inactive"
        self._set_status(f"Camera active ({palm_status})")

    def _stop_camera(self):
        self.frame_timer.stop()
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.btn_start.setText("Demarrer camera")
        self.video_label.setText("Camera")
        self._set_status("Camera arretee")

    def _toggle_system(self):
        self.systeme_actif = self.btn_system.isChecked()
        if self.systeme_actif:
            self.btn_system.setText("Arreter analyse")
            self._reset_stabilisation()
            self._set_status("Analyse active")
        else:
            self.btn_system.setText("Demarrer analyse")
            self._reset_stabilisation()
            self._set_status("Analyse arretee")
        self._refresh_mode_label()

    def _set_first_player(self, player):
        if self.robot_en_cours:
            self._set_status("Impossible de changer le premier joueur pendant un mouvement robot.")
            return
        self.premier_joueur = player
        self._reset_game_tracking(clear_board=False)
        self._refresh_mode_label()
        name = "robot" if player == ROBOT_JOUEUR else "humain"
        self._set_status(f"Premier joueur: {name}")

    def _read_camera_frame(self):
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self._set_status("Lecture camera impossible.")
            return

        self.last_frame = frame
        display_frame, detected_board = self._process_frame(frame)
        if detected_board is not None:
            self._handle_detected_board(detected_board)
        self._show_frame(display_frame)

    def _analyze_current_frame(self):
        if self.last_frame is None:
            self._set_status("Aucune image camera disponible.")
            return
        display_frame, detected_board = self._process_frame(self.last_frame, force=True)
        if detected_board is None:
            self._set_status("Tableau X/O non detecte.")
        else:
            self._set_board(detected_board)
            self._set_status("Tableau analyse depuis l'image courante.")
        self._show_frame(display_frame)

    def _process_frame(self, frame, force=False):
        frame_affiche = appliquer_rotation(frame)

        perturbe = False
        moving_pixels = 0
        if self.det_mouvement is not None:
            perturbe, moving_pixels = self.det_mouvement.update(frame, self.plateau_rect_cache)

        main_confirmee = False
        if self.palm_detector is not None:
            try:
                hand_boxes = self.palm_detector(frame)
                detect_palm = len(hand_boxes) > 0
            except Exception:
                detect_palm = False
            if detect_palm:
                self.main_streak = min(self.main_streak + 1, MAIN_FRAMES_CONFIRM)
            else:
                self.main_streak = max(self.main_streak - 1, 0)
            main_confirmee = self.main_streak >= MAIN_FRAMES_CONFIRM

        perturbation = (perturbe or main_confirmee or self.robot_en_cours) and not force

        if not perturbation:
            board, debug_frame, plateau_rect = detecter_plateau(frame)
            if plateau_rect is not None:
                self.plateau_rect_cache = plateau_rect
            if board is not None:
                board = corriger_board(board)
        else:
            board = None
            debug_frame = None

        if perturbation:
            display_frame = frame_affiche.copy()
            reasons = []
            if self.robot_en_cours:
                reasons.append("Robot en mouvement")
            if main_confirmee:
                reasons.append("Main detectee")
            if perturbe and not self.robot_en_cours and not main_confirmee:
                reasons.append(f"Mouvement hors plateau ({moving_pixels})")
            text = " | ".join(reasons) if reasons else "Perturbation"
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 60), (0, 0, 180), -1)
            cv2.putText(
                display_frame,
                f"DETECTION STOPPEE - {text}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            self._reset_stabilisation()
        else:
            display_frame = debug_frame if debug_frame is not None else frame_affiche.copy()
            if debug_frame is None:
                cv2.putText(
                    display_frame,
                    "En attente du plateau...",
                    (30, display_frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (200, 200, 200),
                    2,
                )

        self._draw_status_overlay(display_frame)
        return display_frame, board

    def _draw_status_overlay(self, display_frame):
        first = "robot" if self.premier_joueur == ROBOT_JOUEUR else "humain"
        active = "ACTIF" if self.systeme_actif else "EN ATTENTE"
        color = (0, 255, 0) if self.systeme_actif else (0, 140, 255)
        cv2.putText(
            display_frame,
            f"{active} | premier={first}",
            (10, display_frame.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
        )

        if self.systeme_actif and self.signature_candidat is not None and self.debut_candidat is not None:
            remaining = STABLE_SECONDS - (time.monotonic() - self.debut_candidat)
            if remaining > 0:
                cv2.putText(
                    display_frame,
                    f"Stabilisation: {remaining:.1f}s",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 200, 0),
                    2,
                )

    def _handle_detected_board(self, board):
        self._set_board(board)

        if not self.systeme_actif:
            return
        if self.robot_en_cours:
            return

        signature = board_to_signature(board)
        now = time.monotonic()

        if self.partie_terminee and board_is_empty(board):
            self._reset_game_tracking(clear_board=False)
            self._set_status("Plateau vide: nouvelle partie prete.")

        if signature == self.dernier_plateau_joue:
            self._reset_stabilisation()
            return

        if signature != self.signature_candidat:
            self.signature_candidat = signature
            self.debut_candidat = now
            return

        if self.debut_candidat is None or (now - self.debut_candidat) < STABLE_SECONDS:
            return

        self._on_stable_new_board(board, signature)

    def _on_stable_new_board(self, board, signature):
        x_count = count_player(board, HUMAIN_JOUEUR)
        o_count = count_player(board, ROBOT_JOUEUR)
        state = etat_jeu(board)

        if state == "robot_gagne":
            self._finish_game(signature, "Le robot a gagne.")
            return
        if state == "humain_gagne":
            self._finish_game(signature, "L'humain a gagne.")
            return
        if state == "nul":
            self._finish_game(signature, "Match nul.")
            return

        legal, reason = self._is_legal_turn_count(x_count, o_count)
        if not legal:
            self.dernier_plateau_joue = signature
            self._reset_stabilisation()
            self._set_status(reason)
            return

        if self.premier_joueur == HUMAIN_JOUEUR:
            if board_is_empty(board):
                self.dernier_plateau_joue = signature
                self._reset_stabilisation()
                self._set_status("Humain commence: le robot attend le premier X.")
                return
            tour_robot = x_count == o_count + 1
        else:
            tour_robot = x_count == o_count

        if not tour_robot:
            self.dernier_plateau_joue = signature
            self._reset_stabilisation()
            self._set_status("Ce n'est pas le tour du robot.")
            return

        coup, score = choisir_coup([row[:] for row in board])
        if coup is None:
            self.dernier_plateau_joue = signature
            self._reset_stabilisation()
            self._set_status("Aucune case libre pour le robot.")
            return

        if coup in self.coups_joues:
            self.dernier_plateau_joue = signature
            self._reset_stabilisation()
            self._set_status(f"Case {coup} deja jouee par le robot: mouvement ignore.")
            return

        row, col = coup
        board_after = [board_row[:] for board_row in board]
        board_after[row][col] = ROBOT_JOUEUR
        self.dernier_plateau_joue = board_to_signature(board_after)
        self.signature_candidat = signature
        self.coups_joues.add(coup)

        self._set_status(f"Robot joue ({row},{col}) score={score}")
        self._start_robot_move(coup)

    def _is_legal_turn_count(self, human_count, robot_count):
        if self.premier_joueur == HUMAIN_JOUEUR:
            if human_count == robot_count or human_count == robot_count + 1:
                return True, ""
            return False, "Etat incoherent: verifier les couleurs detectees."
        if robot_count == human_count or robot_count == human_count + 1:
            return True, ""
        return False, "Etat incoherent: verifier les couleurs detectees."

    def _finish_game(self, signature, message):
        self.dernier_plateau_joue = signature
        self.partie_terminee = True
        self._reset_stabilisation()
        self._set_status(message)
        self.game_state_label.setText(f"Etat: {message}")

    def _start_robot_move(self, coup):
        if coup not in CASES_XYZ:
            self._set_status(f"Case {coup} inconnue dans CASES_XYZ.")
            return

        cx, cy, cz = CASES_XYZ[coup]
        self.robot_steps = [
            ("grab", "grab", 1000),
            ("survol", POS_SURVOL, 2000),
            ("cible", f"v;{cx};{cy};{cz}", 2000),
            ("release", "release", 1000),
            ("survol", POS_SURVOL, 2000),
            ("repos 1", POS_HOME_FINAL1, 2000),
            ("repos 2", POS_HOME_FINAL2, 2000),
        ]
        self.robot_step_index = 0
        self.robot_abort = False
        self.robot_en_cours = True
        self.game_state_label.setText(f"Etat: robot vers case {coup}")
        self._run_next_robot_step()

    def _run_next_robot_step(self):
        if self.robot_abort:
            self.robot_step_timer.stop()
            self.robot_en_cours = False
            self._send_robot_command("home")
            self._set_status("Robot stoppe, home envoye.")
            return

        if self.robot_step_index >= len(self.robot_steps):
            self.robot_en_cours = False
            self._reset_stabilisation()
            self._set_status("Coup robot termine.")
            self.game_state_label.setText("Etat: coup robot termine")
            return

        label, command, delay_ms = self.robot_steps[self.robot_step_index]
        self.robot_step_index += 1
        self._set_status(f"Robot: {label} -> {command}")
        self._send_robot_command(command)
        self.robot_step_timer.start(delay_ms)

    def _stop_robot(self):
        self.robot_abort = True
        self.systeme_actif = False
        self.btn_system.setChecked(False)
        self.btn_system.setText("Demarrer analyse")
        self._reset_stabilisation()
        self._reset_game_tracking(clear_board=False)
        if not self.robot_en_cours:
            self._send_robot_command("home")
            self._set_status("Stop robot: home envoye.")
        else:
            self._set_status("Stop robot demande.")
        self._refresh_mode_label()

    def _send_robot_command(self, command):
        command = command.strip()
        parent = self.parent()
        if parent is not None and hasattr(parent, "_send_serial_command"):
            return parent._send_serial_command(command)
        print(f"[SIMULATION] {command}")
        return True

    def _clear_board(self):
        self._reset_game_tracking(clear_board=True)
        self._set_status("Nouvelle partie.")

    def _reset_game_tracking(self, clear_board):
        self.dernier_plateau_joue = None
        self.signature_candidat = None
        self.debut_candidat = None
        self.coups_joues = set()
        self.partie_terminee = False
        self.main_streak = 0
        if clear_board:
            self._set_board([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.game_state_label.setText("Etat: en attente")

    def _reset_stabilisation(self):
        self.signature_candidat = None
        self.debut_candidat = None

    def _set_board(self, board):
        self.board = board
        symbols = {0: "", HUMAIN_JOUEUR: "X", ROBOT_JOUEUR: "O"}
        for row in range(3):
            for col in range(3):
                value = symbols.get(board[row][col], "")
                cell = self.cell_labels[row][col]
                cell.setText(value)
                cell.setProperty("state", value)
                cell.style().unpolish(cell)
                cell.style().polish(cell)

        state = etat_jeu(board)
        self.current_player_label.setText(f"Tour detecte: {self._next_player_label()}")
        if not self.partie_terminee:
            self.game_state_label.setText(f"Etat: {state}")

    def _next_player_label(self):
        human_count = count_player(self.board, HUMAIN_JOUEUR)
        robot_count = count_player(self.board, ROBOT_JOUEUR)
        legal, _reason = self._is_legal_turn_count(human_count, robot_count)
        if not legal:
            return "etat incoherent"
        if self.premier_joueur == HUMAIN_JOUEUR:
            return "robot" if human_count == robot_count + 1 else "humain"
        return "robot" if human_count == robot_count else "humain"

    def _refresh_mode_label(self):
        first = "robot" if self.premier_joueur == ROBOT_JOUEUR else "humain"
        active = "actif" if self.systeme_actif else "pause"
        self.mode_label.setText(f"Mode: {active} | premier: {first}")

    def _show_frame(self, frame):
        if not CV_AVAILABLE or frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        image = QImage(
            rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        )
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def _set_status(self, text):
        self.status_label.setText(text)

    def closeEvent(self, event):
        if self.robot_en_cours:
            answer = QMessageBox.question(
                self,
                "Robot en mouvement",
                "Stopper le robot et fermer la fenetre ?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._stop_robot()
        self._stop_camera()
        super().closeEvent(event)
