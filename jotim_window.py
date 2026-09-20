from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QPushButton,
    QStatusBar,
    QGroupBox,
    QDoubleSpinBox,
    QComboBox,
    QSplitter,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QFont
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.path import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

try:
    import serial
    from serial.tools import list_ports

    SERIAL_AVAILABLE = True
except Exception:
    serial = None
    list_ports = None
    SERIAL_AVAILABLE = False


# ---------------- Robot geometry (cm) ----------------
L1, L2, L3 = 23.2, 15.25, 15.2
c = 18.5

# Limits (deg)
q0_min, q0_max = -90.0, 90.0
q3_min, q3_max = -100.0, 100.0
q1_min, q1_max = -30.0, 160.0
q2_min, q2_max = -160.0, 160.0
Ltarget_min, Ltarget_max = 0.0, 70.0
Rtarget_min = -0.5

# Plane
X0_default = 0.0
phi_default = 90.0

dX = 1.0
N = 800_000

deg2rad = np.pi / 180.0

# Pre-sample q0,q1,q2 once
rng = np.random.default_rng(0)
q0_all = rng.uniform(q0_min, q0_max, N)
q1_all = rng.uniform(q1_min, q1_max, N)
q2_all = rng.uniform(q2_min, q2_max, N)


# ---------------- Inverse kinematics ----------------
def inverse_kinematics(X, Y, Z, phi_deg):
    x_target = X - c
    rho_target = np.sqrt(Y**2 + Z**2)

    if rho_target < 1e-6:
        q0 = 0.0
    else:
        q0 = np.arctan2(Z, Y) * 180.0 / np.pi

    r = np.sqrt(x_target**2 + rho_target**2)
    if r > L1 + L2 + L3 or r < abs(L1 - L2 - L3):
        return None

    cos_alpha = (L1**2 + r**2 - (L2 + L3)**2) / (2 * L1 * r + 1e-9)
    cos_alpha = np.clip(cos_alpha, -1, 1)
    alpha = np.arccos(cos_alpha)
    theta_target = np.arctan2(rho_target, x_target)

    q1_rad = theta_target + alpha
    q1 = q1_rad * 180.0 / np.pi

    if q1 < q1_min or q1 > q1_max:
        q1_rad = theta_target - alpha
        q1 = q1_rad * 180.0 / np.pi
        if q1 < q1_min or q1 > q1_max:
            return None

    d_squared = x_target**2 + rho_target**2 + L1**2 - 2 * L1 * (
        x_target * np.cos(q1_rad) + rho_target * np.sin(q1_rad)
    )
    d = np.sqrt(d_squared)

    if d > L2 + L3 or d < abs(L2 - L3):
        return None

    cos_q12 = (L1**2 + d**2 - (L2 + L3) ** 2) / (2 * L1 * d + 1e-9)
    cos_q12 = np.clip(cos_q12, -1, 1)

    q12_rad = np.arctan2(rho_target, x_target) + np.arccos(cos_q12)
    q2_rad = q12_rad - q1_rad
    q2 = q2_rad * 180.0 / np.pi

    if q2 < q2_min or q2 > q2_max:
        return None

    q3 = phi_deg - q1 - q2
    if q3 < q3_min or q3 > q3_max:
        return None

    Ltarget = q1 - 26.88
    Rtarget = q1 + q2 - 90.0

    if Ltarget < Ltarget_min or Ltarget > Ltarget_max:
        return None
    if Rtarget < Rtarget_min or Rtarget > (Ltarget + 55.0):
        return None

    return (q0, q1, q2, q3)


# ---------------- Convex hull ----------------
def convex_hull(points):
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts

    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])


def compute_plane_borders(X0, phi_deg):
    q0 = q0_all
    q1 = q1_all
    q2 = q2_all
    q3 = phi_deg - q1 - q2

    mask = (q3 >= q3_min) & (q3 <= q3_max)

    Ltarget = q1 - 26.88
    Rtarget = q1 + q2 - 90.0

    mask &= (Ltarget >= Ltarget_min) & (Ltarget <= Ltarget_max)
    mask &= (Rtarget >= Rtarget_min) & (Rtarget <= (Ltarget + 55.0))

    q0m, q1m, q2m, q3m = q0[mask], q1[mask], q2[mask], q3[mask]
    Q0, Q1, Q2, Q3 = q0m * deg2rad, q1m * deg2rad, q2m * deg2rad, q3m * deg2rad

    x_robot = L1 * np.cos(Q1) + L2 * np.cos(Q1 + Q2) + L3 * np.cos(Q1 + Q2 + Q3)
    rho = L1 * np.sin(Q1) + L2 * np.sin(Q1 + Q2) + L3 * np.sin(Q1 + Q2 + Q3)
    y_robot = rho * np.cos(Q0)
    z_robot = rho * np.sin(Q0)

    X = x_robot + c
    Y = y_robot
    Z = z_robot

    plane = np.abs(X - X0) <= dX
    Yp, Zp = Y[plane], Z[plane]

    if Yp.size < 200:
        return Yp, Zp, None, None, Yp.size

    nbins = 200
    y_min, y_max = np.min(Yp), np.max(Yp)
    bins = np.linspace(y_min, y_max, nbins + 1)
    bin_id = np.digitize(Yp, bins) - 1

    y_centers, z_lo, z_hi = [], [], []
    for b in range(nbins):
        idx = bin_id == b
        if np.count_nonzero(idx) < 10:
            continue
        ys = Yp[idx]
        zs = Zp[idx]
        y_centers.append(np.mean(ys))
        z_lo.append(np.min(zs))
        z_hi.append(np.max(zs))

    y_centers = np.array(y_centers)
    z_lo = np.array(z_lo)
    z_hi = np.array(z_hi)

    order = np.argsort(y_centers)
    y_centers, z_lo, z_hi = y_centers[order], z_lo[order], z_hi[order]

    hull = convex_hull(np.c_[Yp, Zp])

    return Yp, Zp, (y_centers, z_lo, z_hi), hull, Yp.size


# ---------------- Computation thread ----------------
class ComputeThread(QThread):
    finished = pyqtSignal(object)

    def __init__(self, X0, phi_deg):
        super().__init__()
        self.X0 = X0
        self.phi_deg = phi_deg

    def run(self):
        Yp, Zp, env, hull, nplane = compute_plane_borders(self.X0, self.phi_deg)
        self.finished.emit(
            {
                "Yp": Yp,
                "Zp": Zp,
                "env": env,
                "hull": hull,
                "nplane": nplane,
            }
        )


# ---------------- Matplotlib canvas ----------------
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=10, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

        self.app_window = None
        self.position_locked = False
        self.locked_Y = None
        self.locked_Z = None

        self.scatter = None
        self.line_hi = None
        self.line_lo = None
        self.line_hull = None
        self.target_marker = None
        self.target_circle = None
        self.cursor_marker = None

        self.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.mpl_connect("button_press_event", self.on_mouse_press)

    def setup_plot(self):
        self.ax.set_xlabel("Y (cm)", fontsize=11, fontweight="bold")
        self.ax.set_ylabel("Z (cm)", fontsize=11, fontweight="bold")
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)

        self.scatter = self.ax.scatter([], [], s=1, alpha=0.3, label="Reachable points")
        self.line_hi, = self.ax.plot([], [], "g-", linewidth=2, label="Upper border")
        self.line_lo, = self.ax.plot([], [], "r-", linewidth=2, label="Lower border")
        self.line_hull, = self.ax.plot([], [], "b-", linewidth=2.5, label="Convex hull")
        self.target_marker, = self.ax.plot([], [], "r*", markersize=14, label="Target", zorder=10)
        self.cursor_marker, = self.ax.plot([], [], "g+", markersize=12, markeredgewidth=2, label="Mouse", zorder=9)

        self.target_circle = Circle((0, 0), 0.5, fill=False, edgecolor="red", linewidth=2, alpha=0)
        self.ax.add_patch(self.target_circle)

        self.ax.legend(loc="upper left", fontsize=9)

    def unlock_position(self):
        self.position_locked = False
        self.locked_Y = None
        self.locked_Z = None

    def on_mouse_move(self, event):
        if event.inaxes != self.ax:
            self.cursor_marker.set_data([], [])
            self.draw_idle()
            return

        Y = event.xdata
        Z = event.ydata
        if Y is not None and Z is not None:
            self.cursor_marker.set_data([Y], [Z])
            if self.app_window is not None:
                if self.position_locked:
                    self.app_window.label_status.setText(
                        f"LOCKED: Y={self.locked_Y:.2f}, Z={self.locked_Z:.2f} | "
                        f"Mouse: Y={Y:.2f}, Z={Z:.2f} (Click to unlock)"
                    )
                else:
                    self.app_window.label_status.setText(
                        f"Mouse: Y={Y:.2f}, Z={Z:.2f} (Click to set target)"
                    )
            self.draw_idle()

    def on_mouse_press(self, event):
        if event.inaxes != self.ax:
            return

        Y = event.xdata
        Z = event.ydata
        if Y is None or Z is None:
            return

        self.locked_Y = Y
        self.locked_Z = Z
        self.position_locked = True

        if self.app_window is not None:
            self.app_window.set_target_and_compute(Y, Z)

    def update_plot(self, Yp, Zp, env, hull, X0, phi_deg, nplane):
        max_show = 30_000
        if Yp.size > max_show:
            idx_show = np.random.choice(Yp.size, size=max_show, replace=False)
            self.scatter.set_offsets(np.c_[Yp[idx_show], Zp[idx_show]])
        else:
            self.scatter.set_offsets(np.c_[Yp, Zp])

        if env is not None:
            y_centers, z_lo, z_hi = env
            self.line_hi.set_data(y_centers, z_hi)
            self.line_lo.set_data(y_centers, z_lo)
        else:
            self.line_hi.set_data([], [])
            self.line_lo.set_data([], [])

        if hull is not None and len(hull) >= 2:
            h = np.vstack([hull, hull[0]])
            self.line_hull.set_data(h[:, 0], h[:, 1])
        else:
            self.line_hull.set_data([], [])

        self.ax.set_title(
            f"Workspace at X={X0:.1f}±{dX} cm | phi={phi_deg:.0f} deg",
            fontsize=11,
            fontweight="bold",
        )

        if Yp.size > 0:
            self.ax.relim()
            self.ax.autoscale_view()

        self.draw_idle()


class Preview3DCanvas(FigureCanvas):
    def __init__(self, parent=None, width=4, height=3, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111, projection="3d")
        super().__init__(self.fig)
        self.setParent(parent)

        self.line = None
        self.point = None
        self._init_plot()

    def _init_plot(self):
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_title("3D preview (theta1 + Z)")
        self.ax.grid(True, alpha=0.2)
        self.line, = self.ax.plot([], [], [], "b-", linewidth=3)
        self.point, = self.ax.plot([], [], [], "ro", markersize=6)

    def update_preview(self, theta1_deg, z_cm):
        L = L1 + L2 + L3
        ang = np.deg2rad(theta1_deg)
        x = L * np.cos(ang)
        y = L * np.sin(ang)
        z = float(z_cm)

        self.line.set_data([0.0, x], [0.0, y])
        self.line.set_3d_properties([0.0, z])
        self.point.set_data([x], [y])
        self.point.set_3d_properties([z])

        lim = L * 1.1
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        self.ax.set_zlim(-lim * 0.2, lim)
        self.draw_idle()


# ---------------- Main dialog ----------------
class JotimDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Espace de travail")
        self.resize(1200, 820)

        self.current_X0 = X0_default
        self.current_phi = phi_default
        self.compute_thread = None
        self.current_env = None
        self.current_hull = None
        self.serial_conn = None
        self.serial_connected = False
        self.last_theta1 = 0.0
        self._pending_recompute = False
        self._pending_values = None

        self._build_ui()
        self.schedule_update()

    def _build_ui(self):
        main_layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(12)

        title_label = QLabel("Workspace Configuration")
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title_label.setFont(title_font)
        left_layout.addWidget(title_label)

        # Plane position
        x0_group = QGroupBox("Plane Position")
        x0_layout = QVBoxLayout()
        self.slider_x0 = QSlider(Qt.Orientation.Horizontal)
        self.slider_x0.setRange(0, 420)
        self.slider_x0.setValue(int(X0_default * 10))
        self.slider_x0.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_x0.setTickInterval(50)
        self.slider_x0.valueChanged.connect(self.on_slider_x0_changed)

        self.label_x0_value = QLabel(f"X0 = {X0_default:.1f} cm")
        self.label_x0_value.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        x0_layout.addWidget(QLabel("X0 (cm): [0, 42]"))
        x0_layout.addWidget(self.slider_x0)
        x0_layout.addWidget(self.label_x0_value)
        x0_group.setLayout(x0_layout)
        left_layout.addWidget(x0_group)

        # Phi slider
        phi_group = QGroupBox("Pen Orientation")
        phi_layout = QVBoxLayout()
        self.slider_phi = QSlider(Qt.Orientation.Horizontal)
        self.slider_phi.setRange(0, 2600)
        self.slider_phi.setValue(int(phi_default * 10))
        self.slider_phi.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_phi.setTickInterval(100)
        self.slider_phi.valueChanged.connect(self.on_slider_phi_changed)

        self.label_phi_value = QLabel(f"phi = {phi_default:.1f} deg")
        self.label_phi_value.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        phi_layout.addWidget(QLabel("phi (deg): [0, 260]"))
        phi_layout.addWidget(self.slider_phi)
        phi_layout.addWidget(self.label_phi_value)
        phi_group.setLayout(phi_layout)
        left_layout.addWidget(phi_group)

        # Target inputs
        target_group = QGroupBox("Target Position (X, Y, Z)")
        target_layout = QVBoxLayout()

        self.input_X = self._make_spin("X (cm):", -10, 50, X0_default, 0.5)
        target_layout.addLayout(self.input_X["layout"])

        self.input_Y = self._make_spin("Y (cm):", -50, 50, 0.0, 0.5, decimals=2)
        target_layout.addLayout(self.input_Y["layout"])

        self.input_Z = self._make_spin("Z (cm):", -50, 50, 0.0, 0.5, decimals=2)
        target_layout.addLayout(self.input_Z["layout"])

        self.input_phi = self._make_spin("phi (deg):", 0, 260, phi_default, 1.0, decimals=1)
        target_layout.addLayout(self.input_phi["layout"])

        target_group.setLayout(target_layout)
        left_layout.addWidget(target_group)

        # Serial controls
        serial_group = QGroupBox("Serial (Arduino)")
        serial_layout = QVBoxLayout()

        port_layout = QHBoxLayout()
        port_layout.addWidget(QLabel("Port:"))
        self.combo_com_port = QComboBox()
        self.combo_com_port.setEditable(True)
        self.combo_com_port.setMinimumWidth(140)
        port_layout.addWidget(self.combo_com_port)
        self.btn_refresh_ports = QPushButton("Refresh")
        self.btn_refresh_ports.clicked.connect(self.refresh_serial_ports)
        port_layout.addWidget(self.btn_refresh_ports)
        serial_layout.addLayout(port_layout)

        baud_layout = QHBoxLayout()
        baud_layout.addWidget(QLabel("Baud:"))
        self.label_baud = QLabel("115200")
        self.label_baud.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        baud_layout.addWidget(self.label_baud)
        baud_layout.addStretch()
        serial_layout.addLayout(baud_layout)

        self.btn_serial_connect = QPushButton("Connect")
        self.btn_serial_connect.setStyleSheet(
            "background-color: #607d8b; color: white; padding: 6px; border-radius: 4px; font-weight: bold;"
        )
        self.btn_serial_connect.clicked.connect(self.toggle_serial_connection)
        serial_layout.addWidget(self.btn_serial_connect)

        self.label_serial_status = QLabel("Serial: Disconnected")
        self.label_serial_status.setStyleSheet(
            "background-color: #eceff1; border: 1px solid #b0bec5; padding: 6px; border-radius: 4px;"
        )
        serial_layout.addWidget(self.label_serial_status)

        send_layout = QHBoxLayout()
        self.btn_send_yzx = QPushButton("Send YZX")
        self.btn_send_yzx.clicked.connect(self.send_yzx_command)
        self.btn_send_hyzx = QPushButton("Send HYZX")
        self.btn_send_hyzx.clicked.connect(self.send_hyzx_command)
        self.btn_send_home = QPushButton("Home")
        self.btn_send_home.clicked.connect(self.send_home_command)
        send_layout.addWidget(self.btn_send_yzx)
        send_layout.addWidget(self.btn_send_hyzx)
        send_layout.addWidget(self.btn_send_home)
        serial_layout.addLayout(send_layout)

        gripper_layout = QHBoxLayout()
        self.btn_grip_open = QPushButton("Pince Open")
        self.btn_grip_open.clicked.connect(lambda: self.send_p_command(0))
        self.btn_grip_close = QPushButton("Pince Close")
        self.btn_grip_close.clicked.connect(lambda: self.send_p_command(180))
        gripper_layout.addWidget(self.btn_grip_open)
        gripper_layout.addWidget(self.btn_grip_close)
        serial_layout.addLayout(gripper_layout)

        serial_group.setLayout(serial_layout)
        left_layout.addWidget(serial_group)

        self.refresh_serial_ports()

        # IK result
        self.label_ik_result = QLabel("Ready")
        self.label_ik_result.setStyleSheet(
            "background-color: #e8f5e9; border: 2px solid #4caf50; padding: 10px; border-radius: 5px;"
        )
        self.label_ik_result.setFont(QFont("Courier", 9))
        self.label_ik_result.setWordWrap(True)
        left_layout.addWidget(QLabel("IK Result:"))
        left_layout.addWidget(self.label_ik_result)

        # Compute button
        self.btn_compute = QPushButton("Compute Target")
        self.btn_compute.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        self.btn_compute.setStyleSheet(
            "background-color: #2196F3; color: white; padding: 10px; border-radius: 5px; font-weight: bold;"
        )
        self.btn_compute.clicked.connect(self.compute_target)
        left_layout.addWidget(self.btn_compute)

        # Status label
        self.label_status = QLabel("Status: Computing...")
        self.label_status.setStyleSheet(
            "background-color: #fff3cd; border: 1px solid #ffc107; padding: 8px; border-radius: 5px;"
        )
        left_layout.addWidget(self.label_status)

        # 3D preview
        preview_group = QGroupBox("3D preview")
        preview_layout = QVBoxLayout()
        self.preview_canvas = Preview3DCanvas(self, width=4, height=3, dpi=100)
        preview_layout.addWidget(self.preview_canvas)
        preview_group.setLayout(preview_layout)
        left_layout.addWidget(preview_group)

        left_layout.addStretch()

        # Right panel: plot
        self.canvas = MplCanvas(self, width=9, height=8, dpi=100)
        self.canvas.app_window = self
        self.canvas.setup_plot()

        splitter.addWidget(left_panel)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        self.statusBar = QStatusBar()
        main_layout.addWidget(self.statusBar)
        self.statusBar.showMessage("Ready")

    def _make_spin(self, label, vmin, vmax, value, step, decimals=1):
        layout = QHBoxLayout()
        layout.addWidget(QLabel(label))
        spin = QDoubleSpinBox()
        spin.setRange(vmin, vmax)
        spin.setValue(value)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setMinimumWidth(90)
        layout.addWidget(spin)
        return {"layout": layout, "spin": spin}

    def on_slider_x0_changed(self, value):
        self.current_X0 = value / 10.0
        self.label_x0_value.setText(f"X0 = {self.current_X0:.1f} cm")
        self.input_X["spin"].setValue(self.current_X0)
        self.schedule_update()

    def on_slider_phi_changed(self, value):
        self.current_phi = value / 10.0
        self.label_phi_value.setText(f"phi = {self.current_phi:.1f} deg")
        self.input_phi["spin"].setValue(self.current_phi)
        self.schedule_update()

    def schedule_update(self):
        self._pending_values = (self.current_X0, self.current_phi)
        if self.compute_thread and self.compute_thread.isRunning():
            self._pending_recompute = True
            return
        if hasattr(self, "update_timer"):
            self.update_timer.stop()
        else:
            self.update_timer = QTimer()
            self.update_timer.setSingleShot(True)
            self.update_timer.timeout.connect(self.perform_update)

        self.update_timer.start(200)

    def perform_update(self):
        if self.compute_thread and self.compute_thread.isRunning():
            self._pending_recompute = True
            return
        self.label_status.setText("Status: Computing...")
        if self._pending_values is not None:
            X0v, phiv = self._pending_values
        else:
            X0v, phiv = self.current_X0, self.current_phi
        self._pending_values = None
        self._pending_recompute = False
        self.compute_thread = ComputeThread(X0v, phiv)
        self.compute_thread.finished.connect(self.on_computation_done)
        self.compute_thread.start()

    def on_computation_done(self, result):
        Yp = result["Yp"]
        Zp = result["Zp"]
        env = result["env"]
        hull = result["hull"]
        nplane = result["nplane"]

        self.current_env = env
        self.current_hull = hull
        self.canvas.update_plot(Yp, Zp, env, hull, self.current_X0, self.current_phi, nplane)
        self.label_status.setText(f"Status: Done | Points: {nplane}")
        self.statusBar.showMessage(f"Workspace computed: {nplane} points on plane")
        if self._pending_recompute:
            self.schedule_update()

    def is_visually_inside_workspace(self, Y, Z):
        if self.current_hull is not None and len(self.current_hull) >= 3:
            try:
                path = Path(self.current_hull)
                return bool(path.contains_point((float(Y), float(Z))))
            except Exception:
                return False

        if self.current_env is not None:
            y_centers, z_lo, z_hi = self.current_env
            if y_centers.size < 2:
                return False
            if Y < np.min(y_centers) or Y > np.max(y_centers):
                return False
            z_lo_i = np.interp(Y, y_centers, z_lo)
            z_hi_i = np.interp(Y, y_centers, z_hi)
            return (Z >= z_lo_i) and (Z <= z_hi_i)

        return False

    def update_serial_status(self, text, ok=False):
        self.label_serial_status.setText(text)
        if ok:
            self.label_serial_status.setStyleSheet(
                "background-color: #c8e6c9; border: 1px solid #4caf50; padding: 6px; border-radius: 4px;"
            )
        else:
            self.label_serial_status.setStyleSheet(
                "background-color: #ffcdd2; border: 1px solid #f44336; padding: 6px; border-radius: 4px;"
            )

    def get_selected_port(self):
        port = self.combo_com_port.currentData()
        if port:
            return str(port).strip()
        text = self.combo_com_port.currentText().strip()
        if " - " in text:
            text = text.split(" - ", 1)[0].strip()
        if " " in text:
            text = text.split(" ", 1)[0].strip()
        return text

    def refresh_serial_ports(self):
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
        if current_text:
            self.combo_com_port.setEditText(current_text)
        elif ports:
            self.combo_com_port.setCurrentIndex(0)
        else:
            self.combo_com_port.setEditText("COM3")

    def toggle_serial_connection(self):
        if self.serial_connected:
            self.disconnect_serial()
        else:
            self.connect_serial()

    def connect_serial(self):
        if not SERIAL_AVAILABLE:
            self.update_serial_status("Serial: pyserial not installed", ok=False)
            return
        port = self.get_selected_port()
        if not port:
            self.update_serial_status("Serial: missing port (e.g. COM3)", ok=False)
            return
        try:
            self.serial_conn = serial.Serial(port, 115200, timeout=1)
        except Exception as exc:
            self.serial_conn = None
            self.serial_connected = False
            self.update_serial_status(f"Serial: connect failed ({exc})", ok=False)
            return
        self.serial_connected = True
        self.btn_serial_connect.setText("Disconnect")
        self.combo_com_port.setEditText(port)
        self.update_serial_status(f"Serial: Connected to {port} @ 115200", ok=True)

    def disconnect_serial(self):
        try:
            if self.serial_conn is not None and self.serial_conn.is_open:
                self.serial_conn.close()
        except Exception:
            pass
        self.serial_conn = None
        self.serial_connected = False
        self.btn_serial_connect.setText("Connect")
        self.update_serial_status("Serial: Disconnected", ok=False)

    def closeEvent(self, event):
        self.disconnect_serial()
        super().closeEvent(event)

    def send_serial_command(self, command):
        if not self.serial_connected or self.serial_conn is None:
            self.update_serial_status("Serial: not connected", ok=False)
            return False
        try:
            self.serial_conn.write((command + "\n").encode("ascii", errors="replace"))
            return True
        except Exception as exc:
            self.update_serial_status(f"Serial: send failed ({exc})", ok=False)
            return False

    def send_yzx_command(self):
        Y = self.input_Y["spin"].value()
        Z = self.input_Z["spin"].value()
        X = self.input_X["spin"].value()
        phi = self.input_phi["spin"].value()
        cmd = f"yzx;{Y:.2f};{Z:.2f};{X:.2f};{phi:.2f}"
        if self.send_serial_command(cmd):
            self.update_serial_status(f"Serial: sent {cmd}", ok=True)

    def send_hyzx_command(self):
        Y = self.input_Y["spin"].value()
        Z = self.input_Z["spin"].value()
        X = self.input_X["spin"].value()
        phi = self.input_phi["spin"].value()
        cmd = f"hyzx;{Y:.2f};{Z:.2f};{X:.2f};{phi:.2f}"
        if self.send_serial_command(cmd):
            self.update_serial_status(f"Serial: sent {cmd}", ok=True)

    def send_p_command(self, angle):
        cmd = f"P;{int(angle)}"
        if self.send_serial_command(cmd):
            self.update_serial_status(f"Serial: sent {cmd}", ok=True)

    def send_home_command(self):
        cmd = "home"
        if self.send_serial_command(cmd):
            self.update_serial_status("Serial: sent home", ok=True)

    def set_target_and_compute(self, Y, Z):
        self.input_Y["spin"].blockSignals(True)
        self.input_Z["spin"].blockSignals(True)
        self.input_X["spin"].blockSignals(True)
        self.input_phi["spin"].blockSignals(True)

        self.input_Y["spin"].setValue(float(Y))
        self.input_Z["spin"].setValue(float(Z))
        self.input_X["spin"].setValue(float(self.current_X0))
        self.input_phi["spin"].setValue(float(self.current_phi))

        self.input_Y["spin"].blockSignals(False)
        self.input_Z["spin"].blockSignals(False)
        self.input_X["spin"].blockSignals(False)
        self.input_phi["spin"].blockSignals(False)

        self.label_status.setText(
            f"TARGET SET: Y={Y:.2f}, Z={Z:.2f} (click elsewhere to change)"
        )
        self.compute_target()

    def compute_target(self):
        X = self.input_X["spin"].value()
        Y = self.input_Y["spin"].value()
        Z = self.input_Z["spin"].value()
        phi = self.input_phi["spin"].value()

        self.canvas.unlock_position()
        self.canvas.target_marker.set_data([Y], [Z])
        self.canvas.target_circle.set_center((Y, Z))
        self.canvas.target_circle.set_alpha(0.3)

        visual_inside = self.is_visually_inside_workspace(Y, Z)
        result = inverse_kinematics(X, Y, Z, phi)

        if result is not None:
            q0, q1, q2, q3 = result
            self.last_theta1 = float(q1)
            self.label_ik_result.setText(
                f"OK\nq0 = {q0:7.2f}\nq1 = {q1:7.2f}\nq2 = {q2:7.2f}\nq3 = {q3:7.2f}"
            )
            self.label_ik_result.setStyleSheet(
                "background-color: #c8e6c9; border: 2px solid #4caf50; padding: 10px; border-radius: 5px;"
            )
            self.label_status.setText("IK computed")
            self.canvas.target_marker.set_color("#2e7d32")
            self.canvas.target_circle.set_edgecolor("#2e7d32")
            self.preview_canvas.update_preview(q1, Z)
        else:
            if visual_inside:
                self.label_ik_result.setText("INSIDE (visual)\nNo IK solution for exact X/phi")
                self.label_ik_result.setStyleSheet(
                    "background-color: #c8e6c9; border: 2px solid #4caf50; padding: 10px; border-radius: 5px;"
                )
                self.label_status.setText("Target appears inside workspace (visual) - IK failed")
                self.canvas.target_marker.set_color("#2e7d32")
                self.canvas.target_circle.set_edgecolor("#2e7d32")
                self.preview_canvas.update_preview(self.last_theta1, Z)
            else:
                self.label_ik_result.setText("NOT REACHABLE\nTarget is outside workspace")
                self.label_ik_result.setStyleSheet(
                    "background-color: #ffcdd2; border: 2px solid #f44336; padding: 10px; border-radius: 5px;"
                )
                self.label_status.setText("Target not reachable")
                self.canvas.target_marker.set_color("#f44336")
                self.canvas.target_circle.set_edgecolor("#f44336")

        self.canvas.draw_idle()

    def set_phi(self, phi_deg: float):
        try:
            self.current_phi = float(phi_deg)
        except Exception:
            return
        self.slider_phi.setValue(int(self.current_phi * 10))

