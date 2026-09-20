"""
Point d'entrée principal de l'application SCARA Robot Controlw
"""
###pour modifier la sensibilte self.mouse_deg_per_pixel dans viewer3d.py (vale  ur actuelle = 0.2°/pixel).
import sys
from PyQt6.QtWidgets import QApplication
from main_window import MainWindow



def main():
    """Fonction principale"""
    app = QApplication(sys.argv)
    

    window = MainWindow()
    window.show()
    

    sys.exit(app.exec())


if __name__ == "__main__":
    main()