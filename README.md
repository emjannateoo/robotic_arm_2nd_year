# Application de Contrôle SCARA Robot - 3 Joints

Application desktop Python avec interface graphique pour contrôler et visualiser un bras manipulateur SCARA à 3 joints (θ₁, θ₂, θ₃).

## Fonctionnalités

- **Interface graphique** avec PyQt6
  - Panneau de contrôle à gauche
  - Vue 3D interactive à droite
  - 3 sliders et spinboxes pour contrôler les angles
  - Boutons de contrôle (Home, Appliquer, Play/Pause, Stop)
  
- **Visualisation 3D** avec PyVista
  - Rotation, zoom, pan de la caméra
  - Rendu en temps réel du robot
  - Modèle simplifié (3 liens + 3 joints)
  
- **Import de modèles 3D**
  - Support STL et OBJ (exportés depuis SolidWorks)
  - Assignation des modèles aux joints
  
- **Animation**
  - Enregistrement de poses
  - Lecture de séquences de poses
  - Animation fluide entre configurations
  
- **Import/Export**
  - Export de configuration en JSON
  - Import de configuration depuis JSON

- **Jeu X/O par camera**
  - Fenetre separee avec flux video, tableau 3x3 et pilotage robot
  - Detection couleur du plateau et des pions depuis l'image camera
  - Stabilisation avant chaque coup pour eviter les lectures instables
  - Minimax pour choisir le meilleur coup du robot
  - Stop automatique de la detection pendant mouvement, main ou perturbation

## Installation

1. **Installer les dépendances** :
```bash
pip install -r requirements.txt
```

2. **Lancer l'application** :
```bash
python main.py
```

## Jeu X/O par camera

Le bouton **Jeu X/O** dans la barre au-dessus de la vue 3D ouvre une nouvelle
fenetre avec :

- une zone camera pour afficher la video en direct ;
- une source **Telephone IP** par defaut (`http://192.168.137.178:8080/video`)
  ou une camera locale `0/1/2` ;
- un tableau 3x3 qui affiche les cases detectees ;
- le choix du premier joueur (**Humain commence** ou **Robot commence**) ;
- un bouton **Demarrer analyse** pour autoriser les coups automatiques ;
- un bouton **Stop robot** qui arrete l'analyse et envoie `home` ;
- les commandes rapides **Home**, **Grab** et **Release**.

La detection est faite avec OpenCV sur les couleurs du script camera fourni :
jaune = humain (`X`), bleu = robot (`O`), noir = grille/plateau. Le robot joue
seulement quand le plateau reste stable pendant quelques secondes et quand les
comptes de pions sont coherents avec le joueur qui commence.

La detection de main par ONNX est optionnelle. Pour l'activer, installer
`onnxruntime` et placer le modele ici :

```text
models/palm_detection_full_inf_post_192x192.onnx
```

Sans ce modele, l'application garde la protection par detection de mouvement
hors plateau.

## Liaison Arduino

Le panneau **Serial (Arduino)** permet de connecter la carte sur un port COM et
d'envoyer les commandes attendues par le sketch fourni.

- Baudrate utilise par l'interface : `9600`.
- Le journal sous le bouton **Connect** affiche les commandes envoyees (`> ...`)
  et les reponses Arduino (`< ...`), notamment les erreurs `ERR ...`.
- Le bouton **Calculer θ depuis XYZ** applique les memes lois que `convert(X,y,z)`
  dans le sketch Arduino et met a jour `θ1/Ltarget`, `θ2/Rtarget`, `θ0/MX1`
  et `θ3/MX2`.
- Dans la visualisation, `θ2` interne `0°` cale le bras 2 a l'horizontale.
  Dans l'affichage, la marge interne `-10°` est montree comme `0°`;
  l'horizontale apparait donc a `10°` affiche.
- La pose **Home** de l'interface affiche `θ2 = 0°`.
- Le bouton **Run XYZ sur Arduino** lit `X cible`, `Y cible`, `Z cible` en mm,
  applique la pose dans l'interface, convertit en cm, puis envoie
  `p;<x_cm>;<y_cm>;<z_cm>`.
- Le bouton **Send XYZ seul** envoie seulement la commande
  `p;<x_cm>;<y_cm>;<z_cm>` depuis les champs `X/Y/Z`, sans appliquer la pose
  dans l'interface.
- Le bouton **Run angles sur Arduino** envoie les valeurs courantes en rafale
  pour declencher les axes en parallele cote Arduino : `release`,
  `MX1;a;<θ0>`, `MX2;a;<θ3>`, `sim;<θ1>;<θ2>`, puis `grab` si `Pick` est
  active.
- Le bouton **Envoi live** envoie automatiquement les angles quand les
  sliders/spinboxes changent, avec un delai de 180 ms et des petits pas pour
  eviter les gros mouvements.
- Les boutons **Home Arduino**, **Grab** et **Release** envoient respectivement
  `home`, `grab` et `release`.
- **Declarer pos θ1/θ2** envoie `setpos;<θ1>;<θ2>` sans bouger. Il faut
  l'utiliser seulement si le robot est deja physiquement dans la pose affichee.
- Le champ **Cmd** permet d'envoyer une commande brute comme `setpos;0;0`,
  `sim;10;10`, `MX1;a;20` ou `MX2;a;0`.

Avant `Run XYZ sur Arduino` ou `Run angles sur Arduino`, le sketch Arduino
demande une reference de position : lancer `home` ou envoyer une commande
`setpos;<angleL>;<angleR>`.

Fermer le moniteur serie de l'IDE Arduino avant de cliquer **Connect**, sinon le
port COM peut rester occupe.

Si seuls des ports "Lien serie sur Bluetooth" apparaissent, la carte Arduino
n'est pas visible en USB pour Python. Brancher la carte, verifier le cable USB
donnees, installer le driver CH340/Arduino si necessaire, puis cliquer
**Refresh**.

## Utilisation

### Contrôle des angles

- Utilisez les **sliders** ou les **spinboxes** pour ajuster θ₁, θ₂, θ₃
- Les valeurs sont en **degrés**
- Limites :
  - θ₁ ∈ [-180°, 180°]
  - θ₂ ∈ [-150°, 150°]
  - θ₃ ∈ [-90°, 90°]

### Boutons de contrôle

- **Home** : Remet le robot à la posture par défaut (0°, 0°, 0°)
- **Appliquer** : Force une mise à jour de la vue
- **▶ Play / ⏸ Pause** : Démarre ou met en pause l'animation
- **⏹ Stop** : Arrête l'animation et remet à la première pose

### Enregistrement et animation

1. Ajustez les angles à la position désirée
2. Cliquez sur **"Enregistrer pose"** pour sauvegarder la configuration
3. Répétez pour créer plusieurs poses
4. Cliquez sur **"Lire séquence"** pour jouer les poses enregistrées

### Import de modèle 3D (SolidWorks)

1. **Exporter depuis SolidWorks** :
   - Fichier → Enregistrer sous → Choisir format **STL** ou **OBJ**
   
2. **Importer dans l'application** :
   - Cliquez sur **"Importer modèle 3D"**
   - Sélectionnez le fichier STL ou OBJ
   - Choisissez à quel joint associer le modèle (0=Base, 1=Link1, 2=Link2)

**Note** : Pour l'instant, les modèles importés sont affichés mais l'animation précise nécessitera une configuration supplémentaire des transformations.

### Maquette SolidWorks intégrée

La maquette fournie a été extraite dans :

```
assets/solidworks/maquette_g10
```

Les fichiers présents sont principalement des `SLDPRT/SLDASM` et quelques `STEP`.
PyVista ne lit pas directement les fichiers SolidWorks natifs, et le support STEP dépend
du VTK installé. Si l'import STEP échoue, exportez les pièces en **STL** ou **OBJ**
depuis SolidWorks, puis importez-les via le bouton **"Importer modèle 3D"**.

### Export/Import de configuration

- **Exporter config** : Sauvegarde les angles actuels, limites, géométrie et poses enregistrées dans un fichier JSON
- **Importer config** : Charge une configuration depuis un fichier JSON

## Architecture du code

Le projet est organisé en modules :

- **`main.py`** : Point d'entrée de l'application
- **`main_window.py`** : Interface graphique principale (MainWindow)
- **`robot_model.py`** : Gestion du modèle robot (angles, limites, poses)
- **`kinematics.py`** : Calculs cinématiques (forward/inverse) - **À compléter**
- **`viewer3d.py`** : Visualisation 3D avec PyVista

## Points d'injection pour les lois cinématiques

Pour intégrer vos propres lois cinématiques, modifiez la classe **`Kinematics`** dans `kinematics.py` :

### 1. Forward Kinematics

Méthode `compute_fk(theta1, theta2, theta3)` :
- Calcule la position de l'effecteur à partir des angles
- Retourne `(position_effecteur, [positions_joints])`
- Implémentation basée sur les lois du rapport (plan O‑u‑z, projection sur X)

### 2. Inverse Kinematics

Méthode `compute_ik(target_pos, phi_deg=0.0, elbow_up=True)` :
- Calcule les angles nécessaires pour atteindre une position
- Retourne `(theta1, theta2, theta3)` en degrés
- Basée sur Al‑Kashi et la loi des sinus (rapport)

### 3. Transformations des joints

Méthode `get_joint_transforms(theta1, theta2, theta3)` :
- Retourne les matrices de transformation 4x4 pour chaque joint
- Utilisé pour positionner les modèles importés
- Actuellement : implémentation basique

## Structure JSON de configuration

```json
{
  "current_pose": {
    "theta1": 0.0,
    "theta2": 0.0,
    "theta3": 0.0
  },
  "limits": {
    "theta1": [-180.0, 180.0],
    "theta2": [-150.0, 150.0],
    "theta3": [-90.0, 90.0]
  },
  "geometry": {
    "link1_length": 200.0,
    "link2_length": 150.0,
    "link3_length": 100.0,
    "base_height": 50.0
  },
  "home_pose": [0.0, 0.0, 0.0],
  "saved_poses": [
    [0.0, 0.0, 0.0],
    [45.0, -30.0, 15.0]
  ]
}
```

## Notes techniques

- **Unités** : Les angles sont en degrés dans l'interface, convertis en radians pour les calculs
- **Performance** : Le rendu 3D vise 30-60 FPS selon la complexité des modèles
- **Formats supportés** : STL (binaire/ASCII), OBJ
- **STEP** : Non supporté directement par PyVista, nécessiterait une conversion préalable

## Dépendances

- **PyQt6** : Interface graphique
- **PyVista** : Visualisation 3D (basé sur VTK)
- **NumPy** : Calculs numériques
- **OpenCV** : Capture camera et detection du jeu X/O

## Prochaines améliorations possibles

- Support des fichiers STEP (via conversion)
- Animation plus fluide avec interpolation spline
- Contrôle de la vitesse d'animation
- Visualisation de la trajectoire de l'effecteur
- Mode simulation avec collisions
- Export de séquences d'animation

### Pince du bras

La pince affichée au joint 3 est chargée depuis :

```text
assets/solidworks/pince_du_bras
```

- `source/` contient l'assemblage SolidWorks et ses pièces.
- Les 19 fichiers STL sont les composants exportés de `pince.SLDASM`.
- `placement.json` définit le montage sur le moyeu existant.
- `export_solidworks_stl.vbs` permet de refaire l'export avec SolidWorks installé.
