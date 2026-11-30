#!/usr/bin/env python3
"""EdittingHub — point d'entrée Python.

Délègue à run.sh pour n'avoir qu'une seule logique de démarrage
(venv, attente du ping, ouverture de la fenêtre).

Usage :
    python3 main.py            → lance le serveur + la fenêtre de l'app
    python3 main.py --browser  → ouvre un onglet dans le navigateur par défaut
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    sys.exit(subprocess.call([str(ROOT / "run.sh"), *sys.argv[1:]]))
