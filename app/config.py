"""Configuration centrale du hub EdittingHub.

Toutes les constantes, chemins vers les outils externes et paramètres
d'export sont définis ici pour être centralisés et facilement modifiables.
"""
import os
import shutil
import sys
from pathlib import Path

# ── Chemins du projet ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = PROJECT_ROOT / "vendor"
VENV_DIR = PROJECT_ROOT / ".venv"

# ── Outils embarqués (vendor/) ────────────────────────────────────────────
# Le dépôt est autonome : convert.py (conversion) et transcrire.py
# (sous-titrage) sont livrés avec l'app. Un chemin absolu peut être forcé via
# EDITTINGHUB_CONVERT_SCRIPT / EDITTINGHUB_SUBTITLES_SCRIPT.
CONVERT_SCRIPT = Path(
    os.environ.get("EDITTINGHUB_CONVERT_SCRIPT") or VENDOR_DIR / "convert.py"
)
SUBTITLES_SCRIPT = Path(
    os.environ.get("EDITTINGHUB_SUBTITLES_SCRIPT") or VENDOR_DIR / "transcrire.py"
)

# Venv du projet (créé par install.sh) : c'est là que faster-whisper est
# installé si l'option sous-titrage l'a été. Repli : ~/.venvs/edittinghub
# (obligatoire sur exFAT/FAT), ancien venv resolvesubs, puis python système.
_HOME = Path(os.environ.get("HOME", ""))


def _pick_subtitles_python() -> Path:
    """Premier venv qui contient réellement faster-whisper (sinon 1er existant).

    Un simple test d'existence du paquet suffit : importer faster_whisper ici
    coûterait plusieurs secondes au démarrage du serveur.
    """
    venvs = (
        VENV_DIR,
        _HOME / ".venvs" / "edittinghub",
        _HOME / ".venvs" / "resolvesubs",
    )
    for venv in venvs:
        if any(venv.glob("lib/python3*/site-packages/faster_whisper")):
            return venv / "bin" / "python"
    for venv in venvs:
        if (venv / "bin" / "python").exists():
            return venv / "bin" / "python"
    return Path("/usr/bin/python3")


SUBTITLES_PYTHON = _pick_subtitles_python()

# Interpréteur GPU : venv ROCm (torch + openai-whisper) utilisé par transcrire.py
# pour transcrire sur la RX 6600. `None` si absent → repli CPU.
SUBTITLES_PYTHON_GPU = (
    Path(os.environ.get("HOME", "")) / ".venvs" / "tts-rocm" / "bin" / "python"
)
if not SUBTITLES_PYTHON_GPU.exists():
    SUBTITLES_PYTHON_GPU = None

# Python pour convert.py (stdlib uniquement) : système de préférence,
# repli sur l'interpréteur courant (venv) si /usr/bin/python3 est absent.
CONVERT_PYTHON = shutil.which("python3") or sys.executable

# ── Paramètres serveur ────────────────────────────────────────────────────
HOST = "127.0.0.1"
PORT = 8005
BASE_URL = f"http://{HOST}:{PORT}"

# ── Dossiers de sortie par défaut (relatifs au projet) ────────────────────
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
SCENES_DIR = OUTPUT_ROOT / "scenes"
BEATS_DIR = OUTPUT_ROOT / "beats"
EDL_DIR = OUTPUT_ROOT / "edl"

# ── Paramètres par défaut pour la détection de plans ──────────────────────
DEFAULT_SCENE_THRESHOLD = 30.0       # seuil de détection de changement de plan (0-100)
DEFAULT_MIN_SCENE_LEN = 15           # durée minimale d'une scène (frames)
DEFAULT_FPS = 24                     # fps de référence pour l'EDL

# ── Paramètres par défaut pour l'analyse audio ────────────────────────────
DEFAULT_AUDIO_SR = 22050             # sample rate pour librosa
DEFAULT_RANK1_PERCENTILE = 66.0      # percentile pour le rang 1 (beats forts)
DEFAULT_RANK2_PERCENTILE = 33.0      # percentile pour le rang 2 (beats moyens)

# Intervalle minimum entre deux onsets distincts (s). Sert de `wait` au
# peak-picking : un même transitoire ne doit pas déclencher deux marqueurs.
# 80 ms laisse passer les doubles-croches jusqu'à ~180 BPM (2 par temps).
MIN_BEAT_INTERVAL = 0.08
# Résolution temporelle visée pour l'enveloppe d'onset (s). Un hop de 512
# échantillons à 22050 Hz donnait 23 ms (plus d'une demi-image à 24 fps) et
# décalait tous les marqueurs d'environ +20 ms.
ONSET_HOP_SECONDS = 0.005
# Seuil de peak-picking : hauteur minimale au-dessus de la moyenne locale,
# en fraction de la dynamique globale de l'enveloppe (0-1).
ONSET_DELTA = 0.07
# Fenêtre de peak-picking : on exige un maximum local sur ±20 ms, jamais
# ±150 ms (l'ancien réglage fusionnait des frappes distinctes).
ONSET_PRE_MAX = 0.02
# Fenêtre de la moyenne glissante qui sert de seuil adaptatif (s).
ONSET_AVG_WINDOW = 0.10
# Recherche du début d'attaque autour d'un onset détecté (s).
ONSET_REFINE_SEARCH = 0.035
# Retour maximal en arrière depuis le pic d'énergie (s) : évite de coller le
# marqueur au transitoire précédent dans un passage dense.
ONSET_REFINE_MAX_BACK = 0.012

# Couleurs Resolve pour les marqueurs EDL
RANK_COLORS = {
    1: "Red",       # impacts forts
    2: "Yellow",    # secondaires
    3: "Blue",      # contre-temps / micro-variations
}

# ── Vérification des outils externes ──────────────────────────────────────
def check_external_tools():
    """Vérifie que les outils externes requis sont disponibles.

    Retourne un dict d'état pour le endpoint /api/config.
    """
    import shutil
    tools = {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "convert_script": CONVERT_SCRIPT.exists(),
        "subtitles_script": SUBTITLES_SCRIPT.exists(),
        "subtitles_python": str(SUBTITLES_PYTHON),
        "convert_python": CONVERT_PYTHON,
    }
    # Vérifie les paquets locaux
    try:
        import scenedetect
        tools["scenedetect"] = True
        tools["scenedetect_version"] = scenedetect.__version__
    except ImportError:
        tools["scenedetect"] = False

    try:
        import librosa
        tools["librosa"] = True
        tools["librosa_version"] = librosa.__version__
    except ImportError:
        tools["librosa"] = False

    # Crée les dossiers de sortie
    for d in (SCENES_DIR, BEATS_DIR, EDL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    return tools
