#!/usr/bin/env bash
# EdittingHub — installation en une commande.
#
#   ./install.sh            → venv + dépendances + icône + entrée de menu
#   ./install.sh --full     → idem + sous-titrage/coupe-blancs (faster-whisper)
#
# Relançable sans risque : ne réinstalle que ce qui manque.
set -eu
cd "$(dirname "$(readlink -f "$0")")"

FULL=0
for arg in "$@"; do
    case "$arg" in
        --full) FULL=1 ;;
        -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Option inconnue : $arg (voir --help)" >&2; exit 2 ;;
    esac
done

say() { printf '\033[1;35m▸\033[0m %s\n' "$*"; }
ok()  { printf '\033[1;32m✔\033[0m %s\n' "$*"; }
warn(){ printf '\033[1;33m!\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m✘\033[0m %s\n' "$*" >&2; exit 1; }

# ── 1. Python ─────────────────────────────────────────────────────────────
command -v python3 >/dev/null 2>&1 || die "Python 3 est requis : sudo apt install python3 python3-venv"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || die "Python 3.11+ requis (détecté : $(python3 -V 2>&1))"
ok "Python $(python3 -c 'import platform; print(platform.python_version())')"

# ── 2. Environnement virtuel ──────────────────────────────────────────────
# Un dépôt posé sur exFAT/FAT (clé USB, disque 2A14-B525…) ne peut pas
# héberger de venv : python refuserait la création de lib64 (lien symbolique).
# Repli automatique sur le disque système, là où vit déjà ~/.venvs/.
VENV="$PWD/.venv"
if [ ! -x "$VENV/bin/python" ]; then
    say "Création du venv .venv…"
    if ! python3 -m venv "$VENV" 2>/dev/null; then
        rm -rf "$VENV"
        VENV="$HOME/.venvs/edittinghub"
        warn "Venv impossible dans le dépôt (exFAT/FAT ?) → $VENV"
        mkdir -p "$HOME/.venvs"
        python3 -m venv "$VENV" 2>/dev/null || die \
            "Impossible de créer le venv. Installez-le : sudo apt install python3-venv"
    fi
fi
PY="$VENV/bin/python"
ok "Venv : $VENV"

# ── 3. Dépendances Python ─────────────────────────────────────────────────
say "Installation des dépendances (quelques minutes la 1re fois)…"
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet -r requirements.txt || die "Échec de pip install -r requirements.txt"
ok "Dépendances installées"

if [ "$FULL" -eq 1 ]; then
    say "Installation du sous-titrage (faster-whisper)…"
    "$PY" -m pip install --quiet -r requirements-full.txt \
        || warn "faster-whisper non installé : le sous-titrage restera indisponible"
    ok "Sous-titrage prêt (modèles téléchargés au 1er usage)"
fi

# ── 4. Outils système ─────────────────────────────────────────────────────
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    warn "ffmpeg/ffprobe manquants — la conversion et l'audio ne fonctionneront pas."
    warn "Installez-les : sudo apt install ffmpeg"
else
    ok "ffmpeg présent"
fi

if ! command -v curl >/dev/null 2>&1; then
    warn "curl manquant — run.sh en a besoin pour attendre le serveur."
    warn "Installez-le : sudo apt install curl"
else
    ok "curl présent"
fi

# ── 5. Icône + entrée de menu ─────────────────────────────────────────────
# Le nom du fichier .desktop doit être IDENTIQUE au --class de run.sh :
# GNOME/Chromium associent la fenêtre à son entrée (donc à son icône) par ce
# nom. `edittinghub.desktop` (minuscules) ne matchait pas → icône générique.
APP_DIR="$PWD"
ICON_THEME_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
ICON_DIR="$ICON_THEME_DIR/scalable/apps"
DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$ICON_DIR" "$DESKTOP_DIR"
cp app/static/icon.svg "$ICON_DIR/edittinghub.svg"

# Ancienne entrée (v1.6.0) : supprimée pour éviter un doublon dans le menu.
rm -f "$DESKTOP_DIR/edittinghub.desktop"

cat > "$DESKTOP_DIR/EdittingHub.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=EdittingHub
GenericName=Studio de montage local
Comment=Conversion, sous-titrage, plans, audio et montage au rythme — 100 % offline
Exec="$APP_DIR/run.sh"
Path=$APP_DIR
Icon=$ICON_DIR/edittinghub.svg
Terminal=false
Categories=AudioVideo;Video;
Keywords=montage;video;conversion;subtitles;beats;davinci;offline;
StartupWMClass=EdittingHub
StartupNotify=true
EOF
chmod +x "$DESKTOP_DIR/EdittingHub.desktop" run.sh stop.sh main.py

command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1 || true
# Cache du thème à la RACINE de hicolor (pas dans scalable/), sinon l'icône
# ajoutée n'est pas indexée et le dock affiche une roue d'engrenage.
command -v gtk-update-icon-cache >/dev/null 2>&1 && \
    gtk-update-icon-cache -f -t "$ICON_THEME_DIR" >/dev/null 2>&1 || true
ok "Entrée de menu + icône installées : $DESKTOP_DIR/EdittingHub.desktop"

# ── 6. Vérification ───────────────────────────────────────────────────────
"$PY" -c "import fastapi, uvicorn" || die "Dépendances incomplètes — relancez ./install.sh"
"$PY" -c "import scenedetect, librosa, cv2" >/dev/null 2>&1 \
    || warn "Modules Plans/Audio partiellement installés — relancez ./install.sh"

# ── 7. Fin ────────────────────────────────────────────────────────────────
printf '\n'
ok "Installation terminée."
printf '   Lancer : ./run.sh   (ou chercher « EdittingHub » dans le menu d’applications)\n'
if [ "$FULL" -eq 0 ]; then
    printf '   Sous-titrage : ./install.sh --full\n'
fi
