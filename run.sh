#!/usr/bin/env bash
# EdittingHub — lanceur unique (double-clic, menu d'applications, terminal).
#
#   ./run.sh                  → démarre le serveur et ouvre la fenêtre de l'app
#   ./run.sh --browser        → ouvre un onglet dans le navigateur par défaut
#   ./run.sh --keep-server    → ne pas arrêter le serveur à la fermeture
#   ./run.sh --install-desktop→ (ré)installe seulement l'entrée de menu
#   python3 main.py           → même chose en Python pur
#
# Le serveur FastAPI tourne en local, 100 % offline.
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PORT=8005
URL="http://127.0.0.1:$PORT"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/edittinghub"
LOG="$STATE_DIR/server.log"
PROFILE="${XDG_DATA_HOME:-$HOME/.local/share}/edittinghub/profile"

# ── Entrée de menu + icône (idempotent, rejoué à chaque lancement) ────────
# Pourquoi ici et pas seulement dans install.sh : le dépôt peut être déplacé
# ou copié, et une entrée .desktop périmée pointe vers un Exec inexistant.
# Le nom du fichier .desktop DOIT rester identique au --class de la fenêtre.
install_desktop_entry() {
    local icon_dir desktop_dir icon
    icon_dir="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
    desktop_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    icon="$icon_dir/edittinghub.svg"
    mkdir -p "$icon_dir" "$desktop_dir" 2>/dev/null || return 0
    [ -f app/static/icon.svg ] && cp -f app/static/icon.svg "$icon" 2>/dev/null
    # Ancienne entrée (minuscules) : doublon dans le menu, on la retire.
    rm -f "$desktop_dir/edittinghub.desktop" 2>/dev/null
    cat > "$desktop_dir/EdittingHub.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=EdittingHub
GenericName=Studio de montage local
Comment=Conversion, sous-titrage, plans, audio et montage au rythme — 100 % offline
Exec="$PWD/run.sh"
TryExec=$PWD/run.sh
Path=$PWD
Icon=$icon
Terminal=false
Categories=AudioVideo;Video;
Keywords=montage;video;conversion;subtitles;beats;davinci;offline;
StartupWMClass=EdittingHub
StartupNotify=true
EOF
    chmod +x "$desktop_dir/EdittingHub.desktop" "$PWD/run.sh" "$PWD/stop.sh" 2>/dev/null
    command -v update-desktop-database >/dev/null 2>&1 && \
        update-desktop-database "$desktop_dir" >/dev/null 2>&1
    # Cache d'icônes à la RACINE du thème (pas dans scalable/), sinon l'icône
    # n'est pas indexée et le dock affiche une roue d'engrenage.
    command -v gtk-update-icon-cache >/dev/null 2>&1 && \
        gtk-update-icon-cache -f -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" \
            >/dev/null 2>&1
    return 0
}

KEEP_SERVER=0
case " $* " in *" --keep-server "*) KEEP_SERVER=1 ;; esac

if [ "${1:-}" = "--install-desktop" ]; then
    install_desktop_entry
    echo "Entrée de menu : ${XDG_DATA_HOME:-$HOME/.local/share}/applications/EdittingHub.desktop"
    exit 0
fi

# Interpréteur : venv du projet (install.sh), ancien venv perso, puis système.
PY=""
for cand in "./.venv/bin/python" "$HOME/.venvs/edittinghub/bin/python"; do
    if [ -x "$cand" ]; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
    PY="$(command -v python3 || true)"
fi
if [ -z "$PY" ]; then
    echo "Python 3 est introuvable. Lancez ./install.sh" >&2
    exit 1
fi

ping_ok() { curl -sf --max-time 1 "$URL/api/ping" >/dev/null 2>&1; }

# ── Démarrage du serveur si ce n'est pas déjà fait ────────────────────────
STARTED_SERVER=0
if ! ping_ok; then
    mkdir -p "$STATE_DIR"
    setsid nohup "$PY" -m uvicorn app.server:app \
        --host 127.0.0.1 --port "$PORT" \
        --log-level warning > "$LOG" 2>&1 < /dev/null &
    disown 2>/dev/null || true
    STARTED_SERVER=1

    # Attend que le serveur réponde réellement (max ~20 s) avant d'ouvrir
    for _ in $(seq 1 40); do
        ping_ok && break
        sleep 0.5
    done

    if ! ping_ok; then
        echo "Le serveur n'a pas démarré. Voir $LOG" >&2
        echo "Test manuel : \"$PY\" -m uvicorn app.server:app --port $PORT" >&2
        # Cas fréquent : dépendances manquantes après un simple git clone.
        grep -qi "no module named" "$LOG" 2>/dev/null && \
            echo "Dépendances manquantes ? Lancez ./install.sh" >&2
        exit 1
    fi
fi

install_desktop_entry

# ── Ouverture de l'interface ──────────────────────────────────────────────
if [ "${1:-}" = "--browser" ]; then
    xdg-open "$URL" >/dev/null 2>&1 &
    disown 2>/dev/null || true
    exit 0
fi

# Fenêtre autonome (Chromium/Electron-like) : pas de barre d'adresse, icône et
# entrée propres dans la barre des tâches. Repli : navigateur par défaut.
mkdir -p "$PROFILE"
BROWSER_BIN=""
for browser in brave-browser brave chromium chromium-browser google-chrome \
               google-chrome-stable microsoft-edge vivaldi; do
    if command -v "$browser" >/dev/null 2>&1; then BROWSER_BIN="$browser"; break; fi
done

# À la fermeture de la fenêtre : on arrête le serveur qu'on a démarré nous-même
# (comportement d'une app normale). `--keep-server` conserve le serveur.
stop_server_if_ours() {
    [ "$STARTED_SERVER" = "1" ] || return 0
    [ "${KEEP_SERVER:-0}" = "1" ] && return 0
    "$PWD/stop.sh" >/dev/null 2>&1 || true
}

if [ -n "$BROWSER_BIN" ]; then
    "$BROWSER_BIN" --app="$URL" --class=EdittingHub \
        --user-data-dir="$PROFILE" --window-size=1360,900 \
        --no-first-run --no-default-browser-check \
        >/dev/null 2>&1
    stop_server_if_ours
    exit 0
fi

# Repli sans navigateur Chromium : on ne peut pas savoir quand la fenêtre se
# ferme, donc le serveur reste (arrêt manuel via ./stop.sh).
if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
    disown 2>/dev/null || true
else
    echo "Ouvrez $URL dans votre navigateur."
fi
