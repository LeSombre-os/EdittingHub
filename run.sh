#!/usr/bin/env bash
# EdittingHub — lanceur unique (double-clic, menu d'applications, terminal).
#
#   ./run.sh              → démarre le serveur et ouvre la fenêtre de l'app
#   ./run.sh --browser    → ouvre un onglet dans le navigateur par défaut
#   python3 main.py       → même chose en Python pur
#
# Le serveur FastAPI tourne en local, 100 % offline.
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PORT=8005
URL="http://127.0.0.1:$PORT"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/edittinghub"
LOG="$STATE_DIR/server.log"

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
if ! ping_ok; then
    mkdir -p "$STATE_DIR"
    setsid nohup "$PY" -m uvicorn app.server:app \
        --host 127.0.0.1 --port "$PORT" \
        --log-level warning > "$LOG" 2>&1 < /dev/null &
    disown 2>/dev/null || true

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

# ── Ouverture de l'interface ──────────────────────────────────────────────
if [ "${1:-}" = "--browser" ]; then
    xdg-open "$URL" >/dev/null 2>&1 &
    disown 2>/dev/null || true
    exit 0
fi

# Fenêtre autonome (Chromium/Electron-like) : pas de barre d'adresse, icône et
# entrée propres dans la barre des tâches. Repli : navigateur par défaut.
PROFILE="${XDG_DATA_HOME:-$HOME/.local/share}/edittinghub/profile"
mkdir -p "$PROFILE"
for browser in brave-browser brave chromium chromium-browser google-chrome \
               google-chrome-stable microsoft-edge vivaldi; do
    if command -v "$browser" >/dev/null 2>&1; then
        "$browser" --app="$URL" --class=EdittingHub \
            --user-data-dir="$PROFILE" --window-size=1360,900 \
            --no-first-run --no-default-browser-check \
            >/dev/null 2>&1 &
        disown 2>/dev/null || true
        exit 0
    fi
done

if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
    disown 2>/dev/null || true
else
    echo "Ouvrez $URL dans votre navigateur."
fi
