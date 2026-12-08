#!/usr/bin/env bash
# EdittingHub — installation en une commande.
#
#   ./install.sh            → venv + dépendances + icône + entrée de menu
#   ./install.sh --full     → idem + sous-titrage/coupe-blancs (faster-whisper)
#   ./install.sh --no-llm   → saute le LLM local (regroupement = règles seules)
#
# Relançable sans risque : ne réinstalle que ce qui manque.
set -eu
cd "$(dirname "$(readlink -f "$0")")"

FULL=0
LLM=1
for arg in "$@"; do
    case "$arg" in
        --full) FULL=1 ;;
        --no-llm) LLM=0 ;;
        -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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

# ── 5. LLM local (regroupement sémantique des sous-titres) ────────────────
# Le mode « LLM local » a besoin de deux choses : `llama-server` (llama.cpp) et
# un petit modèle GGUF. Les deux sont posés dans ~/.local/share/edittinghub/ :
# hors dépôt (rien de lourd à publier), et l'app les trouve toute seule au
# premier usage. Sans eux le regroupement reste en mode règles — pas d'erreur,
# juste des frontières moins fines.
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/edittinghub"
MODEL_DIR="$DATA_DIR/models"
LLAMA_DIR="$DATA_DIR/llama"
MODEL_FILE="$MODEL_DIR/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"

llm_server() {
    local cand
    command -v llama-server 2>/dev/null && return 0
    for cand in "$LLAMA_DIR/llama-server" "$HOME/.local/bin/llama-server" \
                "$HOME/llama.cpp/build/bin/llama-server" \
                /etc/ajean/backends/llama.cpp-prebuilt/*/llama-server; do
        [ -x "$cand" ] && { printf '%s\n' "$cand"; return 0; }
    done
    return 1
}

llm_model() {
    "$PY" -c 'import sys
from app.services.srt_rewrite import _resolve_model
sys.exit(0 if _resolve_model() else 1)' >/dev/null 2>&1
}

install_llama_server() {
    local variant=ubuntu-x64 asset tmp
    # Build Vulkan dès qu'un pilote Vulkan est présent (GPU AMD/NVIDIA) : même
    # modèle, ~10x plus rapide. Sinon le binaire générique CPU suffit pour un 1,5 B.
    ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1' && variant=ubuntu-vulkan-x64
    asset=$(python3 - "$variant" <<'PY' || true
import json, sys, urllib.request
want = sys.argv[1]
try:
    rel = json.load(urllib.request.urlopen(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1",
        timeout=30))[0]
except Exception:
    sys.exit(0)
for a in rel.get("assets", []):
    if a["name"].startswith("llama-") and a["name"].endswith("-bin-%s.tar.gz" % want):
        print(a["browser_download_url"])
        break
PY
)
    [ -n "$asset" ] || { warn "llama.cpp : binaire Linux introuvable (GitHub)"; return 1; }
    say "llama-server ($variant, ~25 Mo)…"
    mkdir -p "$LLAMA_DIR"
    tmp=$(mktemp -d)
    if curl -sL --retry 3 -o "$tmp/llama.tgz" "$asset" \
        && tar -xzf "$tmp/llama.tgz" -C "$LLAMA_DIR" --strip-components=1; then
        rm -rf "$tmp"
    else
        rm -rf "$tmp"
        return 1
    fi
    [ -x "$LLAMA_DIR/llama-server" ] || return 1
    "$LLAMA_DIR/llama-server" --version >/dev/null 2>&1
}

install_llm_model() {
    local part="$MODEL_FILE.part" size=0
    say "Modèle Qwen2.5-1.5B-Instruct (~1,1 Go, une seule fois)…"
    mkdir -p "$MODEL_DIR"
    if ! curl -L --retry 3 -C - -o "$part" "$MODEL_URL"; then
        rm -f "$part"
        return 1
    fi
    [ -f "$part" ] && size=$(stat -c%s "$part" 2>/dev/null || echo 0)
    if [ "$size" -lt 100000000 ]; then
        rm -f "$part"
        return 1
    fi
    mv -f "$part" "$MODEL_FILE"
}

if [ "$LLM" -eq 1 ]; then
    if llm_model; then
        ok "Modèle de regroupement présent ($("$PY" -c 'from app.services.srt_rewrite import _resolve_model; print(_resolve_model())'))"
    elif install_llm_model; then
        ok "Modèle téléchargé : $MODEL_FILE"
    else
        warn "Modèle non téléchargé (hors ligne ?) — regroupement par règles uniquement"
    fi
    if llm_server >/dev/null; then
        ok "llama-server présent ($(llm_server))"
    elif install_llama_server; then
        ok "llama-server installé : $LLAMA_DIR/llama-server"
    else
        warn "llama-server non installé — regroupement par règles uniquement"
    fi
else
    ok "LLM local ignoré (--no-llm) : regroupement par règles"
fi

# ── 6. Icône + entrée de menu ─────────────────────────────────────────────
# Une seule implémentation : `run.sh --install-desktop`. Elle est aussi rejouée
# à chaque lancement de l'app, donc l'entrée reste valide même si le dépôt est
# déplacé (Exec/TryExec/Path sont régénérés avec les chemins réels).
chmod +x run.sh stop.sh main.py
./run.sh --install-desktop >/dev/null || warn "Entrée de menu non installée"
ok "Entrée de menu + icône : ${XDG_DATA_HOME:-$HOME/.local/share}/applications/EdittingHub.desktop"

# ── 7. Vérification ───────────────────────────────────────────────────────
"$PY" -c "import fastapi, uvicorn" || die "Dépendances incomplètes — relancez ./install.sh"
"$PY" -c "import scenedetect, librosa, cv2" >/dev/null 2>&1 \
    || warn "Modules Plans/Audio partiellement installés — relancez ./install.sh"

# ── 8. Fin ────────────────────────────────────────────────────────────────
printf '\n'
ok "Installation terminée."
printf '   Lancer : ./run.sh   (ou chercher « EdittingHub » dans le menu d’applications)\n'
if [ "$FULL" -eq 0 ]; then
    printf '   Sous-titrage : ./install.sh --full\n'
fi
