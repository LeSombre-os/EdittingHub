# EdittingHub — AGENTS.md

## Vue d'ensemble
Hub local 100% offline (aucun cloud, aucune télémétrie) regroupant des outils de
montage vidéo existants et de nouveaux modules de traitement local, sous forme
d'une app web locale (FastAPI backend + interface statique).

## Architecture
```
EdittingHub/
├── LICENSE                   # MIT (Copyright 2026 lesombre)
├── install.sh                # Installation 1 commande : venv, deps, icône, menu, LLM local
├── run.sh                    # Lanceur : serveur + fenêtre d'app (Chromium --app)
├── stop.sh                   # Arrêt propre (évite le pkill qui tue le shell)
├── main.py                   # Point d'entrée Python (délègue à run.sh)
├── tests/smoke.py            # Tests de fumée (DaVinci, FCPXML, exports, rythme)
├── tests/test_srt_rewrite.py # Tests du moteur de réécriture SRT (règles + LLM, hors ligne)
├── tests/smoke.py --api      # + tests HTTP (serveur sur 8005)
├── requirements.txt          # Dépendances de base
├── requirements-full.txt     # + faster-whisper (sous-titrage / coupe blancs / ScriptCheck)
├── vendor/                   # Scripts embarqués (dépôt autonome)
│   ├── convert.py            # Conversion Resolve (DNxHR) / Export (MP4)
│   └── transcrire.py         # Sous-titrage faster-whisper (CPU/GPU)
├── app/
│   ├── config.py             # Configuration : chemins, constantes, vérif outils
│   ├── utils.py              # Utilitaires : timecode, formatage, parsing
│   ├── server.py             # Application FastAPI + routes API (v1.8.0)
│   ├── davinci.py            # Script marqueurs Resolve + installation menu Scripts
│   ├── fcpxml.py             # FCPXML 1.9 (marqueurs beats, découpe de plans, montage rythme)
│   ├── media.py              # ffprobe : durée, codecs, dimensions
│   ├── procs.py              # Sous-processus + killpg (annulation réelle)
│   ├── estimates.py          # Estimations de durée calibrées (ajouté : autotrim, scriptcheck)
│   ├── errors.py             # Exceptions métier (JobCancelled)
│   ├── runtime.py            # Budget threads, priorité nice, sondes CPU/GPU, système_snapshot() mémoïsé 1 s
│   ├── cache.py              # Cache disque des analyses coûteuses
│   ├── services/
│   │   ├── asr.py            # Transcription Whisper partagée (autotrim + ScriptCheck, worker dédié)
│   │   ├── convert.py        # Hub Conversion  → subprocess vers vendor/convert.py
│   │   ├── scriptcheck.py    # Hub ScriptCheck → ASR vs script de référence (difflib)
│   │   ├── subtitles.py      # Hub Sous-titrage → subprocess vers vendor/transcrire.py
│   │   ├── scene_detect.py   # Découpage plans → PySceneDetect (scenedetect 0.7.x)
│   │   ├── audio_beats.py    # Analyse audio → Librosa 1.0 (enveloppe fine partagée, vectorisée)
│   │   ├── rhythm.py         # Montage au rythme → coupes séquentielles, plan, exports
│   │   └── srt_rewrite.py    # Réécriture SRT : règles déterministes + regroupement LLM local
│   └── static/
│       ├── index.html        # Interface web (CSS inline + Vanilla JS, 0 CDN) (v1.6)
│       └── icon.svg          # Icône du projet (en-tête web, favicon, menu apps)
```

## Installation & démarrage
```bash
cd EdittingHub
./install.sh          # venv .venv + deps + icône + menu + LLM local (idempotent)
./install.sh --full   # + faster-whisper (sous-titrage / coupe blancs / ScriptCheck)
./install.sh --no-llm # sans llama-server ni modèle : regroupement par règles seules
./run.sh              # serveur + fenêtre d'app (--browser pour un onglet)
```

**LLM local automatique (v1.8)** : `install.sh` pose `llama-server` (build
Vulkan si `libvulkan.so.1` est présent, sinon CPU générique) dans
`~/.local/share/edittinghub/llama/` et Qwen2.5-1.5B-Instruct Q4_K_M (~1,1 Go)
dans `~/.local/share/edittinghub/models/`. `app/server.py::_find_llama_server`
et `srt_rewrite._MODEL_DIRS` cherchent ces dossiers (le dossier géré par l'app
est **prioritaire** sur un GGUF quelconque de `~/Téléchargements`).
→ le serveur écoute sur http://127.0.0.1:8005 (127.0.0.1 uniquement).

`run.sh` ouvre une **fenêtre d'application** via le mode `--app` de
Chromium/Brave (profil isolé dans `~/.local/share/edittinghub/profile`,
`--class=EdittingHub` pour que l'entrée de menu et l'icône correspondent).
Repli : `xdg-open`. Log serveur : `~/.local/state/edittinghub/server.log`.

**App « normale » (v1.7)** : `install_desktop_entry()` vit dans `run.sh` et est
rejouée à **chaque lancement** (icône + `EdittingHub.desktop` avec `Exec`,
`TryExec`, `Path` et `Icon` absolus régénérés) → le dépôt peut être déplacé,
l'entrée reste valide. `install.sh` ne fait qu'appeler
`./run.sh --install-desktop` (une seule implémentation, plus de duplication du
template `.desktop`). Fermer la fenêtre arrête le serveur démarré par ce
lancement (`--keep-server` pour l'éviter), et `llama-server` meurt avec l'app
(`PR_SET_PDEATHSIG`).
Le dépôt est autonome : `app/config.py` pointe sur `vendor/convert.py` et
`vendor/transcrire.py` (surcharge possible par `EDITTINGHUB_CONVERT_SCRIPT` /
`EDITTINGHUB_SUBTITLES_SCRIPT`). `EDITTINGHUB_WORKSPACE` n'existe plus.

## Modules

### 1. Hub de Conversion
- Wrappe `vendor/convert.py` par subprocess (`python3 vendor/convert.py`)
- Paramètres : target (resolve/export), preset (lb/sq/hq), keep_4k, force, jobs
- Sortie : `CONVERTIS/` (Resolve) ou `EXPORT/` (mp4)
- Le terme « TikTok » a été retiré du produit en v1.6 : la cible s'appelle
  **export** partout (API, UI, dossiers). Ne pas le réintroduire.

### 2. Hub de Sous-titrage
- Wrappe `vendor/transcrire.py` par subprocess
- Utilise le venv du projet `.venv` (faster-whisper), repli `~/.venvs/resolvesubs`
  puis python3 système (sans whisper → module indisponible)
- Paramètres : language, model, device, offset, mode, music, prompt
- Sortie : `SOUS_TITRES/<nom>.srt`
- **Post-traitement** (`app/services/srt_rewrite.py`, v1.7–1.8) : à la fin du job,
  tout le lot de `.srt` est réécrit en une passe (`rewrite_batch`) :
  1–2 mots par bloc regroupés par lien grammatical, ponctuation supprimée
  (apostrophes contractées gardées), `max_chars` 18 par défaut, timecodes
  recalculés **continus** (fin d'un bloc = début du suivant), fidélité stricte,
  gros mots → `*****`. Deux modes : `rules` (déterministe, défaut) et `llm`
  (frontières proposées par un petit modèle local). Le LLM ne décide **que**
  des frontières ; toute réponse invalide → repli règles. `POST
  /api/subtitles/rewrite` réécrit des SRT existants sans retranscrire,
  `GET /api/subtitles/rewrite/preview` sert l'aperçu avant/après de l'UI.
  Original sauvegardé en `<nom>.orig.srt` (jamais écrasé, sert de source aux
  passages suivants → idempotent).
- **Contrat LLM (v1.8)** : le modèle doit **recopier** les mots en insérant
  « / » (`la maison / est / grande`). Validation : la suite de mots repliée
  (minuscules, sans accents) doit être identique à l'entrée, sinon rejet ;
  un groupe > `max_words` est raboté par `group_words`. Pas de JSON, pas
  d'indices : les petits modèles y échouent. Testé : Qwen2.5-1.5B OK
  (1 rejet sur 5 phrases, le reste fidèle), Qwen2.5-3B et LFM3-Omni-2B rejetés.

### 3. Découpage Automatique de Plans
- Utilise `scenedetect` (PySceneDetect) directement (pas de subprocess)
- API 0.7.x : `AVAILABLE_BACKENDS['opencv']` pour ouvrir la vidéo
- Export : EDL (CMX 3600), XML (FCPXML), CSV

### 4. Analyseur de Beats Audio
- Utilise `librosa` directement (pas de subprocess)
- Extraction d'onsets → classification 3 rangs par percentile d'énergie
- Filtre des rangs côté serveur (`ranks: list[int]`) et côté UI (cases 1/2/3)
- Export : CSV, EDL (markers M), FCPXML, script Python DaVinci

### 5. Montage au Rythme (auto-cut beats)
- Nouveau moteur `app/services/rhythm.py` : `selected_beats`, `cut_points`, `build_cut_plan` (min/max, subdivisions, bouclage, `video_start`, troncature), `export_rhythm_edl/csv`, `export_rhythm`, `probe_sources`.
- `app/fcpxml.py` : helper `_append_cut_clips` + `rhythm_document` (vidéo + musique liée `lane="-1"`, option `include_audio`).
- Serveur : `RhythmScanRequest`, `RhythmRequest`, `RhythmExportRequest`, `_rhythm_sources`, `_run_rhythm_job`, routes `POST /api/rhythm/scan`, `/api/rhythm/start`, `/api/rhythm/export`.
- UI : 5e onglet `panel-rhythm`, CSS `--rhy`, sources vidéo/musique + explorateur intégré, réglages min/max/fps/départ, rangs 1/2, bouclage, musique, boutons Vérifier/Générer/Arrêter, stats + table + exports.
- Export FCPXML : plans vidéo + musique sur piste liée (`lane="-1"`), importable par Resolve.
- 100 % local, aucune inférence LLM, aucun upload.

### 6. Marqueurs DaVinci Resolve (`app/davinci.py`)
- **L'import FCPXML/EDL ne restitue PAS les marqueurs dans Resolve Free Linux.**
  Ne pas promettre le contraire : c'est une limite de l'importeur, pas de l'export.
- Voie fiable = API Python **interne** (`resolve` fourni par la console / le menu
  *Workspace → Scripts*). Le scripting externe renvoie `resolve = None` ici.
- `build_script()` génère un `.py` **autonome** (marqueurs embarqués, encodage
  compact `t|rang|nom` sur **une seule ligne**).
- `install_script()` écrit le fichier dans
  `~/.local/share/DaVinciResolve/Fusion/Scripts/Utility/EdittingHub_Beat_Markers.py`.
  Resolve n'énumère ce dossier qu'au démarrage → **redémarrage la 1re fois**,
  puis le fichier est relu à chaque clic (pas besoin de redémarrer).
- Endpoint : `POST /api/audio/davinci/install` (`job_id`, `fps`, `ranks`, `file_index`).

### 7. Coupe des blancs et hésitations (`app/services/autotrim.py`)
- Détecte les silences (librosa split, top_db=35) et les hésitations
  (« euh… », « hmm… », « um… ») via faster-whisper/Whisper (GPU si venv
  ROCm, sinon CPU).
- Fusionne les plages à supprimer, garde ~100 ms de respiration aux bords.
- Produit un fichier réel (`<nom>_trimmed.mp4/.wav`) à côté du rush — pas
  une timeline.
- Job `autotrim`, statut en temps réel + barre de suivi globale, matériel CPU
  (silences) + GPU/CPU (Whisper).
- Routes : `POST /api/autotrim/scan`, `POST /api/autotrim/start`.

### 8. ScriptCheck (`app/services/scriptcheck.py`)
- Compare un script de travail (texte de référence) à ce qui est réellement dit
  dans le rush (ASR via `app.services.asr`).
- Rapport : couverture %, mots du script / dits, écarts d'ordre (difflib),
  verdict (OK / Partiel / Divergence importante).
- Rejette 400 si pas de piste audio ou script vide.
- Routes : `POST /api/scriptcheck/scan`, `POST /api/scriptcheck/start`.
- Matériel : CPU (silences/ASR) ou GPU (Whisper ROCm) selon `device`.

### Infrastructure (v1.5)
- `app/runtime.py` : budget de threads BLAS (THREAD_BUDGET, env EDITTINGHUB_THREADS),
  priorité `nice` pour les sous-processus (EDITTINGHUB_NICE), sondes CPU/GPU
  AMD via sysfs (probes gpu_busy_percent), mémoire, charge.
  `system_snapshot(ttl=1.0)` est maintenant mémoïsée 1 seconde : `/api/system`,
  `/api/jobs` (900 ms) et le ping (10 s) ne relisent plus /proc + /sys en
  boucle pour rien.
- `app/cache.py` : cache disque des analyses coûteuses (`outputs/cache/audio`,
  `scenes`) — clé = chemin+taille+mtime+paramètres, invalidation automatique.
- `GET /api/jobs` : suivi global de tous les jobs (tous onglets), consommé par
  la barre collante `#taskDock` de l'interface (matériel CPU/GPU/CPU+GPU, ETA).
- Sous-titrage : interpréteur GPU (venv ROCm `tts-rocm`) automatique selon
  `device`, propagation de `error` au frontend, repli automatique musique si VAD
  ne trouve rien, `_check_backend` corrigé (importlib.util explicite).
- Barre de suivi + chips matériel (`hwchip`, `hwbar`) dans chaque onglet.
- FCPXML : plan nul ignoré (lève le crash à l'import sous Resolve).
- Beats : enveloppe fine d'attaque calculée **une seule fois** par analyse
  (`_fine_envelope`) et réutilisée par le recalage, le filtre des faux onsets
  et les marqueurs ; ratio d'attaque vectorisé (`_rolling_median` /
  `_forward_max`) au lieu d'une boucle Python sur ~240 000 trames ; `plp`
  retiré (résultat jeté). Analyse ~4 min en ~2,5 s (librosa).
- Autotrim : rendu en **une seule passe ffmpeg** (`select`/`aselect` +
  `setpts`) au lieu d'un encodage libx264 par segment + concaténation MPEG-TS.
  L'ancien `-movflags +faststart` sur du mpegts était invalide. L'audio est
  rendu depuis la **source** (pas la copie 16 kHz mono) : qualité préservée.
- `app/services/asr.py` : transcription partagée (autotrim + ScriptCheck).
  Le worker tourne en sous-processus (torch ROCm + faster-whisper dans le même
  processus = crash natif). CPU lit le WAV en numpy pour éviter PyAV
  (version `resolvesubs` incompatible avec `decode_audio(..., metadata_errors=)`).
  Fichier worker unique par job (pas de collision pid-only). Annulation tue le
  groupe de processus.
- `estimates.DEFAULTS`/`OVERHEAD` : ajout des clés `autotrim` et
  `scriptcheck` (gpu/cpu) avec overhead par fichier.
- `MODULE_HW` : doublon retiré (la seconde copie mettait `scriptcheck: cpu/gpu`,
  label matériel invalide). `davinci_install` retourne maintenant le payload
  complet (`markers`, `path`, `menu_label`, `restart_needed`, `resolve_running`,
  `fps`, `file_index`, `source`) — l'UI ne plante plus en lisant `info.restart_needed`.
- `autotrim_scan` : plus d'estimation `convert` détournée ; `estimates.estimate("autotrim", …)`
  directe, rejet 400 si pas de piste audio.
- ScriptCheck : worker `.py` unique par job, `device` honoré (GPU/CPU),
  support annulation, timeout, normalisation accents conservés (`\w` Unicode).

### Pièges nouveaux
- `app/static/index.html` : tout `$('id')` doit exister ; la valeur renvoyée par
  `JOB_LABEL` doit toujours être définie (utiliser `job.module` côté frontend).
- Les bandeaux matériel sont remplis par `/api/system` (GPU via sysfs AMD) — pas
  de rocm-smi requis.
- CSS inline via variables `--bg`, `--card`, `--acc`, etc.
- Vanilla JS, pas de framework (React/Vue)
- Backend : FastAPI + uvicorn (threadpool pour les jobs background)
- Jobs asynchrones : thread + dict en mémoire (`JOBS`)
- Annulation propre via `threading.Event`
- Tous les modules lourds (scènes, audio, rythme, autotrim, scriptcheck,
  conversion, sous-titrage) claiment désormais un créneau `_claim_slot` pour
  la mise en attente quand `MAX_HEAVY_JOBS` est atteint.

## Tests rapides
```bash
curl http://127.0.0.1:8005/api/ping
curl http://127.0.0.1:8005/api/config
curl "http://127.0.0.1:8005/api/ls?path=/media"

# Analyse audio réelle (133 beats sur fragment-trailer.mp4)
curl -X POST http://127.0.0.1:8005/api/audio/analyze \
     -H 'Content-Type: application/json' \
     -d '{"paths":["/media/lesombre/2A14-B525/SSD_E/Opencode/_externes/test_vidéo/fragment-trailer.mp4"]}'

# Exports (rangs 1+2 = 101 marqueurs)
curl -X POST http://127.0.0.1:8005/api/audio/export \
     -H 'Content-Type: application/json' \
     -d '{"job_id":1,"fmt":"davinci_script","fps":24,"ranks":[1,2]}'

# Installation dans le menu Scripts de Resolve
curl -X POST http://127.0.0.1:8005/api/audio/davinci/install \
     -H 'Content-Type: application/json' \
     -d '{"job_id":1,"fps":24,"ranks":[1,2]}'
```

Tests de fumée (à lancer après toute modif backend) :

```bash
.venv/bin/python tests/smoke.py        # unitaire, < 1 s
.venv/bin/python tests/smoke.py --api  # + HTTP (serveur sur 8005)
.venv/bin/python tests/test_srt_rewrite.py   # moteur de réécriture SRT (15 tests, hors ligne)
# venv système si le dépôt est en exFAT : ~/.venvs/edittinghub/bin/python
# fixture vidéo optionnelle : EH_TEST_VIDEO=/chemin/rush.mp4 (sinon test ignoré)
```

Vérifier un script généré sans Resolve :

```bash
python3 -m py_compile ~/.local/share/DaVinciResolve/Fusion/Scripts/Utility/EdittingHub_Beat_Markers.py
grep -n '^[[:space:]]\+[^#]' <fichier>.py   # doit être vide (aucune ligne indentée)
```

## Vérifications avant de livrer une modif UI

1. **IDs uniques** : `grep -c 'id="browser"' app/static/index.html` doit renvoyer 0
   (un conteneur par onglet : `browser-conv`, `browser-sub`, `browser-scene`,
   `browser-audio`, `browser-rhythm`).
2. **Syntaxe JS** : extraire le `<script>` et `node --check`.
3. **Cohérence** : chaque `$('id')` doit exister ; chaque handler `onclick=` doit
   être défini **et** exporté via `Object.assign(window, …)` ; chaque clé
   `t.<x>` du frontend doit exister dans `tools` de `/api/config`
   (attention : `subtitles_script`, pas `subtitle_script`).
4. **Clics réels** : les onglets doivent avoir un `addEventListener('click', …)`
   — un `onclick` inline absent = onglets morts. Test headless possible :
   copier `index.html` en `app/static/__test_*.html` avec un script de test,
   puis `brave-browser --headless --dump-dom http://127.0.0.1:8005/static/__test_*.html`
   (le serveur ne monte que `/static`), et supprimer le fichier ensuite.
5. **E2E backend** : scan conversion + scan sous-titrage, job scènes + exports
   EDL/XML/CSV, job audio + exports CSV/EDL/XML/`davinci_script`, job rythme
   (scan + start + exports FCPXML/EDL/CSV), puis
   `POST /api/audio/davinci/install` → vérifier que le `.py` écrit dans
   `Fusion/Scripts/Utility/` passe `python3 -m py_compile` et ne contient
   aucune ligne indentée.

## Pièges connus
- `subtitles.py` parse la sortie de `transcrire.py` : la ligne réelle est
  « Terminé en 0:03 : 1 **transcrits**, 0 déjà OK, 0 échecs. » (regex alignée sur
  ce texte exact).
- Un trailer purement instrumental fait échouer le sous-titrage avec
  « aucune parole détectée » : comportement normal, relancer en mode musique.
- `run.sh` attend que `/api/ping` réponde (max 20 s) avant d'ouvrir la fenêtre ;
  ne pas revenir à un `sleep` fixe.
- `pkill -f "…/profile"` peut tuer le shell appelant (le motif est dans sa propre
  ligne de commande) : utiliser un motif crocheté, ex. `[p]rofile`.
- **Le nom du fichier `.desktop` doit être identique au `--class` de `run.sh`**
  (`EdittingHub` ↔ `EdittingHub.desktop`). GNOME/Chromium associent la fenêtre à
  son entrée (donc à son icône) par ce nom ; `edittinghub.desktop` en minuscules
  ne matchait pas → roue d'engrenage générique.
- **Cache d'icônes** : `gtk-update-icon-cache -f -t` se lance sur la **racine**
  du thème (`…/icons/hicolor`), jamais sur `…/hicolor/scalable` : sinon l'icône
  ajoutée n'est pas indexée (même symptôme de roue crantée).
- L'entrée générée utilise un `Icon=` **absolu** (chemin du SVG installé) pour
  ne dépendre ni du cache ni de la résolution de thème. Le SVG est aussi copié
  dans `hicolor/scalable/apps/edittinghub.svg` pour les autres consommateurs.
- Le logo est un seul fichier : `app/static/icon.svg` (favicon + en-tête UI +
  icône de fenêtre + icône de menu). `Pixbuf`/`librsvg` le rend correctement à
  toutes les tailles (vérifié 128 et 256 px).
- **Le workspace vit sur exFAT** (`/media/lesombre/2A14-B525`) : `python3 -m venv`
  y échoue (`Operation not permitted: 'lib' -> '.venv/lib64'`, pas de lien
  symbolique). `install.sh` bascule alors sur `~/.venvs/edittinghub`, et
  `run.sh` + `app/config.py` cherchent **les deux**. Ne jamais coder en dur un
  seul chemin de venv.
- **Ne jamais importer `DaVinciResolveScript` / charger `fusionscript.so` dans un
  script exécuté *dans* Resolve** : double chargement → `SIGSEGV` (Signal 11).
  Le script généré réutilise `resolve` via `globals()` → `bmd` → `sys.modules['fusionscript']`.
- **`Timeline.AddMarker()` attend un numéro de frame entier**, jamais un timecode
  (`int(seconds * fps + 0.5)`). Un type non entier = crash.
- Chaque instruction du script généré doit tenir sur **une seule ligne** (pas de
  bloc indenté) pour rester valide si la console exécute le collage ligne à ligne.
- Les `print()` du script sont forcés en ASCII (`encode('ascii','replace')`) :
  la console Resolve n'est pas garantie UTF-8.
- **Ne pas toucher à `config.dat` / `.config.data`** de Resolve (surtout GPU) :
  Resolve réécrit ces fichiers à sa fermeture. Le mode scripting reste à `1`
  (console + menu Scripts fonctionnent sans mode externe).
- `pkill -f "uvicorn app.server:app"` tue aussi le shell qui contient la commande :
  utiliser `./stop.sh` (prévu pour ça) ou un motif `[u]vicorn`.
- **Réécriture SRT** : `.orig.srt` est la source dès qu'il existe (idempotence).
  Pour repartir du Whisper brut, supprimer `<stem>.orig.srt` puis relancer la
  transcription.
- **Le mode LLM ne doit jamais décider du texte** : il recopie les mots avec
  des « / », et la réponse est acceptée seulement si la suite de mots repliée
  est identique (sinon repli règles). Ne pas revenir à un contrat « indices » ou
  « longueurs de groupes » : Qwen 1.5B/3B et LFM3 y échouent. Une réponse sans
  aucun regroupement est refusée (pire que les règles). Tester un nouveau modèle
  avec `llm_group_words(split_words("…"))` avant de promettre quoi que ce soit.
- **Tuer `llama-server` sans se tuer soi-même** : `pkill -f "llama-server"` matche
  la ligne de commande du shell appelant (il contient le motif) → `pkill -x
  llama-server` (nom exact) ou `./stop.sh`.
- `llama-server` est lancé **à la demande** en mode LLM et meurt avec l'app
  (`PR_SET_PDEATHSIG`) : pas d'orphelin qui tient la VRAM. Ne pas le tuer avec
  `pkill -f "llama-server"` (le motif est dans la ligne de commande du shell) :
  `./stop.sh` s'en occupe via l'app.

## Nouveautés (v1.2.0)
- **Annulation réelle** : chaque job de conversion/sous-titrage tue le groupe
  de processus (SIGTERM → SIGKILL via `killpg`) incluant les enfants
  (ffmpeg/whisper). Le bouton « Arrêt » coupe les processus au fond, pas
  seulement le parent. Voir `app/procs.py` / `server.py`.
- **Sélecteur natif** : les boutons « Parcourir » ouvrent `zenity --file-selection`
  (séparateur `\n`, filtres par extension, dossier multiple). Si zenity ou
  l'affichage manque, bascule automatiquement sur l'explorateur intégré.
- **Estimations calibrées** : ratios `s de traitement / s de média` par module
  (convert `target:preset`, subtitles `model:device`, scenes `dsN`, audio),
  lissés par moyenne pondérée 0.5 et stockés dans `outputs/estimates.json`.
  L'UI affiche la durée estimée avant le lancement et l'ETA en direct.
- **Export ZIP (batch)** : détection/scène/audio sur plusieurs fichiers → ZIP
  contenant les exports (EDL/XML/CSV ou XML/CSV/EDL selon le format choisi).
- **FCPXML 1.9 correct** : structure `library > event > project > sequence > spine > asset-clip > marker`
  (pas de markers directs sur la séquence, asset avec `media-rep` + `src`).
  Importable par DaVinci Resolve (testé : 22 plans, 133 beats sur 2 fichiers).
- **Interface mise à jour** : durée estimée, ETA live, boutons « Dossier » et
  « Parcourir » natifs par onglet, arrêt « Traitement interrompu », exports
  ZIP par lot, fichiers sélectionnables parmi le lot.

## Nouveautés (v1.3.0)
- **Marqueurs DaVinci fiables** : bouton **⚡ Envoyer à DaVinci** → écrit
  `EdittingHub_Beat_Markers.py` dans `Fusion/Scripts/Utility/`, puis
  *Workspace → Scripts → EdittingHub Beat Markers*. Remplace la voie
  « terminal externe » qui renvoyait `resolve = None`.
- **Script durci** : zéro import, frames entiers, une instruction par ligne,
  sorties ASCII, `CLEAR_FIRST` optionnel. Fini les `SIGSEGV` de la console.
- **Téléchargement du `.py`** conservé (méthode console / installation manuelle).
- **Aide intégrée réécrite** en français : les 2 méthodes, le résultat attendu,
  les 4 erreurs courantes et leur solution.
- **README complet** (installation, modules, API, architecture, dépannage, limites).
- **Nettoyage UI** : suppression du texte d'aide dupliqué et des libellés
  parasites (`(CancellationToken)`, `showDavinciRunHelp`).

## Nouveautés (v1.4.0)
- **Module Montage au rythme (auto-cut beats)** : 5e onglet UI, découpe
  séquentielle de la vidéo sur les beats (rangs 1/2), plans min/max, bouclage
  optionnel, départ vidéo, exports FCPXML (piste musique liée `lane="-1"`),
  EDL (4 timecodes), CSV.
- **API rythme** : `/api/rhythm/scan` (vérification sources), `/api/rhythm/start`
  (job analyse + plan), `/api/rhythm/export` (FCPXML/EDL/CSV).
- **Moteur `rhythm.py`** : sélection beats par rangs, points de coupe, plan de
  montage complet (bouclage, troncature, stats), exports.
- **FCPXML étendu** : `rhythm_document()` avec musique sur piste liée,
  `_append_cut_clips()` factorisé.
- **Tests** : `test_rhythm()` + `test_api_rhythm()` (scan, start, exports, erreurs
  400/404), 76 tests totaux (`--api`).
- **UI** : onglet `rhythm`, variables CSS `--rhy/--rhy2`, explorateur natif,
  cases rangs 1/2 (3 décoché), bouton boucle, piste musique optionnelle.
- **Version** : 1.4.0 (serveur + footer UI).

## Nouveautés (v1.5.0)
- **Module ScriptCheck** : 7e onglet, comparaison ASR vs script de référence,
  rapport de couverture %, rejette si pas d'audio ou script vide.
- **Optimisation autotrim** : rendu en une passe ffmpeg (`select`/`aselect`),
  audio depuis la source (qualité préservée), ASR honore `device` (GPU/CPU),
  liste de fillers restreinte (plus de mots-outils), worker ASR partagé
  (`app/services/asr.py`), fichier worker unique par job.
- **Optimisation beats** : enveloppe fine partagée, ratio d'attaque vectorisé,
  `plp` retiré. Analyse ~4 min en ~2,5 s.
- **Sondes système** : `system_snapshot()` mémoïsée 1 s (moins de lectures
  /proc /sys), sonde GPU Whisper lancée en arrière-plan au démarrage.
- **Corrections** : `davinci_install` retourne le payload complet (plus de `null`
  → TypeError côté UI), doublon `MODULE_HW` retiré, `autotrim_scan` estimation
  directe, `scenes`/`audio`/`rhythm` claiment un créneau de job, version
  bumpée à 1.5.0 (serveur + footer UI).
- **Tests** : +23 tests API (convert/autotrim/scriptcheck scans, davinci_install
  payload + script compile + zéro ligne indentée), 115 tests totaux (`--api`).

## Nouveautés (v1.6.0)
- **Lancement comme une application** : `run.sh` ouvre une fenêtre autonome
  (`--app`) au lieu d'un onglet, avec profil isolé et `--class=EdittingHub`
  (icône + entrée de menu correctes). `--browser` force l'onglet.
- **`install.sh`** : installation en une commande (venv `.venv`, dépendances,
  icône dans `hicolor`, `.desktop` généré avec chemins absolus,
  `update-desktop-database`). Idempotent. `--full` ajoute faster-whisper.
- **Logo / icône de menu** : entrée renommée `EdittingHub.desktop` (identique au
  `--class`), `Icon=` absolu vers `hicolor/scalable/apps/edittinghub.svg`, cache
  d'icônes régénéré à la racine du thème. Corrige la roue crantée générique
  affichée par le dock.
- **Dépôt autonome** : `vendor/convert.py` et `vendor/transcrire.py` embarqués
  (plus de dépendance à `../ResolveConvert` / `../ResolveSubs`,
  `EDITTINGHUB_WORKSPACE` supprimé). Le worker `gpu_worker.py` de ResolveSubs
  n'était importé par personne : supprimé plutôt que copié.
- **Licence MIT** (`LICENSE`, copyright 2026 lesombre), section « Licence » du
  README mise à jour.
- **« TikTok » → « Export »** : cible API `export`, dossier `EXPORT/`,
  ratios d'estimation `export:*`, libellé UI « 📤 Export ». Aucune occurrence
  du mot dans le produit.
- **`main.py`** réduit à une délégation à `run.sh` (une seule logique de
  démarrage).
- **Version** : 1.6.0 (serveur + footer UI).

## Nouveautés (v1.7.0)
- **App normale, permanente** : l'entrée de menu + l'icône sont (ré)écrites par
  `run.sh` à chaque lancement (`--install-desktop`), donc une entrée ne peut
  plus pointer vers un `Exec` disparu après un déplacement du dépôt. Fermer la
  fenêtre arrête le serveur lancé par ce lancement (`--keep-server` pour
  garder). `install.sh` délègue au même code (plus de template dupliqué).
- **Réécriture SRT** (`app/services/srt_rewrite.py`) : post-traitement
  automatique de **tout le lot** à la fin du job de sous-titrage. 1–2 mots par
  bloc, ponctuation retirée (apostrophes contractées conservées), 18 car/ligne
  par défaut, timecodes continus recalculés, fidélité stricte, gros mots →
  `*****`. Deux modes : `rules` (déterministe) et `llm` (frontières proposées
  par un petit modèle local, validées sinon repli règles).
- **LLM local optionnel** : `llama-server` (llama.cpp) est détecté puis lancé
  à la demande (`EDITTINGHUB_LLAMA_SERVER`, `EDITTINGHUB_LLM_URL`,
  `EDITTINGHUB_LLM_MODEL`, `EDITTINGHUB_LLM_NGL`), GGUF cherché dans
  `~/Téléchargements/Application/Llama.cpp/modèle/`, `~/models/`,
  `~/.local/share/edittinghub/models/`. Il meurt avec l'app.
- **API** : `POST /api/subtitles/rewrite` (réécrit des SRT existants sans
  retranscrire) ; `GET /api/config` expose `srt_rewrite.llm`.
- **UI** : carte « Réécriture des sous-titres » dans l'onglet Sous-titrage
  (auto, mode, mots/bloc, car/ligne, lignes, masquage) + bouton
  « ♻️ Réécrire les SRT ».
- **Version** : 1.7.0 (serveur + footer UI).

## Nouveautés (v1.8.0)
- **LLM local installé automatiquement** : `install.sh` télécharge
  `llama-server` (build Vulkan si pilote Vulkan, sinon CPU) dans
  `~/.local/share/edittinghub/llama/` et Qwen2.5-1.5B-Instruct Q4_K_M dans
  `~/.local/share/edittinghub/models/` (reprise de téléchargement, vérif de
  taille, `--no-llm` pour sauter). `llama-server` reste lancé à la demande.
- **Contrat LLM robuste** : « recopie les mots avec des / » au lieu d'indices
  ou de longueurs ; validation mot à mot, groupe trop long raboté par les
  règles, paquets de 40 mots. Testé : Qwen2.5-1.5B ≈ 1 s/paquet et fiable,
  Qwen2.5-3B plus lent et moins fiable (rejeté), LFM3-Omni-2B rejeté.
- **UI réécriture clarifiée** : intro explicite, libellés courts + aides,
  **aperçu avant/après réel** (`GET /api/subtitles/rewrite/preview`, recalculé
  à chaque changement de réglage) et état de l'IA locale (prête / installée /
  absente) via `srt_rewrite.llm.installed` dans `/api/config`.
- **Modèle géré par l'app prioritaire** sur un GGUF quelconque trouvé dans
  `~/Téléchargements`.
- **Version** : 1.8.0 (serveur + footer UI). Tests : 15 moteur SRT + 124 smoke
  `--api`.
