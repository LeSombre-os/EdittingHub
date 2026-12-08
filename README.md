# EdittingHub

Studio de montage **100 % local** (aucun cloud, aucune télémétrie, aucune IA
distante) qui réunit **sept** outils autour d'une même interface web :

| Module | Ce qu'il fait | Techno |
|---|---|---|
| **Conversion** | Convertit les rushes vers un codec montable dans DaVinci Resolve (DNxHR) ou vers un MP4 prêt à publier (Export) | `ffmpeg` (`vendor/convert.py`) |
| **Sous-titrage** | Transcrit l'audio en `.srt` (faster-whisper, modèles locaux) | `vendor/transcrire.py` |
| **Plans** | Découpe une vidéo en plans et exporte EDL / FCPXML / CSV | PySceneDetect + OpenCV |
| **Audio** | Détecte les *beats*, les classe en 3 rangs d'énergie et les pose en **marqueurs dans DaVinci Resolve** | Librosa |
| **Rythme** | Monte la vidéo **au rythme de la musique** : découpe séquentielle sur les beats, plans min/max, bouclage, exports FCPXML/EDL/CSV | Librosa + logique locale |
| **Coupe blancs** | Supprime les passages silencieux et les hésitations (« euh… ») d'un rush audio/vidéo et produit un fichier prêt à publier | ffmpeg + librosa + Whisper (CPU/GPU) |
| **ScriptCheck** | Compare le script de travail à ce qui est réellement dit (ASR) : couverture %, mots manquants, écarts d'ordre | ffmpeg + Whisper + difflib |

Interface : un seul fichier HTML (CSS + Vanilla JS, zéro CDN, zéro framework).
Backend : FastAPI + uvicorn, jobs asynchrones annulables.

Version : **1.6**.

---

## Sommaire

1. [Démarrage rapide](#démarrage-rapide)
2. [Les modules](#les-modules)
3. [Marqueurs de beats dans DaVinci Resolve](#marqueurs-de-beats-dans-davinci-resolve)
4. [API HTTP](#api-http)
5. [Architecture du code](#architecture-du-code)
6. [Dépannage](#dépannage)
7. [Limites connues](#limites-connues)
8. [Licence](#licence)

---

## Démarrage rapide

### Prérequis

- Linux (testé sur Zorin OS 17 / Ubuntu 24.04)
- Python 3.11+
- `ffmpeg` et `ffprobe` dans le `PATH`
- DaVinci Resolve (gratuit) pour l'usage des marqueurs
- Facultatif : `zenity` pour les sélecteurs de fichiers natifs

```bash
sudo apt install ffmpeg zenity
```

### Installation (une commande)

```bash
git clone <url-du-depot> EdittingHub
cd EdittingHub
./install.sh          # (ou: bash install.sh) venv + deps + icône + menu
```

C'est tout. Le script est relançable sans risque : il crée `.venv/`, installe
les dépendances Python, copie le **logo** (`app/static/icon.svg`) dans le thème
d'icônes et crée l'entrée **EdittingHub** dans le menu d'applications, avec son
icône (clap de cinéma), son nom et sa description.

> Dépôt posé sur une clé USB ou un disque **exFAT/FAT** ? Un venv n'y est pas
> possible (pas de liens symboliques). `install.sh` bascule alors tout seul sur
> `~/.venvs/edittinghub` ; `run.sh` cherche les deux emplacements.

Le sous-titrage, la coupe des blancs et ScriptCheck utilisent Whisper
(≈ 400 Mo de dépendances + modèles téléchargés au premier usage) :

```bash
./install.sh --full
```

Le dépôt est **autonome** : les scripts de conversion et de sous-titrage sont
embarqués dans `vendor/`. Aucun autre projet n'est nécessaire.

**Regroupement sémantique des sous-titres (v1.8)** : `install.sh` installe
aussi le petit LLM local, sans rien demander :

- `llama-server` (llama.cpp, ~25 Mo) dans `~/.local/share/edittinghub/llama/`,
  en build **Vulkan** si un pilote Vulkan est présent (GPU AMD/NVIDIA), sinon
  en build CPU générique ;
- le modèle **Qwen2.5-1.5B-Instruct Q4_K_M** (~1,1 Go) dans
  `~/.local/share/edittinghub/models/`, téléchargé une seule fois.

L'app les trouve toute seule et lance `llama-server` à la demande, uniquement
en mode « IA locale ». Pour installer sans LLM (ou l'ignorer) :

```bash
./install.sh --no-llm
```

Pour utiliser une version externe de ces scripts :

```bash
export EDITTINGHUB_CONVERT_SCRIPT=/chemin/convert.py
export EDITTINGHUB_SUBTITLES_SCRIPT=/chemin/transcrire.py
```

### Tests

```bash
.venv/bin/python tests/smoke.py        # tests unitaires, < 1 s
.venv/bin/python tests/smoke.py --api  # + tests HTTP (serveur sur 8005)
.venv/bin/python tests/test_srt_rewrite.py   # moteur de réécriture SRT (hors ligne)
# venv sur le disque système (exFAT) : ~/.venvs/edittinghub/bin/python
```

Couvre le script DaVinci (compilation, frames entiers, collage console), le
FCPXML, les quatre exports, l'installation dans Resolve, et les contrats des
modules Conversion / Coupe blancs / ScriptCheck (dont `davinci_install`
retourne un payload complet, pas `null`) / Réécriture SRT.

### Lancement

```bash
./run.sh                  # démarre le serveur + ouvre la fenêtre de l'app
./run.sh --browser        # ouvre un onglet dans le navigateur par défaut
./run.sh --keep-server    # garde le serveur après fermeture de la fenêtre
./run.sh --install-desktop# (ré)installe seulement l'entrée de menu
python3 main.py           # équivalent Python (délègue à run.sh)
```

`run.sh` démarre le serveur puis ouvre une **fenêtre d'application** (mode
`--app` de Chromium/Brave : pas de barre d'adresse, icône et entrée propres
dans la barre des tâches). Si aucun navigateur Chromium n'est présent, il
retombe sur le navigateur par défaut.

Depuis le menu d'applications, cliquer sur **EdittingHub** fait exactement la
même chose. L'interface est aussi accessible sur **<http://127.0.0.1:8005>**.
Le serveur écoute uniquement sur `127.0.0.1` : rien n'est exposé au réseau.

Comme une application normale : fermer la fenêtre arrête le serveur qu'elle a
démarré (sauf `--keep-server`). L'entrée de menu est **régénérée à chaque
lancement** (`Exec`, `TryExec`, `Path`, icône) : le dépôt peut être déplacé ou
copié, l'app reste lançable. `./install.sh` ne fait qu'appeler ce même code.

**Logo** : le clap de cinéma (`app/static/icon.svg`) sert de favicon, de logo
d'en-tête dans l'interface, d'icône de fenêtre et d'icône de menu / barre des
tâches. Pour le remplacer : écraser ce fichier puis relancer `./install.sh`
(c'est le même SVG qui est copié dans le thème d'icônes).

Pour arrêter : `./stop.sh` (ne tue que le serveur, pas le shell appelant).

---

## Les modules

### 1. Conversion

Deux cibles :

- **Resolve** — DNxHR (`.mov`), presets `lb` / `sq` / `hq`, option « conserver la 4K ».
  Indispensable sous Linux : Resolve Free n'ouvre pas le H.264 (`avc1`) de
  beaucoup de rushes.
- **Export** — MP4 H.264/AAC prêt à publier (petit côté ≤ 1080p, fps ≤ 60).

Sorties : `CONVERTIS/` (Resolve) et `EXPORT/` (Export), créés à côté des rushes.

### 2. Sous-titrage

Transcription locale (faster-whisper). Paramètres exposés : langue, modèle,
périphérique (`cpu` / `gpu`), décalage, mode (`phrases` / `mots`), prompt.

Sortie : `SOUS_TITRES/<nom>.srt`.

> Un trailer purement instrumental échoue volontairement avec
> « aucune parole détectée » : relancez en mode `musique`.

#### Réécriture automatique des SRT

À la fin du job, **tout le lot est réécrit en une seule passe** (aucun
aller-retour manuel fichier par fichier) :

- **1 à 2 mots par bloc**, regroupés par lien grammatical (`la maison`,
  `c'est`, `il va`, `dans le`) — jamais deux mots sans lien ;
- **ponctuation supprimée** (`. , ! ? : ; …` et guillemets), apostrophe des
  formes contractées conservée (`c'est`, `j'ai`, `d'un`) ;
- **timecodes recalculés et continus** : la fin d'un bloc colle au début du
  suivant, aucun trou. Quand l'horodatage mot à mot n'existe pas, la durée est
  répartie proportionnellement au nombre de caractères ;
- **fidélité stricte** : aucun mot ajouté, reformulé ou supprimé ;
- **gros mots → `*****`** (désactivable) ;
- réglages : mots par bloc (1–2), caractères par ligne (18 par défaut),
  lignes par bloc (1–4).

Deux modes de regroupement, au choix dans l'onglet :

| Mode | Ce qu'il fait | Coût |
|---|---|---|
| **Règles** (défaut) | Heuristique française déterministe | instantané, aucun modèle |
| **IA locale** | Un petit modèle (Qwen2.5-1.5B-Instruct, installé par `install.sh`) propose les frontières de groupes | ~1 s par paquet de 40 mots |

Le mode IA ne décide **que** des frontières : la fidélité, la ponctuation et
les timecodes restent calculés par le code. Le modèle doit **recopier les mots**
en insérant un séparateur (`la maison / est / grande`) ; sa réponse est acceptée
seulement si la suite de mots est identique à l'entrée (à la casse et aux
accents près). Mot ajouté, supprimé, reformulé, serveur muet → repli immédiat
sur les règles. Un groupe de 3 mots ou plus est raboté par les règles. Le texte
est envoyé par paquets de 40 mots : un petit modèle perd le fil sur un fichier
entier, et un paquet raté ne fait perdre que lui.

L'onglet affiche un **aperçu avant/après réel** qui suit les réglages
(mots par bloc, caractères par ligne, masquage), plus l'état de l'IA locale
(prête / installée mais pas démarrée / absente).

> **Modèle** : un modèle **texte instruct** de 1 à 3 B est le bon calibre.
> Qwen2.5-1.5B-Instruct (installé par défaut) répond correctement au format
> « recopie avec séparateurs » ; Qwen2.5-3B-Instruct, testé, est plus lent et
> *moins* fiable ici (il « corrige » des mots → réponses rejetées). Les modèles
> « omni »/audio (LFM3-Omni-2B) échouent aussi : SRT correct, mais sans apport
> du LLM. Remplacer le modèle :
> `EDITTINGHUB_LLM_MODEL=/chemin/modele.gguf`.

Le serveur LLM est **lancé tout seul** au besoin (`llama-server` détecté dans
`~/.local/share/edittinghub/llama/`, le `PATH`, `~/.local/bin`, `~/llama.cpp/build/bin`
ou via `EDITTINGHUB_LLAMA_SERVER` ; GGUF via `EDITTINGHUB_LLM_MODEL`, sinon
cherché dans `~/.local/share/edittinghub/models/`, `~/models/`,
`~/Téléchargements/Application/Llama.cpp/modèle/`). Un serveur déjà lancé est
réutilisé via `EDITTINGHUB_LLM_URL`. Il meurt avec l'app (pas d'orphelin).

```bash
# Réécrire des SRT déjà présents, sans retranscrire
curl -X POST http://127.0.0.1:8005/api/subtitles/rewrite \
     -H 'Content-Type: application/json' \
     -d '{"paths":["/chemin/SOUS_TITRES"],"mode":"rules","max_words":2,"max_chars":18}'

# Aperçu « avant / après » sur un échantillon (utilisé par l'UI)
curl 'http://127.0.0.1:8005/api/subtitles/rewrite/preview?max_words=2&max_chars=18'
```

Premier passage : l'original est sauvegardé en `<nom>.orig.srt` (jamais
écrasé). Les passages suivants repartent de ce fichier → la réécriture est
idempotente.

### 3. Découpage de plans

Détection des changements de plan (seuil réglable, durée minimale en frames).
Export **EDL (CMX 3600)**, **FCPXML 1.9** ou **CSV**, par fichier ou en ZIP
pour un lot.

### 4. Analyse audio

Détection d'onsets par Librosa, puis classification en trois rangs selon
l'énergie (percentiles 66 / 33) :

| Rang | Signification | Couleur du marqueur |
|---|---|---|
| 1 | Impact fort (kick, snare, drop) | Rouge |
| 2 | Intermédiaire | Jaune |
| 3 | Micro-variations (décoché par défaut) | Bleu |

Chaque rang est filtrable à l'export via les cases à cocher.

### 5. Montage au rythme (auto-cut beats)

Découpe la vidéo **séquentiellement** pour coller aux temps forts de la musique :

- **Source** : une vidéo (rush) + une musique (beats via Librosa).
- **Beats retenus** : rangs 1 et/ou 2 (rang 3 trop dense, optionnel).
- **Durée de plan** : min / max (ex: 0.8 s – 3 s) — beats trop proches fusionnés, silences trop longs subdivisés.
- **Bouclage** : si la musique est plus longue que la vidéo, le rush est relu depuis le début (option décochable).
- **Départ vidéo** : offset en secondes dans le rush (par défaut 0).
- **Exports** :
  - **FCPXML 1.9** : plans vidéo + musique sur **piste liée** (`lane="-1"`), importable par Resolve.
  - **EDL CMX 3600** : 4 timecodes par événement (source + record).
  - **CSV** : tableau lisible (plan, beat, source in/out, durée, timeline).
- **Import Resolve** : *Fichier → Importer → Timeline…* → choisir le `.fcpxml`. La musique arrive déjà alignée sur la piste liée.

### 6. Coupe blancs

Supprime les passages silencieux et les hésitations (« euh… ») d'un rush
audio/vidéo et produit un fichier `_trimmed` à côté de la source.

### 7. ScriptCheck

Compare un script de travail (texte de référence) à ce qui est réellement dit
dans le rush (ASR). Rapport : couverture (%), mots manquants, mots en plus et
écarts d'ordre — utile pour relire des rushes parlés contre un texte prévu.

Tout est local : ffmpeg pour l'extraction audio, Whisper (faster-whisper CPU ou
openai-whisper ROCm GPU) pour la transcription, difflib pour l'alignement.

---

## Marqueurs de beats dans DaVinci Resolve

### Pourquoi un script et pas un import ?

L'export FCPXML 1.9 produit par EdittingHub est **valide** (structure
`library > event > project > sequence > spine > asset-clip > marker`), mais
**DaVinci Resolve Free sous Linux n'importe pas les `<marker>`** : la timeline
arrive avec l'audio, sans aucun marqueur. Même constat pour l'EDL. Ce n'est pas
un bug de l'export, c'est une limite de l'importeur de la version gratuite.

Le seul canal fiable est l'**API Python interne** de Resolve — celle qui fournit
l'objet `resolve` dans la console et dans les scripts du menu *Workspace → Scripts*.

### Méthode 1 — « Envoyer à DaVinci » (recommandée)

1. Analysez la musique dans l'onglet **Audio**, cochez les rangs voulus.
2. Cliquez **⚡ Envoyer à DaVinci**.
   Le script est écrit dans :

   ```
   ~/.local/share/DaVinciResolve/Fusion/Scripts/Utility/EdittingHub_Beat_Markers.py
   ```

3. Dans Resolve : **Workspace → Scripts → EdittingHub Beat Markers**.
4. Ouvrez la timeline qui doit recevoir la musique, puis relancez le script.

> **Première installation uniquement** : Resolve n'énumère le dossier `Scripts`
> qu'au démarrage, il faut donc le redémarrer une fois. Ensuite le fichier est
> relu à chaque clic — plus besoin de redémarrer, même après une nouvelle analyse.

### Méthode 2 — console (sans redémarrage)

1. Cliquez **🐍 Télécharger le .py**, ouvrez le fichier dans un éditeur de texte.
2. Dans Resolve : **Workspace → Console** (`Alt+Maj+C`), onglet **Python**
   — surtout **pas** l'onglet *Lua*.
3. Collez tout le contenu, puis `Ctrl+Entrée`.

### Ce que fait le script

```
Timeline  : Ma timeline
FPS       : 24.0
Marqueurs : 101 / 101
OK - marqueurs ajoutes sur la timeline active.
```

- Il lit le framerate réel de la timeline (`timelineFrameRate`).
- Il convertit chaque temps en **numéro de frame entier** :
  `AddMarker()` attend un entier, pas un timecode — un timecode provoque un
  `SIGSEGV` dans Resolve.
- Il **n'importe rien** : il réutilise l'objet `resolve` déjà présent
  (`globals()` → `bmd` → module `fusionscript` déjà chargé). Recharger
  `fusionscript.so` dans le processus de Resolve est précisément ce qui faisait
  planter les anciennes versions.
- Chaque instruction tient sur **une seule ligne** : un collage ligne à ligne
  dans la console reste valide.
- Les sorties écran sont forcées en ASCII, pour éviter un `UnicodeEncodeError`
  si la console n'est pas en UTF-8.

Pour repartir de zéro avant de relancer, passez `CLEAR_FIRST = True` en tête du
script : il supprime d'abord les marqueurs Rouge / Jaune / Bleu.

### Le scripting externe ne marche pas

Lancer le script depuis un terminal :

```bash
export RESOLVE_SCRIPT_API=/opt/resolve/Developer/Scripting
export RESOLVE_SCRIPT_LIB=/opt/resolve/libs/Fusion/fusionscript.so
export PYTHONPATH=$RESOLVE_SCRIPT_API/Modules:$PYTHONPATH
python3 EdittingHub_Beat_Markers.py
```

renvoie `resolve = None` sur cette installation : le mode *External scripting*
n'est pas exposé par la version gratuite. Le script affiche alors un message
explicite et s'arrête proprement — utilisez le menu Scripts ou la console.

---

## API HTTP

Toutes les routes sont locales (`127.0.0.1:8005`).

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/api/ping` | Sonde de disponibilité |
| `GET` | `/api/config` | Outils détectés, valeurs par défaut |
| `GET` | `/api/system` | CPU, GPU (sysfs AMD), RAM, charge |
| `GET` | `/api/ls?path=…` | Explorateur de fichiers intégré |
| `POST` | `/api/pick` | Sélecteur natif (zenity) |
| `POST` | `/api/convert/scan` | Liste les fichiers convertibles |
| `POST` | `/api/convert/start` | Lance un job de conversion |
| `POST` | `/api/subtitles/scan` | Liste les médias à sous-titrer |
| `POST` | `/api/subtitles/start` | Lance un job de transcription (+ réécriture du lot) |
| `POST` | `/api/subtitles/rewrite` | Réécrit des `.srt` existants (règles ou IA locale) |
| `GET` | `/api/subtitles/rewrite/preview` | Aperçu avant/après sur un échantillon (réglages en query) |
| `POST` | `/api/scenes/scan` | Liste les vidéos à découper |
| `POST` | `/api/scenes/detect` | Lance un job de détection de plans |
| `POST` | `/api/scenes/export` | Export EDL / FCPXML / CSV / ZIP |
| `POST` | `/api/audio/scan` | Liste les médias à analyser |
| `POST` | `/api/audio/analyze` | Lance une analyse de beats |
| `POST` | `/api/audio/export` | Export CSV / EDL / FCPXML / script `.py` |
| `POST` | `/api/audio/davinci/install` | Installe le script dans le menu Scripts |
| `POST` | `/api/rhythm/scan` | Vérifie vidéo + musique, renvoie durées + estimation |
| `POST` | `/api/rhythm/start` | Lance analyse beats + calcul du montage (job) |
| `POST` | `/api/rhythm/export` | Export FCPXML / EDL / CSV du montage |
| `POST` | `/api/autotrim/scan` | Vérifie un fichier et estime la durée |
| `POST` | `/api/autotrim/start` | Coupe blancs + hésitations (job, fichier `_trimmed`) |
| `POST` | `/api/scriptcheck/scan` | Vérifie un fichier + script et estime la durée |
| `POST` | `/api/scriptcheck/start` | Compare ASR à un script de référence (job, rapport de couverture) |
| `GET` | `/api/jobs` | Suivi global de *tous* les jobs (tous onglets) : progression, ETA, matériel |
| `GET` | `/api/cache` | État du cache d'analyses (beats, plans) |
| `POST` | `/api/cache/clear` | Vide le cache (tout ou par type) |
| `GET` | `/api/job/{id}` | État, progression, résultat d'un job |
| `POST` | `/api/job/{id}/cancel` | Annule le job et tue ses sous-processus |

### Exemples

```bash
curl http://127.0.0.1:8005/api/ping

# Analyse
curl -X POST http://127.0.0.1:8005/api/audio/analyze \
     -H 'Content-Type: application/json' \
     -d '{"paths":["/chemin/musique.mp3"]}'

# Export des rangs 1 et 2 uniquement
curl -X POST http://127.0.0.1:8005/api/audio/export \
     -H 'Content-Type: application/json' \
     -d '{"job_id":1,"fmt":"davinci_script","fps":24,"ranks":[1,2]}'

# Installation dans Resolve
curl -X POST http://127.0.0.1:8005/api/audio/davinci/install \
     -H 'Content-Type: application/json' \
     -d '{"job_id":1,"fps":24,"ranks":[1,2]}'

# Montage au rythme
curl -X POST http://127.0.0.1:8005/api/rhythm/scan \
     -H 'Content-Type: application/json' \
     -d '{"video_path":"/chemin/rush.mp4","audio_path":"/chemin/musique.mp3"}'

curl -X POST http://127.0.0.1:8005/api/rhythm/start \
     -H 'Content-Type: application/json' \
     -d '{"video_path":"/chemin/rush.mp4","audio_path":"/chemin/musique.mp3","ranks":[1],"min_shot":0.8,"max_shot":3.0,"loop":true,"fps":24}'

curl -X POST http://127.0.0.1:8005/api/rhythm/export \
     -H 'Content-Type: application/json' \
     -d '{"job_id":1,"fmt":"fcpxml","include_audio":true}'
```

`fmt` accepte : `csv`, `edl`, `xml`, `fcpxml` (alias de `xml`), `davinci_script`.
`ranks` est optionnel ; omis, tous les rangs sont exportés.

---

## Architecture du code

```
EdittingHub/
├── LICENSE                    # MIT
├── install.sh                 # Installation : venv, deps, icône, menu, LLM local (--no-llm)
├── run.sh                     # Lanceur (attend /api/ping, puis ouvre la fenêtre de l'app)
├── stop.sh                    # Arrêt propre du serveur
├── main.py                    # Lanceur Python (délègue à run.sh)
├── requirements.txt           # Dépendances de base
├── requirements-full.txt      # + Whisper (sous-titrage / coupe blancs / ScriptCheck)
├── vendor/
│   ├── convert.py             # Conversion vers Resolve (DNxHR) ou Export (MP4)
│   └── transcrire.py          # Sous-titrage faster-whisper (CPU/GPU)
├── app/
│   ├── config.py              # Chemins, constantes, détection des outils
│   ├── server.py              # FastAPI : routes, jobs, exports
│   ├── davinci.py             # Génération + installation du script Resolve
│   ├── fcpxml.py              # FCPXML 1.9 (marqueurs, découpe de plans, montage rythme)
│   ├── media.py               # ffprobe : durée, codecs, dimensions
│   ├── procs.py               # Gestion des sous-processus (killpg)
│   ├── estimates.py           # Estimations de durée calibrées
│   ├── errors.py              # Exceptions métier
│   ├── runtime.py             # Budget threads, nice, sondes CPU/GPU/RAM
│   ├── cache.py               # Cache disque des analyses coûteuses
│   ├── utils.py               # Timecode, tailles, collecte de fichiers
│   ├── services/
│   │   ├── asr.py             # Transcription Whisper partagée (autotrim + ScriptCheck)
│   │   ├── convert.py         # → vendor/convert.py
│   │   ├── scriptcheck.py     # → ScriptCheck (ASR vs script de référence)
│   │   ├── subtitles.py       # → vendor/transcrire.py
│   │   ├── scene_detect.py    # → PySceneDetect
│   │   ├── audio_beats.py     # → Librosa (analyse beats)
│   │   ├── autotrim.py        # → Coupe des blancs et hésitations
│   │   ├── rhythm.py          # → Montage au rythme (coupes, plan, exports)
│   │   └── srt_rewrite.py     # → Réécriture SRT (règles + regroupement LLM local)
│   └── static/
│       ├── index.html         # Toute l'UI (CSS + JS inline)
│       └── icon.svg           # Logo : favicon, en-tête, icône de fenêtre et de menu
├── tests/
│   ├── smoke.py               # Tests de fumée (unitaire + --api)
│   ├── validate_fcpxml.py     # Validation des FCPXML générés
│   └── eval_beats_local.py    # Banc d'évaluation de la détection de beats
└── outputs/                   # Généré à l'exécution : plans, beats, EDL,
                               #   estimations, cache (non versionné)
```

### Choix techniques

- **Jobs en mémoire** : un `dict` + un `thread` par job, annulation via
  `threading.Event` puis `killpg` (SIGTERM → SIGKILL) pour tuer réellement
  `ffmpeg` / `whisper`.
- **Estimations calibrées** : ratios *secondes de traitement / secondes de média*
  par module, lissés par moyenne pondérée (poids 0.5) dans
  `outputs/estimates.json`.
- **Aucune dépendance frontend** : pas de CDN, pas de build, un seul
  `index.html` lisible hors ligne.
- **Exports texte** : CSV / EDL / FCPXML sont générés en Python pur, sans
  bibliothèque XML tierce.

---

## Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `Le serveur n'a pas démarré` | port 8005 occupé, dépendance manquante | `./install.sh` puis voir `~/.local/state/edittinghub/server.log` |
| Icône générique (roue crantée) dans le dock / menu | cache du thème d'icônes obsolète | relancer `./install.sh` (il réindexe l'icône et réécrit l'entrée de menu) |
| Boutons « Parcourir » sans effet | `zenity` absent | `sudo apt install zenity` (repli intégré automatique sinon) |
| Sous-titrage : « aucune parole détectée » | piste instrumentale | relancer en mode `musique` |
| Resolve n'ouvre pas un rush | H.264 non supporté (Linux, version gratuite) | convertir en DNxHR via le module **Conversion** |
| `objet resolve introuvable` | script lancé depuis un terminal externe | utiliser *Workspace → Scripts* ou la console |
| `aucune timeline active` | aucune timeline ouverte | double-cliquer une timeline, relancer |
| Script absent de *Workspace → Scripts* | dossier Scripts lu au démarrage | redémarrer Resolve (une seule fois) |
| Marqueurs invisibles sur la règle | timeline sans focus | cliquer sur la timeline, relancer le script |

Logs utiles :

```bash
tail -f ~/.local/state/edittinghub/server.log
tail -f ~/.local/share/DaVinciResolve/logs/ResolveDebug.txt
```

---

## Limites connues

- **Resolve Free sous Linux** : l'import FCPXML/EDL ne restitue pas les
  marqueurs ; le scripting externe renvoie `resolve = None`. D'où le passage par
  le menu Scripts / la console.
- **Rang 3** : très dense (une micro-variation tous les 2-3 dixièmes). Décoché
  par défaut pour garder une timeline lisible.
- Le module **Sous-titrage** (et **Coupe blancs** / **ScriptCheck**) exige
  `./install.sh --full` ; sans lui ces trois modules restent indisponibles,
  les autres fonctionnent.
- **Montage au rythme** : ne génère pas de fichiers médias, seulement des
  timelines (FCPXML/EDL/CSV). La musique n'est pas ré-encodée, elle est
  référencée par son chemin local — les chemins doivent rester valides pour
  l'import Resolve.
- Les tests de fumée (`tests/smoke.py`) couvrent les contrats backend et les
exports ; les scénarios E2E manuels sont décrits dans `AGENTS.md`.

---

## Licence

MIT — voir [LICENSE](LICENSE). Copyright (c) 2026 lesombre.

Aucune donnée ne quitte la machine : pas de cloud, pas de télémétrie, aucun
appel réseau en dehors du `pip install` d'installation et du téléchargement
initial des modèles Whisper (si `--full`).
