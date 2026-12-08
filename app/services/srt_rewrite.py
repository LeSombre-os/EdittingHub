"""Réécriture de sous-titres SRT pour un montage lisible.

Le module prend un SRT issu de Whisper (blocs numérotés, timecodes
``HH:MM:SS,mmm``) et le réécrit selon sept règles :

1. format SRT conservé (timecodes ``HH:MM:SS,mmm``) ;
2. regroupement lexical par 1 ou 2 mots liés (« la maison », « c'est »,
   « dans le ») — jamais deux mots sans lien ;
3. ponctuation supprimée, apostrophe des contractions conservée
   (« c'est », « j'ai », « d'un ») ;
4. coupure de ligne dans le bloc au-delà de ``max_chars``, sans jamais
   couper un mot ;
5. timecodes recalculés et **continus** : la fin d'un bloc est le début du
   suivant, aucun trou ;
6. fidélité totale : aucun mot ajouté, reformulé ou omis ;
7. gros mots remplacés par ``*****``.

Le regroupement est déterministe par défaut (``group_words``). Un petit
modèle local servi par llama.cpp peut proposer une découpe
(``llm_group_words``) ; elle est validée avant usage et on retombe
silencieusement sur l'heuristique en cas d'échec (serveur absent, JSON
invalide, somme incohérente).

Aucune dépendance externe : stdlib + ``app.utils``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from app.utils import seconds_to_srt

# ── Constantes ─────────────────────────────────────────────────────────────
DEFAULT_MAX_WORDS = 2
DEFAULT_MAX_CHARS = 18
DEFAULT_MAX_LINES = 2
DEFAULT_LLM_URL = "http://127.0.0.1:8477"
# Taille d'un paquet envoyé au LLM : au-delà, un petit modèle perd le fil et
# rend un tableau invalide (donc tout le fichier repasserait en règles).
_LLM_CHUNK = 40

# Dossiers fouillés pour trouver un GGUF local (1er fichier non-mmproj).
_MODEL_DIRS = (
    # Dossier géré par l'app (téléchargé par install.sh) : prioritaire, sinon un
    # GGUF quelconque posé dans ~/Téléchargements prendrait sa place.
    "~/.local/share/edittinghub/models",
    "~/models",
    "~/Téléchargements/Application/Llama.cpp/modèle",
)

# Gros mots français, en minuscules **sans accents** (comparaison après repli).
PROFANITY = frozenset("""
    merde merdes putain putains pute putes salope salopes salaud salauds
    connard connards connasse connasses con cons conne connes connerie conneries
    cul culs enculer encule encules enfoire enfoires enfoiree enfoirees
    foutre foutu foutue foutus foutues bite bites couille couilles
    couillon couillons couillonne chier chie chient chiant chiante chiants chiantes
    emmerde emmerdes emmerder emmerdeur emmerdeuse bordel bordels
    batard batards batarde batardes nique niquer niques petasse petasses
    branler branlette branleur branleuse sodomie sodomiser fdp ntm pd tg
    poufiasse poufiasses grognasse tapette pede pedes chiasse pisser pisse
""".split())

# Mots « liants » : déterminants, prépositions, pronoms, conjonctions,
# auxiliaires, élisions. Formes repliées (minuscules, sans accents).
LINKING = frozenset("""
    le la les l un une des du de d au aux ce cet cette ces mon ma mes ton ta tes
    son sa ses notre nos votre vos leur leurs chaque plusieurs quelques aucun aucune
    a dans par pour sur sous avec sans chez vers entre depuis pendant avant apres
    contre selon parmi malgre hors jusque jusqu pres loin autour devant derriere
    je tu il elle on nous vous ils elles me te se moi toi lui y en celui celle ceux
    celles ceci cela ca qui que qu quoi dont ou
    et ou mais donc or ni car si quand comme lorsque puisque parce afin tandis alors
    ai as avons avez ont avais avait avions aviez avaient aurai auras aura aurons
    aurez auront suis es est sommes etes sont etais etait etions etiez etaient serai
    seras sera serons serez seront serais serait serions seriez seraient sois soit
    soyons soyez soient fus fut avoir etre ayant eu ete va vas vont allait aller
    c j n s m t ne pas plus jamais rien
    tres trop bien mieux peu beaucoup assez moins toujours encore deja ici
""".split())

# Clitiques sujets/objets : ils ouvrent un groupe verbal et ne doivent pas
# absorber le déterminant qui suit (« c'est » | « la maison »).
CLITICS = frozenset("""
    je j tu t il elle on nous vous ils elles me m te se s ce c ca cela ceci
    ne n y en qui qu que moi toi lui
""".split())

# Déterminants (et assimilés) : ce qui suit un clitique commence un groupe.
DETERMINERS = frozenset("""
    le la les l un une des du de d au aux ce cet cette ces mon ma mes ton ta
    tes son sa ses notre nos votre vos leur leurs chaque plusieurs quelques
    aucun aucune
""".split())

# Ponctuation supprimée (l'apostrophe est traitée à part : contractions gardées).
_PUNCT_RE = re.compile(r"[.,!?:;…«»\"“”„()\[\]{}—–]+")
# Ligne de timecode : « 00:00:01,000 --> 00:00:02,500 » (virgule ou point).
_ARROW_RE = re.compile(r"(?P<a>\d[\d:.,]*)\s*-->\s*(?P<b>\d[\d:.,]*)")
# HH:MM:SS,mmm ou MM:SS,mmm ; millisecondes de 1 à 3 chiffres.
_TC_RE = re.compile(r"(?:(\d{1,3}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})")

_MIN_DURATION = 0.05  # plancher : jamais de bloc nul ou négatif


# ── Normalisation des mots ────────────────────────────────────────────────

def _fold(text):
    """Minuscule sans accents (comparaison des mots-outils et gros mots)."""
    t = unicodedata.normalize("NFD", str(text).lower().replace("’", "'"))
    return "".join(c for c in t if not unicodedata.combining(c))


def split_words(text):
    """Découpe un texte SRT en mots nettoyés.

    Ponctuation retirée, apostrophes typographiques normalisées et
    contractions conservées (« C'est », « d'un », « j'ai »).
    """
    if not text:
        return []
    t = unicodedata.normalize("NFC", str(text)).replace("’", "'").replace("‘", "'")
    t = _PUNCT_RE.sub(" ", t)
    words = []
    for raw in t.split():
        w = raw.strip("-\"'")
        if w:
            words.append(w)
    return words


# ── Lecture / écriture SRT ────────────────────────────────────────────────

def _to_seconds(value):
    """Convertit un timecode SRT en secondes (None si illisible)."""
    m = _TC_RE.search(value or "")
    if not m:
        return None
    hours, minutes, seconds, ms = m.groups()
    ms = int(str(ms).ljust(3, "0"))
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + ms / 1000.0


def _num(value, default=0.0):
    """Convertit tolérant en float (None, '' ou texte → valeur par défaut)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_srt(text):
    """Parse un SRT tolérant : CRLF, BOM, blocs mal formés ignorés.

    Retourne ``[{'start': float, 'end': float, 'text': str}]``. Ne lève
    jamais : un bloc sans timecode exploitable est simplement ignoré.
    """
    if not text:
        return []
    t = (str(text).lstrip("\ufeff")
         .replace("\r\n", "\n").replace("\r", "\n"))
    cues = []
    for block in re.split(r"\n\s*\n", t):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        index = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if index is None:
            continue
        m = _ARROW_RE.search(lines[index])
        if not m:
            continue
        start = _to_seconds(m.group("a"))
        end = _to_seconds(m.group("b"))
        if start is None or end is None or end < start:
            continue
        body = lines[index + 1:]
        if not body:
            continue
        cues.append({"start": start, "end": end, "text": "\n".join(body)})
    return cues


def format_srt(cues, *, renumber=True):
    """Formate des blocs en SRT propre (bloc vide final inclus).

    ``renumber=False`` réutilise ``cue['index']`` quand il existe.
    """
    blocks = []
    for i, cue in enumerate(cues or [], 1):
        number = i
        if not renumber and cue.get("index") is not None:
            number = cue["index"]
        start = seconds_to_srt(_num(cue.get("start")))
        end = seconds_to_srt(_num(cue.get("end")))
        body = str(cue.get("text") or "").strip()
        blocks.append(f"{number}\n{start} --> {end}\n{body}\n")
    return "\n".join(blocks) + "\n" if blocks else ""


# ── Regroupement lexical (heuristique française) ──────────────────────────

def _is_linking(word):
    """Ce mot est-il un mot-outil qui s'attache au suivant ?"""
    return _base(word) in LINKING


def _base(word):
    """Forme repliée, élision réduite à sa lettre (« c'est » → « c »)."""
    base = _fold(word)
    if "'" in base:
        base = base.split("'", 1)[0]
    return base


def group_words(words, max_words=DEFAULT_MAX_WORDS):
    """Longueurs de groupes (1..max_words) dont la somme vaut len(words).

    Un mot liant s'attache au mot suivant (« la maison », « c'est ») ; deux
    liants peuvent former un groupe (« dans le », « il va »). Un mot plein ne
    s'attache jamais à un autre mot plein. Sauf : un clitique sujet ne mange
    pas le déterminant qui suit (« c'est » + « la maison », pas « c'est la »).
    """
    n = len(words)
    if n == 0:
        return []
    limit = max(1, int(max_words))
    sizes = []
    i = 0
    while i < n:
        size = 1
        if limit >= 2 and _is_linking(words[i]):
            while size < limit and i + size < n and _is_linking(words[i + size - 1]):
                if (size == 1 and _base(words[i]) in CLITICS
                        and _base(words[i + 1]) in DETERMINERS):
                    break
                size += 1
        sizes.append(size)
        i += size
    return sizes


def _valid_sizes(sizes, total, max_words=DEFAULT_MAX_WORDS):
    """Vérifie une liste de longueurs de groupes (entiers 1..max_words)."""
    if not isinstance(sizes, (list, tuple)) or not sizes:
        return False
    if total <= 0:
        return False
    acc = 0
    for value in sizes:
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        if not 1 <= value <= max_words:
            return False
        acc += value
    return acc == total


# ── Masquage des gros mots ────────────────────────────────────────────────

def _is_profane(word):
    """Le mot est-il un gros mot de la liste (pluriel et élision tolérés) ?"""
    base = _fold(word)
    candidates = {base, *re.split(r"[-']", base)}
    for c in list(candidates):
        if c.endswith(("s", "x")):
            candidates.add(c[:-1])
    return any(c and c in PROFANITY for c in candidates)


def _mask_words(words):
    """Remplace les gros mots par ``*****`` ; retourne (mots, nb masqués)."""
    out = []
    hits = 0
    for w in words:
        if _is_profane(w):
            out.append("*****")
            hits += 1
        else:
            out.append(w)
    return out, hits


# ── Mise en lignes et timecodes ───────────────────────────────────────────

def _wrap(words, max_chars):
    """Découpe des mots en lignes ≤ max_chars, sans jamais couper un mot."""
    lines = []
    current = ""
    for w in words:
        if not current:
            current = w
        elif len(current) + 1 + len(w) <= max_chars:
            current = f"{current} {w}"
        else:
            lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines or [""]


def _word_times(start, end, words):
    """Répartit [start, end] proportionnellement au nombre de caractères."""
    weights = [max(1, len(w)) for w in words]
    total = float(sum(weights))
    duration = max(0.0, end - start)
    times = []
    acc = 0
    for weight in weights:
        a = start + duration * acc / total
        acc += weight
        b = start + duration * acc / total
        times.append((a, b))
    return times


def _force_continuity(cues, floor=_MIN_DURATION):
    """end[i] = start[i+1] ; plancher 0.05 s si le bloc deviendrait nul."""
    for i in range(len(cues) - 1):
        nxt = cues[i + 1]["start"]
        cues[i]["end"] = nxt if nxt > cues[i]["start"] else cues[i]["start"] + floor
    if cues and cues[-1]["end"] <= cues[-1]["start"]:
        cues[-1]["end"] = cues[-1]["start"] + floor


# ── Cœur de la réécriture ─────────────────────────────────────────────────

def _rewrite_core(cues, *, max_words=DEFAULT_MAX_WORDS, max_chars=DEFAULT_MAX_CHARS,
                  max_lines=DEFAULT_MAX_LINES, mask_profanity=True,
                  groups=None, groups_fn=None):
    """Réécrit les blocs ; retourne (blocs, méta) — voir rewrite_cues."""
    cues = list(cues or [])
    limit = max(1, int(max_words))
    width = max(1, int(max_chars))
    # max_lines est un plafond indicatif : au-delà on ajoute des lignes
    # plutôt que de perdre un mot (règle 6).

    sources = []
    for cue in cues:
        words = split_words(cue.get("text", ""))
        if not words:
            continue
        start = _num(cue.get("start"))
        end = _num(cue.get("end"), start)
        sources.append((start, max(start, end), words))

    total = sum(len(ws) for _, _, ws in sources)
    all_words = [w for _, _, ws in sources for w in ws]

    # Priorité : groupes explicites > groupes_fn (LLM) > heuristique.
    sizes = None
    if total and groups is not None:
        groups = list(groups)
        if not _valid_sizes(groups, total, limit):
            raise ValueError(
                f"groups invalide : {len(groups)} groupes pour {total} mots "
                f"(entiers 1..{limit} et somme == {total} attendus)")
        sizes = [int(g) for g in groups]
    elif total and groups_fn is not None:
        try:
            proposed = groups_fn(all_words, limit)
        except Exception:  # noqa: BLE001 — un LLM ne doit jamais casser un rendu
            proposed = None
        if _valid_sizes(proposed, total, limit):
            sizes = [int(g) for g in proposed]

    out = []
    masked = 0
    cursor = 0
    for start, end, words in sources:
        times = _word_times(start, end, words)
        if sizes is None:
            cue_sizes = group_words(words, limit)
        else:
            # Les groupes sont consommés dans l'ordre ; une frontière de bloc
            # coupe un groupe trop long plutôt que de fusionner deux blocs.
            cue_sizes = []
            remaining = len(words)
            while remaining > 0:
                size = sizes[cursor] if cursor < len(sizes) else 1
                cursor += 1
                size = min(size, remaining)
                cue_sizes.append(size)
                remaining -= size
        k = 0
        for size in cue_sizes:
            chunk = words[k:k + size]
            if mask_profanity:
                chunk, hits = _mask_words(chunk)
                masked += hits
            out.append({
                "start": times[k][0],
                "end": times[k + size - 1][1],
                "text": "\n".join(_wrap(chunk, width)),
            })
            k += size

    _force_continuity(out)
    return out, {"cues_in": len(cues), "words": total, "masked": masked}


def rewrite_cues(cues, *, max_words=DEFAULT_MAX_WORDS, max_chars=DEFAULT_MAX_CHARS,
                 max_lines=DEFAULT_MAX_LINES, mask_profanity=True,
                 groups=None, groups_fn=None):
    """Réécrit des blocs SRT (voir les règles du module).

    Args:
        cues: blocs source ``[{'start','end','text'}]``.
        max_words: taille maximale d'un groupe (défaut 2).
        max_chars: largeur maximale d'une ligne (défaut 18).
        max_lines: plafond indicatif de lignes par bloc (dépassement toléré).
        mask_profanity: remplace les gros mots par ``*****``.
        groups: longueurs imposées (ex. LLM). Validées, sinon ValueError.
        groups_fn: callable ``(words, max_words) -> list[int] | None`` ;
            toute valeur invalide ou None retombe sur ``group_words``.

    Returns:
        Nouveaux blocs ``[{'start','end','text'}]``, timecodes continus.
    """
    out, _ = _rewrite_core(
        cues, max_words=max_words, max_chars=max_chars, max_lines=max_lines,
        mask_profanity=mask_profanity, groups=groups, groups_fn=groups_fn)
    return out


def rewrite_srt(data, **opts):
    """Réécrit un texte SRT ; retourne ``(srt, stats)``.

    ``stats`` = ``{'cues_in','cues_out','words','groups','masked','duration'}``.
    Les options sont celles de :func:`rewrite_cues`.
    """
    cues = parse_srt(data)
    out, meta = _rewrite_core(cues, **opts)
    stats = {
        "cues_in": meta["cues_in"],
        "cues_out": len(out),
        "words": meta["words"],
        "groups": len(out),
        "masked": meta["masked"],
        "duration": round(out[-1]["end"], 3) if out else 0.0,
    }
    return format_srt(out), stats


# ── LLM local (llama.cpp, API OpenAI compatible) ──────────────────────────

# Contrat du LLM : recopier les mots en insérant « / ». Les petits modèles
# échouent sur « donne les longueurs des groupes » (ils inventent des indices
# ou comptent mal) mais réussissent très bien « recopie en ajoutant un
# séparateur », et la fidélité se vérifie alors mot à mot.
_SYSTEM_PROMPT = (
    "Tu recopies des mots de sous-titres français en insérant « / » entre les "
    "groupes de 1 ou 2 mots qui vont ensemble (déterminant + nom, préposition + "
    "article, pronom + verbe, auxiliaire + participe, élision + mot). "
    "Tu ne changes AUCUN mot : ni ajout, ni suppression, ni correction.\n"
    "Exemple.\nMots : la maison est grande et le chat dort\n"
    "Réponse : la maison / est / grande / et le / chat / dort\n"
    "Exemple.\nMots : elle a mangé une pomme\n"
    "Réponse : elle a / mangé / une pomme\n"
    "Réponds uniquement par les mots séparés par « / », sans autre texte."
)

_REPLY_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _split_reply(content):
    """Réponse « mots / groupes » → liste de groupes de mots (ou ``None``)."""
    if not isinstance(content, str):
        return None
    text = content.strip()
    # Un modèle bavard ajoute une phrase : garder la ligne la plus découpée.
    lines = [ln for ln in text.splitlines() if "/" in ln]
    if lines:
        text = max(lines, key=lambda ln: (ln.count("/"), len(ln)))
    groups = [[w for w in _REPLY_WORD.findall(part)] for part in text.split("/")]
    groups = [g for g in groups if g]
    return groups or None


def _ask_sizes(base, model, words, timeout, max_words=DEFAULT_MAX_WORDS):
    """Groupes proposés par le LLM pour un paquet de mots, validés.

    Retourne les longueurs de groupes, ou ``None`` si la réponse touche au
    texte (mot ajouté, supprimé, reformulé) ou ne respecte pas les bornes.
    Un groupe trop long est raboté par les règles, jamais accepté tel quel.
    """
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": min(2048, 32 + 12 * len(words)),
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": "Mots : " + " ".join(words)},
        ],
    }
    data = _http_json(base + "/v1/chat/completions", payload=payload,
                      timeout=timeout)
    groups = _split_reply(data["choices"][0]["message"]["content"])
    if groups is None:
        return None
    flat = [w for g in groups for w in g]
    if [_fold(w) for w in flat] != [_fold(w) for w in words]:
        return None  # fidélité rompue : on jette la réponse
    sizes: list[int] = []
    for g in groups:
        if len(g) > max_words:
            sizes.extend(group_words(g, max_words))
        else:
            sizes.append(len(g))
    if not _valid_sizes(sizes, len(words), max_words):
        return None
    # Aucun regroupement : la réponse ne sert à rien, les règles font mieux.
    if len(words) > 3 and all(s == 1 for s in sizes):
        return None
    return sizes


def _resolve_model(model_path=None):
    """GGUF à annoncer au serveur : argument, env, puis 1er *.gguf local."""
    if model_path:
        return str(model_path)
    env = (os.environ.get("EDITTINGHUB_LLM_MODEL") or "").strip()
    if env:
        return env
    for raw in _MODEL_DIRS:
        folder = Path(raw).expanduser()
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.gguf")):
            if "mmproj" not in f.name.lower():
                return str(f)
    return None


def _http_json(url, payload=None, timeout=5.0):
    """GET/POST JSON minimal via urllib (aucune dépendance)."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _probe(base, timeout=2.0):
    """Le serveur llama.cpp répond-il sur {base}/v1/models ?"""
    try:
        _http_json(base.rstrip("/") + "/v1/models", timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


def _is_loopback(url):
    """L'URL pointe-t-elle sur la machine locale ?"""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def llm_group_words(words, *, model_path=None, url=None, timeout=30):
    """Longueurs de groupes proposées par llama-server, ou ``None``.

    Le texte est découpé en paquets de ``_LLM_CHUNK`` mots : un petit modèle
    perd le fil sur un fichier entier, et un paquet raté ne fait perdre que
    lui (repli règles). Ne lève jamais : pas de modèle, serveur absent,
    timeout ou JSON incohérent → ``None`` si aucun paquet n'a répondu.
    """
    try:
        words = [str(w) for w in words]
        if not words:
            return []
        if len(words) == 1:
            return [1]
        base = (url or os.environ.get("EDITTINGHUB_LLM_URL")
                or DEFAULT_LLM_URL).strip().rstrip("/")
        model = _resolve_model(model_path)
        if not model:
            return None
        sizes: list[int] = []
        answered = False
        for i in range(0, len(words), _LLM_CHUNK):
            part = words[i:i + _LLM_CHUNK]
            got = _ask_sizes(base, model, part, timeout) if len(part) > 1 else [1]
            if got is None:
                sizes.extend(group_words(part))
            else:
                sizes.extend(got)
                answered = True
        return sizes if answered else None
    except Exception:  # noqa: BLE001 — jamais d'exception côté rendu
        return None


def llm_status():
    """État du LLM local, sans jamais bloquer plus de 2 s.

    Ordre : ``EDITTINGHUB_LLM_URL`` puis serveur déjà répondant sur
    ``http://127.0.0.1:8477``. Ce module ne lance aucun serveur.
    """
    model = _resolve_model()
    env_url = (os.environ.get("EDITTINGHUB_LLM_URL") or "").strip().rstrip("/")
    candidates = []
    if env_url:
        candidates.append((env_url, "local" if _is_loopback(env_url) else "externe"))
    if not any(u == DEFAULT_LLM_URL for u, _ in candidates):
        candidates.append((DEFAULT_LLM_URL, "local"))

    deadline = time.monotonic() + 2.0
    for base, kind in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if _probe(base, timeout=min(2.0, remaining)):
            return {"available": bool(model), "url": base, "model": model,
                    "server": kind,
                    "error": None if model else "aucun modèle GGUF trouvé"}
    return {"available": False, "url": env_url or None, "model": model,
            "server": None,
            "error": ("serveur LLM injoignable (llama-server attendu sur "
                      f"{DEFAULT_LLM_URL})")}


def _tracking_llm(tracker):
    """``groups_fn`` qui tente le LLM une seule fois et note s'il a servi."""
    def fn(words, max_words):
        try:
            sizes = llm_group_words(words)
        except Exception:  # noqa: BLE001
            tracker["used"] = False
            return None
        ok = _valid_sizes(sizes, len(words), max_words)
        tracker["used"] = ok
        return sizes if ok else None
    return fn


# ── Fichiers ──────────────────────────────────────────────────────────────

def _rewrite_file(src, dst=None, *, llm=False, groups_fn=None, **opts):
    """Réécrit un fichier ; retourne (résultat, LLM utilisé ?)."""
    src_p = Path(src)
    dst_p = Path(dst) if dst is not None else src_p
    tracker = {"used": None}
    if llm and groups_fn is None:
        groups_fn = _tracking_llm(tracker)
    if groups_fn is not None:
        opts["groups_fn"] = groups_fn
    data = src_p.read_text(encoding="utf-8", errors="replace")
    text, stats = rewrite_srt(data, **opts)
    if data.strip() and not stats["cues_in"]:
        # Jamais écraser un fichier lisible par une sortie vide (perte de données).
        raise ValueError(f"aucun bloc SRT exploitable : {src_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dst_p.write_text(text, encoding="utf-8")
    return {**stats, "src": str(src_p), "dst": str(dst_p)}, tracker["used"]


def rewrite_file(src, dst=None, *, llm=False, groups_fn=None, **opts):
    """Réécrit un SRT (``dst`` par défaut = ``src``) ; retourne stats + src/dst.

    ``llm=True`` tente ``llm_group_words`` (une fois) avec repli déterministe.
    """
    result, _ = _rewrite_file(src, dst, llm=llm, groups_fn=groups_fn, **opts)
    return result


def rewrite_text_file(path, **opts):
    """Réécrit un SRT sur place (alias lisible de :func:`rewrite_file`)."""
    return rewrite_file(path, **opts)


def _pair(path):
    """(source, destination) selon la règle du ``.orig.srt`` (idempotence)."""
    p = Path(path)
    if p.name.lower().endswith(".orig.srt"):
        return p, p.with_name(p.name[:-len(".orig.srt")] + ".srt")
    orig = p.with_name(p.stem + ".orig.srt")
    return (orig if orig.exists() else p), p


def _collect_srt(paths):
    """Liste les .srt à traiter (dossiers récursifs, .orig.srt exclus)."""
    files = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.is_file() and f.suffix.lower() == ".srt"
                        and not f.name.lower().endswith(".orig.srt")):
                    files.append(f)
        elif p.suffix.lower() == ".srt":
            files.append(p)
    seen = set()
    unique = []
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def rewrite_batch(paths, *, llm=False, groups_fn=None, **opts):
    """Réécrit un lot de .srt / dossiers, chaque fichier indépendamment.

    Avant la 1re réécriture, ``<stem>.srt`` est copié en ``<stem>.orig.srt``
    (jamais écrasé) ; si ``.orig.srt`` existe, c'est lui la source.
    ``llm=True`` tente le LLM une seule fois par fichier (repli silencieux).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = {"ok": 0, "fail": 0, "files": [], "error": None,
              "llm_used": 0, "llm_fallback": 0}
    files = _collect_srt(paths)
    if not files:
        result["error"] = "aucun fichier .srt trouvé"
        return result

    for path in files:
        src, dst = _pair(path)
        entry = {"src": str(src), "dst": str(dst), "ok": False,
                 "error": None, "stats": None}
        try:
            backup = dst.with_name(dst.stem + ".orig.srt")
            if not backup.exists() and src.exists():
                shutil.copy2(src, backup)
            outcome, used = _rewrite_file(src, dst, llm=llm,
                                          groups_fn=groups_fn, **opts)
            entry["stats"] = {k: v for k, v in outcome.items()
                              if k not in ("src", "dst")}
            entry["ok"] = True
            result["ok"] += 1
            if llm:
                if used:
                    result["llm_used"] += 1
                else:
                    result["llm_fallback"] += 1
        except Exception as e:  # noqa: BLE001 — un fichier ne bloque pas le lot
            entry["error"] = str(e)
            result["fail"] += 1
        result["files"].append(entry)

    if result["fail"]:
        result["error"] = f"{result['fail']} fichier(s) en échec"
    return result


