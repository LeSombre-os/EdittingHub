#!/usr/bin/env python3
"""EdittingHub sous-titres — audio/vidéo -> .srt pour DaVinci Resolve Free (Linux).

DaVinci Resolve Free ne sait pas transcrire (fonction Studio payante) :
cet outil génère un .srt local (faster-whisper, offline) à importer via
File > Import > Subtitle, puis Insert Selected Subtitles to Timeline Using Timecode.

Usage:
    python3 transcrire.py AUDIO_OU_VIDEO [...] [--language auto|fr|en]
        [--model base|small|medium|large-v3] [--device auto|gpu|cpu] [--offset SEC]
        [--max-chars N] [--max-lines N] [--mode phrases|mots] [--words-per-cue N]
        [--music] [--prompt TEXTE] [--force] [--jobs N] [--estimate]
    ./lancer.sh  (ouvre l'interface web)

Sortie: pour chaque source -> <dossier_parent>/SOUS_TITRES/<nom>.srt
Stdlib uniquement (+ faster-whisper pour la transcription), ffmpeg + ffprobe requis.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

EXTS_AUDIO = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga",
              ".opus", ".wma", ".aiff", ".aif"}
EXTS_VIDEO = {".mts", ".m2ts", ".mp4", ".m4v", ".mkv", ".avi", ".mov",
              ".mxf", ".ts", ".vob", ".webm"}
EXTS = EXTS_AUDIO | EXTS_VIDEO
# base ~150Mo rapide, small ~500Mo équilibré, medium ~1.5Go précis,
# turbo ~1.6Go (distillé de large-v3 : rapide et quasi aussi bon),
# large-v3 ~3Go (qualité max, mais ~6Go de VRAM en fp32 ROCm : 8Go de carte = turbo)
MODELS = ("base", "small", "medium", "turbo", "large-v3")
LANGS = ("auto", "fr", "en")
DEF_CHARS, DEF_LINES = 42, 2  # découpage par défaut (standard pro)
MODES = ("phrases", "mots")   # mots = timestamps par mot (1 mot/sous-titre ou groupes)


def fmt_dur(s):
    s = max(0, int(round(s or 0)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_size(n):
    for unit in ("o", "Ko", "Mo", "Go"):
        if n < 1000 or unit == "Go":
            txt = f"{n:.1f}".replace(".", ",") if unit != "o" else f"{n:d}"
            return f"{txt} {unit}"
        n /= 1000.0


def collect(paths, recursive=True):
    files = []
    for p in paths:
        if os.path.isfile(p):
            files.append(os.path.abspath(p))
        elif os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if d != "SOUS_TITRES"]
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in EXTS:
                        files.append(os.path.join(root, n))
                if not recursive:
                    break
        else:
            print(f"[ignore] introuvable: {p}", file=sys.stderr)
    return list(dict.fromkeys(files))


def probe(src):
    """Retourne {duration} ou None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", src],
            capture_output=True, text=True, timeout=60, check=True).stdout
        return {"duration": float(json.loads(out).get("format", {}).get("duration") or 0)}
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
            json.JSONDecodeError, ValueError, TypeError, FileNotFoundError):
        return None


def out_path(src):
    parent = os.path.dirname(os.path.abspath(src))
    base = os.path.splitext(os.path.basename(src))[0]
    return os.path.join(parent, "SOUS_TITRES", base + ".srt")


def sec_to_srt(t):
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap_lines(text, max_chars=42):
    """Découpe un texte en lignes de max_chars car max, coupure sur espaces.

    Ne perd jamais de mots : un mot seul plus long que max_chars garde sa ligne.
    """
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if len(trial) <= max_chars:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def split_segment(start, end, text, max_chars=42, max_lines=2):
    """Texte -> cues de max_lines lignes (durée répartie au prorata des caractères)."""
    groups, cur = [], []
    for line in wrap_lines(text, max_chars):
        cur.append(line)
        if len(cur) >= max_lines:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    if not groups:
        return []
    if len(groups) == 1 and end - start <= 7.0:
        return [(start, end, "\n".join(groups[0]))]
    total = sum(len(" ".join(g)) for g in groups) or 1
    dur = end - start
    out, t = [], start
    for g in groups:
        d = max(1.0, dur * len(" ".join(g)) / total)
        e = min(end, t + d)
        if e <= t:  # reste de temps épuisé : durée plancher plutôt que cue nulle (Resolve)
            e = t + 0.5
        out.append((t, e, "\n".join(g)))
        t = e
    return out


def _words_cues(words, per=1, min_dur=0.15):
    """Mots (start, end, texte) -> cues de `per` mot(s), durées bornées.

    Chaque cue dure au moins min_dur et s'arrête au plus tard au début du
    suivant (pas de chevauchement dans une même piste Resolve).
    """
    cues, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max(1, per):
            cues.append(cur)
            cur = []
    if cur:
        cues.append(cur)
    out = []
    for g in cues:
        start = g[0][0]
        end = max(w[1] for w in g)
        text = " ".join(w[2] for w in g).strip()
        if text:
            out.append([start, max(end, start + min_dur), text])
    for i, c in enumerate(out):
        if i + 1 < len(out) and out[i + 1][0] < c[1] and out[i + 1][0] > c[0]:
            c[1] = out[i + 1][0]
        if c[1] <= c[0]:
            c[1] = c[0] + min_dur
    return [(s, e, t) for s, e, t in out]


def _seg_words(seg, start, end, text, edited=False):
    """Mots d'un segment brut, recalés sur [start, end] après retouches.

    - texte retouché ou mots absents (segment silencieux, vieux job) :
      répartition régulière des mots du texte sur la durée du segment ;
    - début/fin retouchés : glissement proportionnel des timestamps d'origine.
    """
    ws = [w for w in (seg.get("words") or [])
          if w.get("word") and str(w["word"]).strip()]
    if not ws or edited:
        toks = text.split()
        if not toks:
            return []
        step = max(0.05, (end - start) / len(toks))
        return [(start + i * step, min(end, start + (i + 1) * step), t)
                for i, t in enumerate(toks)]
    o0 = float(seg.get("start", start))
    o1 = float(seg.get("end", end))
    if abs(start - o0) > 0.001 or abs(end - o1) > 0.001:
        scale = (end - start) / (o1 - o0) if o1 > o0 else 1.0
        ws = [{**w, "start": start + (float(w["start"]) - o0) * scale,
               "end": start + (float(w["end"]) - o0) * scale} for w in ws]
    return [(float(w["start"]), float(w["end"]), str(w["word"]).strip())
            for w in ws]


def write_srt(cues, dst, offset=0.0):
    with open(dst, "w", encoding="utf-8") as f:
        n = 0
        for start, end, text in cues:
            text = text.strip()
            if not text:
                continue
            n += 1
            f.write(f"{n}\n{sec_to_srt(start + offset)} --> {sec_to_srt(end + offset)}\n{text}\n\n")
    return n


_MODEL_CACHE = {}


def rocm_python():
    """Chemin du python ROCm (venv tts-rocm) s'il a openai-whisper, sinon None.

    Test par existence du paquet (pas d'import : torch met ~4 s à charger).
    """
    import glob
    base = os.path.expanduser("~/.venvs/tts-rocm")
    py = os.path.join(base, "bin", "python")
    if os.path.isfile(py) and glob.glob(os.path.join(
            base, "lib", "python3*", "site-packages", "whisper", "__init__.py")):
        return py
    return None


_GPU_PROBE = None


def _gpu_available():
    """GPU utilisable ? Sonde via sous-processus isolé (jamais d'import torch ici).

    torch ROCm + faster-whisper dans un même processus = crash natif
    ('free(): invalid pointer'). Résultat mémorisé pour la session.
    """
    global _GPU_PROBE
    if _GPU_PROBE is None:
        py = rocm_python()
        if not py:
            _GPU_PROBE = False
        else:
            try:
                r = subprocess.run(
                    [py, "-c", "import torch; print(torch.cuda.is_available())"],
                    capture_output=True, text=True, timeout=180)
                _GPU_PROBE = r.stdout.strip().endswith("True")
            except Exception:  # noqa: BLE001
                _GPU_PROBE = False
    return _GPU_PROBE


def _load_model_cpu(model):
    from faster_whisper import WhisperModel
    return WhisperModel(model, device="cpu", compute_type="int8")


def _load_model_gpu(model):
    import whisper
    return whisper.load_model(model, device="cuda")


def transcribe_raw(src, language="auto", model="small", device="auto",
                   word_ts=False, music=False, prompt=None):
    """Transcrit src -> phrases brutes [{start, end, text, words?}] (sans découpe).

    device auto = GPU (openai-whisper + torch ROCm/CUDA, ~10x) si dispo, sinon CPU
    (faster-whisper int8). device gpu/cpu pour forcer. Lève ImportError si le
    backend demandé manque.
    word_ts : ajoute les timestamps par mot (nécessaire pour le mode mot à mot).
    music : chansons — VAD coupé (le chant n'est pas de la parole) et contexte
    coupé (évite les boucles d'hallucination sur les instrus). prompt : indice
    de contexte / extrait de paroles pour guider Whisper.
    """
    use_gpu = (device == "gpu") or (device == "auto" and _gpu_available())
    if device == "gpu" and not _gpu_available():
        raise RuntimeError("GPU demandée mais torch/cuda indisponible "
                           "(venv tts-rocm requis)")
    key = ("gpu" if use_gpu else "cpu", model)
    if key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[key] = _load_model_gpu(model) if use_gpu else _load_model_cpu(model)
        except ImportError as e:
            need = "openai-whisper + torch ROCm (venv tts-rocm)" if use_gpu else "faster-whisper"
            raise ImportError(f"backend {need} manquant : pip install {need.split(' (')[0]}") from e
    wm = _MODEL_CACHE[key]
    # Whisper veut du 16kHz mono : conversion tmp (évite les surprises mp3/m4a/webm).
    # Le wav est lu en PCM via stdlib + numpy et passé en tableau à Whisper :
    # ça contourne le décodeur PyAV (incompatibilité av>=15, cf. metadata_errors).
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav = tmp.name
    try:
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", src, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav],
                       check=True)
        import wave
        with wave.open(wav, "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
                raise RuntimeError("conversion ffmpeg inattendue (pas du 16kHz mono 16-bit)")
            raw = w.readframes(w.getnframes())
        try:
            import numpy as np
        except ImportError as e:
            raise ImportError("numpy manquant : pip install numpy") from e
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        lang = None if language == "auto" else language
        if use_gpu:
            kw = {"word_timestamps": word_ts, "condition_on_previous_text": not music,
                  "initial_prompt": prompt, "verbose": False}
            try:
                res = wm.transcribe(audio, language=lang, fp16=True, **kw)
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    # un repli fp32 doublerait la VRAM : inutile, remonter tel quel
                    raise
                res = wm.transcribe(audio, language=lang, fp16=False, **kw)
            out = []
            for s in res.get("segments", []):
                d = {"start": s["start"], "end": s["end"],
                     "text": (s["text"] or "").strip()}
                if word_ts and s.get("words"):
                    d["words"] = [{"start": w["start"], "end": w["end"],
                                   "word": w.get("word", "")} for w in s["words"]]
                out.append(d)
            return out
        segments, _info = wm.transcribe(
            audio, language=lang, vad_filter=not music,
            word_timestamps=word_ts, condition_on_previous_text=not music,
            initial_prompt=prompt)
        out = []
        for s in segments:
            d = {"start": s.start, "end": s.end, "text": (s.text or "").strip()}
            if word_ts and s.words:
                d["words"] = [{"start": w.start, "end": w.end, "word": w.word or ""}
                              for w in s.words]
            out.append(d)
        return out
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass


def build_cues(raw_segs, edits=None, max_chars=42, max_lines=2, offset=0.0,
               mode="phrases", words_per_cue=1):
    """Phrases brutes + retouches -> cues finales [(start, end, text)].

    edits : {index: {text?, start?, end?, deleted?}} — retouches de l'éditeur web.
    mode : "phrases" (découpage classique) ou "mots" (timestamps par mot,
    words_per_cue mots par sous-titre — 1 = mot à mot façon lyric video).
    """
    edits = edits or {}
    cues = []
    for i, seg in enumerate(raw_segs):
        e = edits.get(i, edits.get(str(i), {}))
        if e.get("deleted"):
            continue
        text = str(e.get("text", seg.get("text", ""))).strip()
        if not text:
            continue
        try:
            start = float(e.get("start", seg.get("start", 0)))
            end = float(e.get("end", seg.get("end", start + 1)))
        except (ValueError, TypeError):
            start, end = float(seg.get("start", 0)), float(seg.get("end", start + 1))
        if end <= start:
            end = start + 1.0
        if mode == "mots":
            words = [w for w in _seg_words(seg, start, end, text, "text" in e)
                     if any(ch.isalnum() for ch in w[2])]
            cues.extend(_words_cues(words, words_per_cue))
        else:
            cues.extend(split_segment(start, end, text, max_chars, max_lines))
    if mode == "mots":
        cues.sort(key=lambda c: c[0])
    if offset:
        cues = [(s + offset, e + offset, t) for s, e, t in cues]
    return cues


def transcribe_file(src, language="auto", model="small", offset=0.0, device="auto",
                    max_chars=42, max_lines=2, mode="phrases", words_per_cue=1,
                    music=False, prompt=None):
    """Transcrit src -> liste de cues finales (raccourci raw + build, flux direct)."""
    raw = transcribe_raw(src, language, model, device,
                         word_ts=(mode == "mots"), music=music, prompt=prompt)
    return build_cues(raw, None, max_chars, max_lines, offset, mode, words_per_cue)


def transcribe_one(src, language="auto", model="small", offset=0.0,
                   force=False, progress_cb=None, device="auto",
                   max_chars=DEF_CHARS, max_lines=DEF_LINES,
                   mode="phrases", words_per_cue=1, music=False, prompt=None):
    dst = out_path(src)
    if os.path.exists(dst) and not force and os.path.getmtime(dst) >= os.path.getmtime(src):
        return ("skip", src)
    try:
        cues = transcribe_file(src, language, model, offset, device, max_chars, max_lines,
                               mode, words_per_cue, music, prompt)
    except (ImportError, RuntimeError) as e:
        return ("fail", f"{src} ({e})")
    except subprocess.CalledProcessError as e:
        return ("fail", f"{src} (ffmpeg code {e.returncode})")
    except Exception as e:  # noqa: BLE001 - remonte lisible dans CLI/web
        msg = str(e)
        if "out of memory" in msg.lower():
            msg = (f"VRAM GPU insuffisante pour {model} "
                   "(carte 8 Go ? utilisez --model turbo)")
        return ("fail", f"{src} ({msg})")
    if not cues:
        hint = "" if music else " — chanson ? relancez avec --music"
        return ("fail", f"{src} (aucune parole détectée{hint})")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    n = write_srt(cues, dst)
    if progress_cb:
        progress_cb(1.0)
    return ("ok", f"{src} -> {dst} ({n} cues)")


def plan_files(files, language="auto", model="small"):
    plan = []
    for src in files:
        info = probe(src) or {}
        dur = info.get("duration", 0)
        dst = out_path(src)
        done = os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src)
        plan.append({"src": src, "dst": dst, "duration": dur,
                     "est": fmt_dur(dur) if dur else "?", "done": done})
    return plan


def main():
    ap = argparse.ArgumentParser(description="Audio/vidéo -> .srt pour DaVinci Resolve Free")
    ap.add_argument("sources", nargs="+", help="fichier(s) ou dossier(s) à transcrire")
    ap.add_argument("--language", choices=LANGS, default="auto",
                    help="langue audio : auto (défaut), fr, en")
    ap.add_argument("--model", choices=MODELS, default="small",
                    help="base=rapide, small=équilibré (défaut), medium=précis, "
                         "turbo=chansons/paroles rapide (~1,6 Go), "
                         "large-v3=qualité max (~3 Go, 12 Go de VRAM conseillés)")
    ap.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                    help="auto=GPU si dispo sinon CPU (défaut), gpu=force GPU, cpu=force CPU")
    ap.add_argument("--max-chars", type=int, default=DEF_CHARS,
                    help=f"caractères max par ligne (défaut {DEF_CHARS})")
    ap.add_argument("--max-lines", type=int, default=DEF_LINES,
                    help=f"lignes max par sous-titre (défaut {DEF_LINES})")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="décalage secondes ajouté aux timestamps (ex: 3600 si timeline à 01:00:00:00)")
    ap.add_argument("--mode", choices=MODES, default="phrases",
                    help="phrases=blocs classiques (défaut), mots=1 mot par sous-titre "
                         "façon lyric video (voir --words-per-cue)")
    ap.add_argument("--words-per-cue", type=int, default=1,
                    help="mots par sous-titre en mode mots (défaut 1, max 10)")
    ap.add_argument("--music", action="store_true",
                    help="chansons : coupe le filtre VAD et le contexte (chant + instrus)")
    ap.add_argument("--prompt", default=None,
                    help="indice de contexte ou extrait de paroles pour guider Whisper "
                         "(très efficace sur les chansons)")
    ap.add_argument("--force", action="store_true", help="retranscrit même si le .srt existe déjà")
    ap.add_argument("--jobs", type=int, default=1, help="fichiers en parallèle (défaut: 1, Whisper aime le séquentiel)")
    ap.add_argument("--estimate", action="store_true", help="affiche le plan (JSON) sans transcrire")
    a = ap.parse_args()

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("Erreur: ffmpeg/ffprobe introuvables (sudo apt install ffmpeg)")

    files = collect(a.sources)
    if not files:
        sys.exit("Rien à transcrire (extensions: %s)" % ", ".join(sorted(EXTS)))
    plan = plan_files(files, a.language, a.model)

    if a.estimate:
        print(json.dumps({"files": plan, "language": a.language,
                          "model": a.model, "offset": a.offset,
                          "device": a.device, "max_chars": a.max_chars,
                          "max_lines": a.max_lines, "mode": a.mode,
                          "words_per_cue": a.words_per_cue,
                          "music": a.music, "prompt": a.prompt},
                         indent=1, ensure_ascii=False))
        sys.exit(0)

    # vérifie le backend avant de lancer (message clair plutôt qu'échec par fichier)
    want_gpu = (a.device == "gpu") or (a.device == "auto" and _gpu_available())
    if a.device == "gpu" and not _gpu_available():
        sys.exit("Erreur: GPU demandée mais torch/cuda indisponible.\n"
                 "  Utilisez le venv ROCm : ~/.venvs/tts-rocm/bin/python transcrire.py … --device gpu")
    if want_gpu:
        try:
            import whisper  # noqa: F401
        except ImportError:
            sys.exit("Erreur: openai-whisper manquant.\n"
                     "  ~/.venvs/tts-rocm/bin/pip install openai-whisper")
    else:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            sys.exit("Erreur: faster-whisper manquant.\n"
                     "  Depuis le dépôt EdittingHub : ./install.sh --full\n"
                     "  (ou : python3 -m venv ~/.venvs/resolvesubs && "
                     "~/.venvs/resolvesubs/bin/pip install faster-whisper)")

    per = min(10, max(1, a.words_per_cue))
    details = f", mode={a.mode}"
    if a.mode == "mots":
        details += f" ({per} mot(s)/sous-titre)"
    if a.music:
        details += ", musique"
    if a.offset:
        details += f", offset=+{a.offset}s"
    print(f"EdittingHub sous-titres — {len(plan)} fichier(s), langue={a.language}, "
          f"modèle={a.model}, device={'GPU' if want_gpu else 'CPU'}{details}")
    if want_gpu:
        print("(backend openai-whisper + torch ROCm/CUDA, modèles dans ~/.cache/whisper)")
    elif a.model in ("small", "medium", "turbo", "large-v3"):
        size = {"small": "500 Mo", "medium": "1,5 Go",
                "turbo": "1,6 Go", "large-v3": "3 Go"}[a.model]
        print(f"(1er usage du modèle {a.model} : téléchargement "
              f"~{size} depuis HuggingFace, une seule fois — "
              "sans progression affichée, laissez tourner)")
    t0 = time.time()
    stats = {"ok": 0, "skip": 0, "fail": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {ex.submit(transcribe_one, p["src"], a.language, a.model,
                          a.offset, a.force, None, a.device,
                          a.max_chars, a.max_lines, a.mode, per,
                          a.music, a.prompt): p for p in plan}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            p = futs[fut]
            status, msg = fut.result()
            stats[status] += 1
            done += 1
            print(f"[{done}/{len(plan)}] {status.upper():4} {msg}", flush=True)
    print(f"Terminé en {fmt_dur(time.time() - t0)} : {stats['ok']} transcrits, "
          f"{stats['skip']} déjà OK, {stats['fail']} échecs.")
    print("Import Resolve : Media Pool → clic droit → Import Subtitle → "
          "Add Subtitle Track → Insert Selected Subtitles to Timeline Using Timecode.")
    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
