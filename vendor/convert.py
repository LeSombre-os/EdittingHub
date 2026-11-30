#!/usr/bin/env python3
"""Convertit des rushs génériques (vidéo/audio) vers deux cibles :
  - resolve (défaut) : formats lisibles dans DaVinci Resolve Free sous Linux
    (qui refuse H.264/H.265/AAC/AC3) :
      vidéo -> .mov DNxHR + PCM 48 kHz (downscale auto 4K->1080p Lanczos, sauf --keep-4k)
      audio seul (.m4a/.mp3/...) -> .wav PCM 48 kHz stéréo
  - export (--target export) : .mp4 H.264 High + AAC prêt à publier
    (petit côté <= 1080p, fps <= 60 ; audio seul ignoré).

Usage:
    python3 convert.py DOSSIER_OU_FICHIER [...] [--target resolve|export]
                     [--preset lb|sq|hq] [--jobs N]
                     [--force] [--keep-4k] [--no-hwaccel] [--gui] [--estimate]
    ./lancer.sh  (ouvre l'interface web)

Sorties: <parent>/CONVERTIS/<nom>.mov|.wav (resolve),
         <parent>/EXPORT/<nom>.mp4 (export).
Stdlib uniquement, ffmpeg + ffprobe requis.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

EXTS_VIDEO = {".mts", ".m2ts", ".mp4", ".m4v", ".mkv", ".avi", ".mov",
              ".mxf", ".ts", ".vob", ".webm"}
EXTS_AUDIO = {".m4a", ".mp3", ".aac", ".wav", ".flac", ".ogg", ".oga",
              ".opus", ".wma", ".aiff", ".aif"}
EXTS = EXTS_VIDEO | EXTS_AUDIO
PRESETS = ("lb", "sq", "hq")  # LB éco / SQ équilibré / HQ qualité
TARGETS = ("resolve", "export")
OUTDIRS = {"resolve": "CONVERTIS", "export": "EXPORT"}
# Débits indicatifs à 1080p25 (Mbps) pour estimer la taille avant conversion.
PRESET_MBPS = {"lb": 36, "sq": 145, "hq": 175}  # DNxHR
CRF = {"lb": 24, "sq": 20, "hq": 18}  # H.264 (cible Export)
EXPORT_MBPS = {"lb": 5, "sq": 9, "hq": 14}  # H.264, estimation disque
AAC_BPS = 192000
MAX_FPS = 60  # plafond Export
AUDIO_BPS = 48000 * 2 * 2  # PCM s16le stéréo 48 kHz = 192 ko/s
REF_PIXELS = 1920 * 1080
TARGET_H = 1080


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
                # ne jamais reconvertir nos propres sorties
                dirs[:] = [d for d in dirs if d not in set(OUTDIRS.values())]
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in EXTS:
                        files.append(os.path.join(root, n))
                if not recursive:
                    break
        else:
            print(f"[ignore] introuvable: {p}", file=sys.stderr)
    # déduplique en gardant l'ordre
    return list(dict.fromkeys(files))


def probe(src):
    """Retourne {has_video, has_audio, width, height, fps, duration} ou None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=index,codec_type,width,height,avg_frame_rate"
               ":stream_disposition=attached_pic:format=duration",
             "-of", "json", src],
            capture_output=True, text=True, timeout=60, check=True).stdout
        data = json.loads(out)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
            json.JSONDecodeError, FileNotFoundError):
        return None
    info = {"has_video": False, "has_audio": False, "width": 0,
            "height": 0, "fps": 0.0, "duration": 0.0}
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and not info["has_video"]:
            # Les MP3/M4A avec pochette embarquée exposent une stream
            # vidéo MJPEG en "attached_pic" : ce n'est pas de vraie vidéo,
            # ignorer pour traiter le fichier comme audio seul.
            if (st.get("disposition") or {}).get("attached_pic"):
                continue
            info["has_video"] = True
            info["width"] = int(st.get("width") or 0)
            info["height"] = int(st.get("height") or 0)
            num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
            try:
                info["fps"] = float(num) / float(den or 1)
            except (ValueError, ZeroDivisionError):
                pass
        elif st.get("codec_type") == "audio":
            info["has_audio"] = True
    try:
        info["duration"] = float(data.get("format", {}).get("duration") or 0)
    except (ValueError, TypeError):
        pass
    return info


def kind_of(src, info):
    if info is None:
        return "unknown"
    if info["has_video"]:
        return "video"
    if info["has_audio"]:
        return "audio"
    ext = os.path.splitext(src)[1].lower()
    if ext in EXTS_AUDIO:
        return "audio"  # garde-fou si ffprobe n'a rien vu
    return "unknown"


def out_path(src, kind, target="resolve"):
    parent = os.path.dirname(os.path.abspath(src))
    base = os.path.splitext(os.path.basename(src))[0]
    if target == "export":
        return os.path.join(parent, OUTDIRS["export"], base + ".mp4")
    ext = ".wav" if kind == "audio" else ".mov"
    return os.path.join(parent, OUTDIRS["resolve"], base + ext)


def out_dims(info, keep4k, target="resolve"):
    """Dimensions de sortie : plafonne le *petit côté* à 1080p (une 9:16
    1080x1920 reste intacte ; 4K -> 1080p), sauf --keep-4k en cible resolve."""
    w, h = info["width"], info["height"]
    cap = target == "export" or not keep4k
    if cap and w and h and min(w, h) > TARGET_H:
        f = TARGET_H / min(w, h)
        return (max(2, round(w * f)) // 2 * 2, max(2, round(h * f)) // 2 * 2,
                True)
    if w % 2 or h % 2:  # dimensions paires requises (DNxHR, H.264 yuv420p)
        return w // 2 * 2, h // 2 * 2, False
    return w, h, False


def estimate(src, info, kind, preset, keep4k, target="resolve"):
    """Taille de sortie approximative (octets), marge incluse."""
    dur = info.get("duration") if info else 0
    if kind == "audio":
        return int(AUDIO_BPS * (dur or os.path.getsize(src) / 32000)) * 11 // 10
    if dur:
        w, h, _ = out_dims(info, keep4k, target)
        fps = info.get("fps") or 25.0
        if target == "export":
            fps = min(fps, MAX_FPS)
            mbps = EXPORT_MBPS[preset] * (w * h / REF_PIXELS) * (fps / 25.0)
            return int(mbps * 1e6 / 8 * dur * 1.15) + int(AAC_BPS / 8 * dur)
        mbps = PRESET_MBPS[preset] * (w * h / REF_PIXELS) * (fps / 25.0)
        return int(mbps * 1e6 / 8 * dur * 1.15) + int(AUDIO_BPS * dur)
    return os.path.getsize(src) * 6  # repli sans durée : ~6x la source


def hwaccel_available():
    return os.path.exists("/dev/dri/renderD128")


def build_cmd(src, dst, kind, info, preset, keep4k, force, hwaccel,
              target="resolve"):
    cmd = ["ffmpeg", "-y" if force else "-n", "-hide_banner",
           "-loglevel", "error"]
    if kind == "video" and hwaccel:
        # Décodage GPU (ex : H.264 4K via VAAPI), traitement/encodage en CPU.
        cmd += ["-hwaccel", "vaapi", "-hwaccel_output_format", "yuv420p"]
    cmd += ["-i", src]
    if kind == "audio":
        cmd += ["-map", "0:a:0", "-c:a", "pcm_s16le",
                "-ar", "48000", "-ac", "2"]
    elif target == "export":
        cmd += ["-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "libx264", "-profile:v", "high",
                "-crf", str(CRF[preset]), "-preset", "medium",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "dnxhd", "-profile:v", f"dnxhr_{preset}",
                "-pix_fmt", "yuv422p",
                "-c:a", "pcm_s16le", "-ar", "48000"]
    w, h, downscaled = out_dims(info, keep4k, target)
    vf = []
    if kind == "video":
        if downscaled:
            vf.append(f"scale={w}:{h}:flags=lanczos")
        elif w != info["width"] or h != info["height"]:
            vf.append(f"scale={w}:{h}")
        if target == "export" and (info.get("fps") or 0) > MAX_FPS:
            vf.append(f"fps={MAX_FPS}")  # plafond Export
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-map_metadata", "0"]
    if target == "export":
        # +faststart utile pour la lecture progressive d'un mp4 léger.
        # Jamais en cible resolve : sur un DNxHR de plusieurs Go, ffmpeg
        # recopie tout le fichier après l'encodage (2e passe de plusieurs
        # minutes, fichier sans moov donc illisible, pic disque x2).
        cmd += ["-movflags", "+faststart"]
    cmd.append(dst)
    return cmd


def run_ffmpeg(cmd, duration, progress_cb):
    """Exécute ffmpeg ; appelle progress_cb(0..1) si demandé (via -progress)."""
    if progress_cb is None or not duration:
        subprocess.run(cmd, check=True)
        return
    cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                         stderr=subprocess.DEVNULL)
    try:
        for line in p.stdout:
            if line.startswith("out_time_ms="):
                try:
                    frac = int(line.split("=")[1]) / 1e6 / duration
                    progress_cb(min(1.0, max(0.0, frac)))
                except ValueError:
                    pass
    finally:
        p.stdout.close()
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def convert_one(src, preset, force, keep4k=True, hwaccel=True,
                progress_cb=None, target="resolve"):
    info = probe(src)
    kind = kind_of(src, info)
    if kind == "unknown" or info is None:
        return ("fail", f"{src} (illisible par ffprobe)")
    if target == "export" and kind == "audio":
        return ("skip", src)  # la cible Export ne prend que la vidéo
    dst = out_path(src, kind, target)
    if (os.path.exists(dst) and not force
            and os.path.getmtime(dst) >= os.path.getmtime(src)):
        return ("skip", src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # Écriture dans un fichier temporaire puis rename atomique : un arrêt en
    # cours de route ne laisse jamais un .mov sans moov présenté comme fini
    # (et donc "déjà OK" au prochain scan).
    tmp = os.path.join(os.path.dirname(dst), ".part-" + os.path.basename(dst))
    use_hw = hwaccel and kind == "video" and hwaccel_available()
    try:
        run_ffmpeg(build_cmd(src, tmp, kind, info, preset, keep4k,
                             True, use_hw, target),
                   info.get("duration"), progress_cb)
    except subprocess.CalledProcessError as e:
        if use_hw:  # repli CPU si le décodage GPU échoue
            try:
                run_ffmpeg(build_cmd(src, tmp, kind, info, preset,
                                     keep4k, True, False, target),
                           info.get("duration"), progress_cb)
            except subprocess.CalledProcessError as e2:
                rm_partial(tmp)
                return ("fail", f"{src} (ffmpeg code {e2.returncode})")
        else:
            rm_partial(tmp)
            return ("fail", f"{src} (ffmpeg code {e.returncode})")
    if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        rm_partial(tmp)
        return ("fail", f"{src} (sortie vide)")
    os.replace(tmp, dst)
    return ("ok", src)


def plan_files(files, preset, keep4k, target="resolve"):
    """Probing + estimation pour chaque fichier (rapide, sans convertir)."""
    plan = []
    for src in files:
        info = probe(src)
        kind = kind_of(src, info)
        if kind == "audio" and target == "export":
            kind = "ignored"  # la cible Export ne prend que la vidéo
        kept = kind not in ("unknown", "ignored")
        plan.append({"src": src, "kind": kind,
                     "dst": out_path(src, kind, target) if kept else "",
                     "duration": (info or {}).get("duration", 0),
                     "width": (info or {}).get("width", 0),
                     "height": (info or {}).get("height", 0),
                     "est": estimate(src, info or {}, kind, preset, keep4k,
                                     target) if kept else 0})
    return plan


def rm_partial(dst):
    """Supprime un fichier de sortie partiel (échec en cours de conversion)."""
    try:
        if os.path.exists(dst):
            os.remove(dst)
    except OSError:
        pass


def check_space(plan):
    """need<=free ? + marge 20 %. Retourne (fits, margin_ok, free, need)."""
    need = sum(p["est"] for p in plan)
    dirs = {os.path.dirname(p["dst"]) for p in plan if p["dst"]}
    worst = None
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        free = shutil.disk_usage(d).free
        if worst is None or free < worst:
            worst = free
    worst = worst or 0
    return need <= worst, int(need * 1.2) <= worst, worst, need


def gui_open(title, text):
    """Ouvre zenity --progress, retourne le proc ou None si indisponible."""
    try:
        p = subprocess.Popen(
            ["zenity", "--progress", "--title=" + title, "--text=" + text,
             "--percentage=0", "--auto-close", "--no-cancel", "--width=500"],
            stdin=subprocess.PIPE, text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, OSError):
        return None
    time.sleep(0.3)
    if p.poll() is not None:  # mort aussitôt (pas de serveur X)
        return None
    return p


def gui_update(p, pct, status):
    """Envoie progression + texte. Retourne False si la fenêtre est fermée."""
    try:
        if p.poll() is not None:
            return False
        p.stdin.write(f"{pct}\n#{status}\n")
        p.stdin.flush()
        return True
    except (BrokenPipeError, OSError, ValueError):
        return False


def gui_close(p):
    try:
        p.stdin.close()
    except (BrokenPipeError, OSError, ValueError):
        pass
    try:
        p.wait(timeout=5)
    except Exception:
        p.kill()


def gui_info(title, text):
    try:
        subprocess.run(["zenity", "--info", "--title=" + title,
                        "--width=500", "--text=" + text],
                       check=False, stderr=subprocess.DEVNULL, timeout=120)
    except (FileNotFoundError, OSError):
        pass


def main():
    ap = argparse.ArgumentParser(
        description="Formats génériques -> DNxHR+PCM / WAV (Resolve Free Linux) "
                    "ou MP4 H.264/AAC (Export)")
    ap.add_argument("sources", nargs="+", help="fichier(s) ou dossier(s) à convertir")
    ap.add_argument("--target", choices=TARGETS, default="resolve",
                    help="resolve=DNxHR lisible par Resolve Free (défaut) ; "
                         "export=MP4 H.264/AAC à publier")
    ap.add_argument("--preset", choices=PRESETS, default="sq",
                    help="lb=léger, sq=équilibré (défaut), hq=qualité")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2),
                    help="conversions en parallèle (défaut: nproc-2)")
    ap.add_argument("--force", action="store_true",
                    help="reconvertit même si la sortie existe déjà")
    ap.add_argument("--keep-4k", action="store_true",
                    help="cible resolve uniquement : garde la 4K "
                         "(défaut: downscale 1080p Lanczos)")
    ap.add_argument("--no-hwaccel", action="store_true",
                    help="désactive le décodage GPU")
    ap.add_argument("--gui", action="store_true",
                    help="fenêtre de progression (zenity, sinon repli terminal)")
    ap.add_argument("--estimate", action="store_true",
                    help="affiche l'estimation (JSON) sans convertir")
    a = ap.parse_args()

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("Erreur: ffmpeg/ffprobe introuvables (sudo apt install ffmpeg)")

    files = collect(a.sources)
    if not files:
        sys.exit("Rien à convertir (extensions: %s)" % ", ".join(sorted(EXTS)))

    plan = plan_files(files, a.preset, a.keep_4k, a.target)
    bad = [p["src"] for p in plan if p["kind"] == "unknown"]
    for b in bad:
        print(f"[ignore] illisible: {b}", file=sys.stderr)
    for p in plan:
        if p["kind"] == "ignored":
            print(f"[ignore] audio seul (cible Export = vidéo) : {p['src']}",
                  file=sys.stderr)
    plan = [p for p in plan if p["kind"] not in ("unknown", "ignored")]
    if not plan:
        sys.exit("Rien de lisible à convertir.")
    total = len(plan)
    outdirs = sorted({os.path.dirname(p["dst"]) for p in plan})

    if a.estimate:
        fits, margin_ok, free, need = check_space(plan)
        print(json.dumps({"files": plan, "need": need, "free": free,
                          "space_ok": fits, "margin_ok": margin_ok}, indent=1))
        sys.exit(0 if fits else 2)

    fits, margin_ok, free, need = check_space(plan)
    if not fits:
        sys.exit(f"Erreur: espace insuffisant ({fmt_size(free)} libres, "
                 f"~{fmt_size(need)} requis). Libérez de l'espace ou "
                 f"utilisez --preset lb.")
    if not margin_ok:
        print(f"Attention: marge disque faible ({fmt_size(free)} libres, "
              f"~{fmt_size(need)} requis) — risque de disque plein.",
              file=sys.stderr)

    hw = "GPU+CPU" if (not a.no_hwaccel and hwaccel_available()) else "CPU"
    mode = (f"dnxhr_{a.preset}" if a.target == "resolve"
            else f"h264 crf{CRF[a.preset]}")
    print(f"EdittingHub conversion — {total} fichier(s), cible={a.target}, "
          f"preset {mode}, jobs={a.jobs}, décodage={hw}")
    for s in a.sources:
        print(f"  Source : {s}")
    for d in outdirs:
        print(f"  Sortie : {d}/")
    print(f"  Poids estimé : ~{fmt_size(need)}")

    gui = None
    if a.gui:
        if shutil.which("zenity") and os.environ.get("DISPLAY"):
            dest = outdirs[0] + "/" + (f" (+{len(outdirs) - 1})" if len(outdirs) > 1 else "")
            gui = gui_open("EdittingHub conversion", f"{total} fichier(s), preset {mode} → {dest}")
            if gui is None:
                print("(interface graphique indisponible, suite en terminal)", file=sys.stderr)
        else:
            print("(zenity indisponible, suite en terminal)", file=sys.stderr)

    t0 = time.time()
    stats = {"ok": 0, "skip": 0, "fail": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        pending = {ex.submit(convert_one, p["src"], a.preset, a.force,
                             a.keep_4k, not a.no_hwaccel,
                             target=a.target): (p, time.time())
                   for p in plan}
        done = 0
        for fut in concurrent.futures.as_completed(pending):
            p, started = pending.pop(fut)
            src = p["src"]
            status, info_msg = fut.result()
            stats[status] += 1
            done += 1
            dur = time.time() - started
            elapsed = time.time() - t0
            rem = total - done
            eta = f", fin dans ~{fmt_dur(elapsed / done * rem)}" if done and rem else ""
            running = [os.path.basename(q["src"]) for (q, _) in pending.values()][:2]
            extra = f" +{len(pending) - 2}" if len(pending) > 2 else ""
            cur = (", ".join(running) + extra) if running else os.path.basename(src)
            print(f"[{done}/{total}] {status.upper():4} {os.path.basename(src)} "
                  f"(en {dur:.0f}s, écoulé {fmt_dur(elapsed)}{eta})", flush=True)
            if gui:
                pct = done * 100 // total
                st = (f"Fichier {done}/{total} — en cours : {cur} — "
                      f"restants : {rem} — écoulé {fmt_dur(elapsed)}{eta}")
                if not gui_update(gui, pct, st):
                    gui_close(gui)
                    gui = None
                    print("(fenêtre fermée, suite en terminal)", file=sys.stderr)

    gui_ok = gui is not None
    if gui:
        gui_update(gui, 100, "Terminé !")
        gui_close(gui)

    elapsed = time.time() - t0
    size = sum(os.path.getsize(p["dst"]) for p in plan if os.path.exists(p["dst"]))
    summary = (f"Terminé en {fmt_dur(elapsed)} : {stats['ok']} convertis, "
               f"{stats['skip']} déjà OK, {stats['fail']} échecs.\n"
               f"Sortie ({fmt_size(size)}) :\n" + "\n".join(f"  {d}/" for d in outdirs))
    print(summary)
    if gui_ok:
        gui_info("EdittingHub conversion — terminé", summary)
    if stats["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
