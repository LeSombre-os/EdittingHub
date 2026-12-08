#!/usr/bin/env python3
"""Tests autonomes de ``app/services/srt_rewrite.py`` — assert uniquement.

    python3 tests/test_srt_rewrite.py

Aucun pytest, aucun réseau externe, aucun fichier hors ``tempfile``.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import srt_rewrite as m  # noqa: E402

_CHECKS = 0


def check(condition, label):
    """Assertion comptée (message = ce qui devait être vrai)."""
    global _CHECKS
    _CHECKS += 1
    assert condition, label


def _raise(*_args, **_kwargs):
    """Simule un serveur LLM injoignable / une panne."""
    raise OSError("connexion refusée")


def _regroup(words, sizes):
    """Reconstruit les groupes pour vérifier la concaténation."""
    out, k = [], 0
    for size in sizes:
        out.extend(words[k:k + size])
        k += size
    return out


SRT_CRLF = (
    "\ufeff1\r\n00:00:01,000 --> 00:00:02,500\r\nBonjour, le monde.\r\n\r\n"
    "2\r\n00:00:03,000 --> 00:00:04,250\r\nLa maison est grande.\r\n\r\n"
    "3\r\n00:00:05,000 --> 00:00:06,000\r\nPremière ligne\r\nSeconde ligne\r\n"
)
SRT_CRLF_EXPECTED = (
    "1\n00:00:01,000 --> 00:00:02,500\nBonjour, le monde.\n\n"
    "2\n00:00:03,000 --> 00:00:04,250\nLa maison est grande.\n\n"
    "3\n00:00:05,000 --> 00:00:06,000\nPremière ligne\nSeconde ligne\n\n"
)
SRT_FID = ("1\n00:00:00,000 --> 00:00:02,000\nLa maison est grande.\n\n"
           "2\n00:00:02,000 --> 00:00:04,500\nC'est d'un autre monde !\n")
SRT_LONG = ("1\n00:00:00,000 --> 00:00:05,000\n"
            "la anticonstitutionnellement dans le monde entier\n")
SRT_PROF = "1\n00:00:00,000 --> 00:00:02,000\nPutain, c'est génial.\n"
SRT_A = "1\n00:00:00,000 --> 00:00:01,000\nBonjour le monde.\n"
SRT_B = "1\n00:00:01,000 --> 00:00:02,500\nPutain, c'est grand.\n"
SRT_C = "1\n00:00:00,000 --> 00:00:01,000\nSauvegarde à ne pas toucher.\n"


# ── 1. Aller-retour parse/format (CRLF + BOM) ─────────────────────────────

def test_roundtrip_crlf_bom():
    cues = m.parse_srt(SRT_CRLF)
    check(len(cues) == 3, "3 blocs lus")
    check(cues[0]["start"] == 1.0 and cues[0]["end"] == 2.5, "timecodes décodés")
    out = m.format_srt(cues)
    check(out == SRT_CRLF_EXPECTED, "format_srt canonique")
    check("\r" not in out and "\ufeff" not in out, "ni CR ni BOM en sortie")
    check(out.endswith("\n\n"), "ligne vide finale")
    check(m.parse_srt(out) == cues, "parse(format(parse)) stable")
    check(m.format_srt([{"index": 7, "start": 0, "end": 1, "text": "x"}],
                       renumber=False).startswith("7\n"), "renumber=False")
    check(m.format_srt([]) == "", "aucun bloc → chaîne vide")


def test_parse_tolerant():
    broken = ("pas un srt\n\n1\nxx --> yy\nbloc ignoré\n\n"
              "2\n00:00:01.500 --> 00:00:02.000\nPoint décimal\n\n"
              "3\n00:00:02,000 --> 00:00:01,000\ninversé\n")
    cues = m.parse_srt(broken)
    check(len(cues) == 1, "seul le bloc valide est gardé")
    check(cues[0]["start"] == 1.5, "point décimal toléré")
    check(cues[0]["text"] == "Point décimal", "texte lu")
    check(m.parse_srt("") == [] and m.parse_srt(None) == [], "vide toléré")


# ── 2. Ponctuation / contractions ─────────────────────────────────────────

def test_punctuation_and_contractions():
    words = m.split_words("C'est d'un autre, monde ! … « oui » ? ; : .")
    check(words == ["C'est", "d'un", "autre", "monde", "oui"],
          f"mots nettoyés : {words}")
    check(not any(ch in w for w in words for ch in ",.!?:;…«»"),
          "ponctuation retirée")
    typo = m.split_words("J’ai l’ami")
    check(typo == ["J'ai", "l'ami"], f"apostrophes : {typo}")


# ── 3. Regroupement lexical ───────────────────────────────────────────────

def test_grouping():
    words = ["la", "maison", "est", "grande"]
    sizes = m.group_words(words)
    check(sizes == [2, 2], f"groupes liants : {sizes}")
    check(sum(sizes) == len(words), "somme == nb mots")
    check(all(1 <= s <= m.DEFAULT_MAX_WORDS for s in sizes), "bornes 1..2")
    check(_regroup(words, sizes) == words, "concaténation fidèle")
    plein = ["chien", "mange", "os", "vite"]
    check(m.group_words(plein) == [1, 1, 1, 1], "mot plein jamais attaché")
    autres = ["dans", "le", "monde", "grande", "il", "y", "a"]
    g = m.group_words(autres)
    check(sum(g) == len(autres) and max(g) <= 2, f"invariants : {g}")
    check(g[:2] == [2, 1] and g[3:] == [2, 1], f"liants : {g}")
    check(_regroup(autres, g) == autres, "concaténation fidèle (2)")


# ── 4. Continuité stricte des timecodes ───────────────────────────────────

def test_continuity():
    out = m.rewrite_cues(m.parse_srt(SRT_FID))
    check(len(out) == 5, f"5 blocs en sortie : {len(out)}")
    for i in range(len(out) - 1):
        check(out[i]["end"] == out[i + 1]["start"], f"continuité bloc {i}")
    for cue in out:
        check(cue["end"] > cue["start"], "durée strictement positive")
    zero = m.rewrite_cues([{"start": 1.0, "end": 1.0, "text": "bonjour"}])
    check(abs(zero[0]["end"] - zero[0]["start"] - 0.05) < 1e-9,
          "plancher 0,05 s sur bloc nul")
    overlap = m.rewrite_cues([{"start": 5.0, "end": 5.0, "text": "a b"},
                              {"start": 1.0, "end": 2.0, "text": "c d"}])
    check(all(c["end"] > c["start"] for c in overlap),
          "jamais de bloc nul même en désordre")


# ── 5. Fidélité du texte et timecode final ────────────────────────────────

def test_fidelity():
    cues = m.parse_srt(SRT_FID)
    out = m.rewrite_cues(cues)
    src = " ".join(w for c in cues for w in m.split_words(c["text"]))
    dst = " ".join(w for c in out for w in m.split_words(c["text"]))
    check(src == dst, f"fidélité : {src!r} != {dst!r}")
    check(abs(out[-1]["end"] - cues[-1]["end"]) < 0.002, "timecode final conservé")
    text, stats = m.rewrite_srt(SRT_FID)
    check(stats["words"] == 8 and stats["groups"] == 5, f"stats : {stats}")
    check(stats["cues_in"] == 2 and stats["cues_out"] == 5, "stats blocs")
    check(abs(stats["duration"] - 4.5) < 1e-6, "durée")
    check(set(stats) == {"cues_in", "cues_out", "words", "groups",
                         "masked", "duration"}, "clés de stats")
    check("00:00:04,500" in text, "timecode SRT en sortie")


# ── 6. Largeur de ligne (max_chars) ───────────────────────────────────────

def test_max_chars():
    text, stats = m.rewrite_srt(SRT_LONG, max_chars=18)
    check(stats["groups"] >= 2, "blocs découpés")
    lines = [ln for c in m.parse_srt(text) for ln in c["text"].split("\n")]
    for line in lines:
        check(len(line) <= 18 or len(line.split()) == 1,
              f"ligne trop longue : {line!r}")
    check(any(line == "anticonstitutionnellement" for line in lines),
          "mot long sur sa propre ligne, intact")
    words = " ".join(w for c in m.parse_srt(text) for w in m.split_words(c["text"]))
    check(words == "la anticonstitutionnellement dans le monde entier",
          f"aucun mot perdu : {words!r}")


# ── 7. Masquage des gros mots ─────────────────────────────────────────────

def test_masking():
    text, stats = m.rewrite_srt(SRT_PROF)
    check("*****" in text, "gros mot masqué")
    check("utain" not in text, "forme d'origine absente")
    check(stats["masked"] == 1, f"compteur : {stats['masked']}")
    plain, stats2 = m.rewrite_srt(SRT_PROF, mask_profanity=False)
    check("Putain" in plain, "option de désactivation")
    check(stats2["masked"] == 0, "aucun masquage si désactivé")
    check(m._is_profane("Merdes") and m._is_profane("enculé"),
          "pluriel et accents reconnus")
    check(not m._is_profane("contenu") and not m._is_profane("salon"),
          "pas de faux positif sur mot plus long")


# ── 8. Validation des groupes (LLM) ───────────────────────────────────────

def test_groups_validation():
    cues = m.parse_srt(SRT_FID)  # 8 mots
    for label, bad in (("somme", [2, 1]),
                       ("taille", [3, 1, 1, 1, 1, 1]),
                       ("type", [2.0, 1, 1, 2, 1, 1])):
        try:
            m.rewrite_cues(cues, groups=bad)
            check(False, f"groups {label} invalide doit lever")
        except ValueError:
            check(True, f"groups {label} invalide → ValueError")
    out = m.rewrite_cues(cues, groups=[2, 1, 1, 2, 1, 1])
    check(len(out) == 6, f"groupes explicites : {len(out)}")
    check(" ".join(w for c in out for w in m.split_words(c["text"]))
          == "La maison est grande C'est d'un autre monde", "texte conservé")
    check(len(m.rewrite_cues(cues, groups_fn=lambda w, n: None)) == 5,
          "groups_fn None → heuristique")
    check(len(m.rewrite_cues(cues, groups_fn=lambda w, n: [9])) == 5,
          "groups_fn faux → heuristique")
    check(len(m.rewrite_cues(cues, groups_fn=_raise)) == 5,
          "groups_fn qui lève → heuristique")


# ── 9. Lot de fichiers et idempotence ─────────────────────────────────────

def test_batch():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "a.srt").write_text(SRT_A, encoding="utf-8")
        (d / "b.srt").write_text(SRT_B, encoding="utf-8")
        (d / "c.orig.srt").write_text(SRT_C, encoding="utf-8")

        first = m.rewrite_batch([str(d)])
        check(first["ok"] == 2 and first["fail"] == 0, f"lot 1 : {first['ok']}")
        check(first["error"] is None, "pas d'erreur globale")
        check((d / "a.orig.srt").exists() and (d / "b.orig.srt").exists(),
              "backups créés")
        check((d / "a.orig.srt").read_text(encoding="utf-8") == SRT_A,
              "backup = original")
        check((d / "c.orig.srt").read_text(encoding="utf-8") == SRT_C,
              "orig étranger intact")

        snapshot = {n: (d / n).read_text(encoding="utf-8")
                    for n in ("a.srt", "b.srt")}
        second = m.rewrite_batch([str(d)])
        check(second["ok"] == 2 and second["fail"] == 0, "lot 2")
        check({n: (d / n).read_text(encoding="utf-8") for n in snapshot}
              == snapshot, "2e passage idempotent")
        check((d / "a.orig.srt").read_text(encoding="utf-8") == SRT_A,
              "backup jamais écrasé")
        check(first["files"][0]["stats"]["cues_in"] == 1, "stats par fichier")


def test_batch_errors():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        empty = m.rewrite_batch([str(d)])
        check(empty["ok"] == 0 and empty["error"], "dossier vide → erreur")
        missing = m.rewrite_batch([str(d / "absent.srt")])
        check(missing["fail"] == 1 and missing["files"][0]["error"],
              "fichier absent compté en échec")
        bad = d / "mauvais.srt"
        bad.write_text("pas un srt\n", encoding="utf-8")
        try:
            m.rewrite_file(bad)
            check(False, "SRT illisible doit lever")
        except ValueError:
            check(True, "SRT illisible → ValueError")
        check(bad.read_text(encoding="utf-8") == "pas un srt\n",
              "source jamais vidée")


# ── 10. LLM : pas d'URL ───────────────────────────────────────────────────

def test_llm_without_url():
    old = os.environ.pop("EDITTINGHUB_LLM_URL", None)
    try:
        check(m.llm_group_words(["la", "maison"]) is None, "sans URL → None")
        check(m.llm_group_words([]) == [], "liste vide → []")
        check(m.llm_group_words(["seul"]) == [1], "un mot → [1]")
    finally:
        if old is not None:
            os.environ["EDITTINGHUB_LLM_URL"] = old


# ── 11. LLM : serveur factice et replis ───────────────────────────────────

def test_llm_fallback():
    old_http, old_model = m._http_json, m._resolve_model
    m._resolve_model = lambda *a, **k: "faux.gguf"
    try:
        m._http_json = _raise
        check(m.llm_group_words(["la", "maison"],
                                url="http://127.0.0.1:8477") is None,
              "serveur absent → None")

        def _fake(content):
            return lambda *a, **k: {"choices": [{"message": {"content": content}}]}

        m._http_json = _fake("la maison / est")
        check(m.llm_group_words(["la", "maison", "est"],
                                url="http://127.0.0.1:8477") == [2, 1],
              "séparateurs « / » acceptés")

        # Groupe trop long : raboté par les règles, jamais accepté tel quel.
        m._http_json = _fake("la maison de / mon / père")
        check(m.llm_group_words(["la", "maison", "de", "mon", "père"],
                                url="http://127.0.0.1:8477") == [2, 1, 1, 1],
              "groupe de 3 raboté en 2+1")

        m._http_json = _fake("la maison / est grande")
        check(m.llm_group_words(["la", "maison", "est"],
                                url="http://127.0.0.1:8477") is None,
              "mot ajouté → None")

        m._http_json = _fake("la / maison")
        check(m.llm_group_words(["la", "maison", "est"],
                                url="http://127.0.0.1:8477") is None,
              "mot manquant → None")

        m._http_json = _fake("la / maison / est / grande")
        check(m.llm_group_words(["la", "maison", "est", "grande"],
                                url="http://127.0.0.1:8477") is None,
              "aucun regroupement → None")

        m._http_json = _fake("pas de séparateur ici")
        check(m.llm_group_words(["la", "maison"],
                                url="http://127.0.0.1:8477") is None,
              "réponse vide de sens → None")
    finally:
        m._http_json, m._resolve_model = old_http, old_model


def test_llm_status():
    old_http, old_model = m._http_json, m._resolve_model
    old_env = os.environ.pop("EDITTINGHUB_LLM_URL", None)
    try:
        m._resolve_model = lambda *a, **k: None
        m._http_json = _raise
        status = m.llm_status()
        check(status["available"] is False and status["server"] is None,
              f"statut hors ligne : {status}")
        check(bool(status["error"]), "erreur renseignée")
        check(set(status) == {"available", "url", "model", "server", "error"},
              "clés de llm_status")

        os.environ["EDITTINGHUB_LLM_URL"] = "http://127.0.0.1:8477"
        m._http_json = lambda *a, **k: {"data": []}
        m._resolve_model = lambda *a, **k: "faux.gguf"
        status = m.llm_status()
        check(status["available"] is True and status["server"] == "local",
              f"statut en ligne : {status}")
        check(status["url"] == "http://127.0.0.1:8477", "URL retenue")
        check(status["model"] == "faux.gguf", "modèle retenu")
    finally:
        m._http_json, m._resolve_model = old_http, old_model
        os.environ.pop("EDITTINGHUB_LLM_URL", None)
        if old_env is not None:
            os.environ["EDITTINGHUB_LLM_URL"] = old_env


# ── 12. Lot avec LLM : repli silencieux et compteurs ──────────────────────

def test_batch_llm_fallback():
    old = m.llm_group_words
    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.srt").write_text(SRT_A, encoding="utf-8")
            (d / "b.srt").write_text(SRT_B, encoding="utf-8")
            m.llm_group_words = lambda *a, **k: None
            res = m.rewrite_batch([str(d)], llm=True)
            check(res["ok"] == 2 and res["fail"] == 0, "LLM None → fichiers OK")
            check(res["llm_fallback"] == 2 and res["llm_used"] == 0,
                  f"repli compté : {res}")
            check("*****" in (d / "b.srt").read_text(encoding="utf-8"),
                  "contenu réécrit malgré le repli")
            check(all(e["ok"] for e in res["files"]), "chaque fichier OK")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.srt").write_text(SRT_A, encoding="utf-8")
            (d / "b.srt").write_text(SRT_B, encoding="utf-8")
            m.llm_group_words = _raise
            res = m.rewrite_batch([str(d)], llm=True)
            check(res["ok"] == 2 and res["llm_fallback"] == 2,
                  "LLM qui lève → repli, aucune exception")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.srt").write_text(SRT_A, encoding="utf-8")
            (d / "b.srt").write_text(SRT_B, encoding="utf-8")
            m.llm_group_words = lambda words, **k: [1] * len(words)
            res = m.rewrite_batch([str(d)], llm=True)
            check(res["llm_used"] == 2 and res["llm_fallback"] == 0,
                  f"LLM utilisé : {res}")
    finally:
        m.llm_group_words = old


def main():
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    for name, fn in tests:
        fn()
        print(f"  OK  {name}")
    print(f"{len(tests)} tests OK — {_CHECKS} assertions")
    return 0


if __name__ == "__main__":
    sys.exit(main())

