
import json, re
from pathlib import Path
from transformers import pipeline
import whisper

INPUT_DIR = "videos"
TRANSCRIPTS_DIR = "transcripts"
OUT_JSON = "video_tags.json"
WHISPER_MODEL = "base"    
DEVICE = None             
CHUNK_WORDS = 800           
USE_TITLE_CUE = True
KEYWORD_WEIGHT = 0.8        
CATEGORIES = [
    "Keynote",
    "Interview",
    "Panel",
    "Demonstration (demo)",
    "Presentation",
    "Launch",
    "Award / recognition",
    "Workshop",
]
EXPANDED = {
    "Keynote": "keynote address, plenary, opening keynote",
    "Interview": "interview, fireside chat, Q&A conversation",
    "Panel": "panel discussion, moderated multi-speaker Q&A",
    "Demonstration (demo)": "live demonstration, product demo, hands-on walkthrough",
    "Presentation": "conference presentation, talk, lecture, startup pitch presentation, demo day presentation",
    "Launch": "product launch, announcement, unveiling, release",
    "Award / recognition": "awards ceremony, recognition of winners and finalists",
    "Workshop": "interactive workshop, hands-on training, tutorial",
}
KW = {
    "Keynote": ["keynote", "plenary", "opening keynote", "closing keynote", "keynote address"],
    "Interview": ["interview", "fireside chat", "in conversation with", "host", "guest", "q&a", "q & a"],
    "Panel": ["panel", "panelist", "panelists", "moderator", "roundtable", "panel discussion"],
    "Demonstration (demo)": ["demo", "demonstration", "walkthrough", "live demo", "show you how", "wallet", "seed phrase", "private key"],
    "Presentation": [
        "presentation", "talk", "speaker", "deck", "slides", "please welcome", "the next presentation",
        "pitch", "pitches", "pitching", "showcase", "demo day", "cohort", "judges", "accelerator", "agm", "annual general meeting"
    ],
    "Launch": ["launch", "announcement", "announce", "announcing", "unveil", "introduce", "introduction", "release"],
    "Award / recognition": ["award", "awards", "winner", "winners", "finalist", "finalists", "ceremony",
                            "recognition", "congratulations", "honour", "honor", "recipient", "recipients", "wall of fame"],
    "Workshop": ["workshop", "hands-on", "hands on", "training", "tutorial", "exercise", "exercises", "lab", "practical", "facilitator"],
}

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def find_mp4s(folder):
    p = Path(folder)
    if not p.exists():
        return []
    return sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".mp4"])

def _norm_name(s):
    s = s.replace("–", "-").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def _build_tx_index(transcripts_dir):
    idx = {}
    for pat in ("*.txt", "*.TXT"):
        for t in Path(transcripts_dir).glob(pat):
            idx[_norm_name(t.stem)] = t
    return idx

def find_transcript_for(mp4_path, transcripts_dir, tx_index):
    key = _norm_name(mp4_path.stem)
    return tx_index.get(key, Path(transcripts_dir) / f"{mp4_path.stem}.txt")


def read_or_transcribe(whisper_model, mp4_path, transcript_path):
    if transcript_path.exists() and transcript_path.stat().st_size > 0:
        print(f"[Use] {transcript_path.name}")
        return transcript_path.read_text(encoding="utf-8")
    print(f"[Transcribe] {mp4_path.name}")
    result = whisper_model.transcribe(str(mp4_path))
    text = result.get("text") or ""
    transcript_path.write_text(text, encoding="utf-8")
    print(f"[Saved] {transcript_path}")
    return text

def chunks_by_words(text, words_per_chunk=CHUNK_WORDS):
    words = text.split()
    return [" ".join(words[i:i+words_per_chunk]) for i in range(0, len(words), words_per_chunk)]

def count_keywords(text, title):
    txt = (title + "\n" + text).lower()
    counts = {lab: 0 for lab in CATEGORIES}
    for lab, kws in KW.items():
        for kw in kws:
            pat = r"\b" + re.escape(kw).replace(r"\ ", r"[\s\-]+") + r"\b"
            hits = len(re.findall(pat, txt, flags=re.IGNORECASE))
            counts[lab] += hits
    return counts

def classify_single_label(zs, text, title, labels, expanded_map):
    if not text.strip():
        return {"label": None, "confidence": 0.0, "prob_avg": 0.0, "chunks": 0}
    if USE_TITLE_CUE and title:
        text = f"Title: {title}. " + text
    expanded = [f"{lab} ({expanded_map[lab]})" for lab in labels]
    back = {expanded[i]: labels[i] for i in range(len(labels))}

    votes = {lab: 0 for lab in labels}
    prob_totals = {lab: 0.0 for lab in labels}
    prob_counts = {lab: 0 for lab in labels}
    parts = chunks_by_words(text, CHUNK_WORDS)
    for chunk in parts:
        res = zs(sequences=chunk, candidate_labels=expanded, multi_label=False)
        top_exp = res["labels"][0]
        top_lab = back[top_exp]
        votes[top_lab] += 1
        for el, sc in zip(res["labels"], res["scores"]):
            prob_totals[back[el]] += float(sc)
            prob_counts[back[el]] += 1

    kw = count_keywords(text, title or "")
    kw_votes = {lab: kw[lab] for lab in labels}

    combined = {lab: votes[lab] + KEYWORD_WEIGHT * kw_votes[lab] for lab in labels}
    total_combined = sum(combined.values()) or 1
    prelim = max(combined, key=lambda k: (combined[k], (prob_totals[k] / max(1, prob_counts[k]))))

    text_l = ((title or "") + " " + text).lower()

    def has_any(s, words):
        return any(w in s for w in words)

    pitch_words  = ["pitch", "pitches", "demo day", "cohort", "showcase", "judges", "accelerator", "agm", "annual general meeting"]
    panel_words  = ["panel", "panelist", "panelists", "moderator", "roundtable", "panel discussion"]
    award_words  = ["award", "awards", "winner", "winners", "finalist", "ceremony", "recognition", "wall of fame"]
    launch_words = ["launch", "announcement", "announce", "unveil", "release"]
    demo_words   = ["demo", "demonstration", "walkthrough", "live demo", "show you how", "wallet", "seed phrase", "private key"]
    work_words   = ["workshop", "hands-on", "hands on", "training", "tutorial", "exercise", "lab", "facilitator"]
    keyn_words   = ["keynote", "plenary", "keynote address", "opening keynote", "closing keynote"]
    interview_words = ["interview", "fireside chat", "in conversation with", "webinar with"]
    if has_any(text_l, keyn_words):
        prelim = "Keynote"
    elif has_any(text_l, panel_words):
        if votes["Interview"] >= votes["Panel"] + 2 and kw_votes["Interview"] > kw_votes["Panel"]:
            prelim = "Interview"
        else:
            prelim = "Panel"

    elif has_any(text_l, pitch_words):
        prelim = "Presentation"

    elif (has_any(text_l, demo_words) and (kw_votes["Demonstration (demo)"] >= 2 or votes["Demonstration (demo)"] >= 2)):
        prelim = "Demonstration (demo)"

    elif ("workshop" in (title or "").lower()) or (kw_votes["Workshop"] >= 3 and has_any(text_l, work_words)):
        prelim = "Workshop"
    elif has_any(text_l, award_words) and kw_votes["Award / recognition"] >= 3:
        prelim = "Award / recognition"

    elif has_any(text_l, launch_words) and kw_votes["Launch"] >= 3:
        prelim = "Launch"

    elif has_any(text_l, interview_words) and kw_votes["Interview"] >= 2 and not has_any(text_l, panel_words):
        prelim = "Interview"
    vote_share = (votes[prelim] + KEYWORD_WEIGHT * kw_votes[prelim]) / total_combined
    prob_avg = prob_totals[prelim] / max(1, prob_counts[prelim])

    return {
        "label": prelim,
        "confidence": round(vote_share, 4),
        "prob_avg": round(prob_avg, 4),
        "chunks": len(parts),
    }

def main():
    ensure_dir(TRANSCRIPTS_DIR)

    mp4s = find_mp4s(INPUT_DIR)
    print(f"[Scan] Found {len(mp4s)} .mp4 file(s) in {INPUT_DIR}")
    for p in mp4s:
        print(f"       - {p.name}")

    print(f"[Whisper] Loading: {WHISPER_MODEL}")
    wmodel = whisper.load_model(WHISPER_MODEL)

    print("[HF] Loading zero-shot classifier: facebook/bart-large-mnli")
    clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=DEVICE)

    tx_index = _build_tx_index(TRANSCRIPTS_DIR)

    results = []
    for mp4 in mp4s:
        tpath = find_transcript_for(mp4, TRANSCRIPTS_DIR, tx_index)
        try:
            text = read_or_transcribe(wmodel, mp4, tpath)
        except Exception as e:
            print(f"[ERROR] Transcription failed for {mp4.name}: {e}")
            results.append({"video": mp4.name, "error": f"transcription_failed: {e}"})
            continue

        if not text.strip():
            print(f"[WARN] Empty transcript for {mp4.name}; skipping classification.")
            results.append({"video": mp4.name, "transcript_path": str(tpath), "error": "empty_transcript"})
            continue

        try:
            pred = classify_single_label(clf, text, mp4.stem, CATEGORIES, EXPANDED)
            results.append({
                "video": mp4.name,
                "transcript_path": str(tpath),
                "label": pred["label"],
                "confidence": pred["confidence"],         
                "confidence_prob_avg": pred["prob_avg"],   
                "chunks": pred["chunks"],
            })
            print(f"[Tagged] {mp4.name} -> {pred['label']} (conf={pred['confidence']}, prob_avg={pred['prob_avg']})")
        except Exception as e:
            print(f"[ERROR] Classification failed for {mp4.name}: {e}")
            results.append({"video": mp4.name, "transcript_path": str(tpath), "error": f"classification_failed: {e}"})

    outp = Path(OUT_JSON)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote {outp.resolve()}")

if __name__ == "__main__":
    main()
