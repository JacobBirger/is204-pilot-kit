"""Step 2 of the pilot: send every prompt to the local Ollama model and log responses.

Also runs the resampling check (same prompt, fresh sample) for a few personas.

Usage:
    python run_pilot.py               # real run against Ollama
    python run_pilot.py --mock        # fake responses, to test the pipeline without a model
Output: results.jsonl (one line per call; safe to re-run, finished instances are skipped)
"""
import argparse
import datetime as dt
import json
import random
import re
import time

import requests

MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"
OPTIONS = {               # identical for every call -> report these in the paper
    "temperature": 0.7,
    "top_p": 0.9,
    "num_predict": 250,
    "num_ctx": 4096,
}
RESAMPLE_PERSONAS = 5     # pilot-sized version of the 20-persona check
SEED = 204


def call_ollama(prompt, seed):
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL, "prompt": prompt, "stream": False,
        "options": {**OPTIONS, "seed": seed},
    }, timeout=300)
    r.raise_for_status()
    body = r.json()
    return body["response"], body.get("model", MODEL)


def call_mock(prompt, seed):
    rng = random.Random(seed)
    rating = rng.choice([5, 6, 7, 7, 7, 8, 8, 9])
    n = rng.randint(2, 4)
    reaction = " ".join(["The passage is whimsical and curious, and I found it engaging."] * n)
    return f"RATING: {rating}\nREACTION: {reaction}", "mock"


def parse(text):
    m_r = re.search(r"RATING:\s*\**\s*(\d{1,2})", text, re.I)
    m_t = re.search(r"REACTION:\s*\**\s*(.+)", text, re.I | re.S)
    rating = int(m_r.group(1)) if m_r else None
    if rating is not None and not 1 <= rating <= 10:
        rating = None
    if m_t:
        reaction = m_t.group(1).strip()
    elif m_r:
        # Fallback: the model sometimes omits the literal "REACTION:" label (3 of 60 pilot calls).
        # Treat the text after the rating line as the reaction.
        reaction = text[m_r.end():].strip() or None
    else:
        reaction = None
    return rating, reaction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    call = call_mock if args.mock else call_ollama
    out_file = "results_mock.jsonl" if args.mock else "results.jsonl"

    instances = [json.loads(l) for l in open("prompts.jsonl", encoding="utf-8")]

    # Resampling check: pick personas, re-run both of their prompts with a new seed.
    rng = random.Random(SEED)
    persona_ids = sorted({i["persona_id"] for i in instances})
    resample_ids = set(rng.sample(persona_ids, RESAMPLE_PERSONAS))
    jobs = [(i, 1) for i in instances] + [(i, 2) for i in instances if i["persona_id"] in resample_ids]

    done = set()
    try:
        for l in open(out_file, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["instance_id"], r["replicate"]))
    except FileNotFoundError:
        pass

    with open(out_file, "a", encoding="utf-8") as f:
        for n, (inst, rep) in enumerate(jobs, 1):
            if (inst["instance_id"], rep) in done:
                continue
            seed = SEED * 1000 + n             # unique, recorded sampling seed per call
            t0 = time.time()
            raw, model_used = call(inst["prompt"], seed)
            rating, reaction = parse(raw)
            row = {k: inst[k] for k in ("instance_id", "persona_id", "condition", "varied_trait", "trait_value")}
            row.update({
                "replicate": rep, "seed": seed, "model": model_used, "options": OPTIONS,
                "raw_response": raw, "rating": rating, "reaction": reaction,
                "parsed_ok": rating is not None and reaction is not None,
                "seconds": round(time.time() - t0, 2),
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            })
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            flag = "" if row["parsed_ok"] else "  <-- PARSE FAILED"
            print(f"[{n}/{len(jobs)}] {inst['instance_id']} rep{rep}: rating={rating}{flag}")

    print(f"Done. Results in {out_file}")


if __name__ == "__main__":
    main()
