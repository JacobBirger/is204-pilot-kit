"""Step 3 of the pilot: check whether the design has signal, and decide go / fix / swap.

Usage:  python analyze_pilot.py            (reads results.jsonl)
        python analyze_pilot.py results_mock.jsonl
Output: pilot_report.txt, pilot_scored.csv, pilot_ratings.png
Optional extras (skipped with a note if not installed): sentence-transformers, vaderSentiment
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

IN_FILE = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

# Go / no-go thresholds (from the proposal + pipeline sanity checks)
MAX_MODAL_SHARE = 0.70     # proposal: >70% on one value -> swap stimulus
MIN_PARSE_RATE = 0.95      # below this, fix the response format before the full run

LEAK_WORDS = {
    "openness": ["open", "openness", "curious", "imaginative", "creative", "conventional", "practical"],
    "conscientiousness": ["conscientious", "organized", "organised", "disciplined", "careful", "careless", "structure"],
    "extraversion": ["extravert", "extrovert", "extraversion", "introvert", "outgoing", "reserved", "talkative", "quiet"],
    "agreeableness": ["agreeable", "agreeableness", "warm", "kind", "compassionate", "blunt", "critical"],
    "neuroticism": ["neurotic", "neuroticism", "anxious", "worry", "worried", "calm", "nervous", "tense"],
}
SELF_REF = [r"\bas someone (who|with)\b", r"\bas a (person|persona)\b", r"\bmy personality\b",
            r"\bgiven my\b", r"\bbeing (a|an|someone)\b", r"\bmy (low|high|moderate) (level|score)\b",
            r"\b0?\.\d+\b", r"\bscore\b"]


def leak_flags(text, trait):
    t = (text or "").lower()
    words = [w for w in LEAK_WORDS[trait] if re.search(rf"\b{w}\b", t)]
    selfref = [p for p in SELF_REF if re.search(p, t)]
    return words, selfref


def safe_r(x, y):
    """Spearman rank correlation (robust to the few distinct rating values, e.g. mostly 8s)."""
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    r, p = stats.spearmanr(x, y)
    return r, p


def lenient_parse(raw):
    """Like run_pilot.parse, but if the model skips the 'REACTION:' label, treat the text
    after the rating line as the reaction. (All 3 strict-parse failures in the pilot were this.)"""
    m_r = re.search(r"RATING:\s*\**\s*(\d{1,2})", raw or "", re.I)
    rating = int(m_r.group(1)) if m_r else None
    if rating is not None and not 1 <= rating <= 10:
        rating = None
    m_t = re.search(r"REACTION:\s*\**\s*(.+)", raw or "", re.I | re.S)
    if m_t:
        reaction = m_t.group(1).strip()
    elif m_r:
        reaction = raw[m_r.end():].strip() or None
    else:
        reaction = None
    return rating, reaction


def main():
    df = pd.DataFrame([json.loads(l) for l in open(IN_FILE, encoding="utf-8")])
    df["strict_ok"] = df.parsed_ok                      # what run_pilot.py's strict parser recorded
    parsed = df.raw_response.map(lenient_parse)
    df["rating"] = parsed.str[0]
    df["reaction"] = parsed.str[1]
    df["parsed_ok"] = df.rating.notna() & df.reaction.notna()   # lenient; all analysis below uses this
    main_df = df[df.replicate == 1].copy()
    out = []
    say = out.append
    verdicts = []

    say(f"PILOT REPORT  ({IN_FILE}; model={main_df.model.iloc[0]})")
    say(f"Calls: {len(df)} total, {len(main_df)} main instances, {len(df) - len(main_df)} resample calls\n")

    # 1. Format compliance
    say("1. FORMAT COMPLIANCE (did the model follow RATING/REACTION?)")
    for cond, g in main_df.groupby("condition"):
        rate = g.parsed_ok.mean()
        say(f"   {cond:8s} strict parser {g.strict_ok.sum()}/{len(g)} = {g.strict_ok.mean():.0%};"
            f" lenient parser {g.parsed_ok.sum()}/{len(g)} = {rate:.0%}  (analysis below uses lenient)")
        if rate < MIN_PARSE_RATE:
            verdicts.append(f"FIX: {cond} parse rate {rate:.0%} < {MIN_PARSE_RATE:.0%} even with the lenient parser. Read the failed raw_response values and tighten the format instructions or the parser.")
        elif g.strict_ok.mean() < MIN_PARSE_RATE:
            verdicts.append(f"NOTE: {cond} strict parse rate {g.strict_ok.mean():.0%} < {MIN_PARSE_RATE:.0%}, but the lenient parser recovers all rows. Use lenient_parse in run_pilot.py for the full study.")
    ok = main_df[main_df.parsed_ok].copy()

    # 2. Does the rating move at all?  (the pilot's main question)
    say("\n2. RATING VARIABILITY (main pilot question)")
    for cond, g in ok.groupby("condition"):
        counts = g.rating.value_counts().sort_index()
        mode_val, mode_n = counts.idxmax(), counts.max()
        share = mode_n / len(g)
        say(f"   {cond:8s} mean={g.rating.mean():.2f} sd={g.rating.std():.2f} range={g.rating.min()}-{g.rating.max()} "
            f"mode={mode_val} ({share:.0%})  distribution={ {int(k): int(v) for k, v in counts.items()} }")
        if share > MAX_MODAL_SHARE:
            verdicts.append(f"SWAP STIMULUS: in {cond}, {share:.0%} of ratings = {mode_val} (> {MAX_MODAL_SHARE:.0%}).")
    overall_share = ok.rating.value_counts(normalize=True).max()
    say(f"   overall modal share = {overall_share:.0%}")

    # 3. Direction check per trait (n=5 per cell -> direction only, not significance)
    say("\n3. TRAIT -> RATING CORRELATION (Spearman rho; n=5 per cell: look at direction only)")
    say(f"   {'trait':18s}{'numeric':>10s}{'prose':>10s}")
    for trait in TRAITS:
        rs = []
        for cond in ("numeric", "prose"):
            g = ok[(ok.varied_trait == trait) & (ok.condition == cond)]
            rs.append(safe_r(g.trait_value, g.rating)[0])
        say(f"   {trait:18s}{rs[0]:>10.2f}{rs[1]:>10.2f}")
    say("   (nan = all ratings identical in that cell -> no variance to correlate)")

    # 4. Positive control: extraversion -> response length
    ok["word_count"] = ok.reaction.fillna("").str.split().str.len()
    say("\n4. POSITIVE CONTROL: extraversion -> word count")
    for cond in ("numeric", "prose"):
        g = ok[(ok.varied_trait == "extraversion") & (ok.condition == cond)]
        r, _ = safe_r(g.trait_value, g.word_count)
        say(f"   {cond:8s} r={r:.2f}  word counts by value: "
            f"{dict(zip(g.trait_value, g.word_count))}")
    say(f"   all reactions: mean {ok.word_count.mean():.1f} words, range {ok.word_count.min()}-{ok.word_count.max()}")

    # 5. Trait leakage
    say("\n5. TRAIT LEAKAGE (keyword flags -> verify by hand!)")
    flags = ok.apply(lambda r: leak_flags(r.reaction, r.varied_trait), axis=1)
    ok["leak_words"] = flags.str[0].str.join(",")
    ok["leak_selfref"] = flags.str[1].str.len() > 0
    ok["leaked"] = (ok.leak_words != "") | ok.leak_selfref
    for cond, g in ok.groupby("condition"):
        say(f"   {cond:8s} flagged {g.leaked.sum()}/{len(g)} ({g.leaked.mean():.0%}); self-referential framing {g.leak_selfref.sum()}")

    # 6. Sentiment (VADER), optional
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        ok["vader"] = ok.reaction.fillna("").map(lambda t: sia.polarity_scores(t)["compound"])
        say("\n6. SENTIMENT (VADER compound) vs agreeableness")
        for cond in ("numeric", "prose"):
            g = ok[(ok.varied_trait == "agreeableness") & (ok.condition == cond)]
            say(f"   {cond:8s} r={safe_r(g.trait_value, g.vader)[0]:.2f}   overall mean compound={ok[ok.condition == cond].vader.mean():.2f}")
    except ImportError:
        say("\n6. SENTIMENT: skipped (pip install vaderSentiment)")

    # 7. Embeddings + resampling noise floor
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        allok = df[df.parsed_ok].copy()
        emb = model.encode(allok.reaction.tolist(), normalize_embeddings=True)
        allok["emb"] = list(emb)
        m = allok[allok.replicate == 1]
        say("\n7. TEXTUAL DIFFERENTIATION (cosine similarity, all-MiniLM-L6-v2)")
        for cond, g in m.groupby("condition"):
            E = np.vstack(g.emb)
            S = E @ E.T
            within = S[np.triu_indices(len(E), 1)].mean()
            say(f"   {cond:8s} mean pairwise similarity within condition = {within:.3f} (lower = more differentiated)")
        piv = m.pivot(index="persona_id", columns="condition", values="emb").dropna()
        paired = [float(a @ b) for a, b in zip(piv.numeric, piv.prose)]
        say(f"   same persona, numeric vs prose: mean similarity = {np.mean(paired):.3f}")
        reps = allok.pivot(index="instance_id", columns="replicate", values="emb").dropna()
        if len(reps):
            noise = [float(a @ b) for a, b in zip(reps[1], reps[2])]
            say(f"   NOISE FLOOR: same prompt sampled twice: mean similarity = {np.mean(noise):.3f} (n={len(noise)})")
            say("   -> numeric-vs-prose similarity must be clearly BELOW the noise floor to count as a format effect")
    except Exception as e:
        say(f"\n7. EMBEDDINGS: skipped ({type(e).__name__}: pip install sentence-transformers, and be online the first time so the model can download)")

    # 8. Resampling check on ratings
    say("\n8. RESAMPLING CHECK (ratings)")
    rr = df[df.parsed_ok].pivot(index="instance_id", columns="replicate", values="rating").dropna()
    if len(rr):
        diff = (rr[1] - rr[2]).abs()
        say(f"   {len(rr)} prompts sampled twice: mean |rating difference| = {diff.mean():.2f}, identical in {(diff == 0).mean():.0%}")
    else:
        say("   no replicate pairs found")

    # 9. Timing -> plan the full run
    secs = df.seconds.median()      # median: the first call includes model load time
    full_calls = 300 + 20 * 2
    say(f"\n9. TIMING: {secs:.1f} s per call (median; mean {df.seconds.mean():.1f}) -> full study ({full_calls} calls) ~ {full_calls * secs / 60:.0f} min")

    # Verdict
    say("\nVERDICT")
    if not verdicts:
        say("   GO: ratings vary, format parses. Freeze prompts/settings and run the full study.")
    for v in verdicts:
        say("   " + v)

    report = "\n".join(out)
    print(report)
    open("pilot_report.txt", "w").write(report + "\n")
    ok.drop(columns=[c for c in ["emb"] if c in ok], errors="ignore").to_csv("pilot_scored.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        bins = np.arange(0.5, 11.5, 1)
        for cond, g in ok.groupby("condition"):
            ax.hist(g.rating, bins=bins, alpha=0.6, label=cond)
        ax.axhline(MAX_MODAL_SHARE * len(ok) / 2, ls="--", lw=1, color="gray", label="70% of one condition")
        ax.set_xticks(range(1, 11)); ax.set_xlabel("Rating"); ax.set_ylabel("Count"); ax.legend()
        ax.set_title("Pilot rating distribution by condition")
        fig.tight_layout(); fig.savefig("pilot_ratings.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
