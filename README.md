# Numeric vs. prose persona prompts: IS 204 pilot study

A pilot study for a larger experiment asking one question: **does it matter whether you tell an LLM its personality as numbers ("Openness: 0.75") or as prose ("You are drawn to new ideas...")?**

This repo holds the pilot kit (prompt builder, runner, analysis scripts), the raw results, and a Jupyter notebook that analyzes them. The pilot does **not** answer the research question (n = 5 per cell is far too small). Its job is to find out whether the design *can* work before the full run is spent.

- Analysis notebook (all figures and statistics): [pilot/pilot_analysis.ipynb](pilot/pilot_analysis.ipynb)
- Raw data: [pilot/results.jsonl](pilot/results.jsonl)
- Auto-generated checklist report: [pilot/pilot_report.txt](pilot/pilot_report.txt)

---

## 1. Design

| Item | Setting |
|---|---|
| Model | `llama3.1:8b` via local Ollama |
| Sampling | temperature 0.7, top_p 0.9, max 250 tokens, context 4096; a unique logged seed per call (base seed 204) |
| Stimulus | First ~500 words of *Alice's Adventures in Wonderland*, ch. 1 ([pilot/stimulus.txt](pilot/stimulus.txt)) |
| Task | Respond in a fixed format: `RATING: <1-10>` and `REACTION: <2-4 sentences>` |
| Personas | 5 Big Five traits x 5 levels (0, .25, .5, .75, 1) = 25 personas. **One trait varies at a time; the other four are fixed at 0.5.** |
| Conditions | **numeric:** `Openness: 0.75` lines. **prose:** a short paragraph for the trait's pole plus an intensity qualifier ("somewhat" / "very strongly"). Neutral (0.5) traits contribute no text in prose. Prose strings avoid naming the trait ([pilot/prose_strings.json](pilot/prose_strings.json)). |
| Calls | 25 personas x 2 conditions = 50 main calls, plus 10 resamples (5 random personas, both conditions, new seed) = **60 calls** |
| Order | Shuffled with seed 204 |

Both prompts are identical except for the personality block.

**Useful consequence of the design:** each persona's four non-varied traits are 0.5, so the five "neutral" personas in a condition receive *the exact same prompt*. Their spread is a free, pure measure of sampling noise.

## 2. What the pilot checks

| Check | Why it matters | Rule |
|---|---|---|
| Format compliance | Unparsed responses are lost data | Parse rate >= 95% |
| Rating variability | A ceiling effect leaves nothing to measure | <= 70% of ratings on one value |
| Trait -> rating signal vs. noise | If noise swamps the trait, the full study can't detect an effect | Compare to the noise floor |
| Positive control | Extraversion should lengthen reactions | Direction check |
| Trait leakage | Reactions naming the trait contaminate text measures | Hand-label flagged reactions |
| Format difference vs. noise | Numeric-vs-prose must exceed resampling noise | Embedding similarity |
| Run cost | Plan the full study | Time per call |

## 3. Results

### Summary

**Verdict: FIX, then a conditional GO.** The auto-report says FIX only because of the parse rate, and that fix is trivial. The more important findings are about ceiling effects and unequal noise between conditions.

| # | Finding | Evidence | Action before the full run |
|---|---|---|---|
| 1 | **Parse failures are a parser bug, not a model problem.** | Numeric parse rate was 92% (23/25) under the strict parser. All 3 failed rows (including one resample) have a valid `RATING:` but no `REACTION:` label. | Add a fallback parser (rating present -> reaction = the text after it). Parse rate becomes 100% in both conditions with no prompt change. |
| 2 | **Ratings sit near a ceiling.** | Modal share 60% (numeric) and 68% (prose), just under the 70% limit. Most ratings are 8. Numeric: mean 7.40, sd 0.82, range 6-8. Prose: mean 7.56, sd 1.12, range 4-9. | Passes by the rule but leaves little room to move. Consider a more divisive stimulus. This is the biggest threat to the full study's power. |
| 3 | **Numeric prompts are noisy; prose prompts are stable.** | Identical neutral prompts: numeric ratings `[7, 6, 8, 6, 8]` (sd 1.0) vs. prose `[8, 8, 8, 8, 8]` (sd 0.0). Resampled prompts differ by 0.50 rating points on average (n = 10). | Plan power around the numeric noise level. Differences under about 1 rating point are unresolvable at n = 5 per cell. |
| 4 | **Trait signal appears in prose, not detectably in numeric.** | Pooled permutation test on mean abs. Spearman rho across traits: prose 0.63 (p = 0.003), numeric 0.49 (p = 0.26). | Encouraging that the design can detect a trait effect, but it is exploratory (n = 5 per cell) and prose neuroticism is completely flat. It does **not** show prose is the better format. The very stable prose baseline makes any movement easy to see. |
| 5 | **A format effect is not yet distinguishable from noise.** | Ratings: mean(prose - numeric) = +0.16, Wilcoxon p = 0.54, exact agreement 44%. Text: same-persona numeric-vs-prose similarity 0.63, which is *above* identical-numeric-prompt similarity 0.57. | Measure the noise floor **separately per condition** and with more pairs. The single pooled resample floor (0.75) is misleading. |
| 6 | **The positive control failed.** | Extraversion does not lengthen reactions beyond neutral in either condition. The only consistent pattern is that extraversion 0.0 is shortest (47 words numeric, 40 prose). Reaction length spans just 33-79 words. | The "2-4 sentences" cap limits length. Loosen the format or choose a different control. |
| 7 | **Leakage is real, especially in numeric.** | The keyword flagger flagged 6/25 numeric and 6/25 prose. Hand-reading gives about 3 true leaks in numeric and 1 in prose. One reaction invented a trait that was never set ("As someone with low openness" for an extraversion persona). | Hand-label every flag and improve the detector; it has false positives (words that describe Alice) and misses ("my own personality"). |
| 8 | **Cost is fine.** | 9.1 s median per call; the first call includes model load (29 s). | The full study (340 calls) takes about 52 minutes. |

### Per-trait detail (Spearman rho, trait value vs. rating, n = 5 per cell)

| Trait | numeric rho (exact p) | prose rho (exact p) |
|---|---|---|
| Agreeableness | 0.63 (0.27) | 0.78 (0.20) |
| Conscientiousness | -0.22 (0.80) | -0.78 (0.20) |
| Extraversion | 0.58 (0.40) | 0.89 (0.10) |
| Neuroticism | 0.71 (0.40) | n/a (all ratings = 8) |
| Openness | 0.29 (0.80) | 0.67 (0.30) |

The p-values are **exact permutation p-values** (all 120 orderings of the ratings). At n = 5 the central 95% range of rho for shuffled data is -0.9 to +0.9, so a single rho of 0.7-0.9 is easy to get by chance, and **no individual cell is significant** (the smallest exact p is 0.10, for prose extraversion). Use the pooled test above, not individual rows.

*Correction:* an earlier version of this README said "only prose extraversion is under 0.05". That used scipy's `spearmanr` p-value (0.041), which is an asymptotic approximation and too optimistic at n = 5; the exact p is 0.10. The pooled permutation p-values in the findings table (prose 0.003, numeric 0.26) were never affected, since they permute the ratings directly.

### Text similarity (MiniLM embeddings, cosine)

| Comparison | Mean similarity | n pairs |
|---|---|---|
| Within numeric condition | 0.644 | 300 |
| Within prose condition | 0.615 | 300 |
| Same persona, numeric vs. prose | 0.634 | 25 |
| Resample noise floor (same prompt twice) | 0.748 | 10 |
| Identical prompts, numeric neutral | 0.572 | 10 |
| Identical prompts, prose neutral | 0.829 | 10 |

For formats to count as different, numeric-vs-prose similarity must be clearly *below* the same-prompt floor. It is below the pooled resample floor (0.75), but **not below** the numeric-neutral floor (0.57), so a format effect cannot be separated from numeric noise.

### A note on `pilot_report.txt` vs. this README

The first version of `analyze_pilot.py` used the **strict** parser and **Pearson** correlations, so its numbers differed slightly from the notebook's. That was fixed (the script now re-parses `raw_response` with the lenient fallback, reports Spearman rho, and uses the median call time), and the committed `pilot_report.txt` is regenerated, so all sources now agree.

The difference mattered in one place. The strict parser dropped two numeric rows (P009, conscientiousness 0.75; P018, agreeableness 0.50), leaving 4-point correlations. The old report's numeric agreeableness r = **0.95** came from that incomplete data; with all 5 points it is Pearson 0.57 / Spearman 0.63. Cite the 0.63, not the 0.95.

| Quantity | Old report (strict, Pearson) | Now (lenient, Spearman) |
|---|---|---|
| Numeric mean / sd / modal share | 7.43 / 0.79 / 61% | 7.40 / 0.82 / 60% |
| Numeric agreeableness correlation | 0.95 (n = 4) | 0.63 (n = 5) |
| Numeric conscientiousness correlation | -0.56 (n = 4) | -0.22 (n = 5) |
| Resample noise floor | 0.753 (n = 9) | 0.748 (n = 10) |

## 4. What this pilot cannot tell you

- Whether numeric and prose differ significantly: n = 5 per trait per condition, one stimulus, one model.
- Whether prose strings are an equally strong manipulation as the numbers. If the prose is simply more vivid, a "format" effect would be confounded with "strength" in the full study. Settle this before freezing `prose_strings.json`.
- Five of the 25 prose personas (the neutral ones) are the same prompt, so they are a clean noise estimate but not 25 distinct conditions.
- The keyword leakage figures are rough. The hand labels (a first pass, to be verified) are in the notebook.

## 5. Repo layout

```
README.md                      this file
pilot/
  README.md                    original kit instructions
  stimulus.txt                 Alice in Wonderland excerpt
  prose_strings.json           prose wording per trait pole
  build_prompts.py             -> personas.csv, prompts.jsonl
  run_pilot.py                 -> results.jsonl (resumable; --mock for a dry run)
  analyze_pilot.py             -> pilot_report.txt, pilot_scored.csv, pilot_ratings.png
  pilot_analysis.ipynb         full analysis with figures and conclusions
  results.jsonl                60 raw calls (responses, ratings, seeds, timings)
  personas.csv, prompts.jsonl  generated inputs
.vscode/settings.json          points VS Code at pilot/.venv
```

## 6. Reproducing

Requires Python 3.12 and [Ollama](https://ollama.com).

```powershell
cd pilot
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt ipykernel nbconvert

ollama pull llama3.1:8b
python build_prompts.py        # personas + prompts (seed 204)
python run_pilot.py            # about 10 min; safe to re-run if interrupted
python analyze_pilot.py        # checklist report
jupyter lab pilot_analysis.ipynb
```

Results from a re-run will differ slightly, since sampling at temperature 0.7 is not exactly reproducible even with a fixed seed across Ollama versions or hardware. The committed `results.jsonl` is the data behind every number above.

## 7. Next steps before the full run

1. ~~Add the lenient parser to `run_pilot.py` / `analyze_pilot.py`.~~ Done. The analysis script re-parses the saved responses and the runner records the fallback from now on.
2. Reconsider the stimulus to reduce the ceiling at 8.
3. Decide whether to loosen the "2-4 sentences" constraint so length can serve as a positive control.
4. Check that prose and numeric manipulations are matched in strength, then freeze `prose_strings.json`.
5. Hand-label leakage and tighten the detector.
6. Measure the noise floor per condition with more resample pairs.
