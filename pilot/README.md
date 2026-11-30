# IS 204 pilot study kit: numeric vs prose persona prompts

Pilot = 25 personas (5 per trait, values 0, .25, .5, .75, 1; other traits fixed at .5) x 2 conditions = 50 instances,
plus a resampling check (5 personas re-run in both conditions = 10 extra calls). Total 60 calls.

## Before you run
1. Install Ollama (ollama.com), then: `ollama pull llama3.1:8b`. Record the exact model digest: `ollama show llama3.1:8b`.
2. `pip install -r requirements.txt` (be online the first time so the embedding model downloads).
3. Edit and FREEZE `prose_strings.json` (both partners agree; don't use the trait's own name in the text).
4. Check `stimulus.txt` (first ~500 words of Alice in Wonderland ch. 1, public domain).
5. Settings live at the top of `run_pilot.py` (model, temperature 0.7, top_p 0.9, max 250 tokens). Don't change them between the pilot and the full study unless the pilot tells you to, and if you do, write down why.

## Run
```
python build_prompts.py        # -> personas.csv, prompts.jsonl (seed 204)
python run_pilot.py --mock     # optional: dry run without the model
python run_pilot.py            # -> results.jsonl (re-run safely if interrupted)
python analyze_pilot.py        # -> pilot_report.txt, pilot_scored.csv, pilot_ratings.png
```

## Decide (the report prints a verdict)
- More than 70% of ratings on one value in either condition -> swap the stimulus, rerun the pilot.
- Parse rate below 95% -> look at failed `raw_response`s, tighten the format instructions or parser, and rerun.
- Leakage flags -> read every flagged reaction by hand and record true/false positives.
- Note the noise floor from the resampling check and the time per call for planning the full run.
