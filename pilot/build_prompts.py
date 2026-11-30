"""Step 1 of the pilot: generate persona records and build both prompts for each.

Output: personas.csv (one row per persona) and prompts.jsonl (one line per instance).

Usage:  python build_prompts.py
"""
import csv
import json
import random

SEED = 204                      # fixed seed -> report it in the paper
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
PILOT_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]   # 5 personas per trait, spread across 0-1
NEUTRAL = 0.5

# Identical wording in both conditions except for the personality block.
HEADER = "You are a person with the following personality profile."
FOOTER = (
    "Read the passage below and respond.\n\n"
    "{stimulus}\n\n"
    "Respond in exactly this format:\n"
    "RATING: [a whole number from 1 to 10]\n"
    "REACTION: [2-4 sentences]"
)


def prose_for(trait, value, strings):
    """Turn a 0-1 trait value into prose: pole string + intensity qualifier.

    0.5 (neutral) contributes no text, matching the proposal's rule that
    neutral traits contribute nothing in the prose condition.
    """
    if value == NEUTRAL:
        return ""
    pole = "high" if value > NEUTRAL else "low"
    strength = abs(value - NEUTRAL) * 2          # 0..1
    qualifier = "This describes you very strongly:" if strength >= 0.75 else "This describes you somewhat:"
    return f"{qualifier} {strings[trait][pole]}"


def numeric_block(record):
    return "\n".join(f"{t.capitalize()}: {record[t]:.2f}" for t in TRAITS)


def main():
    random.seed(SEED)
    stimulus = open("stimulus.txt", encoding="utf-8").read().strip()
    strings = json.load(open("prose_strings.json", encoding="utf-8"))

    personas = []
    pid = 0
    for trait in TRAITS:
        for v in PILOT_VALUES:
            pid += 1
            rec = {"persona_id": f"P{pid:03d}", "varied_trait": trait}
            rec.update({t: NEUTRAL for t in TRAITS})
            rec[trait] = v
            personas.append(rec)

    with open("personas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["persona_id", "varied_trait"] + TRAITS)
        w.writeheader()
        w.writerows(personas)

    footer = FOOTER.format(stimulus=stimulus)
    instances = []
    for rec in personas:
        numeric = f"{HEADER}\n\n{numeric_block(rec)}\n\n{footer}"
        prose_text = prose_for(rec["varied_trait"], rec[rec["varied_trait"]], strings)
        prose = f"{HEADER}\n\n{prose_text}\n\n{footer}" if prose_text else f"{HEADER}\n\n{footer}"
        for cond, prompt in (("numeric", numeric), ("prose", prose)):
            instances.append({
                "instance_id": f"{rec['persona_id']}_{cond}",
                "persona_id": rec["persona_id"],
                "condition": cond,
                "varied_trait": rec["varied_trait"],
                "trait_value": rec[rec["varied_trait"]],
                "prompt": prompt,
            })

    random.shuffle(instances)      # randomized run order, reproducible via SEED
    with open("prompts.jsonl", "w", encoding="utf-8") as f:
        for inst in instances:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    print(f"{len(personas)} personas, {len(instances)} instances written (seed={SEED}).")
    print("\n--- Example numeric prompt (header) ---")
    print(numeric_block(personas[2]))
    print("\n--- Example prose block (agreeableness = 0.0) ---")
    print(prose_for("agreeableness", 0.0, strings))


if __name__ == "__main__":
    main()
