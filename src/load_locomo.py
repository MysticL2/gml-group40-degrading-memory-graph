"""Read LoCoMo and return, per speaker, their facts (memories) and the dataset's questions."""
import json
import re
import sys


def turns(x):
    """Find all pointers like "D1:3" in x and return them as (session, line) pairs, e.g. (1, 3)."""
    return [(int(s), int(t)) for s, t in re.findall(r"D(\d+):(\d+)", str(x))]


def first_line(fact):
    """The earliest line in the conversation that this fact comes from."""
    return min(line for _, line in fact["turns"]) if fact["turns"] else 0


def load(path="data/locomo10.json"):
    """Return a list with one entry per speaker: their name, conversation, facts and questions."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    speakers = []
    for conv in data:
        names = [conv["conversation"]["speaker_a"], conv["conversation"]["speaker_b"]]
        # session number -> when it took place, e.g. 1 -> "1:56 pm on 8 May, 2023"
        dates = {int(re.search(r"\d+", key).group()): value
                 for key, value in conv["conversation"].items() if key.endswith("_date_time")}

        questions = []
        for q in conv["qa"]:
            questions.append({
                "question": q["question"],
                "category": q.get("category"),
                "turns": turns(q.get("evidence", [])),
            })

        for name in names:
            facts = []
            for key, per_speaker in conv["observation"].items():
                session = int(re.search(r"\d+", key).group())  # "session_3_observation" -> 3
                for item in per_speaker.get(name, []):
                    facts.append({"text": item[0], "session": session, "turns": turns(item[1:])})

            # put the facts in conversation order, then number them 0, 1, 2, ...
            facts.sort(key=lambda f: (f["session"], first_line(f)))
            for i, fact in enumerate(facts):
                fact["id"] = i

            other = names[1] if name == names[0] else names[0]
            speakers.append({
                "conv": conv["sample_id"],
                "speaker": name,
                "other": other,
                "facts": facts,
                "questions": questions,
                "dates": dates,
            })
    return speakers


def find_person(name, conv=None):
    """Return the one speaker with this name (and conversation, if given)."""
    matches = [p for p in load() if p["speaker"] == name and conv in (None, p["conv"])]
    if len(matches) != 1:
        sys.exit(f"Found {len(matches)} speakers called {name}; for John, add the conversation, e.g. John conv-41")
    return matches[0]


if __name__ == "__main__":
    for s in load():
        print(s["conv"], s["speaker"], len(s["facts"]), "facts")