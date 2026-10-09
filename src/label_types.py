"""Give each memory of one speaker one label (verbal, emotional, sensory or musical), using a local LLM (Ollama).

Run from the main folder (Ollama must be running):
    python src/label_types.py                 (Caroline)
    python src/label_types.py Melanie
    python src/label_types.py John conv-41
Saves outputs/labels_<conv>_<speaker>.json. Memories already in that file are skipped,
so you can stop and restart.
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
from load_locomo import find_person

MODEL = "llama3"  # change to a model shown by `ollama list`
URL = "http://localhost:11434/api/generate"
ROUTE_TYPES = ["verbal", "emotional", "sensory", "musical"]

PROMPT = """You sort a personal memory into exactly one category, by the kind of cue that would best bring it back.

musical: the memory is about music, a song, singing, playing an instrument or dancing.
sensory: the memory is about a concrete thing or scene that can be seen, heard, smelled, tasted or touched:
  an object, a place, an animal, food, a picture, an outdoor activity.
emotional: the memory is mainly about a feeling the person had at one specific moment or event.
verbal: everything else: plans, opinions, beliefs, values, facts, decisions, jobs, things someone said.

General statements such as "values her friends" or "believes support is important" are verbal, not emotional.

Examples:
"Tom is thinking about changing jobs to work in teaching." -> verbal
"Tom believes family support is important." -> verbal
"Tom joined a volunteer group last month." -> verbal
"Tom cried with joy when his daughter was born." -> emotional
"Tom keeps a blue ceramic mug his sister made for him." -> sensory
"Tom went hiking in the mountains last weekend." -> sensory
"Tom plays the violin in a local orchestra." -> musical

Reply with JSON only, like {{"label": "verbal"}}

Memory: {text}"""


def ask_label(text):
    """Ask Ollama for the label of one memory. Anything unexpected counts as verbal."""
    body = {
        "model": MODEL,
        "prompt": PROMPT.format(text=text),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},  # same answer every time
    }
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        reply = json.loads(response.read())["response"]
    try:
        label = json.loads(reply)["label"].strip().lower()
    except Exception:
        label = "verbal"
    return label if label in ROUTE_TYPES else "verbal"


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Caroline"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)

    os.makedirs("outputs", exist_ok=True)
    path = os.path.join("outputs", f"labels_{person['conv']}_{person['speaker']}.json")
    labels = {}
    if os.path.exists(path):  # continue where a previous run stopped
        with open(path) as f:
            labels = json.load(f)

    for fact in person["facts"]:
        key = str(fact["id"])
        if key not in labels:
            labels[key] = [ask_label(fact["text"])]
            with open(path, "w") as f:  # save after every memory
                json.dump(labels, f, indent=1)
        print(key, labels[key], "|", fact["text"])

    print()
    for t in ROUTE_TYPES:
        count = sum(1 for l in labels.values() if l[0] == t)
        print(f"{t:<10}{count}")
    print("Saved", path, "using model", MODEL)