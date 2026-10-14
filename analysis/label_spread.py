"""Compare how evenly each person's memories are spread over the 4 route labels.

Run from the main folder, after labelling people with src/label_types.py:
    python analysis/label_spread.py

Evenness is 1.0 when all 4 labels are equally common and 0.0 when every memory has the same label
(Shannon entropy divided by its maximum, log 4). "Rarest" is the share of the least common label.
Only files named labels_<conv>_<speaker>.json are read, so backups with extra words in the name are skipped.
"""
import glob
import json
import math
import os
import re

ROUTE_TYPES = ["verbal", "emotional", "sensory", "musical"]

rows = []
for path in glob.glob(os.path.join("outputs", "labels_*.json")):
    match = re.fullmatch(r"labels_(conv-\d+)_([A-Za-z]+)\.json", os.path.basename(path))
    if not match:
        continue  # a backup such as labels_conv-26_Caroline_qwen3_final.json
    with open(path) as f:
        labels = [l[0] for l in json.load(f).values()]
    n = len(labels)
    counts = [labels.count(t) for t in ROUTE_TYPES]
    shares = [c / n for c in counts]
    evenness = -sum(s * math.log(s) for s in shares if s > 0) / math.log(len(ROUTE_TYPES))
    rows.append((evenness, min(shares), match.group(2), match.group(1), n, counts))

print(f"{'person':<10}{'conv':<9}{'memories':>9}  " + "".join(f"{t:>10}" for t in ROUTE_TYPES) + f"{'evenness':>10}{'rarest':>8}")
for evenness, rarest, speaker, conv, n, counts in sorted(rows, reverse=True):
    print(f"{speaker:<10}{conv:<9}{n:>9}  " + "".join(f"{c:>10}" for c in counts) + f"{evenness:>10.2f}{100 * rarest:>7.0f}%")