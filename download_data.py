"""Download the LoCoMo dataset (CC BY-NC 4.0) into data/. The file is not committed to this repo."""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
PATH = os.path.join("data", "locomo10.json")

os.makedirs("data", exist_ok=True)
if os.path.exists(PATH):
    print(PATH, "already exists")
else:
    urllib.request.urlretrieve(URL, PATH)
    print("Saved", PATH)