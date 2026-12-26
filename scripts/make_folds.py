"""Create configs/folds.json from the list of Sleep-EDF recording ids (run once, commit the file).

usage: python scripts/make_folds.py recordings.txt configs/folds.json
recordings.txt: one recording id per line, e.g. SC4001E0 (the 153 Sleep-EDF-78 cassette recordings).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
import sys
from sadlite import splits

if __name__ == "__main__":
    recs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    subs = sorted({splits.subject_of_recording(r) for r in recs})
    print(f"{len(recs)} recordings, {len(subs)} subjects")
    if len(subs) != 78:
        print("WARNING: the document expects 78 subjects and 153 recordings")
    h = splits.save_folds(splits.make_subject_folds(subs, 10, 0), sys.argv[2])
    print("folds sha256:", h)
