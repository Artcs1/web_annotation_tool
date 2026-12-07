"""
One-off: mark the groups already changed in /tracking_updater as 'edited' (tracking_annotations.edited_groups).

The updater only records edited groups from now on, so earlier edits are found by comparing the database with
a full export made before them (default: ~/EgoGroups_dataset/results/tracking_annotations.json, Sep 3).
A group counts as edited when any of its boxes (frame, track id, rounded bbox) differs between the two,
including tracks deleted or moved to another group. Safe to re-run: it only adds ids ($addToSet).

Usage:
    python backfill_edited_groups.py [baseline.json] [--dry-run]
"""
import collections
import json
import os
import sys

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
BASELINE = os.path.expanduser('~/EgoGroups_dataset/results/tracking_annotations.json')


def boxes_by_group(frames, deleted):
    out = collections.defaultdict(set)
    for f, dets in frames.items():
        for d in dets:
            if 'bbox' not in d or 'track_id' not in d or d['track_id'] in deleted or d.get('group_id') is None:
                continue
            out[d['group_id']].add((int(f), d['track_id'], tuple(int(round(x)) for x in d['bbox'])))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    dry = '--dry-run' in sys.argv
    old = json.load(open(args[0] if args else BASELINE))
    col = MongoClient(os.getenv('MONGO_URI', 'mongodb://localhost:27017/'))['video_annotations'].tracking_annotations
    total = clips = 0
    for doc in col.find({}, {'clip_id': 1, 'frames': 1, 'deleted_track_ids': 1}):
        base = old.get(str(doc['clip_id']))
        if base is None:
            continue
        a = boxes_by_group(base, set())     # the export already left out deleted tracks
        b = boxes_by_group(doc['frames'], set(doc.get('deleted_track_ids') or []))
        edited = sorted(g for g in set(a) | set(b) if a.get(g) != b.get(g))
        if not edited:
            continue
        clips += 1
        total += len(edited)
        print(f"clip {doc['clip_id']}: groups {edited}")
        if not dry:
            col.update_one({'_id': doc['_id']}, {'$addToSet': {'edited_groups': {'$each': edited}}})
    print(f"{'Would mark' if dry else 'Marked'} {total} groups in {clips} clips as edited.")


if __name__ == '__main__':
    main()
