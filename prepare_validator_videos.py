"""Pre-encode the group validator's per-clip videos (EgoGroups/videos_mp4_gv/clip_XXXX.mp4) for every clip that
has a group, in the order the validator hands clips out, so annotators never wait for encoding.
Same settings as app.py's clip_video(): 960 px wide, 10 fps, H.264 CRF 28, keyframe every 25 frames.
Runs at low priority with 4 threads; skips clips that already have a video. Safe to stop and restart.
Usage: python prepare_validator_videos.py
"""
import collections, hashlib, os, subprocess, sys, time
import pymongo

FRAMES = 'EgoGroups/videos_frames'
OUT = 'EgoGroups/videos_mp4_gv'
rank = lambda *p: hashlib.md5(("egogroups-group-validator:" + ":".join(map(str, p))).encode()).hexdigest()

col = pymongo.MongoClient(os.getenv('MONGO_URI', 'mongodb://localhost:27017/'))['video_annotations'].tracking_annotations
clips = []
for doc in col.find({}, {'clip_id': 1, 'frames': 1, 'deleted_track_ids': 1}):
    dl = set(doc.get('deleted_track_ids') or [])
    for dets in doc['frames'].values():
        n = collections.Counter(d.get('group_id') for d in dets
                                if 'bbox' in d and d.get('track_id') not in dl and d.get('group_id') not in (None, -1))
        if any(v >= 2 for v in n.values()):
            clips.append(doc['clip_id'])
            break
clips.sort(key=rank)                       # round 1 of the validator's sequence visits clips in this order
os.makedirs(OUT, exist_ok=True)
todo = [c for c in clips if not os.path.exists(f'{OUT}/clip_{c:04d}.mp4')]
print(f'{len(clips)} clips with groups, {len(todo)} still need a video', flush=True)
t0 = time.time()
for i, c in enumerate(todo, 1):
    out = f'{OUT}/clip_{c:04d}.mp4'
    if os.path.exists(out):                # the server may have made it meanwhile
        continue
    tmp = f'{OUT}/clip_{c:04d}.batch.mp4'
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-threads', '4', '-framerate', '10',
                        '-i', f'{FRAMES}/clip_{c:04d}/%05d.jpeg', '-vf', 'scale=960:-2', '-c:v', 'libx264',
                        '-preset', 'veryfast', '-crf', '28', '-g', '25', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', tmp])
    if r.returncode == 0 and not os.path.exists(out):
        os.replace(tmp, out)
    elif os.path.exists(tmp):
        os.remove(tmp)
    if i % 100 == 0 or i == len(todo):
        el = time.time() - t0
        print(f'{i}/{len(todo)} done, {el / 60:.1f} min, ~{el / i * (len(todo) - i) / 60:.0f} min left', flush=True)
print('done', flush=True)
