from flask import Flask, render_template, jsonify, request, send_from_directory, session, redirect
from scipy.optimize import linear_sum_assignment

import uuid
import time
import threading
import io
import functools
import os
import json
import glob
import random
import numpy as np
import pickle
import cv2
from pathlib import Path
from datetime import datetime
from pymongo import MongoClient
from dotenv import load_dotenv
from collections import Counter

load_dotenv()


def _propagate_box(frame_paths, start_idx, bbox, min_score=0.5, scale=0.5):
    """Follow one box forward and backward through a clip with template matching (normalised
    cross-correlation of the drawn box) on half-resolution grey frames: the next position is searched
    in a window around the last one, at three box scales. A direction stops when the match drops below
    min_score (occluded, left the frame, or lost). Returns {frame_index: [x1, y1, x2, y2]} without start_idx."""
    cache = {}

    def grey(idx):
        if idx not in cache:
            im = cv2.imread(frame_paths[idx], cv2.IMREAD_GRAYSCALE)
            cache[idx] = None if im is None else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cache[idx]

    first = grey(start_idx)
    if first is None:
        return {}
    H, W = first.shape
    x1, y1, x2, y2 = [v * scale for v in bbox]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W, int(round(x2))), min(H, int(round(y2)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return {}
    template0 = first[y1:y2, x1:x2]

    out = {}
    for step in (1, -1):
        template, box = template0, (x1, y1, x2 - x1, y2 - y1)
        idx = start_idx + step
        while idx in frame_paths:
            im = grey(idx)
            if im is None:
                break
            bx, by, bw, bh = box
            best = None
            for s in (0.95, 1.0, 1.05):
                tw, th = max(4, int(round(bw * s))), max(4, int(round(bh * s)))
                tpl = cv2.resize(template, (tw, th))
                mx, my = max(tw, 16), max(th, 16)            # search margin around the last box
                sx1, sy1 = max(0, bx - mx), max(0, by - my)
                sx2, sy2 = min(W, bx + bw + mx), min(H, by + bh + my)
                region = im[sy1:sy2, sx1:sx2]
                if region.shape[0] < th or region.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if best is None or score > best[0]:
                    best = (score, sx1 + loc[0], sy1 + loc[1], tw, th)
            if best is None or best[0] < min_score:
                break
            score, nx, ny, nw, nh = best
            box = (nx, ny, nw, nh)   # the template stays the drawn box: updating it let the box drift onto the background
            ox1, oy1, ox2, oy2 = nx / scale, ny / scale, (nx + nw) / scale, (ny + nh) / scale
            out[idx] = [int(round(ox1)), int(round(oy1)), int(round(ox2)), int(round(oy2))]
            idx += step
    return out


class VideoAnnotationApp:
    """Video annotation application with MongoDB backend"""
    
    def __init__(self):
        # Flask app setup
        self.app = Flask(__name__)
        self.app.secret_key = os.getenv('SECRET_KEY')
        self.app.config['PERMANENT_SESSION_LIFETIME'] = 60 * 60 * 24 * 181  # 180 days

        if not self.app.secret_key:
            raise ValueError("SECRET_KEY environment variable is not set! Please create a .env file with SECRET_KEY.")
        
        self.MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
        self.MONGO_DB = 'video_annotations'
        self.annotator_per_clip = 3
        self.number_of_clips = 15
        self.VIDEO_BASE_PATH = "EgoGroups/videos_frames/"
        self.YES_NO_VIDEO_BASE_PATH = 'yes_no_videos'
        self.VIDEO_VALIDATION_BASE_PATH = 'validation_videos'
        self.GTS_VALIDATION_BASE_PATH = 'validation_gts'
        self.FRAME_EXTENSION = '.jpeg'
        self.FRAME_PADDING = 4
        self.FRAME_COUNT_PADDING = 5
        self.choices_annotatedframe = [1,21,41]
        self.global_idx = 0

        self.BASE_DIR = Path(__file__).parent
        #self.VIDEOS_DIR = self.BASE_DIR / "EgoGroups"/ "videos_frames"
        self.ANNOTATIONS_FILE = self.BASE_DIR / "results" / "all_annotations.json"
        self.FINEGRAINED_ANNOTATIONS_FILE = self.BASE_DIR / "results" / "finegrained_all_annotations.json"
        self.TRACKING_ANNOTATIONS_FILE = self.BASE_DIR / "results" /  "tracking_annotations.json"
        self.DETECTIONS_CACHE_FILE = self.BASE_DIR / "detections_cache_sam3.json"

        with open(self.ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
            self.COARSE_ANNOTATIONS = json.load(f)

        if self.TRACKING_ANNOTATIONS_FILE.exists():
            with open(self.TRACKING_ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
                self.TRACKING_ANNOTATIONS = json.load(f)
            print(f"[INFO] Loaded tracking annotations: {len(self.TRACKING_ANNOTATIONS)} clips")
        else:
            self.TRACKING_ANNOTATIONS = {}
            print("[WARN] Tracking annotations file not found")
            
        if self.FINEGRAINED_ANNOTATIONS_FILE.exists():
            with open(self.FINEGRAINED_ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
                self.FINEGRAINED_ANNOTATIONS = json.load(f)
            print(f"[INFO] Loaded finegrained annotations: {len(self.FINEGRAINED_ANNOTATIONS.get('annotations', []))} entries")
        else:
            self.FINEGRAINED_ANNOTATIONS = {'annotations': []}
            print("[WARN] Finegrained annotations file not found")

        def load_detections_cache():
            if self.DETECTIONS_CACHE_FILE.exists():
                print("[INFO] Loading cached detections from", self.DETECTIONS_CACHE_FILE)
                with open(self.DETECTIONS_CACHE_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                print("[WARN] Detections cache not found. Run preprocess_detections.py first!")
                return {}
        
        self.DETECTIONS_CACHE = load_detections_cache()
        
        # MongoDB setup
        try:
            self.client = MongoClient(self.MONGO_URI)
            self.db = self.client[self.MONGO_DB]
            self.annotations_collection = self.db['annotations']
            self.yes_no_annotations_collection = self.db['yes_no_annotations']
            self.finegrained_annotations_collection = self.db['finegrained_annotations']
            self.tracking_annotations_collection = self.db['tracking_annotations']
            self.metadata_validations_collection = self.db['metadata_validations']
            self.group_validations_collection = self.db['group_validations']
            print(f"✅ Connected to MongoDB: {self.MONGO_DB}")
        except Exception as e:
            print(f"❌ MongoDB connection failed: {e}")
            self.client = None
            self.db = None

        def generate_boxes(groups):

            boxes = []
            for i, group in enumerate(groups):
                boxes.append({
                    'id': f'box_{str(self.global_idx).zfill(5)}',
                    'tl_x1': group[0],
                    'tl_y1': group[1],
                    'br_x1': group[2],
                    'br_y1': group[3],
                    'confidence': random.randint(1, 5)  # Random confidence 1-5
                })
                self.global_idx+=1

            return boxes

        def generate_visualizer_boxes(groups):

            boxes = []
            for i, group in enumerate(groups):
                boxes.append({
                    'startX': group[0],
                    'startY': group[1],
                    'endX': group[2],
                    'endY': group[3],
                })

            return boxes

        def generate_random_boxes(num_boxes=None, img_width=1920, img_height=1080):
            """Generate random bounding boxes for a frame"""
            if num_boxes is None:
                num_boxes = random.randint(1, 5)  # Random 1-5 boxes
            
            boxes = []
            for i in range(num_boxes):
                box_width = random.randint(50, int(img_width * 0.3))
                box_height = random.randint(50, int(img_height * 0.3))
                
                x = random.randint(0, img_width - box_width)
                y = random.randint(0, img_height - box_height)
                
                tl_x1 = int(x-(box_width//2))
                tl_y1 = int(y-(box_width//2))
                br_x1 = int(x+(box_width//2))
                br_y1 = int(y+(box_width//2))
                
                boxes.append({
                    'id': f'box_{i}',
                    'tl_x1': tl_x1,
                    'tl_y1': tl_y1,
                    'br_x1': br_x1,
                    'br_y1': br_y1,
                    'confidence': random.randint(1, 5)  # Random confidence 1-5
                })

            return boxes


        def iou(boxA, boxB):
            xA = max(boxA[0], boxB[0])
            yA = max(boxA[1], boxB[1])
            xB = min(boxA[2], boxB[2])
            yB = min(boxA[3], boxB[3])
        
            interW = max(0, xB - xA)
            interH = max(0, yB - yA)
            interArea = interW * interH
            if interArea == 0:
                return 0.0
        
            boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
            boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
            unionArea = boxAArea + boxBArea - interArea
            return interArea / unionArea
        
        def best_iou_matching(boxesA, boxesB, threshold=0.5):
            if not boxesA or not boxesB:
                return 0
        
            nA, nB = len(boxesA), len(boxesB)
            iou_matrix = np.zeros((nA, nB))
        
            for i in range(nA):
                for j in range(nB):
                    iou_matrix[i, j] = iou(boxesA[i], boxesB[j])
        
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matches = sum(iou_matrix[i, j] >= threshold for i, j in zip(row_ind, col_ind))
            return matches
        
        # The tracker updater edits the tracking annotations in place. It is off unless TRACKING_UPDATER_ENABLED=1
        # (in .env), so a public deployment (e.g. for the group validator) cannot change the data.
        self.TRACKING_UPDATER_ENABLED = os.getenv('TRACKING_UPDATER_ENABLED', '0').strip().lower() in ('1', 'true', 'yes')

        @self.app.before_request
        def block_tracking_updater():
            if not self.TRACKING_UPDATER_ENABLED and (
                    request.path.startswith('/tracking_updater') or request.path.startswith('/api/tracking_updater/')):
                return jsonify({'success': False,
                                'error': 'The tracking updater is disabled (set TRACKING_UPDATER_ENABLED=1 in .env to enable it).'}), 403

        @self.app.route('/api/get-annotator-id')
        def get_annotator_id():
            """Get or create unique annotator ID"""
            if 'annotator_id' not in session:
                session['annotator_id'] = str(uuid.uuid4())
                session.permanent = True
            return jsonify({'annotator_id': session['annotator_id']})
         
        ################################
        ### COARSE ANNOTATION ROUTES ###
        ################################

        @self.app.route('/annotation')
        def annotation():
            return render_template('annotation.html')
        
        @self.app.route("/thank_you")
        def thank_you():
            return render_template("thank_you.html")
      
        @self.app.route('/api/detect-videos')
        def detect_videos():
            """Detect available video folders"""

            # Get completed annotations
            try:
                ann_results = self.annotations_collection.find({"annotator_id": session['annotator_id']})
            except:
                ann_results = []

            annotated_clips = [(result['globalIndex']-1, result['videoInfo']['annotationFrame']) for result in ann_results]
            annotated_block = [(ann[0]//self.number_of_clips, ann[1]) for ann in annotated_clips]

            counter = Counter(annotated_block)
            unique = list(counter.keys())
            counts = list(counter.values())

            ann_completed   = [u for u, c in zip(unique, counts) if c >= self.number_of_clips] 
            ann_incompleted = [(u, int(c)) for u, c in zip(unique, counts) if c < self.number_of_clips]
            
            # Get video files
            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()
            videos = []
            
            for i, file in enumerate(files):
                folder_path = file
                folder_name = os.path.basename(file)
                
                if os.path.isdir(folder_path):
                    first_frame = f"00001{self.FRAME_EXTENSION}"
                    first_frame_path = os.path.join(folder_path, first_frame)
                    
                    if os.path.exists(first_frame_path):
                        videos.append({
                            'index': i,
                            'folder': folder_name,
                            'path': folder_path
                        })
            
            num_videos   = len(videos)
            num_blocks   = num_videos//self.number_of_clips

            if len(ann_incompleted) == 0:

                possible_choices = [(block, f) for block in np.arange(num_blocks) for f in self.choices_annotatedframe]
                global_counts = [self.annotations_collection.count_documents({"globalIndex": int((p+1)*self.number_of_clips), "videoInfo.annotationFrame": f}) for p, f in possible_choices]
                possible_choices = [p for p, c in zip(possible_choices, global_counts) if c < self.annotator_per_clip]  
                possible_choices = list(set(possible_choices) - set(ann_completed))

                id_r = random.randint(0, len(possible_choices)-1)
                rand_number    = possible_choices[id_r][0]
                videos      = videos[int(rand_number*self.number_of_clips):int((rand_number+1)*self.number_of_clips)]
                start_index = int(rand_number*self.number_of_clips)


                for f in reversed(self.choices_annotatedframe):
                    if (rand_number, f) in set(possible_choices):

                        annotatedFrame = f
                        break

            else:
                
                #print(ann_incompleted)
                possible_choices = [p[0][0] for p in ann_incompleted]
                possible_frames =  [p[0][1] for p in ann_incompleted]
                left_in = [p[1] for p in ann_incompleted]
                
                id_r = random.randint(0, len(possible_choices)-1)

                rand_number    = possible_choices[id_r] 
                videos         = videos[int(rand_number*self.number_of_clips)+left_in[id_r]:int((rand_number+1)*self.number_of_clips)]
                start_index    = int(rand_number*self.number_of_clips)+left_in[id_r]
                annotatedFrame = possible_frames[id_r]

            return jsonify({
                'success': True,
                'start_index': start_index,
                'total_videos': len(videos),
                'annotatedFrame': annotatedFrame,
                'videos': videos
            })

        @self.app.route('/api/video/<int:video_index>/frame/<int:frame_index>')
        def get_frame(video_index, frame_index):
            """Serve a specific frame from a video"""
            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()
            
            folder_name = os.path.basename(files[video_index])
            
            frame_name = f"{str(frame_index + 1).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            
            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
            
            return send_from_directory(folder_path, frame_name)

        @self.app.route('/api/save-annotation', methods=['POST'])
        def save_annotation():
            """Save a single annotation to MongoDB"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            
            try:
                data = request.json
                data['annotator_id'] = session.get('annotator_id', 'unknown')
                data['created_at']   = datetime.utcnow()
                data['updated_at']   = datetime.utcnow()

                result = self.annotations_collection.insert_one(data)

                print(f"✅ Annotation saved with ID: {result.inserted_id}")
                
                return jsonify({
                    'success': True,
                    'message': 'Annotation saved to MongoDB',
                    'annotation_id': str(result.inserted_id)
                })
            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500

        #########################
        ### VALIDATION ROUTES ###
        #########################

        @self.app.route('/')
        def index():
            return render_template('validation.html')

        @self.app.route('/api/validation/detect-videos')
        def validation_detect_videos():
            """Detect available video folders"""

            try:
                ann_results = self.annotations_collection.find({"annotator_id": session['annotator_id']})
            except:
                ann_results = []

            files = glob.glob(self.VIDEO_VALIDATION_BASE_PATH+'/*')
            files.sort()
            videos = []
            
            for i, file in enumerate(files):
                folder_path = file
                folder_name = os.path.basename(file)


                if os.path.isdir(folder_path):
                    first_frame = f"00001{self.FRAME_EXTENSION}"
                    first_frame_path = os.path.join(folder_path, first_frame)
                    
                    if os.path.exists(first_frame_path):
                        videos.append({
                            'index': i,
                            'folder': folder_name,
                            'path': folder_path
                        })

            num_videos   = len(videos)
            id_r = random.randint(0, num_videos-1)
            videos = [videos[id_r]]
            
            return jsonify({
                'success': True,
                'start_index': 0,
                'total_videos': 1,
                'videos': videos
            })
 
 
        
        @self.app.route('/api/validation/video/<int:video_index>/frame/<int:frame_index>')
        def get_validation_frame(video_index, frame_index):
            """Serve a specific frame from a video"""
            files = glob.glob(self.VIDEO_VALIDATION_BASE_PATH+'/*')
            files.sort()
            
            folder_name = os.path.basename(files[video_index])
            
            frame_name = f"{str(frame_index + 1).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            folder_path = os.path.join(self.VIDEO_VALIDATION_BASE_PATH, folder_name)
            
            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
            
            return send_from_directory(folder_path, frame_name)
        
        @self.app.route('/api/validation/save-annotation', methods=['POST'])
        def save_validation_annotation():
            try:
                data = request.json

                data['annotator_id'] = session.get('annotator_id', 'unknown')
                data['created_at']   = datetime.utcnow()
                data['updated_at']   = datetime.utcnow()

                gt_file = data['videoFolder']+'.txt'

                predictions = [bbox['bbox'] for bbox in data['groups']]

                with open(f'{self.GTS_VALIDATION_BASE_PATH}/{gt_file}') as f:
                    gts = f.readlines()

                gts = [gt.strip() for gt in gts]
                gts = [list(map(int, gt.split(' '))) for gt in gts]

                score = best_iou_matching(gts, predictions)
                score = (2*score)/(len(gts)+len(predictions))

                return jsonify({
                    'success': True,
                    'message': 'Annotation saved compared to GT',
                    'score': score
                })

            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500
       
        #########################
        ### YES AND NO ROUTES ###
        #########################

        @self.app.route('/api_yes_no/detect-videos')
        def yes_no_detect_videos():
            """Detect available video folders"""

            # Get completed annotations
            try:
                ann_results = self.yes_no_annotations_collection.find({"annotator_id": session['annotator_id']})
            except:
                ann_results = []

            annotated_clips = [(result['globalIndex']-1, result['videoInfo']['annotationFrame']) for result in ann_results]
            annotated_block = [(ann[0]//self.number_of_clips, ann[1]) for ann in annotated_clips]

            counter = Counter(annotated_block)
            unique = list(counter.keys())
            counts = list(counter.values())

            ann_completed   = [u for u, c in zip(unique, counts) if c == self.number_of_clips]
            ann_incompleted = [(u, int(c)) for u, c in zip(unique, counts) if c != self.number_of_clips]

            files = glob.glob(self.YES_NO_VIDEO_BASE_PATH+'/*')
            files.sort()
            videos = []

            for i, file in enumerate(files):
                folder_path = file
                folder_name = os.path.basename(file)

                if os.path.isdir(folder_path):
                    first_frame = f"00001{self.FRAME_EXTENSION}"
                    first_frame_path = os.path.join(folder_path, first_frame)

                    if os.path.exists(first_frame_path):

                        videos.append({
                            'index': i,
                            'folder': folder_name,
                            'path': folder_path,
                        })

            num_videos   = len(videos)
            num_blocks   = num_videos//self.number_of_clips

            if len(ann_incompleted) == 0:
                possible_choices = [(block, f) for block in np.arange(num_blocks) for f in self.choices_annotatedframe]
                global_counts = [self.yes_no_annotations_collection.count_documents({"globalIndex": int((p+1)*self.number_of_clips), "videoInfo.annotationFrame": f}) for p, f in possible_choices]
                possible_choices = [p for p, c in zip(possible_choices, global_counts) if c < self.annotator_per_clip]
                possible_choices = list(set(possible_choices) - set(ann_completed))

                id_r = random.randint(0, len(possible_choices)-1)
                rand_number    = possible_choices[id_r][0]
                videos      = videos[int(rand_number*self.number_of_clips):int((rand_number+1)*self.number_of_clips)]
                start_index = int(rand_number*self.number_of_clips)


                for f in self.choices_annotatedframe:
                    if (rand_number, f) in set(possible_choices):
                        annotatedFrame = f
                        break

            else:


                possible_choices = [p[0][0] for p in ann_incompleted]
                possible_frames =  [p[0][1] for p in ann_incompleted]
                left_in = [p[1] for p in ann_incompleted]

                id_r = random.randint(0, len(possible_choices)-1)

                rand_number    = possible_choices[id_r]
                videos         = videos[int(rand_number*self.number_of_clips)+left_in[id_r]:int((rand_number+1)*self.number_of_clips)]
                start_index    = int(rand_number*self.number_of_clips)+left_in[id_r]
                annotatedFrame = possible_frames[id_r]


            for ind, video in enumerate(videos):

                self.global_idx = 0
                group_file = f"groups/{annotatedFrame}_{video['folder']}.pkl"
                with open(group_file, 'rb') as f:
                    groups = pickle.load(f)

                all_boxes = []
                splits = []

                for group in groups:
                    boxes = generate_boxes(group)
                    all_boxes.extend(boxes)
                    splits.append(boxes)

                videos[ind]['splits'] = splits
                videos[ind]['boxes']  = all_boxes

            return jsonify({
                'success': True,
                'start_index': start_index,
                'total_videos': len(videos),
                'annotatedFrame': annotatedFrame,
                'videos': videos
            })


        @self.app.route('/api_yes_no/video/<int:video_index>/frame/<int:frame_index>')
        def yes_no_get_frame(video_index, frame_index):
            """Serve a specific frame from a video"""
            files = glob.glob(self.YES_NO_VIDEO_BASE_PATH+'/*')
            files.sort()

            folder_name = os.path.basename(files[video_index])

            frame_name = f"{str(frame_index + 1).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            folder_path = os.path.join(self.YES_NO_VIDEO_BASE_PATH, folder_name)

            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404

            return send_from_directory(folder_path, frame_name)

        @self.app.route('/api_yes_no/save-annotation', methods=['POST'])
        def yes_no_save_annotation():
            """Save a single annotation to MongoDB"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500

            try:
                data = request.json
                data['annotator_id'] = session.get('annotator_id', 'unknown')
                data['created_at']   = datetime.utcnow()
                data['updated_at']   = datetime.utcnow()

                result = self.yes_no_annotations_collection.insert_one(data)

                print(f"✅ Annotation saved with ID: {result.inserted_id}")

                return jsonify({
                    'success': True,
                    'message': 'Annotation saved to MongoDB',
                    'annotation_id': str(result.inserted_id)
                })
            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500

        @self.app.route('/yes_no_annotation')
        def yes_no_index():
            return render_template('yes_no_annotation.html')

        @self.app.route("/yes_no_thank_you")
        def yes_no_thank_you():
            return render_template("yes_no_thank_you.html")

        ##############################
        ### FINEGRAINED ANNOTATION ###
        ##############################

        @self.app.route('/finegrained_annotation')
        def finegrained_index():
            return render_template('finegrained_annotation.html')

        @self.app.route('/finegrained_thank_you')
        def finegrained_thank_you():
            return render_template('finegrained_thank_you.html')

        @self.app.route('/api_finegrained/detect-videos')
        def finegrained_detect_videos():
            """Detect available video folders"""

            # Get completed annotations
            try:
                ann_results = self.finegrained_annotations_collection.find({"annotator_id": session['annotator_id']})
            except:
                ann_results = []

            annotated_clips = [(result['globalIndex']-1, result['videoInfo']['annotationFrame']) for result in ann_results]
            annotated_block = [(ann[0]//self.number_of_clips, ann[1]) for ann in annotated_clips]

            counter = Counter(annotated_block)
            unique = list(counter.keys())
            counts = list(counter.values())

            ann_completed   = [u for u, c in zip(unique, counts) if c >= self.number_of_clips] 
            ann_incompleted = [(u, int(c)) for u, c in zip(unique, counts) if c != self.number_of_clips]
            
            # Get video files
            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()
            videos = []
            
            for i, file in enumerate(files):
                folder_path = file
                folder_name = os.path.basename(file)
                
                if os.path.isdir(folder_path):
                    first_frame = f"00001{self.FRAME_EXTENSION}"
                    first_frame_path = os.path.join(folder_path, first_frame)
                    
                    if os.path.exists(first_frame_path):
                        videos.append({
                            'index': i,
                            'folder': folder_name,
                            'path': folder_path
                        })
            
            num_videos   = len(videos)
            num_blocks   = num_videos//self.number_of_clips

            if len(ann_incompleted) == 0:
                possible_choices = [(block, f) for block in np.arange(num_blocks) for f in self.choices_annotatedframe]
                #possible_choices = [block for block in possible_choices if block[0] <12 or (block[0] >=24 and block[0] <48)] # TEMPORAL UNTIL PRANAV FINISH

                global_counts = [self.finegrained_annotations_collection.count_documents({"globalIndex": int((p+1)*self.number_of_clips), "videoInfo.annotationFrame": f}) for p, f in possible_choices]
                possible_choices = [p for p, c in zip(possible_choices, global_counts) if c < self.annotator_per_clip]  
                possible_choices = list(set(possible_choices) - set(ann_completed))
                
                id_r = random.randint(0, len(possible_choices)-1)
                rand_number    = possible_choices[id_r][0]
                videos      = videos[int(rand_number*self.number_of_clips):int((rand_number+1)*self.number_of_clips)]
                start_index = int(rand_number*self.number_of_clips)


                for f in reversed(self.choices_annotatedframe):
                #for f in self.choices_annotatedframe:
                    if (rand_number, f) in set(possible_choices):
                        annotatedFrame = f
                        break

            else:


                possible_choices = [p[0][0] for p in ann_incompleted]
                possible_frames =  [p[0][1] for p in ann_incompleted]
                left_in = [p[1] for p in ann_incompleted]
                
                id_r = random.randint(0, len(possible_choices)-1)

                rand_number    = possible_choices[id_r] 
                videos         = videos[int(rand_number*self.number_of_clips)+left_in[id_r]:int((rand_number+1)*self.number_of_clips)]
                start_index    = int(rand_number*self.number_of_clips)+left_in[id_r]
                annotatedFrame = possible_frames[id_r]

            #print(start_index)
            #print(annotatedFrame)

            return jsonify({
                'success': True,
                'start_index': start_index,
                'total_videos': len(videos),
                'annotatedFrame': annotatedFrame,
                'videos': videos
            })



        @self.app.route('/api_finegrained/video/<int:video_index>/frame/<int:frame_index>')
        def finegrained_get_frame(video_index, frame_index):
            """Serve a frame from a video"""
            # Get video info from annotations

#            video_info = None
#            for ann in self.COARSE_ANNOTATIONS['annotations']:
#                
#                if ann['videoIndex'] == video_index:
#                    video_info = ann
#                    break
#        
#            if not video_info:
#                return jsonify({'error': 'Video not found'}), 404
#        
#            actual_video_index = video_info['videoIndex']
#            folder_name = f"clip_{actual_video_index:04d}"
#            frame_name = f"{int(frame_index) + 1:05d}.jpeg"
#            folder_path = self.VIDEOS_DIR / folder_name
#            frame_path = folder_path / frame_name
#        
#            if not frame_path.exists():
#                return jsonify({'error': 'Frame not found'}), 404
#
            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()

            folder_name = os.path.basename(files[video_index])

            frame_name = f"{str(frame_index + 1).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)

            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
       
            
            return send_from_directory(str(folder_path), frame_name)
        
        @self.app.route('/api_finegrained/detect-frame/<int:video_index>/frame/<int:frame_index>')
        def finegrained_detect_frame(video_index, frame_index):
            """
            Run fine-grained detection on annotation frame
        
            Algorithm:
            1. Load coarse groups from annotation
            2. Sort by area (smallest first)
            3. Run YOLO person detection on first frame
            4. Assign detected persons to groups (center-point method)
            5. Return detections with group labels
            """
        
            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()
            folder_name = os.path.basename(files[video_index])
            video_index = int(folder_name.split("_")[-1])
    
            # Find video annotation
            video_info = None
            for ann in self.COARSE_ANNOTATIONS['annotations']:
                if ann['videoIndex'] == video_index and ann['videoInfo']['annotationFrame'] == frame_index:
                    video_info = ann
                    break

            if not video_info:
                return jsonify({'error': 'Video not found'}), 404
        
            actual_video_index = video_info['videoIndex']
            coarse_groups = video_info['groups']
            annotation_frame = video_info['videoInfo']['annotationFrame']
        
            # Load annotation frame
            frame_path = f"{self.VIDEO_BASE_PATH}/clip_{actual_video_index:04d}/{annotation_frame+1:05d}.jpeg"
            frame_path = Path(frame_path)

            if not frame_path.exists():
                return jsonify({'error': 'Frame not found'}), 404
        
            # Load and process image
            image = cv2.imread(str(frame_path))
            if image is None:
                return jsonify({'error': 'Failed to load image'}), 500
        
            height, width = image.shape[:2]
        
            # Load detections from cache (preprocessed YOLO results)
            cache_key = str(video_index)+'_'+str(annotation_frame)
            if cache_key in self.DETECTIONS_CACHE:
                print(f"[DETECT] Loading cached detections for video {actual_video_index}")
                detections = []
                for det in self.DETECTIONS_CACHE[cache_key]['detections']:
                    detections.append({
                        'bbox': det['bbox'],
                        'assigned': False
                    })
            else:
                print(f"[ERROR] No cached detections for video {actual_video_index}!")
                print(f"[INFO] Please run: python preprocess_detections.py")
                return jsonify({'error': 'Detections cache not found. Please run preprocess_detections.py first'}), 500
        
            print(f"[DETECT] Found {len(detections)} persons")
        
            # Sort coarse groups by area (smallest first)
            def bbox_area(bbox):
                x1, y1, x2, y2 = bbox
                return max(0, (x2 - x1) * (y2 - y1))
        
            coarse_groups_sorted = sorted(coarse_groups, key=lambda g: bbox_area(g['bbox']))
        
            # Generate boxes data for each detection
            boxes = []
        
            # First, assign detections to groups
            for group in coarse_groups_sorted:
                group_id = group['groupId']
                gx1, gy1, gx2, gy2 = group['bbox']
        
                # Find detections inside this group
                for detection in detections:
                    if detection['assigned']:
                        continue
        
                    dx1, dy1, dx2, dy2 = detection['bbox']
                    center_x = (dx1 + dx2) / 2
                    center_y = (dy1 + dy2) / 2
        
                    # Check if center is inside group bbox
                    if gx1 <= center_x <= gx2 and gy1 <= center_y <= gy2:
                        boxes.append({
                            'id': f'box_{len(boxes):05d}',
                            'tl_x': int(dx1),
                            'tl_y': int(dy1),
                            'br_x': int(dx2),
                            'br_y': int(dy2),
                            'confidence': 5,
                            'label': f'group_{group_id}'
                        })
                        detection['assigned'] = True
        
            # Add unassigned detections as individuals
            for detection in detections:
                if not detection['assigned']:
                    dx1, dy1, dx2, dy2 = detection['bbox']
                    boxes.append({
                        'id': f'box_{len(boxes):05d}',
                        'tl_x': int(dx1),
                        'tl_y': int(dy1),
                        'br_x': int(dx2),
                        'br_y': int(dy2),
                        'confidence': 3,
                        'label': 'individual'
                    })
        
            print(f"[RESULT] Generated {len(boxes)} boxes")
        
            return jsonify({
                'success': True,
                'videoIndex': video_index,
                'folder': video_info['videoFolder'],
                'frameWidth': width,
                'frameHeight': height,
                'boxes': boxes,
                'coarseGroups': coarse_groups,
                'totalFrames': video_info['videoInfo']['totalFrames']
            })

        @self.app.route('/api_finegrained/coarse-groups/<int:video_index>/frame/<int:frame_index>')
        def get_coarse_groups(video_index, frame_index):
            """Get coarse group annotations for a video"""
            try:

                files = glob.glob(self.VIDEO_BASE_PATH+'/*')
                files.sort()
                folder_name = os.path.basename(files[video_index-1])
                video_index = int(folder_name.split("_")[-1])

                #print(self.COARSE_ANNOTATIONS['annotations'])
                # Find video annotation
                video_info = None
                for ann in self.COARSE_ANNOTATIONS['annotations']:
                    if ann['videoIndex'] == video_index and ann['videoInfo']['annotationFrame'] == frame_index:
                        video_info = ann
                        break

                if not video_info:
                    return jsonify({'error': 'Video not found'}), 404
        
                coarse_groups = video_info.get('groups', [])
                return jsonify({'groups': coarse_groups})
            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500
        
        @self.app.route('/api_finegrained/save-annotation', methods=['POST'])
        def finegrained_save_annotation():
            """Save a single annotation to MongoDB"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500

            try:
                data = request.json
                data['annotator_id'] = session.get('annotator_id', 'unknown')
                data['created_at']   = datetime.utcnow()
                data['updated_at']   = datetime.utcnow()

                result = self.finegrained_annotations_collection.insert_one(data)

                print(f"✅ Annotation saved with ID: {result.inserted_id}")

                return jsonify({
                    'success': True,
                    'message': 'Annotation saved to MongoDB',
                    'annotation_id': str(result.inserted_id)
                })
            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500


        ####################
        ### UPDATER-VISU ###
        ####################

        @self.app.route("/visualizer_thank_you")
        def visualizer_thank_you():
            return render_template("visualizer_thank_you.html")

        @self.app.route("/updater_visualizer/<clip_name>/<int:frame>")
        def updater_visualizer(clip_name, frame):
            return render_template(
                "updater_visualizer.html",
                clip_name=clip_name,
                frame=frame
            )

        @self.app.route('/updater_visualizer/detect-videos/<clip_name>/<int:frame>')
        def uv_detect_videos(clip_name, frame):
            """Detect available video folders"""

            number_of_results = self.annotations_collection.count_documents({
                "videoFolder": clip_name,
                "videoInfo.annotationFrame": frame
            })

            number_of_anns = number_of_results

            files = glob.glob(self.VIDEO_BASE_PATH+'/*')
            files.sort()
            videos = []

            for i, file in enumerate(files):
                folder_path = file
                folder_name = os.path.basename(file)

                if os.path.isdir(folder_path):
                    first_frame = f"00001{self.FRAME_EXTENSION}"
                    first_frame_path = os.path.join(folder_path, first_frame)

                    if os.path.exists(first_frame_path):
                        videos.append({
                            'index': i,
                            'folder': folder_name,
                            'path': folder_path
                        })

            

            idx = 0
            for ind, video in enumerate(videos):
                if video['folder'] == clip_name:
                    idx = ind

            import copy

            videos = [copy.deepcopy(videos[idx]) for _ in range(number_of_anns)]

            results = self.annotations_collection.find({
                "videoFolder": clip_name,
                "videoInfo.annotationFrame": frame
            })


            #results_list = list(results)

            for idx, annotation in enumerate(results):

                #print(annotation['annotator_id'])
                #annotation_copy = copy.deepcopy(results_list[idx])
            
                annotation['_id'] = str(annotation['_id'])
            
                if 'created_at' in annotation and isinstance(annotation['created_at'], datetime):
                    annotation['created_at'] = annotation['created_at'].isoformat()
                if 'updated_at' in annotation and isinstance(annotation['updated_at'], datetime):
                    annotation['updated_at'] = annotation['updated_at'].isoformat()
            
                videos[idx]['annotation'] = annotation
                videos[idx]['annotator_id'] = annotation['annotator_id']           

            
            return jsonify({
                'success': True,
                'start_index': 0,
                'total_videos': len(videos),
                'annotatedFrame': frame,
                'videos': videos
            })

        @self.app.route('/updater_visualizer/update-annotation/<annotator_id>/<clip_name>/<int:frame>', methods=['POST'])
        def uv_update_annotation(annotator_id, clip_name, frame):
            """Save a single annotation to MongoDB"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            
            try:

                 

                data = request.json
                #print(data)
                data['annotator_id'] = annotator_id or 'unknown'
                data['created_at']   = datetime.utcnow()
                data['updated_at']   = datetime.utcnow()

                result = self.annotations_collection.replace_one({"videoFolder": clip_name,"videoInfo.annotationFrame": frame, "annotator_id": annotator_id},data)

                print(f"✅ Annotation saved with ID: {result.modified_count}")
                
                return jsonify({
                    'success': True,
                    'message': 'Annotation saved to MongoDB',
                    'annotation_id': str(result.modified_count)
                })
            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500

        ######################
        ### VISUALIZER ANN ###       
        ######################
        
        
        @self.app.route('/visualizer')
        @self.app.route('/visualizer/<int:clip_id>')
        @self.app.route('/visualizer/<int:clip_id>/<int:frame_id>')
        def visualizer(clip_id=1, frame_id=None):
            """Visualizer for coarse annotations"""
            # Determine available frames for this clip
            available_frames = []
            for ann in self.COARSE_ANNOTATIONS.get('annotations', []):
                if ann['videoIndex'] == clip_id:
                    available_frames.append(ann['videoInfo']['annotationFrame'])
            available_frames = sorted(set(available_frames)) or [1, 21, 41]
            if frame_id is None:
                frame_id = available_frames[0]
            total_clips = max(
                ann['videoIndex']
                for ann in self.COARSE_ANNOTATIONS.get('annotations', [])
            )
            return render_template(
                'visualizer.html',
                clip_id=clip_id,
                frame_id=frame_id,
                total_clips=total_clips,
                available_frames=available_frames,
            )

        @self.app.route('/api/visualizer/annotations/<int:clip_id>')
        def visualizer_annotations(clip_id):
            """Return all coarse annotations for a clip (all annotated frames)"""
            results = {}
            for ann in self.COARSE_ANNOTATIONS.get('annotations', []):
                if ann['videoIndex'] == clip_id:
                    frame = ann['videoInfo']['annotationFrame']
                    results[str(frame)] = {
                        'groups': ann.get('groups', []),
                        'numberOfGroups': ann.get('numberOfGroups', 0),
                        'videoInfo': ann.get('videoInfo', {}),
                    }
            return jsonify({'success': True, 'clip_id': clip_id, 'frames': results})

        @self.app.route('/api/visualizer/frame/<int:clip_id>/<int:frame_id>')
        def visualizer_frame(clip_id, frame_id):
            """Serve a specific frame image for the visualizer"""
            frame_id+=1
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            frame_full = os.path.join(folder_path, frame_name)
            if not os.path.exists(frame_full):
                return jsonify({'error': 'Frame not found'}), 404
            return send_from_directory(folder_path, frame_name)
        
        ##################################
        ### FINEGRAINED VISUALIZER ANN ###       
        ##################################
        
        @self.app.route('/finegrained_visualizer')
        @self.app.route('/finegrained_visualizer/<int:clip_id>')
        @self.app.route('/finegrained_visualizer/<int:clip_id>/<int:frame_id>')
        def finegrained_visualizer(clip_id=1, frame_id=None):
            """Visualizer for finegrained annotations"""
            available_frames = []
            for ann in self.FINEGRAINED_ANNOTATIONS.get('annotations', []):
                if ann['videoIndex'] == clip_id:
                    available_frames.append(ann['videoInfo']['annotationFrame'])
            available_frames = sorted(set(available_frames)) or [1, 21, 41]
            if frame_id is None:
                frame_id = available_frames[0]
            all_indices = [
                ann['videoIndex']
                for ann in self.FINEGRAINED_ANNOTATIONS.get('annotations', [])
            ]
            total_clips = max(all_indices) if all_indices else 1
            return render_template(
                'finegrained_visualizer.html',
                clip_id=clip_id,
                frame_id=frame_id,
                total_clips=total_clips,
                available_frames=available_frames,
            )

        @self.app.route('/api/finegrained_visualizer/annotations/<int:clip_id>')
        def finegrained_visualizer_annotations(clip_id):
            """Return all finegrained annotations for a clip"""
            results = {}
            for ann in self.FINEGRAINED_ANNOTATIONS.get('annotations', []):
                if ann['videoIndex'] == clip_id:
                    frame = ann['videoInfo']['annotationFrame']
                    results[str(frame)] = {
                        'groups': ann.get('groups', []),
                        'numberOfGroups': ann.get('numberOfGroups', 0),
                        'videoInfo': ann.get('videoInfo', {}),
                    }
            return jsonify({'success': True, 'clip_id': clip_id, 'frames': results})

        @self.app.route('/api/finegrained_visualizer/frame/<int:clip_id>/<int:frame_id>')
        def finegrained_visualizer_frame(clip_id, frame_id):
            """Serve a specific frame image for the finegrained visualizer"""
            frame_id+=1
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            frame_full = os.path.join(folder_path, frame_name)
            if not os.path.exists(frame_full):
                return jsonify({'error': 'Frame not found'}), 404
            return send_from_directory(folder_path, frame_name)
        
        ##################################
        ### TRACKING    VISUALIZER ANN ###       
        ##################################
        
        @self.app.route('/tracking_visualizer')
        @self.app.route('/tracking_visualizer/<int:clip_id>')
        def tracking_visualizer(clip_id=1):
            """Visualizer for tracking annotations — plays all 50 frames"""
            total_clips = len(self.TRACKING_ANNOTATIONS)
            clip_key = str(clip_id)
            num_frames = len(self.TRACKING_ANNOTATIONS.get(clip_key, {}))
            return render_template(
                'tracking_visualizer.html',
                clip_id=clip_id,
                total_clips=total_clips,
                num_frames=num_frames,
            )

        @self.app.route('/api/tracking_visualizer/annotations/<int:clip_id>')
        def tracking_visualizer_annotations(clip_id):
            """Return all frame tracking data for a clip"""
            clip_key = str(clip_id)
            data = self.TRACKING_ANNOTATIONS.get(clip_key, {})
            return jsonify({'success': True, 'clip_id': clip_id, 'frames': data})

        @self.app.route('/api/tracking_visualizer/frame/<int:clip_id>/<int:frame_id>')
        def tracking_visualizer_frame(clip_id, frame_id):
            """Serve a specific frame image for the tracking visualizer (frame_id is 1-indexed)"""
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            frame_full = os.path.join(folder_path, frame_name)
            if not os.path.exists(frame_full):
                return jsonify({'error': 'Frame not found'}), 404
            return send_from_directory(folder_path, frame_name)

        ################################
        ### TRACKING     UPDATER ANN ###
        ################################

        @self.app.route('/tracking_updater')
        @self.app.route('/tracking_updater/<int:clip_id>')
        def tracking_updater(clip_id=1):
            """Editable tracking view: delete tracks / reassign group membership, backed by MongoDB"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            total_clips = self.tracking_annotations_collection.count_documents({})
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            num_frames = len(doc['frames']) if doc else 0
            return render_template(
                'tracking_updater.html',
                clip_id=clip_id,
                total_clips=total_clips,
                num_frames=num_frames,
            )

        @self.app.route('/api/tracking_updater/annotations/<int:clip_id>')
        def tracking_updater_annotations(clip_id):
            """Return all frame tracking data for a clip, with deleted tracks filtered out"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404

            deleted_track_ids = set(doc.get('deleted_track_ids', []))
            frames = {
                # Some clips contain empty {} entries; drop them so the page never draws a box without coordinates.
                frame_idx: [det for det in dets
                            if 'bbox' in det and 'track_id' in det and det['track_id'] not in deleted_track_ids]
                for frame_idx, dets in doc['frames'].items()
            }

            return jsonify({
                'success': True,
                'clip_id': clip_id,
                'frames': frames,
                'deleted_track_ids': sorted(deleted_track_ids),
                'edited_groups': sorted(doc.get('edited_groups') or []),
                'checked_groups': sorted(doc.get('checked_groups') or []),
            })

        @self.app.route('/api/tracking_updater/frame/<int:clip_id>/<int:frame_id>')
        def tracking_updater_frame(clip_id, frame_id):
            """Serve a specific frame image (frame_id is 1-indexed)"""
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
            # frames never change: let the browser keep them for a week instead of re-downloading each visit
            return send_from_directory(folder_path, frame_name, max_age=7 * 86400)

        def mark_groups_edited(clip_id, *group_ids):
            """Remember which groups were changed in the tracker updater (shown as 'edited' there)."""
            ids = sorted({int(g) for g in group_ids if g is not None})
            if ids:
                self.tracking_annotations_collection.update_one(
                    {'clip_id': clip_id}, {'$addToSet': {'edited_groups': {'$each': ids}}})
            # groups may have appeared or vanished: update the group validator's list for this clip
            try:
                refresh_group_clip(clip_id)
            except Exception:
                pass

        def group_of_track(frames, track_id):
            return next((d.get('group_id') for dets in frames.values() for d in dets if d.get('track_id') == track_id), None)

        @self.app.route('/api/tracking_updater/check-group/<int:clip_id>/<int:group_id>', methods=['POST'])
        def tracking_updater_check_group(clip_id, group_id):
            """Mark (checked=true) or unmark a group as checked by hand, without changing it."""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            checked = bool((request.json or {}).get('checked', True))
            op = {'$addToSet': {'checked_groups': group_id}} if checked else {'$pull': {'checked_groups': group_id}}
            result = self.tracking_annotations_collection.update_one({'clip_id': clip_id}, op)
            if result.matched_count == 0:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            return jsonify({'success': True, 'checked': checked})

        @self.app.route('/api/tracking_updater/delete-track/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_delete_track(clip_id, track_id):
            """Soft-delete a track: hide it from every frame of this clip without losing the data"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            result = self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$addToSet': {'deleted_track_ids': track_id}, '$set': {'updated_at': datetime.utcnow()}}
            )
            if result.matched_count == 0:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id}, {'frames': 1})
            mark_groups_edited(clip_id, group_of_track(doc['frames'], track_id))
            return jsonify({'success': True})

        @self.app.route('/api/tracking_updater/restore-track/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_restore_track(clip_id, track_id):
            """Undo a soft-delete"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            result = self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$pull': {'deleted_track_ids': track_id}, '$set': {'updated_at': datetime.utcnow()}}
            )
            if result.matched_count == 0:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id}, {'frames': 1})
            mark_groups_edited(clip_id, group_of_track(doc['frames'], track_id))
            return jsonify({'success': True})

        @self.app.route('/api/tracking_updater/update-group/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_update_group(clip_id, track_id):
            """Reassign every occurrence of a track_id (across all frames of the clip) to a new group_id"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500

            new_group_id = request.json.get('group_id')
            if new_group_id is None:
                return jsonify({'success': False, 'error': 'group_id is required'}), 400

            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404

            frames = doc['frames']
            old_group = group_of_track(frames, track_id)
            changed = 0
            for dets in frames.values():
                for det in dets:
                    if det.get('track_id') == track_id:
                        det['group_id'] = new_group_id
                        changed += 1

            self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$set': {'frames': frames, 'updated_at': datetime.utcnow()}}
            )
            mark_groups_edited(clip_id, old_group, new_group_id)
            return jsonify({'success': True, 'updated_detections': changed})

        @self.app.route('/api/tracking_updater/add-track/<int:clip_id>', methods=['POST'])
        def tracking_updater_add_track(clip_id):
            """Add a person drawn on one frame as a new track. With propagate=true the box is followed
            forward and backward through the clip (see _propagate_box); otherwise only that frame is set."""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            body = request.json or {}
            try:
                frame_idx = int(body['frame'])
                x1, y1, x2, y2 = [int(round(float(v))) for v in body['bbox']]
            except (KeyError, TypeError, ValueError):
                return jsonify({'success': False, 'error': 'frame and bbox [x1, y1, x2, y2] are required'}), 400
            if x2 - x1 < 4 or y2 - y1 < 4:
                return jsonify({'success': False, 'error': 'Box is too small'}), 400

            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            frames = doc['frames']
            if str(frame_idx) not in frames:
                return jsonify({'success': False, 'error': 'Frame not found'}), 404

            all_dets = [d for dets in frames.values() for d in dets if 'track_id' in d and 'group_id' in d]   # skip empty {} entries
            # Never reuse an id, including soft-deleted ones.
            new_track_id = max([d['track_id'] for d in all_dets] + list(doc.get('deleted_track_ids') or []) + [-1]) + 1
            group_id = body.get('group_id')
            if group_id is None or group_id == '':
                group_id = max([d['group_id'] for d in all_dets] + [-1]) + 1   # a new group of one
            group_id = int(group_id)

            boxes = {frame_idx: [x1, y1, x2, y2]}
            if body.get('propagate', True):
                folder = os.path.join(self.VIDEO_BASE_PATH, f"clip_{clip_id:04d}")
                paths = {int(k): os.path.join(folder, f"{str(int(k) + 1).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}")
                         for k in frames}
                boxes.update(_propagate_box(paths, frame_idx, [x1, y1, x2, y2]))

            for idx, bbox in boxes.items():
                frames[str(idx)].append({'bbox': bbox, 'track_id': new_track_id, 'group_id': group_id})
            self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$set': {'frames': frames, 'updated_at': datetime.utcnow()}}
            )
            mark_groups_edited(clip_id, group_id)
            return jsonify({'success': True, 'track_id': new_track_id, 'group_id': group_id,
                            'frames': sorted(boxes), 'num_frames': len(boxes)})

        @self.app.route('/api/tracking_updater/update-bbox/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_update_bbox(clip_id, track_id):
            """Move / resize one track's box on one frame (frame is the 0-based frame index)."""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            body = request.json or {}
            try:
                frame_idx = int(body['frame'])
                x1, y1, x2, y2 = [int(round(float(v))) for v in body['bbox']]
            except (KeyError, TypeError, ValueError):
                return jsonify({'success': False, 'error': 'frame and bbox [x1, y1, x2, y2] are required'}), 400
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 < 4 or y2 - y1 < 4:
                return jsonify({'success': False, 'error': 'Box is too small'}), 400

            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            frames = doc['frames']
            if str(frame_idx) not in frames:
                return jsonify({'success': False, 'error': 'Frame not found'}), 404
            det = next((d for d in frames[str(frame_idx)] if d.get('track_id') == track_id), None)
            created = False
            if det is None:
                # create=true (copy a box to a neighbouring frame): add the track to this frame,
                # with the group it has elsewhere in the clip.
                group_id = next((d['group_id'] for dets in frames.values() for d in dets if d.get('track_id') == track_id), None)
                if not body.get('create') or group_id is None:
                    return jsonify({'success': False, 'error': f'Track {track_id} is not on frame {frame_idx + 1}'}), 404
                det = {'bbox': None, 'track_id': track_id, 'group_id': group_id}
                frames[str(frame_idx)].append(det)
                created = True
            det['bbox'] = [x1, y1, x2, y2]
            self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$set': {'frames': frames, 'updated_at': datetime.utcnow()}}
            )
            mark_groups_edited(clip_id, det.get('group_id'))
            return jsonify({'success': True, 'bbox': det['bbox'], 'created': created})

        @self.app.route('/api/tracking_updater/delete-box/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_delete_box(clip_id, track_id):
            """Remove this track's box from one frame only (the rest of the track stays). Unlike
            delete-track this is a real removal; the box can be put back with copy-to-frame."""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            try:
                frame_idx = int((request.json or {})['frame'])
            except (KeyError, TypeError, ValueError):
                return jsonify({'success': False, 'error': 'frame is required'}), 400
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            frames = doc['frames']
            dets = frames.get(str(frame_idx), [])
            kept = [d for d in dets if d.get('track_id') != track_id]
            if len(kept) == len(dets):
                return jsonify({'success': False, 'error': f'Track {track_id} is not on frame {frame_idx + 1}'}), 404
            removed = [d for d in dets if d.get('track_id') == track_id]
            frames[str(frame_idx)] = kept
            remaining = sum(1 for v in frames.values() for d in v if d.get('track_id') == track_id)
            self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$set': {'frames': frames, 'updated_at': datetime.utcnow()}}
            )
            mark_groups_edited(clip_id, *[d.get('group_id') for d in removed])
            return jsonify({'success': True, 'removed': removed, 'remaining_frames': remaining})

        @self.app.route('/api/tracking_updater/change-track/<int:clip_id>/<int:track_id>', methods=['POST'])
        def tracking_updater_change_track(clip_id, track_id):
            """Give this track's box a different track id, on one frame (scope 'frame') or on this frame and
            every later one (scope 'forward', the usual ID-switch fix). Where the target id already has a box
            on an affected frame, the two boxes swap ids. The group follows the track id; a new target id
            becomes a new track in a new group of its own."""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            body = request.json or {}
            try:
                frame_idx = int(body['frame'])
                new_id = int(body['new_track_id'])
            except (KeyError, TypeError, ValueError):
                return jsonify({'success': False, 'error': 'frame and new_track_id are required'}), 400
            scope = body.get('scope', 'frame')
            if scope not in ('frame', 'forward'):
                return jsonify({'success': False, 'error': "scope must be 'frame' or 'forward'"}), 400
            if new_id == track_id:
                return jsonify({'success': False, 'error': 'That is already the track id'}), 400
            if new_id < 0:
                return jsonify({'success': False, 'error': 'Track id must be 0 or more'}), 400

            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            deleted = set(doc.get('deleted_track_ids') or [])
            if new_id in deleted:
                return jsonify({'success': False, 'error': f'Track {new_id} is deleted; restore it first'}), 400
            frames = doc['frames']
            if not any(d.get('track_id') == track_id for d in frames.get(str(frame_idx), [])):
                return jsonify({'success': False, 'error': f'Track {track_id} is not on frame {frame_idx + 1}'}), 404

            def group_of(tid):
                return next((d['group_id'] for dets in frames.values() for d in dets if d.get('track_id') == tid), None)
            old_group = group_of(track_id)
            new_group = group_of(new_id)
            is_new_track = new_group is None
            if is_new_track:
                new_group = max([d['group_id'] for dets in frames.values() for d in dets if 'group_id' in d] + [-1]) + 1

            targets = [k for k in frames if int(k) == frame_idx or (scope == 'forward' and int(k) > frame_idx)]
            moved = swapped = 0
            for k in targets:
                a = [d for d in frames[k] if d.get('track_id') == track_id]
                b = [d for d in frames[k] if d.get('track_id') == new_id]
                for d in a:
                    d['track_id'], d['group_id'] = new_id, new_group
                    moved += 1
                for d in b:
                    d['track_id'], d['group_id'] = track_id, old_group
                    swapped += 1
            self.tracking_annotations_collection.update_one(
                {'clip_id': clip_id},
                {'$set': {'frames': frames, 'updated_at': datetime.utcnow()}}
            )
            mark_groups_edited(clip_id, old_group, new_group)
            return jsonify({'success': True, 'new_track_id': new_id, 'group_id': new_group, 'new_track': is_new_track,
                            'moved': moved, 'swapped': swapped})

        ##################################
        ### ACTIVITY    VISUALIZER ANN ###
        ##################################

        @self.app.route('/activity_annotation')
        @self.app.route('/activity_annotation/<int:clip_id>')
        @self.app.route('/activity_annotation/<int:clip_id>/<int:frame_id>')
        def activity_annotation(clip_id=1, frame_id=1):
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            num_frames = len(glob.glob(os.path.join(folder_path, f'*{self.FRAME_EXTENSION}')))
            total_clips = len(glob.glob(self.VIDEO_BASE_PATH + '/*'))
            return render_template(
                'activity_annotation.html',
                clip_id=clip_id,
                frame_id=frame_id,
                total_clips=total_clips,
                num_frames=num_frames,
            )    
             
        @self.app.route('/api/activity_annotation/annotation_frame/<int:clip_id>/<int:frame_id>')
        def activity_annotation_static_frame(clip_id, frame_id):
            """Serve the fixed annotation frame (the static image shown at the top)"""
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
            return send_from_directory(folder_path, frame_name)
             
        @self.app.route('/api/activity_annotation/frame/<int:clip_id>/<int:frame_id>')
        def activity_annotation_frame(clip_id, frame_id):
            """Serve a preview frame (video scrubber)"""
            folder_name = f"clip_{clip_id:04d}"
            folder_path = os.path.join(self.VIDEO_BASE_PATH, folder_name)
            if not os.path.isdir(folder_path):
                return jsonify({'error': 'Clip not found'}), 404
            frame_name = f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}"
            if not os.path.exists(os.path.join(folder_path, frame_name)):
                return jsonify({'error': 'Frame not found'}), 404
            return send_from_directory(folder_path, frame_name)



        ##########################
        ### METADATA VALIDATOR ###
        ##########################
        # Confirm/correct the automatic per-clip labels (crowd density, weather,
        # indoor/outdoor, time of day) stored in EgoGroups/jsons_step1_renewed/clip_XXXX.json.
        # Validations are upserted per (clip_id, annotator_id) into Mongo.

        self.METADATA_JSON_DIR = Path(os.getenv('METADATA_JSON_DIR', self.BASE_DIR / "EgoGroups" / "jsons_step1_renewed"))
        # Weather counts as 'unknown' when the model says indoor AND no weather class exceeds this.
        self.METADATA_WEATHER_MIN_CONF = 0.5
        # One 960x540 MP4 per clip (clip_XXXX.mp4); this page plays these instead of JPEG frames.
        self.METADATA_VIDEO_DIR = Path(os.getenv('METADATA_VIDEO_DIR', self.BASE_DIR / "EgoGroups" / "videos_mp4"))
        self.METADATA_OPTIONS = {
            'density': ['scattered', 'moderate', 'crowded'],
            'weather': ['clear', 'cloudy', 'rainy', 'snowy', 'unknown'],
            'scene':   ['indoor', 'outdoor'],
            'time_of_day': ['day', 'twilight', 'night'],
        }

        def load_clip_metadata(clip_id):
            path = self.METADATA_JSON_DIR / f"clip_{clip_id:04d}.json"
            if not path.exists():
                return None
            with open(path, 'r', encoding='utf-8') as f:
                d = json.load(f)
            return {
                'density': d.get('density'),
                'weather': d.get('weather', {}),
                'scene':   d.get('scene', {}),
                'time_of_day': d.get('time_of_day') or {},
                'city': d.get('city'), 'country': d.get('country'),
                'globe_region': d.get('globe_region'), 'dataset': d.get('dataset'),
                'original_filename': d.get('original_filename'),
            }

        def model_labels(meta):
            """The model's labels as the reviewer is asked to confirm them.

            Weather becomes 'unknown' only when the model says indoor AND no weather
            class has confidence above METADATA_WEATHER_MIN_CONF.
            """
            raw_weather = meta['weather'].get('label')
            weather_probs = meta['weather'].get('probs') or {}
            confident = bool(weather_probs) and max(weather_probs.values()) > self.METADATA_WEATHER_MIN_CONF
            indoor = meta['scene'].get('label') == 'indoor'
            labels = {'density': meta['density'],
                      'weather': 'unknown' if indoor and not confident else raw_weather,
                      'scene': meta['scene'].get('label'),
                      'time_of_day': meta['time_of_day'].get('label')}
            return labels, raw_weather, confident

        def metadata_annotator_id():
            if 'annotator_id' not in session:
                session['annotator_id'] = str(uuid.uuid4())
                session.permanent = True
            return session['annotator_id']

        def metadata_clip_ids():
            return sorted(int(os.path.basename(p)[5:9])
                          for p in glob.glob(str(self.METADATA_JSON_DIR / 'clip_*.json')))

        def pick_unreviewed(current, direction):
            """Return a clip nobody has reviewed yet, or None when all are done.

            direction: 'random', 'next' (after current, wrapping) or 'prev' (before current, wrapping).
            """
            reviewed = set()
            if self.db is not None:
                reviewed = set(self.metadata_validations_collection.distinct('clip_id'))
            ids = metadata_clip_ids()
            todo = [c for c in ids if c not in reviewed and c != current]
            if not todo:
                return None
            if direction == 'random':
                return random.choice(todo)
            if direction == 'prev':
                before = [c for c in todo if c < current]
                return before[-1] if before else todo[-1]
            after = [c for c in todo if c > current]
            return after[0] if after else todo[0]

        @self.app.route('/metadata_validator')
        def metadata_validator_start():
            """Land on a random clip that nobody has reviewed yet."""
            metadata_annotator_id()
            return redirect(f"/metadata_validator/{pick_unreviewed(None, 'random') or 1}")

        @self.app.route('/api/metadata_validator/unreviewed')
        def metadata_validator_unreviewed():
            current = request.args.get('from', type=int)
            direction = request.args.get('direction', 'random')
            if direction not in ('random', 'next', 'prev'):
                return jsonify({'success': False, 'error': f'Invalid direction: {direction}'}), 400
            return jsonify({'success': True, 'clip_id': pick_unreviewed(current or 0, direction)})

        @self.app.route('/metadata_validator/<int:clip_id>')
        def metadata_validator(clip_id):
            metadata_annotator_id()
            total_clips = len(glob.glob(str(self.METADATA_JSON_DIR / 'clip_*.json')))
            return render_template(
                'metadata_validator.html',
                clip_id=clip_id,
                total_clips=total_clips,
                options=self.METADATA_OPTIONS,
            )

        @self.app.route('/api/metadata_validator/clip/<int:clip_id>')
        def metadata_validator_clip(clip_id):
            meta = load_clip_metadata(clip_id)
            if meta is None:
                return jsonify({'success': False, 'error': 'Metadata not found'}), 404
            # Prefill with this annotator's own review; if none, the most recent review by anyone.
            saved, saved_by = None, None
            if self.db is not None:
                me = metadata_annotator_id()
                doc = self.metadata_validations_collection.find_one(
                    {'clip_id': clip_id, 'annotator_id': me}, {'_id': 0})
                if doc:
                    saved_by = 'me'
                else:
                    doc = self.metadata_validations_collection.find_one(
                        {'clip_id': clip_id}, {'_id': 0}, sort=[('updated_at', -1)])
                    saved_by = 'other' if doc else None
                if doc:
                    saved = {k: doc.get(k) for k in (*self.METADATA_OPTIONS, 'notes', 'is_correct')}
            labels, raw_weather, confident = model_labels(meta)
            return jsonify({'success': True, 'clip_id': clip_id, 'predicted': meta,
                            'model_labels': labels, 'raw_weather': raw_weather,
                            'weather_confident': confident,
                            'saved': saved, 'saved_by': saved_by})

        @self.app.route('/api/metadata_validator/video/<int:clip_id>')
        def metadata_validator_video(clip_id):
            video_name = f"clip_{clip_id:04d}.mp4"
            if not (self.METADATA_VIDEO_DIR / video_name).exists():
                return jsonify({'error': 'Video not found'}), 404
            # send_from_directory supports HTTP range requests, so the browser can seek.
            return send_from_directory(str(self.METADATA_VIDEO_DIR.resolve()), video_name,
                                       mimetype='video/mp4', max_age=86400)

        @self.app.route('/api/metadata_validator/progress')
        def metadata_validator_progress():
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            # Shared progress: a clip is reviewed once ANY annotator has saved it.
            # Any annotated clip counts as corrected (human-verified); whether the labels
            # matched the model is still stored per record as is_correct.
            me = metadata_annotator_id()
            rows = self.metadata_validations_collection.aggregate([
                {'$group': {'_id': '$clip_id', 'annotators': {'$addToSet': '$annotator_id'}}},
            ])
            reviewed, mine = [], []
            for r in rows:
                reviewed.append(r['_id'])
                if me in r['annotators']:
                    mine.append(r['_id'])
            return jsonify({'success': True,
                            'reviewed': sorted(reviewed),
                            'mine': sorted(mine)})

        @self.app.route('/api/metadata_validator/save/<int:clip_id>', methods=['POST'])
        def metadata_validator_save(clip_id):
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            meta = load_clip_metadata(clip_id)
            if meta is None:
                return jsonify({'success': False, 'error': 'Metadata not found'}), 404
            data = request.json or {}
            labels = {}
            for key, allowed in self.METADATA_OPTIONS.items():
                value = data.get(key)
                if value not in allowed:
                    return jsonify({'success': False, 'error': f'Invalid {key}: {value}'}), 400
                labels[key] = value
            predicted, raw_weather, _ = model_labels(meta)
            annotator_id = metadata_annotator_id()
            now = datetime.utcnow()
            self.metadata_validations_collection.update_one(
                {'clip_id': clip_id, 'annotator_id': annotator_id},
                {'$set': {**labels,
                          'predicted': predicted,
                          'predicted_raw_weather': raw_weather,
                          'is_correct': labels == predicted,
                          'notes': (data.get('notes') or '').strip(),
                          'updated_at': now},
                 '$setOnInsert': {'created_at': now}},
                upsert=True)
            return jsonify({'success': True, 'is_correct': labels == predicted})

        #######################
        ### GROUP VALIDATOR ###
        #######################
        # One question per social group: "is this a correct group along the video?" (yes/no).
        # A group is a group_id shared by 2+ tracks on at least one frame of a clip in tracking_annotations.
        # One document per (clip_id, group_id, annotator_id) in group_validations.
        # Adaptive number of answers: every group gets GROUP_VALIDATOR_BASE (2) answers; a third only when
        # those disagree (so every group ends with an agreement or a 2-of-3 majority).
        # GROUP_VALIDATOR_AUDIT > 0 would make a fixed random share of groups always get 3 (off).

        self.GROUP_VALIDATOR_BASE = 2
        self.GROUP_VALIDATOR_MAX = 3
        self.GROUP_VALIDATOR_AUDIT = 0.0
        self.GROUP_VALIDATOR_CACHE_TTL = 600          # seconds between rescans of the groups in the DB
        self._group_cache = {'at': 0.0, 'groups': {}, 'building': False}

        def clip_groups(doc):
            """{group_id: {'track_ids': [...], 'frames': [...]}} for groups of 2+ people in this clip.
            'frames' are the frames where 2+ of its people are visible."""
            deleted = set(doc.get('deleted_track_ids') or [])
            members, frames = {}, {}
            for f, dets in doc.get('frames', {}).items():
                per = {}
                for d in dets:
                    if 'bbox' not in d or 'track_id' not in d or d['track_id'] in deleted:
                        continue
                    g = d.get('group_id')
                    if g is None or g == -1:
                        continue
                    per.setdefault(g, set()).add(d['track_id'])
                for g, tracks in per.items():
                    if len(tracks) >= 2:
                        members.setdefault(g, set()).update(tracks)
                        frames.setdefault(g, []).append(int(f))
            return {g: {'track_ids': sorted(members[g]), 'frames': sorted(frames[g])} for g in members}

        def build_all_groups():
            out = {}
            for doc in self.tracking_annotations_collection.find({}, {'clip_id': 1, 'frames': 1, 'deleted_track_ids': 1}):
                for g, v in clip_groups(doc).items():
                    out[(int(doc['clip_id']), g)] = v['frames'][0]
            return out

        def refresh_all_groups_in_background():
            c = self._group_cache
            if c.get('building'):
                return
            c['building'] = True

            def work():
                try:
                    c['groups'], c['at'] = build_all_groups(), time.time()
                finally:
                    c['building'] = False
            threading.Thread(target=work, daemon=True).start()

        def all_groups():
            """{(clip_id, group_id): first frame} for every group in the DB. Reading all clips takes ~4 s, so it
            is never done while someone waits (except the very first time): a stale list keeps serving while a
            background rebuild runs, and tracker edits update their own clip right away (refresh_group_clip)."""
            c = self._group_cache
            if not c['groups']:
                c['groups'], c['at'] = build_all_groups(), time.time()
            elif time.time() - c['at'] > self.GROUP_VALIDATOR_CACHE_TTL:
                refresh_all_groups_in_background()
            return c['groups']

        def refresh_group_clip(clip_id):
            """Recompute the groups of one clip (after a tracker edit), in milliseconds."""
            c = self._group_cache
            if not c['groups']:
                return
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id}, {'frames': 1, 'deleted_track_ids': 1})
            new = {k: v for k, v in c['groups'].items() if k[0] != clip_id}      # a new dict: group_order() notices
            for g, v in (clip_groups(doc).items() if doc else []):
                new[(clip_id, g)] = v['frames'][0]
            c['groups'] = new

        refresh_all_groups_in_background()       # build the list at startup, so the first annotator does not wait

        def group_annotators():
            """{(clip_id, group_id): {annotator_id: correct}} of saved validations."""
            out = {}
            for r in self.group_validations_collection.find({}, {'clip_id': 1, 'group_id': 1, 'annotator_id': 1, 'correct': 1}):
                out.setdefault((r['clip_id'], r['group_id']), {})[r['annotator_id']] = bool(r.get('correct'))
            return out

        def in_audit(key):
            """Fixed ~10% of groups (by a hash of clip and group id, so it never changes) that always get 3 answers."""
            import hashlib
            return hashlib.md5(f"{key[0]}:{key[1]}".encode()).digest()[0] < 256 * self.GROUP_VALIDATOR_AUDIT

        def answers_needed(key, answers):
            """2 answers; 3 if it is an audit group or the answers so far disagree."""
            if in_audit(key) or len(set(answers.values())) > 1:
                return self.GROUP_VALIDATOR_MAX
            return self.GROUP_VALIDATOR_BASE

        def group_status(key, answers):
            n, need = len(answers), answers_needed(key, answers)
            yes = sum(answers.values())
            if n < need:
                return 'open', None
            return 'done', ('yes' if yes * 2 > n else 'no')

        def stable_rank(*parts):
            """Fixed pseudo-random rank (same for everyone, every run): a hash, not random()."""
            import hashlib
            return hashlib.md5(("egogroups-group-validator:" + ":".join(map(str, parts))).encode()).hexdigest()

        self._group_order_cache = {'src': None, 'order': []}

        def group_order():
            """The fixed sequence every annotator follows. Clips are shuffled and so are the groups inside each
            clip (both by hash); the sequence then takes one group from each clip in turn (round 1: one group
            of every clip, round 2: a second group of every clip that has one, ...). Neighbouring groups are
            therefore from different clips, and early results are a spread-out sample of the whole dataset."""
            g = all_groups()
            c = self._group_order_cache
            if c['src'] is not g:                         # all_groups() returns a new dict when it rescans
                per_clip = {}
                for clip_id, group_id in g:
                    per_clip.setdefault(clip_id, []).append((clip_id, group_id))
                for keys in per_clip.values():
                    keys.sort(key=lambda k: stable_rank(*k))
                clips = sorted(per_clip, key=stable_rank)
                order, rnd = [], 0
                while True:
                    batch = [per_clip[cl][rnd] for cl in clips if rnd < len(per_clip[cl])]
                    if not batch:
                        break
                    order += batch
                    rnd += 1
                c['src'], c['order'] = g, order
            return c['order']

        def prepare_videos_after(key, n=4):
            """Encode, in the background, the videos of the clips of the next n groups after key in the sequence."""
            order = group_order()
            if key not in order:
                return
            i = order.index(key)
            upcoming = list(dict.fromkeys(cl for cl, _ in order[i + 1:i + 1 + n]))

            def work():
                for cl in upcoming:
                    try:
                        clip_video(cl)
                    except Exception:
                        pass
            threading.Thread(target=work, daemon=True).start()

        def pick_group(me, current=None):
            """Earliest (clip_id, group_id) in the fixed sequence that this annotator has not answered or
            skipped and that still needs answers (incl. a 3rd answer after a disagreement), or None.
            Groups this annotator skipped come back only when nothing else is left."""
            done = group_annotators()
            skipped = {tuple(k) for k in session.get('gv_skipped', [])}
            later = []
            for key in group_order():
                ann = done.get(key, {})
                if key == current or me in ann or len(ann) >= answers_needed(key, ann):
                    continue
                if key in skipped:
                    later.append(key)
                    continue
                prepare_videos_after(key)
                return key
            return later[0] if later else None

        @functools.lru_cache(maxsize=4000)          # ~25 KB each -> at most ~100 MB of RAM
        def small_frame(path, mtime, width):
            """JPEG of a frame scaled to `width` px (decoded at reduced size by libjpeg, so it is fast)."""
            from PIL import Image
            im = Image.open(path)
            im.draft('RGB', (width, width))
            im = im.convert('RGB')
            if im.width != width:
                im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=80, optimize=True)
            return buf.getvalue()

        # One small H.264 video per clip (960x540, 10 fps) for the validator: ~1 MB instead of ~6 MB of JPEGs.
        # Encoded from the frames the first time a clip is opened (~0.5 s) and kept on disk.
        self.GROUP_VALIDATOR_VIDEO_DIR = Path(os.getenv('GROUP_VALIDATOR_VIDEO_DIR', self.BASE_DIR / "EgoGroups" / "videos_mp4_gv"))
        self._gv_video_locks = {}
        self._gv_video_lock = threading.Lock()

        def clip_video(clip_id):
            out = self.GROUP_VALIDATOR_VIDEO_DIR / f"clip_{clip_id:04d}.mp4"
            if out.exists():
                return out
            src = os.path.join(self.VIDEO_BASE_PATH, f"clip_{clip_id:04d}")
            if not os.path.isdir(src):
                return None
            with self._gv_video_lock:
                lock = self._gv_video_locks.setdefault(clip_id, threading.Lock())
            with lock:                                   # two annotators opening the same clip encode it once
                if not out.exists():
                    import subprocess
                    out.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out.with_name(out.stem + '.part.mp4')
                    subprocess.run(['nice', '-n', '10', 'ffmpeg', '-y', '-loglevel', 'error', '-threads', '4', '-framerate', '10',
                                    '-i', os.path.join(src, f"%0{self.FRAME_COUNT_PADDING}d{self.FRAME_EXTENSION}"),
                                    '-vf', 'scale=960:-2', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
                                    '-g', '25', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)],
                                   check=True, timeout=120)
                    tmp.rename(out)
            return out

        @self.app.route('/api/group_validator/video/<int:clip_id>')
        def group_validator_video(clip_id):
            try:
                path = clip_video(clip_id)
            except Exception as e:
                return jsonify({'error': f'Could not make the video: {e}'}), 500
            if path is None:
                return jsonify({'error': 'Clip not found'}), 404

            # range requests (seeking) are supported; the file never changes, so the browser keeps it
            return send_from_directory(str(path.parent.resolve()), path.name, mimetype='video/mp4', max_age=7 * 86400)

        @self.app.route('/api/group_validator/frame/<int:clip_id>/<int:frame_id>')
        def group_validator_frame(clip_id, frame_id):
            """Half-size frame (960 px wide, ~1/4 of the bytes) for the validator's player; frame_id is 1-indexed.
            Boxes stay in full-resolution coordinates: the page scales the image up to the original size."""
            path = os.path.join(self.VIDEO_BASE_PATH, f"clip_{clip_id:04d}",
                                f"{str(frame_id).zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}")
            if not os.path.exists(path):
                return jsonify({'error': 'Frame not found'}), 404
            mtime = os.path.getmtime(path)
            etag = f'"{clip_id}-{frame_id}-{int(mtime)}-960"'
            if request.headers.get('If-None-Match') == etag:
                return '', 304
            from flask import Response
            resp = Response(small_frame(path, mtime, 960), mimetype='image/jpeg')
            resp.headers['Cache-Control'] = 'public, max-age=604800, immutable'
            resp.headers['ETag'] = etag
            return resp

        def group_url(key):
            return f"/group_validator/{key[0]}/{key[1]}"

        @self.app.route('/group_validator')
        def group_validator_start():
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            key = pick_group(metadata_annotator_id())
            if key is None:
                return "<h2 style='font-family:sans-serif;padding:40px'>Every group already has enough answers, " \
                       "or you have answered every group still open. Thank you!</h2>"
            return redirect(group_url(key))

        @self.app.route('/group_validator/<int:clip_id>/<int:group_id>')
        def group_validator(clip_id, group_id):
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            metadata_annotator_id()
            return render_template('group_validator.html', clip_id=clip_id, group_id=group_id)

        @self.app.route('/api/group_validator/group/<int:clip_id>/<int:group_id>')
        def group_validator_group(clip_id, group_id):
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            if not doc:
                return jsonify({'success': False, 'error': 'Clip not found'}), 404
            groups = clip_groups(doc)
            if group_id not in groups:
                refresh_group_clip(clip_id)           # the list is out of date for this clip: fix it now
                return jsonify({'success': False, 'gone': True,
                                'error': f'Group {group_id} is no longer a group of 2+ people in clip {clip_id} (it was edited in the tracker)'}), 404
            deleted = set(doc.get('deleted_track_ids') or [])
            frames = {f: [{'bbox': d['bbox'], 'track_id': d['track_id'], 'group_id': d.get('group_id')}
                          for d in dets if 'bbox' in d and 'track_id' in d and d['track_id'] not in deleted]
                      for f, dets in doc['frames'].items()}
            q = {'clip_id': clip_id, 'group_id': group_id}
            mine = self.group_validations_collection.find_one({**q, 'annotator_id': metadata_annotator_id()})
            meta = load_clip_metadata(clip_id) or {}
            order = sorted(groups, key=lambda g: groups[g]['frames'][0])
            try:
                from PIL import Image
                with Image.open(os.path.join(self.VIDEO_BASE_PATH, f"clip_{clip_id:04d}",
                                             f"{'1'.zfill(self.FRAME_COUNT_PADDING)}{self.FRAME_EXTENSION}")) as im0:
                    frame_size = list(im0.size)      # header only, no decode
            except Exception:
                frame_size = [1920, 1080]
            return jsonify({'success': True, 'clip_id': clip_id, 'group_id': group_id,
                            'num_frames': len(frames), 'frames': frames, 'frame_size': frame_size,
                            'group': groups[group_id],
                            # frames where at least one member is visible (the player runs over all of them)
                            'member_frames': sorted(int(f) for f, dets in frames.items()
                                                    if any(d.get('group_id') == group_id for d in dets)),
                            'other_groups': [g for g in order if g != group_id],
                            'index_in_clip': order.index(group_id) + 1, 'groups_in_clip': len(order),
                            'my_answer': None if not mine else ('yes' if mine['correct'] else 'no'),
                            'my_notes': (mine or {}).get('notes', ''),
                            'n_annotators': len(answers := {r['annotator_id']: bool(r.get('correct')) for r in
                                                            self.group_validations_collection.find(q, {'annotator_id': 1, 'correct': 1})}),
                            'needed': answers_needed((clip_id, group_id), answers),
                            'info': {k: meta.get(k) for k in ('city', 'country', 'globe_region')}})

        @self.app.route('/api/group_validator/save/<int:clip_id>/<int:group_id>', methods=['POST'])
        def group_validator_save(clip_id, group_id):
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            data = request.json or {}
            if data.get('answer') not in ('yes', 'no'):
                return jsonify({'success': False, 'error': 'answer must be yes or no'}), 400
            doc = self.tracking_annotations_collection.find_one({'clip_id': clip_id})
            group = clip_groups(doc).get(group_id) if doc else None
            if group is None:
                return jsonify({'success': False, 'error': 'Group not found'}), 404
            now = datetime.utcnow()
            self.group_validations_collection.update_one(
                {'clip_id': clip_id, 'group_id': group_id, 'annotator_id': metadata_annotator_id()},
                # keep the group as it was shown, so later tracker edits can be told apart
                {'$set': {'correct': data['answer'] == 'yes', 'track_ids': group['track_ids'],
                          'frames': group['frames'], 'notes': (data.get('notes') or '').strip(),
                          'updated_at': now},
                 '$setOnInsert': {'created_at': now}},
                upsert=True)
            return jsonify({'success': True})

        @self.app.route('/api/group_validator/next')
        def group_validator_next():
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            c, g = request.args.get('clip', type=int), request.args.get('group', type=int)
            if c is not None and request.args.get('skip'):
                session['gv_skipped'] = (session.get('gv_skipped', []) + [[c, g]])[-1000:]
            key = pick_group(metadata_annotator_id(), (c, g) if c is not None else None)
            return jsonify({'success': True, 'url': group_url(key) if key else None})

        @self.app.route('/api/group_validator/progress')
        def group_validator_progress():
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            me = metadata_annotator_id()
            groups = all_groups()
            done = group_annotators()
            st = [group_status(k, done.get(k, {})) for k in groups]
            two = [list(done[k].values())[:2] for k in groups if len(done.get(k, {})) >= 2]
            return jsonify({'success': True, 'groups': len(groups),
                            'complete': sum(s == 'done' for s, _ in st),
                            'started': sum(len(done.get(k, {})) > 0 for k in groups),
                            'decided_yes': sum(v == 'yes' for _, v in st), 'decided_no': sum(v == 'no' for _, v in st),
                            'pairs': len(two), 'pairs_agree': sum(a[0] == a[1] for a in two),
                            'audit_groups': sum(in_audit(k) for k in groups),
                            'answers': sum(len(a) for a in done.values()),
                            'mine': sum(me in a for a in done.values())})

        ####################
        ### MISCELANIOUS ###
        ####################

        @self.app.route('/my-annotator-id')
        def show_annotator_id():
            """Display the annotator ID in a user-friendly page"""
            if 'annotator_id' not in session:
                session['annotator_id'] = str(uuid.uuid4())
                session.permanent = True
            return render_template('annotator_id.html', annotator_id=session['annotator_id'])
         
        @self.app.route('/api/save-all-annotations', methods=['POST'])
        def save_all_annotations():
            """Save all annotations in a single file"""
            if self.db is None:
                return jsonify({'success': False, 'error': 'Database not connected'}), 500
            
            datas = request.json
            try:
                for data in datas['annotations']:
                    # Add server-side metadata
                    data['annotator_id'] = session.get('annotator_id', 'unknown')
                    data['created_at']   = datetime.utcnow()
                    data['updated_at']   = datetime.utcnow()
                    
                    # Insert into MongoDB
                    result = self.annotations_collection.insert_one(data)
                    print(f"✅ Annotation saved with ID: {result.inserted_id}")
                
                return jsonify({
                    'success': True,
                    'message': 'All annotations save to DB',
                    'annotation_id': str(result.inserted_id)
                })
            except Exception as e:
                print(f"❌ Error saving annotation: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'error': str(e)}), 500

video_app = VideoAnnotationApp()
app = video_app.app

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
        
