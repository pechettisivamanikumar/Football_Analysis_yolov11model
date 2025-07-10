#Import All the Required Libraries
import cv2
import os
import numpy as np
import pickle
from ultralytics import YOLO
from supervision.tracker.byte_tracker.core import ByteTrack
from supervision.detection.core import Detections
from utils import get_center_of_bbox, get_bbox_width

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = ByteTrack()

    def detect_frames(self, frames):
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i: i + batch_size], conf=0.1)
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None, fps=24, memory_seconds=3):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)
        tracks = {
            "football_players": [],
            "refrees": [],
            "ball": []
        }

        # --- Enhanced Persistent Player ID Memory for Re-Identification ---
        memory = {}  # id: {"center": (x, y), "size": (w, h), "bbox": bbox, "color_hist": hist}
        next_id = 1
        memory_frames = int(memory_seconds * fps)
        id_assignments = {}  # track_id in tracker -> persistent id

        def bbox_center(bbox):
            x1, y1, x2, y2 = bbox
            return ((x1 + x2) / 2, (y1 + y2) / 2)
        
        def bbox_size(bbox):
            x1, y1, x2, y2 = bbox
            return (x2 - x1, y2 - y1)
        
        def iou(b1, b2):
            x1 = max(b1[0], b2[0])
            y1 = max(b1[1], b2[1])
            x2 = min(b1[2], b2[2])
            y2 = min(b1[3], b2[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            union = area1 + area2 - inter
            return inter / union if union > 0 else 0

        def euclidean_distance(p1, p2):
            return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

        def extract_color_histogram(frame, bbox):
            """Extract color histogram from player region for appearance matching"""
            try:
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                
                if x2 > x1 and y2 > y1:
                    player_region = frame[y1:y2, x1:x2]
                    # Use upper body region for jersey color (more distinctive)
                    height = y2 - y1
                    upper_region = player_region[:int(height*0.6), :]  # Upper 60% of player
                    
                    # Convert to HSV for better color representation
                    hsv = cv2.cvtColor(upper_region, cv2.COLOR_BGR2HSV)
                    
                    # Calculate separate histograms for H, S channels
                    hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
                    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])
                    
                    # Normalize and combine
                    hist_h = cv2.normalize(hist_h, hist_h).flatten()
                    hist_s = cv2.normalize(hist_s, hist_s).flatten()
                    
                    return np.concatenate([hist_h, hist_s])
                return None
            except:
                return None

        def compare_histograms(hist1, hist2):
            """Compare two histograms using correlation"""
            if hist1 is None or hist2 is None:
                return 0.0
            # Use correlation for better similarity measurement
            correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
            # Ensure positive correlation values
            return max(0, correlation)

        def calculate_similarity_score(current_bbox, current_center, current_hist, stored_features):
            """Calculate comprehensive similarity score for re-identification"""
            # IoU similarity (spatial overlap) - reduced weight
            iou_score = iou(current_bbox, stored_features["bbox"]) * 0.25
            
            # Center distance similarity (spatial proximity) - reduced weight
            max_distance = 200  # pixels
            distance = euclidean_distance(current_center, stored_features["center"])
            distance_score = max(0, (max_distance - distance) / max_distance) * 0.25
            
            # Color histogram similarity (appearance) - increased weight for jersey matching
            color_score = compare_histograms(current_hist, stored_features.get("color_hist")) * 0.5
            
            return iou_score + distance_score + color_score

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convert to Supervision Detection Format
            detection_supervision = Detections.from_ultralytics(detection)

            # Track Objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)
            print(f"Frame {frame_num}: {len(detection_with_tracks)} tracks")

            tracks["football_players"].append({})
            tracks["refrees"].append({})
            tracks["ball"].append({})

            # --- Enhanced Player Re-Identification Logic ---
            current_frame = frames[frame_num]
            
            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if "player" in cls_names_inv and cls_id == cls_names_inv["player"]:
                    current_center = bbox_center(bbox)
                    current_hist = extract_color_histogram(current_frame, bbox)
                    
                    # During initial assignment period
                    if frame_num < memory_frames:
                        if track_id not in id_assignments:
                            id_assignments[track_id] = next_id
                            memory[next_id] = {
                                "center": current_center,
                                "size": bbox_size(bbox),
                                "bbox": bbox,
                                "color_hist": current_hist
                            }
                            next_id += 1
                        pid = id_assignments[track_id]
                        # Update memory with current features
                        memory[pid].update({
                            "center": current_center,
                            "bbox": bbox,
                            "color_hist": current_hist
                        })
                    else:
                        # Re-identification phase: match to existing memory
                        best_id = None
                        best_score = 0.0
                        
                        for pid, stored_features in memory.items():
                            similarity = calculate_similarity_score(
                                bbox, current_center, current_hist, stored_features
                            )
                            if similarity > best_score:
                                best_score = similarity
                                best_id = pid
                        
                        # Assign ID based on similarity threshold
                        if best_score > 0.4:  # Threshold for positive match
                            pid = best_id
                            # Update memory with current observation
                            memory[pid].update({
                                "center": current_center,
                                "bbox": bbox,
                                "color_hist": current_hist
                            })
                        else:
                            # New player not seen before
                            pid = next_id
                            memory[next_id] = {
                                "center": current_center,
                                "size": bbox_size(bbox),
                                "bbox": bbox,
                                "color_hist": current_hist
                            }
                            next_id += 1
                    
                    tracks["football_players"][frame_num][pid] = {"bbox": bbox}
                
                if "referee" in cls_names_inv and cls_id == cls_names_inv["referee"]:
                    tracks["refrees"][frame_num][track_id] = {"bbox": bbox}

            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]

                if "ball" in cls_names_inv and cls_id == cls_names_inv["ball"]:
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks

    def get_cross_camera_tracks(self, broadcast_frames, tacticam_frames, memory_seconds=10, fps=24):
        """
        Improved Cross-camera player re-identification
        1. Process broadcast video completely and extract player features
        2. Process tacticam video and match against broadcast features
        3. Assign same IDs for matches >30% similarity, unique IDs for others
        """
        print("Starting improved cross-camera player re-identification...")
        print(f"Broadcast video: {len(broadcast_frames)} frames")
        print(f"Tacticam video: {len(tacticam_frames)} frames")
        
        # Step 1: Process broadcast video completely
        print("Step 1: Processing broadcast video completely...")
        broadcast_tracks = self.get_object_tracks(
            broadcast_frames, read_from_stub=False, 
            stub_path='tracker_stubs/broadcast_detection.pkl', 
            memory_seconds=memory_seconds, fps=fps
        )
        
        # Step 2: Extract complete player features from broadcast video
        print("Step 2: Extracting complete broadcast player features...")
        broadcast_features = self._extract_complete_player_features(
            broadcast_frames, broadcast_tracks
        )
        print(f"Extracted features for {len(broadcast_features)} broadcast players")
        
        # Step 3: Process tacticam video
        print("Step 3: Processing tacticam video...")
        tacticam_tracks_temp = self.get_object_tracks(
            tacticam_frames, read_from_stub=False, 
            stub_path='tracker_stubs/tacticam_detection.pkl', 
            memory_seconds=memory_seconds, fps=fps
        )
        
        # Step 4: Extract tacticam player features
        print("Step 4: Extracting tacticam player features...")
        tacticam_features = self._extract_complete_player_features(
            tacticam_frames, tacticam_tracks_temp
        )
        print(f"Extracted features for {len(tacticam_features)} tacticam players")
        
        # Step 5: Match tacticam players against broadcast players
        print("Step 5: Matching tacticam players against broadcast...")
        cross_camera_mapping, next_unique_id = self._match_tacticam_to_broadcast(
            tacticam_features, broadcast_features, similarity_threshold=0.3
        )
        
        # Step 6: Remap tacticam IDs based on matching results
        print("Step 6: Remapping tacticam player IDs...")
        synchronized_tacticam_tracks = self._remap_tacticam_ids(
            tacticam_tracks_temp, cross_camera_mapping, next_unique_id
        )
        
        print("Cross-camera re-identification completed!")
        return broadcast_tracks, synchronized_tacticam_tracks, cross_camera_mapping
    
    def _match_players_across_cameras(self, broadcast_frames, tacticam_frames, 
                                    broadcast_tracks, tacticam_tracks, 
                                    memory_seconds, fps):
        """
        Match players between broadcast and tacticam using multi-modal features
        """
        print("Matching players across cameras...")
        
        # Extract player features from both cameras
        broadcast_features = self._extract_player_features(
            broadcast_frames, broadcast_tracks, memory_seconds, fps
        )
        tacticam_features = self._extract_player_features(
            tacticam_frames, tacticam_tracks, memory_seconds, fps
        )
        
        # Cross-camera matching algorithm
        mapping = {}  # tacticam_id -> broadcast_id
        used_broadcast_ids = set()
        
        # For each tacticam player, find best match in broadcast
        for tacticam_id, tacticam_feat in tacticam_features.items():
            best_match_id = None
            best_similarity = 0.0
            
            for broadcast_id, broadcast_feat in broadcast_features.items():
                if broadcast_id in used_broadcast_ids:
                    continue
                    
                similarity = self._calculate_cross_camera_similarity(
                    tacticam_feat, broadcast_feat
                )
                
                if similarity > best_similarity and similarity > 0.3:  # Threshold
                    best_similarity = similarity
                    best_match_id = broadcast_id
            
            if best_match_id is not None:
                mapping[tacticam_id] = best_match_id
                used_broadcast_ids.add(best_match_id)
                print(f"Matched tacticam player {tacticam_id} -> broadcast player {best_match_id} (similarity: {best_similarity:.3f})")
        
        print(f"Cross-camera matching completed: {len(mapping)} matches found")
        return mapping
    
    def _extract_player_features(self, frames, tracks, memory_seconds, fps):
        """
        Extract comprehensive features for each player across the memory period
        """
        player_features = {}
        memory_frames = int(memory_seconds * fps)
        
        # Collect features from memory period
        for frame_idx in range(min(memory_frames, len(frames))):
            if frame_idx >= len(tracks["football_players"]):
                continue
                
            frame = frames[frame_idx]
            player_dict = tracks["football_players"][frame_idx]
            
            for player_id, player_data in player_dict.items():
                if player_id not in player_features:
                    player_features[player_id] = {
                        "positions": [],
                        "sizes": [],
                        "color_hists": [],
                        "temporal_pattern": []
                    }
                
                bbox = player_data["bbox"]
                
                # Spatial features
                center = ((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2)
                size = ((bbox[2] - bbox[0]), (bbox[3] - bbox[1]))
                
                player_features[player_id]["positions"].append(center)
                player_features[player_id]["sizes"].append(size)
                player_features[player_id]["temporal_pattern"].append(frame_idx)
                
                # Appearance features
                color_hist = self._extract_color_histogram_from_bbox(frame, bbox)
                if color_hist is not None:
                    player_features[player_id]["color_hists"].append(color_hist)
        
        # Aggregate features
        aggregated_features = {}
        for player_id, features in player_features.items():
            if len(features["positions"]) > 5:  # Minimum observations threshold
                aggregated_features[player_id] = {
                    "avg_position": np.mean(features["positions"], axis=0),
                    "avg_size": np.mean(features["sizes"], axis=0),
                    "position_variance": np.var(features["positions"], axis=0),
                    "avg_color_hist": np.mean(features["color_hists"], axis=0) if features["color_hists"] else None,
                    "temporal_span": len(features["temporal_pattern"]),
                    "movement_pattern": self._analyze_movement_pattern(features["positions"])
                }
        
        return aggregated_features
    
    def _extract_color_histogram_from_bbox(self, frame, bbox):
        """Extract color histogram from bounding box region"""
        try:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            if x2 > x1 and y2 > y1:
                player_region = frame[y1:y2, x1:x2]
                # Use upper body region for jersey color
                height = y2 - y1
                upper_region = player_region[:int(height*0.6), :]
                
                if upper_region.size > 0:
                    hsv = cv2.cvtColor(upper_region, cv2.COLOR_BGR2HSV)
                    hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
                    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])
                    hist_h = cv2.normalize(hist_h, hist_h).flatten()
                    hist_s = cv2.normalize(hist_s, hist_s).flatten()
                    return np.concatenate([hist_h, hist_s])
            return None
        except:
            return None
    
    def _analyze_movement_pattern(self, positions):
        """Analyze player movement pattern for cross-camera matching"""
        if len(positions) < 3:
            return {"velocity": 0, "direction": 0, "acceleration": 0}
        
        positions = np.array(positions)
        
        # Calculate velocity
        velocities = np.diff(positions, axis=0)
        avg_velocity = np.mean(np.linalg.norm(velocities, axis=1))
        
        # Calculate dominant direction
        avg_direction = np.mean(velocities, axis=0)
        direction_angle = np.arctan2(avg_direction[1], avg_direction[0])
        
        # Calculate acceleration
        accelerations = np.diff(velocities, axis=0)
        avg_acceleration = np.mean(np.linalg.norm(accelerations, axis=1)) if len(accelerations) > 0 else 0
        
        return {
            "velocity": avg_velocity,
            "direction": direction_angle,
            "acceleration": avg_acceleration
        }
    
    def _calculate_cross_camera_similarity(self, tacticam_feat, broadcast_feat):
        """
        Calculate similarity between players from different cameras
        Uses appearance, spatial, and temporal cues
        """
        similarity_scores = []
        
        # Appearance similarity (color histogram)
        if (tacticam_feat["avg_color_hist"] is not None and 
            broadcast_feat["avg_color_hist"] is not None):
            color_sim = cv2.compareHist(
                tacticam_feat["avg_color_hist"].astype(np.float32),
                broadcast_feat["avg_color_hist"].astype(np.float32),
                cv2.HISTCMP_CORREL
            )
            similarity_scores.append(max(0, color_sim) * 0.4)  # 40% weight
        
        # Size similarity
        size_diff = np.linalg.norm(
            np.array(tacticam_feat["avg_size"]) - np.array(broadcast_feat["avg_size"])
        )
        size_sim = max(0, 1 - size_diff / 200)  # Normalize by typical size difference
        similarity_scores.append(size_sim * 0.2)  # 20% weight
        
        # Movement pattern similarity
        movement_sim = self._compare_movement_patterns(
            tacticam_feat["movement_pattern"],
            broadcast_feat["movement_pattern"]
        )
        similarity_scores.append(movement_sim * 0.2)  # 20% weight
        
        # Temporal consistency
        min_span = min(
            tacticam_feat["temporal_span"],
            broadcast_feat["temporal_span"]
        )
        max_span = max(
            tacticam_feat["temporal_span"],
            broadcast_feat["temporal_span"]
        )
        temporal_sim = min_span / max_span if max_span > 0 else 0
        similarity_scores.append(temporal_sim * 0.2)  # 20% weight
        
        return sum(similarity_scores)
    
    def _compare_movement_patterns(self, pattern1, pattern2):
        """Compare movement patterns between two players"""
        try:
            # Velocity similarity
            vel_diff = abs(pattern1["velocity"] - pattern2["velocity"])
            vel_sim = max(0, 1 - vel_diff / 50)  # Normalize
            
            # Direction similarity
            dir_diff = abs(pattern1["direction"] - pattern2["direction"])
            dir_diff = min(dir_diff, 2*np.pi - dir_diff)  # Handle circular difference
            dir_sim = max(0, 1 - dir_diff / np.pi)
            
            return (vel_sim + dir_sim) / 2
        except:
            return 0.0
    
    def _synchronize_player_ids(self, tacticam_tracks, mapping):
        """
        Remap tacticam player IDs to match broadcast IDs based on cross-camera mapping
        """
        synchronized_tracks = {
            "football_players": [],
            "refrees": tacticam_tracks["refrees"].copy(),  # Keep referee IDs as is
            "ball": tacticam_tracks["ball"].copy()  # Keep ball tracking as is
        }
        
        for frame_idx, frame_dict in enumerate(tacticam_tracks["football_players"]):
            new_frame_dict = {}
            
            for tacticam_id, player_data in frame_dict.items():
                # Use mapped ID if available, otherwise keep original
                new_id = mapping.get(tacticam_id, tacticam_id + 1000)  # Offset unmapped IDs
                new_frame_dict[new_id] = player_data
            
            synchronized_tracks["football_players"].append(new_frame_dict)
        
        return synchronized_tracks

    def _extract_complete_player_features(self, frames, tracks):
        """
        Extract comprehensive features for each player across the entire video
        """
        player_features = {}
        
        # Collect features from all frames
        for frame_idx, frame in enumerate(frames):
            if frame_idx >= len(tracks["football_players"]):
                continue
                
            player_dict = tracks["football_players"][frame_idx]
            
            for player_id, player_data in player_dict.items():
                if player_id not in player_features:
                    player_features[player_id] = {
                        "positions": [],
                        "sizes": [],
                        "color_hists": [],
                        "frame_indices": [],
                        "bboxes": []
                    }
                
                bbox = player_data["bbox"]
                
                # Spatial features
                center = ((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2)
                size = ((bbox[2] - bbox[0]), (bbox[3] - bbox[1]))
                
                player_features[player_id]["positions"].append(center)
                player_features[player_id]["sizes"].append(size)
                player_features[player_id]["frame_indices"].append(frame_idx)
                player_features[player_id]["bboxes"].append(bbox)
                
                # Appearance features
                color_hist = self._extract_color_histogram_from_bbox(frame, bbox)
                if color_hist is not None:
                    player_features[player_id]["color_hists"].append(color_hist)
        
        # Aggregate features for each player
        aggregated_features = {}
        for player_id, features in player_features.items():
            if len(features["positions"]) >= 3:  # Minimum observations threshold
                aggregated_features[player_id] = {
                    "avg_position": np.mean(features["positions"], axis=0),
                    "avg_size": np.mean(features["sizes"], axis=0),
                    "position_variance": np.var(features["positions"], axis=0),
                    "avg_color_hist": np.mean(features["color_hists"], axis=0) if features["color_hists"] else None,
                    "total_detections": len(features["positions"]),
                    "frame_span": max(features["frame_indices"]) - min(features["frame_indices"]) + 1,
                    "movement_pattern": self._analyze_movement_pattern(features["positions"]),
                    "size_consistency": np.std(features["sizes"], axis=0)
                }
        
        return aggregated_features
    
    def _match_tacticam_to_broadcast(self, tacticam_features, broadcast_features, similarity_threshold=0.3):
        """
        Match each tacticam player to broadcast players based on similarity
        """
        mapping = {}  # tacticam_id -> broadcast_id
        used_broadcast_ids = set()
        next_unique_id = max(broadcast_features.keys()) + 1 if broadcast_features else 1
        
        print(f"Matching {len(tacticam_features)} tacticam players against {len(broadcast_features)} broadcast players...")
        
        # Sort tacticam players by total detections (more reliable players first)
        sorted_tacticam = sorted(
            tacticam_features.items(), 
            key=lambda x: x[1]["total_detections"], 
            reverse=True
        )
        
        for tacticam_id, tacticam_feat in sorted_tacticam:
            best_match_id = None
            best_similarity = 0.0
            
            # Compare against all available broadcast players
            for broadcast_id, broadcast_feat in broadcast_features.items():
                if broadcast_id in used_broadcast_ids:
                    continue
                    
                similarity = self._calculate_improved_similarity(
                    tacticam_feat, broadcast_feat
                )
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = broadcast_id
            
            # Assign ID based on similarity threshold
            if best_similarity > similarity_threshold and best_match_id is not None:
                mapping[tacticam_id] = best_match_id
                used_broadcast_ids.add(best_match_id)
                print(f"✅ Matched tacticam player {tacticam_id} -> broadcast player {best_match_id} (similarity: {best_similarity:.3f})")
            else:
                mapping[tacticam_id] = next_unique_id
                print(f"🆕 Assigned tacticam player {tacticam_id} -> unique ID {next_unique_id} (best similarity: {best_similarity:.3f})")
                next_unique_id += 1
        
        print(f"Matching completed: {len([m for m in mapping.values() if m in broadcast_features])} matches, {len([m for m in mapping.values() if m not in broadcast_features])} unique IDs")
        return mapping, next_unique_id
    
    def _calculate_improved_similarity(self, tacticam_feat, broadcast_feat):
        """
        Calculate comprehensive similarity between players from different cameras
        """
        similarity_scores = []
        
        # 1. Appearance similarity (color histogram) - 50% weight
        if (tacticam_feat["avg_color_hist"] is not None and 
            broadcast_feat["avg_color_hist"] is not None):
            color_sim = cv2.compareHist(
                tacticam_feat["avg_color_hist"].astype(np.float32),
                broadcast_feat["avg_color_hist"].astype(np.float32),
                cv2.HISTCMP_CORREL
            )
            similarity_scores.append(max(0, color_sim) * 0.5)  # 50% weight
        else:
            similarity_scores.append(0.0)
        
        # 2. Size similarity - 20% weight
        size_diff = np.linalg.norm(
            np.array(tacticam_feat["avg_size"]) - np.array(broadcast_feat["avg_size"])
        )
        size_sim = max(0, 1 - size_diff / 300)  # Normalize by typical size difference
        similarity_scores.append(size_sim * 0.2)
        
        # 3. Movement pattern similarity - 15% weight
        movement_sim = self._compare_movement_patterns(
            tacticam_feat["movement_pattern"],
            broadcast_feat["movement_pattern"]
        )
        similarity_scores.append(movement_sim * 0.15)
        
        # 4. Detection consistency - 10% weight
        detection_ratio = min(
            tacticam_feat["total_detections"],
            broadcast_feat["total_detections"]
        ) / max(float(tacticam_feat["total_detections"]), float(broadcast_feat["total_detections"]))
        similarity_scores.append(detection_ratio * 0.1)
        
        # 5. Size consistency - 5% weight
        size_consistency_sim = 1.0 / (1.0 + np.mean(tacticam_feat["size_consistency"]) + np.mean(broadcast_feat["size_consistency"]))
        similarity_scores.append(size_consistency_sim * 0.05)
        
        return sum(similarity_scores)
    
    def _remap_tacticam_ids(self, tacticam_tracks, mapping, next_unique_id):
        """
        Remap tacticam player IDs based on the cross-camera mapping
        """
        synchronized_tracks = {
            "football_players": [],
            "refrees": tacticam_tracks["refrees"].copy(),
            "ball": tacticam_tracks["ball"].copy()
        }
        
        for frame_dict in tacticam_tracks["football_players"]:
            new_frame_dict = {}
            
            for tacticam_id, player_data in frame_dict.items():
                # Use mapped ID from the mapping
                new_id = mapping.get(tacticam_id, tacticam_id)
                new_frame_dict[new_id] = player_data
            
            synchronized_tracks["football_players"].append(new_frame_dict)
        
        return synchronized_tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        rectangle_width = 40
        rectangle_height = 20
        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (y2 - rectangle_height // 2) + 15
        y2_rect = (y2 + rectangle_height // 2) + 15

        if track_id is not None:
            cv2.rectangle(frame,
                          (int(x1_rect), int(y1_rect)),
                          (int(x2_rect), int(y2_rect)),
                          color,
                          cv2.FILLED)

            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        return frame

    def draw_traingle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20],
        ])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)

        return frame

    def draw_annotations(self, video_frames, tracks):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["football_players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            refree_dict = tracks["refrees"][frame_num]

            # Draw Football Players
            for track_id, player in player_dict.items():
                frame = self.draw_ellipse(frame, player["bbox"], (0, 0, 255), track_id)

            # Draw Refree
            for _, refree in refree_dict.items():
                frame = self.draw_ellipse(frame, refree["bbox"], (0, 255, 255))

            # Draw Football
            for track_id, ball in ball_dict.items():
                frame = self.draw_traingle(frame, ball["bbox"], (0, 255, 0))

            output_video_frames.append(frame)

        return output_video_frames
