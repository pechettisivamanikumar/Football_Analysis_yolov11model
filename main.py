#Import All the Required Libraries
from utils import read_video, save_video
from trackers import Tracker
import cv2
import numpy as np

def task1_cross_camera_reid():
    """Task 1: Cross-Camera Player Re-Identification"""
    print("Running Task 1: Cross-Camera Player Re-Identification")
    print("Processing broadcast.mp4 and tacticam.mp4...")
    
    # Read both video feeds
    broadcast_frames = read_video("input_video/broadcast.mp4")
    tacticam_frames = read_video("input_video/tacticam.mp4")
    
    print(f"Broadcast video: {len(broadcast_frames)} frames")
    print(f"Tacticam video: {len(tacticam_frames)} frames")
    
    # Initialize tracker for both cameras
    tracker = Tracker("best.pt")
    
    # Get tracks for both videos with cross-camera matching
    broadcast_tracks, tacticam_tracks, cross_camera_mapping = tracker.get_cross_camera_tracks(
        broadcast_frames, tacticam_frames, 
        memory_seconds=10
    )
    
    # Draw annotations for both videos
    broadcast_output = tracker.draw_annotations(broadcast_frames, broadcast_tracks)
    tacticam_output = tracker.draw_annotations(tacticam_frames, tacticam_tracks)
    
    # Save both output videos
    save_video(broadcast_output, 'output_videos/broadcast_annotated.mp4')
    save_video(tacticam_output, 'output_videos/tacticam_annotated.mp4')
    
    print("Task 1 completed!")
    print("Output videos saved:")
    print("- output_videos/broadcast_annotated.mp4")
    print("- output_videos/tacticam_annotated.mp4")
    print(f"Cross-camera mapping: {len(cross_camera_mapping)} player matches found")

def task2_single_feed_reid():
    """Task 2: Single Feed Re-Identification"""
    print("Running Task 2: Single Feed Re-Identification")
    print("Processing 15sec_input_720p.mp4...")
    
    # Read Video
    video_frames = read_video("input_video/15sec_input_720p.mp4")

    # Initialize Tracker
    tracker = Tracker("best.pt")
    tracks = tracker.get_object_tracks(
        video_frames, 
        read_from_stub=False, 
        stub_path='tracker_stubs/player_detection.pkl', 
        memory_seconds=10
    )

    # Draw Output
    output_video_frames = tracker.draw_annotations(video_frames, tracks)

    # Save Video
    save_video(output_video_frames, 'output_videos/single_feed_output.mp4')
    
    print("Task 2 completed!")
    print("Output video saved: output_videos/single_feed_output.mp4")

def main():
    print("=== Soccer Player Re-Identification System ===")
    print()
    print("Available Tasks:")
    print("1. Cross-Camera Player Re-Identification (broadcast.mp4 + tacticam.mp4)")
    print("2. Single Feed Re-Identification (15sec_input_720p.mp4)")
    print()
    
    while True:
        try:
            choice = input("Select task (1 or 2): ").strip()
            if choice == "1":
                task1_cross_camera_reid()
                break
            elif choice == "2":
                task2_single_feed_reid()
                break
            else:
                print("Invalid choice. Please enter 1 or 2.")
        except KeyboardInterrupt:
            print("\nOperation cancelled.")
            break
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    main()