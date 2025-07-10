import cv2

video_path = "input_video/15sec_input_720p.mp4"  # Change to your video path if needed
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()
print(f"FPS: {fps}")