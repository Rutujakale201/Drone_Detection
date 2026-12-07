from ultralytics import YOLO
import cv2
import os


# ---------------------------
# Step 1: Load YOLOv8 pretrained model
# ---------------------------
model = YOLO("yolov8n.pt")  # small pretrained model

# ---------------------------
# Step 2: Local image detection
# ---------------------------
image_path = "person.jpg"  # replace with your local image if you have

if os.path.exists(image_path):
    print(f"Using local image: {image_path}")
    img = cv2.imread(image_path)
    results = model(img)
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Detection - Image", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Local image not found. Skipping image detection.")

# ---------------------------
# Step 3: Local video detection
# ---------------------------
video_path = "sample_video.mp4"  # replace with your local video file
if os.path.exists(video_path):
    print(f"Using local video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video file")
    else:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        output_path = "output_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print("Processing video... Press 'q' to quit early.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated_frame = results[0].plot()
            cv2.imshow("YOLO Video Detection", annotated_frame)
            out.write(annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"Processed video saved to: {output_path}")
else:
    print("Local video not found. Skipping video detection.")

# ---------------------------
# Step 4: Webcam detection (fallback)
# ---------------------------
print("Starting webcam detection. Press 'q' to quit.")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam. Exiting.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Detection - Webcam", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()