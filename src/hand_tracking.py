# Initialize MediaPipe, detect hands, extract 21 landmarks
import mediapipe as mp  # type: ignore
import camera
import cv2
import time
import joblib # type: ignore

from pathlib import Path
from collections import deque
from statistics import mode
import pandas as pd

# Locate project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate trained model
MODEL_FILE = PROJECT_DIR / "models" / "gesture_model.pkl"

# Load trained Random Forest
model = joblib.load(MODEL_FILE)

print("Gesture recognition model loaded!")

# Define the expected landmark feature columns
FEATURE_COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ("x", "y")
]

# access hand landmarker model from mediapipe
MODEL_PATH = Path(__file__).parent.parent /"models"/"hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions # defines config for mediapipe task (BaseOptions: General config setting)
HandLandmarker = mp.tasks.vision.HandLandmarker # provides hand-detection task
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions # 
VisionRunningMode = mp.tasks.vision.RunningMode

# define the configuration you want to use; in this case, i want to use a specific model (hand landmarker) using video capture
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.VIDEO, # will capture video from webcam
    num_hands=1, # testing only 1 for now
)

cap = camera.open_camera()
start_time = time.perf_counter()
gesture_history = deque(maxlen=5) # initialize prediction history

# get the frame timestamps
def get_timestamp():
     return int((time.perf_counter()- start_time) * 1000)

try:
    
    with HandLandmarker.create_from_options(options) as landmarker: # create_from_options() creates an instance using my config
        while True:
            frame = camera.get_frame(cap)
            print("Frame received:", frame is not None)

            if frame is not None:
                print("Frame dimensions:", frame.shape)
                print("Frame data:", frame.mean())
            if frame is None:
                break

            saved = cv2.imwrite("debug_frame.jpg", frame)
            print("Image saved:", saved)


            # convert to SRGB; otherwise, color channels will be incorrect
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # .cvtColor() syntax: src, code[, dst[, dstCn]]
            print("RGB dimensions:", rgb_frame.shape)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # send frame to mediapipe
            timestamp_ms = get_timestamp()
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # process landmarks: (21*3=63 coordinate values for single hand)
            hands_data = []
            if result.hand_landmarks: # if hand detected ...
                for hand in result.hand_landmarks: # ... iterate through each hand ...
                    features = [] # extract x and y coordinates from all 21 landmarks

                    for landmark in hand:
                        features.append(landmark.x)
                        features.append(landmark.y)

                    # convert features into a DataFrame
                    # this preserves the same column names used during training
                    input_data = pd.DataFrame(
                        [features],
                        columns=FEATURE_COLUMNS
                    )

                    # Use the trained Random forest to predict the gesture
                    gesture = model.predict(input_data)[0]

                    # store prediction for smoothing
                    gesture_history.append(gesture)

                    # find the most common recent prediction
                    stable_gesture = mode(gesture_history)

                    # display predicted gesture
                    cv2.putText(
                        frame,
                        stable_gesture,
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    # draw hand landmarks
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        frame,
                        hand,
                        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                    )
            else:
                gesture_history.clear() # clear previous predictions if no hand is detected
                
                cv2.putText(
                frame,
                "NO HAND",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            ) 

            print("Hands detected:", len(result.hand_landmarks))
            cv2.imshow("Hand Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): # waitKey() allows windows to process display events and refresh
                break
finally:
    camera.close_camera(cap)
    
# NOTES:
# HAND_CONNECTIONS: Frozenset of tuples pairing landmark indices from 0 to 20 (wrist to pinky tip)
# draw_landmarks() loops through these pairs and draws a line between the (x,y) coordinates of each connected landmark on OpenCV frame.
# Optional: Can specify certain parts of the hand (HAND_THUMB_CONNECTIONS, HAND_INDEX_FINGER_CONNECTIONS, etc.)