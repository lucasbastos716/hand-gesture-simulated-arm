# openCV module ref for color conversions: https://docs.opencv.org/3.4.20/d8/d01/group__imgproc__color__conversions.html
# enable virtual environment: .\.venv\Scripts\Activate.ps1
import cv2 as cv

def open_camera():
# only 1 cam connected; thus, use 0 or -1
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
    return cap

def get_frame(cap):
        # Capture frame-by-frame; cap.read() returns bool
        ret, frame = cap.read()

        # if frame is read correctly ret is True
        if not ret:
             return None
        return frame

def close_camera(cap):
    # When everything done, release the capture
    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    cap = open_camera()

    try:
        while True:
            frame = get_frame(cap)

            if frame is None:
                print("No frame received")
                break

            print("Frame shape:", frame.shape)

            cv.imshow("Camera Test", frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        close_camera(cap)

# (mediapipe needs color image)
# # TO TURN INTO GRAYSCALE IF NEEDED:
# gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
# # Display the resulting frame
# cv.imshow('frame', gray)
# if cv.waitKey(1) == ord('q'):
#     break