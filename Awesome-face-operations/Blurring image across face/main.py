import cv2
from pathlib import Path

CASCADE_PATH = Path(__file__).with_name("haarcascade_frontalface_default.xml")

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open the default camera (index 0).")

detector = cv2.CascadeClassifier(str(CASCADE_PATH))
if detector.empty():
    camera.release()
    raise FileNotFoundError(f"Could not load face cascade: {CASCADE_PATH}")

try:
    while True:
        ret, frame = camera.read()
        if not ret or frame is None:
            print("Could not read a frame from the camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Blur only the detected face ROI, not the background.
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size:
                frame[y:y + h, x:x + w] = cv2.blur(face_roi, (10, 10))

        cv2.imshow("Face blur (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
