import cv2
import numpy as np

# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def detect_face(image):
    if image is None:
        raise ValueError("Image is None. Check the file path.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    return faces


def main(picture: str):
    # Load target image (person you want to look like)
    target_image = cv2.imread(picture)
    if target_image is None:
        raise Exception("Target image not found.")

    target_faces = detect_face(target_image)
    for (x, y, w, h) in target_faces:
        cv2.rectangle(target_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.imshow("Target Image Face Detection", target_image)
    cv2.waitKey(2000)  # Show for 2 seconds

    # Start webcam
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_face(frame)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Live Face Detection", frame)

        if cv2.waitKey(1) == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main("data/Image/96.jpg")
