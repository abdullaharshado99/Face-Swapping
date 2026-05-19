import cv2
import dlib
import numpy as np
from deepface import DeepFace

# Initialize dlib's face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("data/shape_predictor_68_face_landmarks.dat")  # You need to download this file


def load_reference_face(image_path):
    """Load the reference face image and extract facial landmarks"""
    ref_image = cv2.imread(image_path)
    if ref_image is None:
        raise ValueError(f"Could not load image from {image_path}")

    # Convert to RGB (dlib uses RGB)
    ref_image_rgb = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)

    # Detect faces in the reference image
    faces = detector(ref_image_rgb)
    if len(faces) == 0:
        raise ValueError("No face detected in the reference image")

    # Get the largest face
    face = max(faces, key=lambda rect: rect.width() * rect.height())

    # Get landmarks
    landmarks = predictor(ref_image_rgb, face)
    landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])

    return ref_image, landmarks


def get_face_mask(image, landmarks):
    """Create a mask for the face region based on landmarks"""
    hull = cv2.convexHull(landmarks)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def align_faces(img1, img2, landmarks1, landmarks2):
    """Align two faces based on their landmarks"""
    # Estimate affine transform
    transform = cv2.estimateAffinePartial2D(landmarks1, landmarks2, method=cv2.RANSAC)[0]

    # Apply transform to img1 to align with img2
    aligned_img = cv2.warpAffine(img1, transform, (img2.shape[1], img2.shape[0]),
                                 borderMode=cv2.BORDER_REPLICATE)
    return aligned_img


def blend_faces(target_img, warped_ref_img, mask):
    """Blend the warped reference face into the target image"""
    # Normalize mask
    mask = mask.astype(np.float32) / 255.0
    mask = np.dstack([mask] * 3)

    # Blend images
    blended = target_img * (1 - mask) + warped_ref_img * mask
    return blended.astype(np.uint8)


def main(picture: str):
    # Load reference image
    ref_image, ref_landmarks = load_reference_face(picture)

    # Initialize webcam
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to RGB for dlib
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces in the frame
        faces = detector(frame_rgb)
        if len(faces) > 0:
            # Get the largest face
            face = max(faces, key=lambda rect: rect.width() * rect.height())

            # Get landmarks
            landmarks = predictor(frame_rgb, face)
            landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])

            # Get face mask
            mask = get_face_mask(frame, landmarks)

            # Align reference face to current face
            aligned_ref = align_faces(ref_image, frame, ref_landmarks, landmarks)

            # Blend faces
            result = blend_faces(frame, aligned_ref, mask)

            # Show result
            cv2.imshow('Face Swap', result)
        else:
            cv2.imshow('Face Swap', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main("data/Image/96.jpg")