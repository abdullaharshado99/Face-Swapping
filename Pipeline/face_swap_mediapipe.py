import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=2)

# Define landmark indices for affine transform
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263
MOUTH_IDX = 13


def extract_landmarks(image):
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        h, w, _ = image.shape
        landmarks = [(int(l.x * w), int(l.y * h)) for l in face_landmarks.landmark]
        return landmarks
    return None


def get_affine_transform_points(landmarks):
    try:
        left_eye = np.array(landmarks[LEFT_EYE_IDX], dtype=np.float32)
        right_eye = np.array(landmarks[RIGHT_EYE_IDX], dtype=np.float32)
        mouth = np.array(landmarks[MOUTH_IDX], dtype=np.float32)
    except IndexError:
        print("[ERROR] Landmark index out of range.")
        return None
    return np.array([left_eye, right_eye, mouth], dtype=np.float32)


def face_swap(src_img, dst_img):
    src_landmarks = extract_landmarks(src_img)
    dst_landmarks = extract_landmarks(dst_img)

    if src_landmarks is None or dst_landmarks is None:
        print("[ERROR] Failed to detect faces.")
        return dst_img

    src_pts = get_affine_transform_points(src_landmarks)
    dst_pts = get_affine_transform_points(dst_landmarks)

    if src_pts is None or dst_pts is None:
        print("[ERROR] Failed to get points for affine transform.")
        return dst_img

    if src_pts.shape == (3, 2) and dst_pts.shape == (3, 2):
        M = cv2.getAffineTransform(src_pts, dst_pts)
        warped_src = cv2.warpAffine(src_img, M, (dst_img.shape[1], dst_img.shape[0]))
        mask = np.ones_like(warped_src[:, :, 0], dtype=np.uint8) * 255
        warped_mask = cv2.warpAffine(mask, M, (dst_img.shape[1], dst_img.shape[0]))
        warped_mask = cv2.merge([warped_mask] * 3)

        dst_face_swapped = np.where(warped_mask > 0, warped_src, dst_img)
        return dst_face_swapped
    else:
        print("[ERROR] Incorrect shape for affine transform points.")
        return dst_img


# Capture from webcam
cap = cv2.VideoCapture(0)
src_image = cv2.imread("data/Image/Elon.jpg")  # Load a source face image

while True:
    ret, frame = cap.read()
    if not ret:
        break

    output = face_swap(src_image, frame)
    cv2.imshow("Face Swap", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

