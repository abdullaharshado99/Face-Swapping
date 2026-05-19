import cv2
import dlib
import numpy as np
from deepface import DeepFace
from imutils import face_utils

# Load facial landmark predictor
predictor_path = "data/shape_predictor_68_face_landmarks.dat"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

def extract_index_nparray(nparray):
    index = None
    for num in nparray[0]:
        index = num
        break
    return index

def get_landmarks(image):
    if image is None:
        raise ValueError("Image is None. Check the file path.")

    # Ensure it's uint8
    if image.dtype != 'uint8':
        image = (image * 255).astype('uint8')

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Validate shape and type
    if gray is None or len(gray.shape) != 2 or gray.dtype != 'uint8':
        raise ValueError("Image is not a valid 8-bit grayscale image.")

    faces = detector(gray)

    if len(faces) == 0:
        return None, None
    face = faces[0]
    landmarks = predictor(gray, face)
    return face, face_utils.shape_to_np(landmarks)


def face_swap(src_img, dst_img, src_points, dst_points):
    # Convex hull
    hull1 = []
    hull2 = []
    hullIndex = cv2.convexHull(np.array(dst_points), returnPoints=False)
    for i in range(0, len(hullIndex)):
        hull1.append(src_points[hullIndex[i][0]])
        hull2.append(dst_points[hullIndex[i][0]])

    # Delaunay triangulation
    sizeImg2 = dst_img.shape
    rect = (0, 0, sizeImg2[1], sizeImg2[0])
    subdiv = cv2.Subdiv2D(rect)
    for p in hull2:
        subdiv.insert((p[0], p[1]))
    triangles = subdiv.getTriangleList()
    triangles = np.array(triangles, dtype=np.int32)

    indexes_triangles = []
    for t in triangles:
        pt1 = (t[0], t[1])
        pt2 = (t[2], t[3])
        pt3 = (t[4], t[5])

        index_pt1 = np.where((dst_points == pt1).all(axis=1))
        index_pt1 = extract_index_nparray(index_pt1)
        index_pt2 = np.where((dst_points == pt2).all(axis=1))
        index_pt2 = extract_index_nparray(index_pt2)
        index_pt3 = np.where((dst_points == pt3).all(axis=1))
        index_pt3 = extract_index_nparray(index_pt3)

        if index_pt1 is not None and index_pt2 is not None and index_pt3 is not None:
            triangle = [index_pt1, index_pt2, index_pt3]
            indexes_triangles.append(triangle)

    # Create mask and new face
    mask = np.zeros_like(dst_img)
    for triangle_index in indexes_triangles:
        tr1_pt1 = src_points[triangle_index[0]]
        tr1_pt2 = src_points[triangle_index[1]]
        tr1_pt3 = src_points[triangle_index[2]]
        triangle1 = np.array([tr1_pt1, tr1_pt2, tr1_pt3], np.int32)

        tr2_pt1 = dst_points[triangle_index[0]]
        tr2_pt2 = dst_points[triangle_index[1]]
        tr2_pt3 = dst_points[triangle_index[2]]
        triangle2 = np.array([tr2_pt1, tr2_pt2, tr2_pt3], np.int32)

        # Warp triangle
        rect1 = cv2.boundingRect(np.float32([triangle1]))
        rect2 = cv2.boundingRect(np.float32([triangle2]))

        (x, y, w, h) = rect1
        cropped_triangle = src_img[y: y + h, x: x + w]
        cropped_tr1_mask = np.zeros((h, w), np.uint8)

        points = np.array([[triangle1[0][0] - x, triangle1[0][1] - y],
                           [triangle1[1][0] - x, triangle1[1][1] - y],
                           [triangle1[2][0] - x, triangle1[2][1] - y]], np.int32)

        cv2.fillConvexPoly(cropped_tr1_mask, points, 255)

        points2 = np.array([[triangle2[0][0] - rect2[0], triangle2[0][1] - rect2[1]],
                            [triangle2[1][0] - rect2[0], triangle2[1][1] - rect2[1]],
                            [triangle2[2][0] - rect2[0], triangle2[2][1] - rect2[1]]], np.int32)

        M = cv2.getAffineTransform(np.float32(points), np.float32(points2))
        warped_triangle = cv2.warpAffine(cropped_triangle, M, (rect2[2], rect2[3]))
        warped_triangle = cv2.bitwise_and(warped_triangle, warped_triangle, mask=cropped_tr1_mask)

        mask_area = mask[rect2[1]: rect2[1] + rect2[3], rect2[0]: rect2[0] + rect2[2]]
        mask_area_gray = cv2.cvtColor(mask_area, cv2.COLOR_BGR2GRAY)
        _, mask_triangles_designed = cv2.threshold(mask_area_gray, 1, 255, cv2.THRESH_BINARY_INV)
        warped_triangle = cv2.bitwise_and(warped_triangle, warped_triangle, mask=mask_triangles_designed)

        mask[rect2[1]: rect2[1] + rect2[3], rect2[0]: rect2[0] + rect2[2]] += warped_triangle

    # Combine with background
    center_face = (dst_points[30][0], dst_points[30][1])  # Nose tip
    seamless = cv2.seamlessClone(mask, dst_img, cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY), center_face, cv2.NORMAL_CLONE)
    return seamless

def main(picture: str):
    # --- Load target image (person you want to look like) ---
    target_image = cv2.imread(picture)
    _, target_landmarks = get_landmarks(target_image)
    if target_landmarks is None:
        raise Exception("Could not detect face in target image.")

    # --- Start webcam ---
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        _, landmarks = get_landmarks(frame)
        if landmarks is not None:
            try:
                swapped = face_swap(target_image, frame, target_landmarks, landmarks)
                cv2.imshow("Live Face Swap", swapped)
            except:
                cv2.imshow("Live Face Swap", frame)
        else:
            cv2.imshow("Live Face Swap", frame)

        if cv2.waitKey(1) == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main("data/Image/96.jpg")
