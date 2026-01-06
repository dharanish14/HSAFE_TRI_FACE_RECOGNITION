import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# RELAXED THRESHOLDS
# =========================
HSAFE_AVG_T = 0.35     # average region similarity
HSAFE_MIN_T = 0.20     # weakest region allowed
ARC_T = 0.40           # ArcFace final threshold

# =========================
# LOAD MODEL
# =========================
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

# =========================
# LOAD DATABASE
# =========================
with open("embeddings.pkl", "rb") as f:
    DB = pickle.load(f)

print("[INFO] Loaded users:", list(DB.keys()))

# =========================
# SAFE UTILITY FUNCTIONS
# =========================
def split_face(face):
    h = face.shape[0]
    return (
        face[:int(0.33*h), :],
        face[int(0.33*h):int(0.66*h), :],
        face[int(0.66*h):, :]
    )

def get_embedding(img):
    if img is None or img.size == 0:
        return None
    if img.shape[0] < 20 or img.shape[1] < 20:
        return None
    try:
        faces = app.get(img)
        if not faces:
            return None
        return faces[0].embedding
    except Exception:
        return None

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)

        # Clamp bounding box
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # Default outputs (ALWAYS INITIALIZED)
        name = "Unknown"
        hsafe_status = "HSAFE-TRI -X"
        arc_status = "ARCFACE -X"
        final_status = "NO MATCH"

        # Draw face box always
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Prepare HSAFE embeddings
        upper, middle, lower = split_face(face_crop)
        eu = get_embedding(upper)
        em = get_embedding(middle)
        el = get_embedding(lower)

        matched = False

        for person, data in DB.items():

            # ---------------- HSAFE (SOFT) ----------------
            hsafe_ok = False
            if eu is not None and em is not None and el is not None:
                sims = [
                    cosine_similarity(eu.reshape(1,-1), data["full"].reshape(1,-1))[0][0],
                    cosine_similarity(em.reshape(1,-1), data["full"].reshape(1,-1))[0][0],
                    cosine_similarity(el.reshape(1,-1), data["full"].reshape(1,-1))[0][0]
                ]

                if np.mean(sims) > HSAFE_AVG_T and np.min(sims) > HSAFE_MIN_T:
                    hsafe_ok = True

            # ---------------- ARCFACE (FINAL) ----------------
            arc_score = cosine_similarity(
                face.embedding.reshape(1,-1),
                data["full"].reshape(1,-1)
            )[0][0]

            if arc_score > ARC_T:
                # FINAL, CONSISTENT ASSIGNMENT
                name = person
                hsafe_status = "HSAFE-TRI matched" if hsafe_ok else "HSAFE-TRI -X"
                arc_status = "ARCFACE matched"
                final_status = "100% MATCH FOUND"
                matched = True
                break

        # Display text (NO ??? POSSIBLE)
        y = y1 - 10
        for text in [name, hsafe_status, arc_status, final_status]:
            cv2.putText(
                frame,
                text,
                (x1, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            y -= 25

    cv2.imshow("HSafe-TRI + ArcFace", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
