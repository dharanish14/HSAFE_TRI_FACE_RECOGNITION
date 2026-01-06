import os, cv2, pickle
import numpy as np
from insightface.app import FaceAnalysis

DATASET = "dataset"
OUT = "embeddings.pkl"

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640,640))

# =========================
# LOAD EXISTING DATABASE
# =========================
if os.path.exists(OUT):
    with open(OUT, "rb") as f:
        db = pickle.load(f)
    print("[INFO] Loaded users:", list(db.keys()))
else:
    db = {}

# =========================
# PROCESS ONLY USERS IN DATASET
# =========================
for person in os.listdir(DATASET):
    pdir = os.path.join(DATASET, person)
    if not os.path.isdir(pdir):
        continue

    images = os.listdir(pdir)

    # 🔴 DELETE USER (explicit action)
    if len(images) == 0:
        if person in db:
            del db[person]
            print(f"[DELETE] User removed: {person}")
        os.rmdir(pdir)
        continue

    # 🟢 UPDATE / ADD USER ONLY IF IMAGES EXIST
    print(f"[TRAIN] Updating user: {person}")

    full_embeddings = []

    for imgf in images:
        path = os.path.join(pdir, imgf)
        img = cv2.imread(path)

        if img is None:
            os.remove(path)
            continue

        faces = app.get(img)
        if not faces:
            os.remove(path)
            continue

        face = max(
            faces,
            key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])
        )

        full_embeddings.append(face.embedding)

        # ❌ DELETE IMAGE AFTER EXTRACTION
        os.remove(path)

    # 🔐 UPDATE ONLY THIS USER
    if full_embeddings:
        db[person] = {
            "full": np.mean(full_embeddings, axis=0)
        }
        print(f"[OK] User updated: {person}")

    # Clean empty folder
    if not os.listdir(pdir):
        os.rmdir(pdir)

# =========================
# SAVE DATABASE (SAFE)
# =========================
with open(OUT, "wb") as f:
    pickle.dump(db, f)

print("✅ Training finished | Existing users untouched")
