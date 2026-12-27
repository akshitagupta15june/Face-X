# USAGE
# python cluster_faces.py --encodings encodings.pickle

from pathlib import Path
import argparse
import pickle

import cv2
import numpy as np
from imutils import build_montages
from sklearn.cluster import DBSCAN

from constants import CLUSTERING_RESULT_PATH


def save_face(face, image_id, label_id):
    """Save a cropped face into its cluster directory."""
    output_dir = Path(CLUSTERING_RESULT_PATH) / f"label{label_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}.jpg"
    if face is None or face.size == 0:
        return
    if not cv2.imwrite(str(output_path), face):
        raise OSError(f"Could not save clustered face: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--encodings", required=True,
                        help="path to serialized database of facial encodings")
    parser.add_argument("-j", "--jobs", type=int, default=-1,
                        help="# of parallel jobs to run (-1 uses all CPUs)")
    parser.add_argument("--eps", type=float, default=0.5,
                        help="DBSCAN maximum distance between samples")
    parser.add_argument("--min-samples", type=int, default=2,
                        help="minimum samples required to form a cluster")
    args = parser.parse_args()

    if args.eps <= 0 or args.min_samples < 1:
        parser.error("--eps must be positive and --min-samples must be at least 1")

    print("[INFO] loading encodings...")
    with open(args.encodings, "rb") as encoding_file:
        data = pickle.load(encoding_file)

    if not data:
        parser.error("No face encodings found. Run encode_faces.py on a dataset first.")

    encodings = np.asarray([item["encoding"] for item in data])
    if encodings.ndim != 2 or len(encodings) == 0:
        parser.error("Encoding data is empty or has an invalid shape.")

    print("[INFO] clustering...")
    clusterer = DBSCAN(
        eps=args.eps,
        min_samples=args.min_samples,
        metric="euclidean",
        n_jobs=args.jobs,
    ).fit(encodings)

    label_ids = np.unique(clusterer.labels_)
    unique_face_count = len(label_ids[label_ids >= 0])
    print(f"[INFO] # unique faces: {unique_face_count}")

    for label_id in label_ids:
        indexes = np.where(clusterer.labels_ == label_id)[0]
        indexes = np.random.choice(indexes, size=min(25, len(indexes)), replace=False)
        faces = []

        for index in indexes:
            item = data[index]
            image = cv2.imread(item["imagePath"])
            if image is None:
                print(f"[WARN] Could not read image: {item['imagePath']}")
                continue

            top, right, bottom, left = item["loc"]
            height, width = image.shape[:2]
            top, bottom = max(0, top), min(height, bottom)
            left, right = max(0, left), min(width, right)
            face = image[top:bottom, left:right]
            if face.size == 0:
                print(f"[WARN] Empty face crop in: {item['imagePath']}")
                continue

            # Save the detected face crop, rather than duplicating the full image.
            save_face(face, index, label_id)
            faces.append(cv2.resize(face, (96, 96)))

        if not faces:
            print(f"[WARN] No readable face crops for cluster {label_id}; skipping montage.")
            continue

        montage = build_montages(faces, (96, 96), (5, 5))[0]
        title = "Unknown Faces" if label_id == -1 else f"Face ID #{label_id}"
        output_path = Path(CLUSTERING_RESULT_PATH) / f"{title}.jpg"
        if not cv2.imwrite(str(output_path), montage):
            raise OSError(f"Could not save montage: {output_path}")
        print(f"[INFO] saved {output_path}")


if __name__ == "__main__":
    main()
