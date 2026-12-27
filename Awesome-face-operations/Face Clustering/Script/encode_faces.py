# USAGE
# python encode_faces.py --dataset dataset --encodings encodings.pickle

import argparse
import pickle

import cv2
import face_recognition
from imutils import paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--dataset", required=True,
                        help="path to input directory of faces + images")
    parser.add_argument("-e", "--encodings", required=True,
                        help="path to serialized database of facial encodings")
    parser.add_argument("-d", "--detection_method", choices=("hog", "cnn"), default="cnn",
                        help="face detection model to use")
    args = parser.parse_args()

    image_paths = list(paths.list_images(args.dataset))
    if not image_paths:
        parser.error(f"No supported images found in dataset: {args.dataset}")

    data = []
    for index, image_path in enumerate(image_paths, start=1):
        print(f"[INFO] processing image {index}/{len(image_paths)}: {image_path}")
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"[WARN] Could not read image; skipping: {image_path}")
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(image_rgb, model=args.detection_method)
        encodings = face_recognition.face_encodings(image_rgb, boxes)
        data.extend(
            {"imagePath": image_path, "loc": box, "encoding": encoding}
            for box, encoding in zip(boxes, encodings)
        )

    if not data:
        parser.error("No faces could be encoded. Check the images and face detection settings.")

    output_path = args.encodings
    with open(output_path, "wb") as output_file:
        pickle.dump(data, output_file)

    print(f"[INFO] saved {len(data)} face encodings to {output_path}")


if __name__ == "__main__":
    main()
