import argparse

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Find all occurrences of a template in an image.")
    parser.add_argument("--image", default="image1.png", help="source image path")
    parser.add_argument("--template", default="image2.png", help="template image path")
    parser.add_argument("--output", default="res.png", help="output image path")
    parser.add_argument("--threshold", type=float, default=0.8, help="matching threshold (0-1)")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    image = cv2.imread(args.image)
    template = cv2.imread(args.template, cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error(f"Could not read source image: {args.image}")
    if template is None:
        parser.error(f"Could not read template image: {args.template}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image_h, image_w = gray.shape
    template_h, template_w = template.shape
    if template_h > image_h or template_w > image_w:
        parser.error("Template must not be larger than the source image")

    result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    locations = np.where(result >= args.threshold)
    for x, y in zip(*locations[::-1]):
        cv2.rectangle(
            image,
            (x, y),
            (x + template_w, y + template_h),
            (0, 0, 255),
            2,
        )

    if not cv2.imwrite(args.output, image):
        raise OSError(f"Could not write output image: {args.output}")
    print(f"Annotated image saved to {args.output}")


if __name__ == "__main__":
    main()
