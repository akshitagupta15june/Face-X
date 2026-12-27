import argparse

import cv2


def do_mosaic(frame, x, y, w, h, neighbor=9):
    """Apply a pixelated mosaic to a rectangular region in-place."""
    if frame is None or frame.size == 0:
        raise ValueError("frame must be a non-empty image")
    if neighbor < 1:
        raise ValueError("neighbor must be at least 1")

    frame_height, frame_width = frame.shape[:2]
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError("region coordinates and dimensions must be positive")
    if x + w > frame_width or y + h > frame_height:
        raise ValueError("mosaic region extends outside the image")

    for row in range(y, y + h, neighbor):
        for col in range(x, x + w, neighbor):
            row_end = min(row + neighbor, y + h)
            col_end = min(col + neighbor, x + w)
            roi = frame[row:row_end, col:col_end]
            if roi.size:
                color = roi[0, 0].copy()
                cv2.rectangle(
                    frame,
                    (col, row),
                    (col_end - 1, row_end - 1),
                    color.tolist(),
                    thickness=-1,
                )
    return frame


def main():
    parser = argparse.ArgumentParser(description="Apply a mosaic effect to an image.")
    parser.add_argument("--image", default="test.jpg", help="input image path")
    parser.add_argument("--output", default="mosaic_output.jpg", help="output image path")
    parser.add_argument("--neighbor", type=int, default=9, help="mosaic block size")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"Could not read input image: {args.image}")

    height, width = image.shape[:2]
    # Preserve the sample's approximate region while staying within image bounds.
    x, y = min(219, width - 1), min(61, height - 1)
    w, h = min(460 - 219, width - x), min(412 - 61, height - y)
    do_mosaic(image, x, y, w, h, args.neighbor)

    if not cv2.imwrite(args.output, image):
        raise OSError(f"Could not write output image: {args.output}")
    print(f"Mosaic image saved to {args.output}")


if __name__ == "__main__":
    main()
