
import cv2
import numpy as np


def process_image(image_path, operation):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    # 1. Grayscale
    if operation == "grayscale":

        output = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        output = cv2.cvtColor(
            output,
            cv2.COLOR_GRAY2BGR
        )

    # 2. Gaussian Blur
    elif operation == "blur":

        output = cv2.GaussianBlur(
            image,
            (15, 15),
            0
        )

    # 3. Canny Edge Detection
    elif operation == "edges":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            100,
            200
        )

        output = cv2.cvtColor(
            edges,
            cv2.COLOR_GRAY2BGR
        )

    # 4. Sharpening
    elif operation == "sharpen":

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        output = cv2.filter2D(
            image,
            -1,
            kernel
        )

    # 5. Binary Threshold
    elif operation == "threshold":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        _, thresholded = cv2.threshold(
            gray,
            127,
            255,
            cv2.THRESH_BINARY
        )

        output = cv2.cvtColor(
            thresholded,
            cv2.COLOR_GRAY2BGR
        )

    else:
        raise ValueError("Invalid image processing operation.")

    return output
