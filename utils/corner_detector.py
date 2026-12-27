
import cv2
import numpy as np


def detect_corners(image_path, algorithm="shi-tomasi"):

    # Read uploaded image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    # Convert image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    output_image = image.copy()
    corners = []

    # ---------------- HARRIS ----------------

    if algorithm == "harris":

        gray_float = np.float32(gray)

        response = cv2.cornerHarris(
            gray_float,
            blockSize=2,
            ksize=3,
            k=0.04
        )

        response = cv2.dilate(response, None)

        maximum = response.max()

        if maximum > 0:

            threshold = 0.01 * maximum

            # Find local maxima above threshold
            local_maxima = (
                response == cv2.dilate(response, None)
            )

            corner_mask = (
                (response > threshold)
                & local_maxima
            )

            ys, xs = np.where(corner_mask)

            # Keep at most 500 strongest corners
            if len(xs) > 500:
                values = response[ys, xs]

                indices = np.argsort(values)[-500:]

                xs = xs[indices]
                ys = ys[indices]

            corners = list(zip(xs, ys))

    # ---------------- SHI-TOMASI ----------------

    elif algorithm == "shi-tomasi":

        detected = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=500,
            qualityLevel=0.01,
            minDistance=10,
            useHarrisDetector=False
        )

        if detected is not None:

            corners = [
                tuple(point.ravel().astype(int))
                for point in detected
            ]

    # ---------------- FAST ----------------

    elif algorithm == "fast":

        detector = cv2.FastFeatureDetector_create(
            threshold=20,
            nonmaxSuppression=True
        )

        keypoints = detector.detect(
            gray,
            None
        )

        # Keep at most 500 strongest points
        keypoints = sorted(
            keypoints,
            key=lambda point: point.response,
            reverse=True
        )[:500]

        corners = [
            (
                int(point.pt[0]),
                int(point.pt[1])
            )
            for point in keypoints
        ]

    else:
        raise ValueError("Unknown corner detection algorithm.")

    # Draw detected corner points
    for x, y in corners:

        cv2.circle(
            output_image,
            (int(x), int(y)),
            4,
            (0, 255, 255),
            -1
        )

    total_corners = len(corners)

    return output_image, total_corners
