"""Find the two confirmed index-jaw landmarks near its detected silhouette."""

import cv2
import numpy as np


def image_gray(image):
    if image.shape[:2] != (540, 960):
        image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalized_gradients(gray):
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.sqrt(cv2.GaussianBlur(dx*dx + dy*dy, (0, 0), 6)).clip(8)
    return np.clip(np.stack((dx/energy, dy/energy), axis=-1), -2, 2)


def match(gradients, patch, guess, search, min_score):
    radius = patch.shape[0] // 2
    center = np.rint(guess).astype(int)
    search = np.asarray(search)
    lower = np.maximum(center - search - radius, 0)
    upper = np.minimum(center + search + radius + 1, [960, 540])
    cropped = gradients[lower[1]:upper[1], lower[0]:upper[0]]
    if np.any(np.array(cropped.shape[:2]) < patch.shape[:2]):
        return None
    similarity = cv2.matchTemplate(cropped, patch, cv2.TM_CCORR_NORMED)
    x_offset = lower[0] + radius + np.arange(similarity.shape[1]) - center[0]
    y_offset = lower[1] + radius + np.arange(similarity.shape[0]) - center[1]
    score = similarity - .08*((x_offset/search[0])**2 + (y_offset[:, None]/search[1])**2)
    _, _, _, (px, py) = cv2.minMaxLoc(score)
    return lower + [px + radius, py + radius] if similarity[py, px] >= min_score else None


def housing_corner(gray, guess):
    """Find the top-right housing corner, where dark jaw meets background on two sides."""
    x, y = np.rint(guess).astype(int)
    xs = np.arange(max(12, x - 23), min(gray.shape[1] - 12, x + 24))
    ys = np.arange(max(12, y - 17), min(gray.shape[0] - 12, y + 18))
    if not xs.size or not ys.size:
        return None
    xx, yy = np.meshgrid(xs, ys)
    integral = cv2.integral(gray)

    def average(x0, x1, y0, y1):
        return (integral[yy+y1, xx+x1] - integral[yy+y0, xx+x1] -
                integral[yy+y1, xx+x0] + integral[yy+y0, xx+x0]) / ((x1-x0)*(y1-y0))

    jaw = average(-12, -3, 3, 12)
    top = average(-12, -3, -12, -3)
    right = average(3, 12, 3, 12)
    contrast = np.minimum(top-jaw, right-jaw)
    score = contrast - .012*((xx-x)**2 + (yy-y)**2)
    row, col = np.unravel_index(score.argmax(), score.shape)
    return np.array([xs[col], ys[row]]) if contrast[row, col] >= 35 else None


class IndexLandmarks:
    """Follow the pad and use its location to disambiguate the adjacent housing corner."""

    def __init__(self, reference_image, reference_features, points):
        pad, housing = (np.asarray(points[name], dtype=int) for name in ("pad_inner_tip", "housing_outer_corner"))
        gray = image_gray(reference_image)
        gradients = normalized_gradients(gray)
        self.pad_patch = self.patch(gradients, pad, 11)
        corner = housing_corner(gray, housing)
        if corner is None:
            raise ValueError("Reference image has no repeatable outer housing corner")
        self.housing_offset = housing - corner
        origin = self.silhouette_location(reference_features)
        if not np.isfinite(origin).all():
            raise ValueError("Reference image has no visible index-jaw silhouette")
        self.pad_offset = pad - origin
        self.pad_to_housing = housing - pad

    @staticmethod
    def patch(gradients, point, radius):
        x, y = point
        patch = gradients[y-radius:y+radius+1, x-radius:x+radius+1]
        if patch.shape[:2] != (2*radius+1, 2*radius+1):
            raise ValueError("A reference landmark is too close to the image border")
        return patch.copy()

    @staticmethod
    def silhouette_location(features):
        y_values = features[10:12]
        y_values = y_values[np.isfinite(y_values)]
        return np.array([features[7], y_values.min() if len(y_values) else np.nan])

    def measure(self, image, silhouette):
        """Return the pad pixel position and pad-to-housing displacement."""
        origin = self.silhouette_location(silhouette)
        if not np.isfinite(origin).all():
            return np.full(4, np.nan)
        gray = image_gray(image)
        gradients = normalized_gradients(gray)
        pad = match(gradients, self.pad_patch, origin + self.pad_offset, [23, 24], .5)
        if pad is None:
            return np.full(4, np.nan)
        housing = housing_corner(gray, pad + self.pad_to_housing)
        return np.r_[pad, housing+self.housing_offset-pad if housing is not None else [np.nan, np.nan]]
