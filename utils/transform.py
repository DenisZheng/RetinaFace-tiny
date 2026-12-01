import cv2
import random
import numpy as np
from typing import Tuple

from utils.box_utils import matrix_iof


BGR_MEAN = (104, 117, 123)
CROP_SCALES = (0.3, 0.45, 0.6, 0.8, 1.0)


def _crop(
    image, boxes, labels, landmarks, image_size, min_face_size=0, *, crop_scales=CROP_SCALES, bgr_mean=BGR_MEAN,
):
    height, width, _ = image.shape
    pad_image_flag = True

    for _ in range(250):
        scale = random.choice(crop_scales)
        w = h = max(1, int(scale * min(width, height)))

        # 放大的裁剪窗口允许负原点；原有尺度继续使用原来的取样范围。
        dx, dy = width - w, height - h
        l = random.randrange(dx, 1) if dx < 0 else (random.randrange(dx) if dx else 0)
        t = random.randrange(dy, 1) if dy < 0 else (random.randrange(dy) if dy else 0)
        roi = np.array((l, t, l + w, t + h))

        value = matrix_iof(boxes, roi[np.newaxis])
        flag = (value >= 1)
        if not flag.any():
            continue

        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        mask_a = np.logical_and(roi[:2] < centers, centers < roi[2:]).all(axis=1)
        boxes_t = boxes[mask_a].copy()
        labels_t = labels[mask_a].copy()

        landmarks_t = landmarks[mask_a].copy()
        landmarks_t = landmarks_t.reshape([-1, 5, 2])

        if boxes_t.shape[0] == 0:
            continue

        x1, y1 = max(l, 0), max(t, 0)
        x2, y2 = min(l + w, width), min(t + h, height)
        image_t = image[y1:y2, x1:x2]
        if image_t.shape[:2] != (h, w):
            canvas = np.full((h, w, 3), bgr_mean, dtype=image.dtype)
            canvas[y1 - t:y2 - t, x1 - l:x2 - l] = image_t
            image_t = canvas

        boxes_t[:, :2] = np.maximum(boxes_t[:, :2], roi[:2])
        boxes_t[:, :2] -= roi[:2]
        boxes_t[:, 2:] = np.minimum(boxes_t[:, 2:], roi[2:])
        boxes_t[:, 2:] -= roi[:2]

        # landmarks
        landmarks_t[:, :, :2] = landmarks_t[:, :, :2] - roi[:2]
        landmarks_t[:, :, :2] = np.maximum(landmarks_t[:, :, :2], np.array([0, 0]))
        landmarks_t[:, :, :2] = np.minimum(landmarks_t[:, :, :2], roi[2:] - roi[:2])
        landmarks_t = landmarks_t.reshape([-1, 10])

        widths = boxes_t[:, 2] - boxes_t[:, 0]
        heights = boxes_t[:, 3] - boxes_t[:, 1]
        if min_face_size:
            # 按缩放后真实边长过滤；恰好 8px 的脸仍可匹配 8px Anchor。
            mask_b = np.minimum(widths / w, heights / h) * image_size >= min_face_size
        else:
            # 保留其他模型原先的像素端点和过滤口径。
            mask_b = np.minimum((widths + 1) / w, (heights + 1) / h) > 0
        boxes_t = boxes_t[mask_b]
        labels_t = labels_t[mask_b]
        landmarks_t = landmarks_t[mask_b]

        if boxes_t.shape[0] == 0:
            continue

        pad_image_flag = False

        return image_t, boxes_t, labels_t, landmarks_t, pad_image_flag
    return image, boxes, labels, landmarks, pad_image_flag


def distort_image(image):
    """Applies random color distortions to an image, including brightness, contrast, saturation, and hue adjustments.

    Args:
        image (numpy.ndarray): The input image to be distorted.

    Returns:
        numpy.ndarray: The distorted image.
    """

    def apply_adjustments(image, alpha=1.0, beta=0.0):
        """Adjusts the image based on alpha (contrast) and beta (brightness) values.

        Args:
            image (numpy.ndarray): The image to be adjusted.
            alpha (float): Contrast adjustment factor.
            beta (float): Brightness adjustment factor.
        """
        tmp = image.astype(float) * alpha + beta
        np.clip(tmp, 0, 255, out=tmp)  # Ensure values are within [0, 255]
        image[:] = tmp

    image = image.copy()

    if random.random() >= 0.5:
        # Brightness distortion
        if random.random() >= 0.5:
            apply_adjustments(image, beta=random.uniform(-32, 32))

        # Contrast distortion
        if random.random() >= 0.5:
            apply_adjustments(image, alpha=random.uniform(0.5, 1.5))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Saturation distortion
        if random.random() >= 0.5:
            apply_adjustments(image[:, :, 1], alpha=random.uniform(0.5, 1.5))

        # Hue distortion
        if random.random() >= 0.5:
            hue_shift = image[:, :, 0].astype(int) + random.randint(-18, 18)
            image[:, :, 0] = np.mod(hue_shift, 180)

        image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)

    else:
        # Brightness distortion
        if random.random() >= 0.5:
            apply_adjustments(image, beta=random.uniform(-32, 32))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Saturation distortion
        if random.random() >= 0.5:
            apply_adjustments(image[:, :, 1], alpha=random.uniform(0.5, 1.5))

        # Hue distortion
        if random.random() >= 0.5:
            hue_shift = image[:, :, 0].astype(int) + random.randint(-18, 18)
            image[:, :, 0] = np.mod(hue_shift, 180)

        image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)

        # Contrast distortion
        if random.random() >= 0.5:
            apply_adjustments(image, alpha=random.uniform(0.5, 1.5))

    return image


def horizontal_flip(image, boxes, landmarks, p=0.5):
    # Get the height and width of the image
    height, width, _ = image.shape

    if random.random() >= p:
        # Flip the image horizontally
        flipped_image = np.fliplr(image)

        # Create a copy of the bounding boxes to adjust
        adjusted_boxes = boxes.copy()

        # Adjust the x-coordinates of the bounding boxes
        # The x-coordinates are mirrored around the center of the image
        adjusted_boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

        # Landmarks
        landmarks = landmarks.copy()
        landmarks = landmarks.reshape([-1, 5, 2])

        # Flip x-coordinates
        landmarks[:, :, 0] = width - landmarks[:, :, 0]

        # Swap the symmetrical points (left and right eyes, and left and right mouth corners)
        # Assuming that the order is: [left_eye, right_eye, nose, left_mouth, right_mouth]
        landmarks[:, [0, 1]] = landmarks[:, [1, 0]]  # Swap left_eye and right_eye
        landmarks[:, [3, 4]] = landmarks[:, [4, 3]]  # Swap left_mouth and right_mouth

        # Reshape back to [batch_size, 10] flat format
        landmarks = landmarks.reshape([-1, 10])

        return flipped_image, adjusted_boxes, landmarks

    # If the image is not flipped, return the original image and bounding boxes
    return image, boxes, landmarks


def pad_image_to_square(image, bgr_mean, pad_image):
    if not pad_image:
        return image

    # Get the dimensions of the original image
    height, width, _ = image.shape

    # Determine the length of the longest side
    longest_side = max(width, height)

    # Create an empty square image with the RGB mean value
    padded_image = np.empty((longest_side, longest_side, 3), dtype=image.dtype)
    padded_image[:, :] = bgr_mean

    # Place the original image in the top-left corner of the padded image
    padded_image[0:height, 0:width] = image

    return padded_image


def preprocess_bgr(image, height, width, bgr_mean=BGR_MEAN, interpolation=cv2.INTER_LINEAR):
    image = cv2.resize(image, (width, height), interpolation=interpolation).astype(np.float32)
    image -= bgr_mean
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def letterbox_bgr(image, height, width, bgr_mean=BGR_MEAN):
    """等比缩放、居中补边；返回取整后像素真正使用的 XY 比例与偏移。"""
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    left, top = (width - new_w) // 2, (height - new_h) // 2
    pixels = np.zeros((3, height, width), dtype=np.float32)
    pixels[:, top:top + new_h, left:left + new_w] = preprocess_bgr(image, new_h, new_w, bgr_mean)
    return pixels, (new_w / src_w, new_h / src_h), (left, top)


def resize_subtract_mean(image, target_size, bgr_mean):
    # Define interpolation methods
    interpolation_methods = [
        cv2.INTER_LINEAR,
        cv2.INTER_CUBIC,
        cv2.INTER_AREA,
        cv2.INTER_NEAREST,
        cv2.INTER_LANCZOS4
    ]

    return preprocess_bgr(
        image, target_size, target_size, bgr_mean, random.choice(interpolation_methods),
    )


class Augmentation:

    def __init__(
        self, image_size: int, bgr_mean: Tuple[int, int, int], *, scale_min_face_size: bool = False,
        crop_scales=CROP_SCALES,
    ):
        self.image_size = image_size
        self.bgr_mean = bgr_mean
        self.crop_scales = crop_scales
        self.min_face_size = max(1, round(16 * image_size / 640)) if scale_min_face_size else 0

    @classmethod
    def from_config(cls, cfg):
        return cls(
            cfg["image_size"], BGR_MEAN, scale_min_face_size=cfg.get("scale_min_face_size", False),
            crop_scales=cfg.get("crop_scales", CROP_SCALES),
        )

    def __call__(self, image, targets):
        assert targets.shape[0] > 0, "This image does not have ground truth."

        boxes = targets[:, :4].copy()
        labels = targets[:, -1].copy()
        landmarks = targets[:, 4:-1].copy()

        image, boxes, labels, landmarks, requires_padding = _crop(
            image, boxes, labels, landmarks, self.image_size, self.min_face_size,
            crop_scales=self.crop_scales, bgr_mean=self.bgr_mean,
        )

        # Apply image distortions
        image = distort_image(image)

        # Pad the image to a square
        image = pad_image_to_square(image, self.bgr_mean, requires_padding)

        # Apply horizontal flip
        image, boxes, landmarks = horizontal_flip(image, boxes, landmarks)

        # Get the dimensions of the image
        height, width, _ = image.shape

        # Resize image and subtract mean BGR values
        image = resize_subtract_mean(image, self.image_size, self.bgr_mean)

        # Normalize the bounding boxes
        boxes[:, 0::2] /= width
        boxes[:, 1::2] /= height

        # Normalize the landmarks
        landmarks[:, 0::2] /= width
        landmarks[:, 1::2] /= height

        # Expand labels dimension and concatenate with boxes and landmarks
        labels = np.expand_dims(labels, 1)
        targets = np.hstack((boxes, landmarks, labels))

        return image, targets
