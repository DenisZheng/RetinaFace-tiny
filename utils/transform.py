import cv2
import random
import numpy as np
from typing import Tuple

from utils.box_utils import matrix_iof


BGR_MEAN = (104, 117, 123)
CROP_SCALES = (0.3, 0.45, 0.6, 0.8, 1.0)


def normalize_image_size(image_size) -> Tuple[int, int]:
    """将 int 或 (H, W) 统一规范为 (height, width)。"""
    if isinstance(image_size, (tuple, list)):
        if len(image_size) != 2:
            raise ValueError(f"Expected (height, width), got {image_size}")
        h, w = int(image_size[0]), int(image_size[1])
    else:
        h = w = int(image_size)
    if h <= 0 or w <= 0:
        raise ValueError(f"Image size must be positive, got {(h, w)}")
    return h, w


def _crop(
    image, boxes, labels, landmarks, image_size, min_face_size=0, *, crop_scales=CROP_SCALES,
):
    """返回真实像素及待补边宽度（上、下、左、右）；坐标已计入补边。支持正方形或矩形 (H, W) 裁剪比例。"""
    height, width, _ = image.shape
    target_h, target_w = normalize_image_size(image_size)
    aspect = target_w / target_h  # 目标宽高比 (例如 128/96 = 4/3)

    for _ in range(250):
        scale = random.choice(crop_scales)
        if target_w == target_h:
            w = h = max(1, int(scale * min(width, height)))
        else:
            # 保持与目标一致的宽高比，避免矩形输入拉伸人脸。
            h = max(1, int(scale * min(height, width / aspect)))
            w = max(1, int(round(h * aspect)))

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
            mask_b = np.minimum(widths / w * target_w, heights / h * target_h) >= min_face_size
        else:
            # 保留其他模型原先的像素端点和过滤口径。
            mask_b = np.minimum((widths + 1) / w, (heights + 1) / h) > 0
        boxes_t = boxes_t[mask_b]
        labels_t = labels_t[mask_b]
        landmarks_t = landmarks_t[mask_b]

        if boxes_t.shape[0] == 0:
            continue

        x1, y1 = max(l, 0), max(t, 0)
        x2, y2 = min(l + w, width), min(t + h, height)
        padding = (y1 - t, t + h - y2, x1 - l, l + w - x2)
        return image[y1:y2, x1:x2], boxes_t, labels_t, landmarks_t, padding if any(padding) else None
    if target_w == target_h:
        side = max(width, height)
        return image, boxes, labels, landmarks, (0, side - height, 0, side - width)
    # 矩形回退：按目标宽高比居中补边，保持 4:3 不拉伸。
    if width / height >= aspect:
        pad_w = width
        pad_h = max(height, int(round(width / aspect)))
    else:
        pad_h = height
        pad_w = max(width, int(round(height * aspect)))
    left = (pad_w - width) // 2
    top = (pad_h - height) // 2
    right = pad_w - width - left
    bottom = pad_h - height - top
    boxes_out = boxes.copy()
    boxes_out[:, 0::2] += left
    boxes_out[:, 1::2] += top
    landm_out = landmarks.copy()
    valid_lm = (labels > 0)
    if np.any(valid_lm):
        lm = landm_out[valid_lm].reshape(-1, 5, 2)
        mask_lm = (lm >= 0).all(axis=2)
        lm[mask_lm, 0] += left
        lm[mask_lm, 1] += top
        landm_out[valid_lm] = lm.reshape(-1, 10)
    return image, boxes_out, labels, landm_out, (top, bottom, left, right) if any((top, bottom, left, right)) else None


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


def preprocess_bgr(image, height, width, bgr_mean=BGR_MEAN, interpolation=cv2.INTER_LINEAR):
    image = cv2.resize(image, (width, height), interpolation=interpolation).astype(np.float32)
    image -= bgr_mean
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def preprocess_rgb_raw(image, height, width, interpolation=cv2.INTER_LINEAR):
    """BGR 输入转 RGB 原像素 (0-255, 不除 255、不减均值)，返回 NCHW FP32。"""
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def letterbox_bgr(image, height, width, bgr_mean=BGR_MEAN, *, allow_upscale=True):
    """等比缩放、居中补边；返回取整后像素真正使用的 XY 比例与偏移。"""
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    if not allow_upscale:
        scale = min(1.0, scale)
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    left, top = (width - new_w) // 2, (height - new_h) // 2
    pixels = np.zeros((3, height, width), dtype=np.float32)
    pixels[:, top:top + new_h, left:left + new_w] = preprocess_bgr(image, new_h, new_w, bgr_mean)
    return pixels, (new_w / src_w, new_h / src_h), (left, top)


def letterbox_rgb_raw(image, height, width, *, allow_upscale=True):
    """等比缩放、居中黑边（RGB 0-255 原像素，与 SCRFD 128×96 部署前处理一致）。"""
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    if not allow_upscale:
        scale = min(1.0, scale)
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    left, top = (width - new_w) // 2, (height - new_h) // 2
    pixels = np.zeros((3, height, width), dtype=np.float32)
    pixels[:, top:top + new_h, left:left + new_w] = preprocess_rgb_raw(image, new_h, new_w)
    return pixels, (new_w / src_w, new_h / src_h), (left, top)


def resize_subtract_mean(image, target_size, bgr_mean, *, input_format="bgr_mean"):
    # Define interpolation methods
    interpolation_methods = [
        cv2.INTER_LINEAR,
        cv2.INTER_CUBIC,
        cv2.INTER_AREA,
        cv2.INTER_NEAREST,
        cv2.INTER_LANCZOS4
    ]
    target_h, target_w = normalize_image_size(target_size)
    interp = random.choice(interpolation_methods)
    if input_format == "rgb_raw":
        return preprocess_rgb_raw(image, target_h, target_w, interp)
    return preprocess_bgr(image, target_h, target_w, bgr_mean, interp)


class Augmentation:

    def __init__(
        self, image_size, bgr_mean: Tuple[int, int, int] = BGR_MEAN, *, scale_min_face_size: bool = False,
        crop_scales=CROP_SCALES, input_format: str = "bgr_mean",
    ):
        if input_format not in ("bgr_mean", "rgb_raw"):
            raise ValueError(f"Unsupported input_format: {input_format}")
        self.image_size = image_size
        self.target_h, self.target_w = normalize_image_size(image_size)
        self.bgr_mean = bgr_mean
        self.crop_scales = crop_scales
        self.input_format = input_format
        self.pad_value = (0, 0, 0) if input_format == "rgb_raw" else bgr_mean
        self.min_face_size = max(1, round(16 * min(self.target_h, self.target_w) / 640)) if scale_min_face_size else 0

    @classmethod
    def from_config(cls, cfg):
        return cls(
            cfg["image_size"], BGR_MEAN, scale_min_face_size=cfg.get("scale_min_face_size", False),
            crop_scales=cfg.get("crop_scales", CROP_SCALES),
            input_format=cfg.get("input_format", "bgr_mean"),
        )

    def __call__(self, image, targets):
        assert targets.shape[0] > 0, "This image does not have ground truth."

        boxes = targets[:, :4].copy()
        labels = targets[:, -1].copy()
        landmarks = targets[:, 4:-1].copy()

        image, boxes, labels, landmarks, padding = _crop(
            image, boxes, labels, landmarks, self.image_size, self.min_face_size, crop_scales=self.crop_scales,
        )

        # 只扰动真实像素，之后再按原来的坐标和边宽填充边界（BGR 均值或 RGB 黑边）。
        image = distort_image(image)
        if padding and any(padding):
            image = cv2.copyMakeBorder(image, *padding, cv2.BORDER_CONSTANT, value=self.pad_value)

        # Apply horizontal flip
        image, boxes, landmarks = horizontal_flip(image, boxes, landmarks)

        # Get the dimensions of the image
        height, width, _ = image.shape

        # Resize image and apply input format (BGR subtract mean or RGB raw 0-255)
        image = resize_subtract_mean(image, (self.target_h, self.target_w), self.bgr_mean, input_format=self.input_format)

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
