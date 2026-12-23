"""Map retina masks back to the original camera image."""
import cv2
import numpy as np


def restore_mask(tensor, view_shape, image_shape, matrix):
    mask = tensor.cpu().numpy().astype(np.uint8)
    if mask.shape != view_shape[:2]:
        raise ValueError("Unexpected mask resolution")
    if matrix is None:
        return mask
    return cv2.warpAffine(
        mask, matrix, (image_shape[1], image_shape[0]),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
