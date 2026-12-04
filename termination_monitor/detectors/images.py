"""Image helpers without JAX (openpi's resize_with_pad, reimplemented with PIL bilinear; the VFE wrapper uses
openpi's own)."""
import numpy as np
from PIL import Image


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize keeping the aspect ratio, then pad with zeros (centered) to height x width. HxWx3 uint8."""
    h, w = img.shape[:2]
    if (h, w) == (height, width):
        return img
    r = max(w / width, h / height)
    nh, nw = int(h / r), int(w / r)
    im = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.zeros((height, width, 3), np.uint8)
    y, x = (height - nh) // 2, (width - nw) // 2
    out[y:y + nh, x:x + nw] = im
    return out
