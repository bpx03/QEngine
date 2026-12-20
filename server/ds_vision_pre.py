# -*- coding: utf-8 -*-
# [dsv4-vision] DeepSeek-V4.1-Flash vision preprocessing + span generation (for the QEngine DSV4 engine).
# Ported from the official inference/image_processor.py (authoritative): min_pixels upsampling -> 14-alignment ->
# 1024-token budget shrink (the analytic solve_resize_ratio) -> gray letterbox -> /255 -> (x-0.5)/0.5 -> bf16 ->
# patchify. Span layout: [IMAGE_START] + ([IMAGE]*n_w + [IMAGE_NEW_LINE])*n_h + [IMAGE_END], every position's token
# id = image_token_id. Dependencies: Pillow, numpy (pure numpy + Pillow, no torch: the bf16 rounding is arithmetic).
import io
import math

import numpy as np
from PIL import Image, ImageOps

# token types (as in the official image_processor.py)
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)

# DeepSeek-V4.1-Flash-1214 vision geometry (official config + vision.json)
PATCH = 14            # vision.patch_size
MERGE = 3             # vision.downsample_ratio (3x3 pixel-unshuffle)
MAX_TOKENS = 1024     # vision.max_image_tokens
MIN_PIXELS = 295936   # vision.min_pixels = 544^2
IMAGE_TOKEN_ID = 129264
ROPE_THETA = 10000.0  # vision.rope_theta
MAX_WH_RATIO = None   # 1214 does no aspect-ratio crop (the old V4-Flash-Vision-Exp model did: 8)


def num_image_tokens(n_llm_h, n_llm_w):
    """Tokens one picture takes in the prompt: n_h*(n_w+1)+2."""
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_h, best_w, patch=PATCH, merge=MERGE):
    """The token grid the aligner produces from the patch grid."""
    return math.ceil((best_h // patch) / merge), math.ceil((best_w // patch) / merge)


def solve_resize_ratio(height, width, patch=PATCH, merge=MERGE, max_n_token=MAX_TOKENS):
    """The largest aspect-preserving pixel size whose token grid fits max_n_token (the official analytic solution)."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch * merge
    if max_w_float < 1.0:  # extremely flat: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # extremely tall: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch) * patch, math.floor(width * beta / patch) * patch


def safe_resize(height, width, best_h, best_w, patch=PATCH, merge=MERGE, max_n_token=MAX_TOKENS):
    """Shrink so the picture costs at most max_n_token LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, merge)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_h, best_w = solve_resize_ratio(height, width, patch, merge, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, merge)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_h, best_w


def plan_image_grid(width, height):
    """The resize plan for an original picture size (pure function). -> (n_llm_h, n_llm_w, best_h, best_w)"""
    if MAX_WH_RATIO is not None and width > height * MAX_WH_RATIO:
        width = height * MAX_WH_RATIO
    if 0 < width * height < MIN_PIXELS:
        ratio = (MIN_PIXELS / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_w = math.ceil(width / PATCH) * PATCH
    best_h = math.ceil(height / PATCH) * PATCH
    return safe_resize(height, width, best_h, best_w)


def image_token_types(n_llm_h, n_llm_w):
    """The span's token-type sequence (reading order, one IMAGE_NEW_LINE per row)."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return types


def _f32_to_bf16(x):
    """float32 -> bfloat16 (round-to-nearest-even), returned as a uint16 view. Pure numpy, no torch."""
    u = x.astype(np.float32).view(np.uint32)
    # RNE: add 0x7FFF + (bit16), then take the high 16 bits
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def load_image(data):
    """Image bytes -> (patches [N,3,14,14] uint16 bf16 view, n_vit_h, n_vit_w, n_llm_h, n_llm_w). A port of the
    official load_image (pure numpy)."""
    with Image.open(io.BytesIO(data)) as source:
        image = source.convert("RGB")
    n_llm_h, n_llm_w, best_h, best_w = plan_image_grid(image.width, image.height)
    n_vit_h, n_vit_w = best_h // PATCH, best_w // PATCH
    if MAX_WH_RATIO is not None and image.width >= MAX_WH_RATIO * image.height:
        image = image.resize((best_w, best_h))
    else:
        image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))  # gray letterbox, no stretch
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0   # [3,H,W]
    x = (x - 0.5) / 0.5                                                  # [-1,1]
    xb = _f32_to_bf16(x)                                                 # bf16 uint16 [3,H,W]
    # patchify: [3, n_vit_h*14, n_vit_w*14] -> [n_vit_h*n_vit_w, 3, 14, 14] (the official reshape/permute order)
    xb = xb.reshape(3, n_vit_h, PATCH, n_vit_w, PATCH)
    xb = xb.transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, PATCH, PATCH)
    return xb, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def expand_prompt(ids, pictures):
    """Expand every image_token_id placeholder in ids into its picture's span.
    ids: the prompt's token id list (exactly one placeholder per picture); pictures: image bytes (prompt order).
    -> (new ids, image_inputs); image_inputs = [(start, patches, n_vit_h, n_vit_w, types), ...]"""
    marks = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
    if len(marks) != len(pictures):
        raise ValueError(f"{len(marks)} image placeholders but {len(pictures)} pictures")
    out, image_inputs = [], []
    last = 0
    for pos, data in zip(marks, pictures):
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(data)
        types = image_token_types(n_llm_h, n_llm_w)
        image_inputs.append((len(out), patches, n_vit_h, n_vit_w, types))
        out += ids[last:pos]
        out += [IMAGE_TOKEN_ID] * len(types)
        last = pos + 1
    out += ids[last:]
    return out, image_inputs


def image_mm(images, ids):
    """[dsv4-vision] the DSV4 image input of a prompt (the engine's dsv4_add_image contract): images = the request's
    raw image bytes (prompt order), ids = the prompt's tokens (one <｜deepseek_image｜> placeholder each, id 129264)
    -> (mm, new_ids). Every placeholder becomes its image's span (image_start + n_h rows of n_w image tokens + n_h
    newlines + image_end, every position the same id, n_h*(n_w+1)+2 tokens); mm = [(start, w, h, rgb), ...] with
    start = the image_start row's position in new_ids, w/h the 14-aligned picture size (the official load_image's
    plan, gray letterbox) and rgb = w*h*3 row-major bytes (the engine's ViT patchifies and normalises)."""
    import io

    from PIL import Image, ImageOps
    marks = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
    if len(marks) != len(images):
        raise ValueError(f"{len(marks)} image placeholders but {len(images)} images")
    out, mm, last = [], [], 0
    for pos, data in zip(marks, images):
        with Image.open(io.BytesIO(data)) as source:
            img = source.convert("RGB")
        n_h, n_w, best_h, best_w = plan_image_grid(img.width, img.height)
        img = ImageOps.pad(img, (best_w, best_h), color=(127, 127, 127))  # gray letterbox, no stretch (as load_image)
        out += ids[last:pos]
        mm.append((len(out), best_w, best_h, img.tobytes()))
        out += [IMAGE_TOKEN_ID] * num_image_tokens(n_h, n_w)
        last = pos + 1
    out += ids[last:]
    return mm, out
