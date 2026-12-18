# -*- coding: utf-8 -*-
# DeepSeek-V4.1-Flash 视觉预处理 + span 生成（给 QEngine DSV4 引擎用）
# 移植自官方 inference/image_processor.py（权威），算法：min_pixels 上采样 → 14 对齐 →
# 1024-token 预算收缩（解析解 solve_resize_ratio）→ 灰边 letterbox → /255 → (x-0.5)/0.5 → bf16 → patchify。
# span 布局：[IMAGE_START] + ([IMAGE]*n_w + [IMAGE_NEW_LINE])*n_h + [IMAGE_END]，每位置 token id = image_token_id。
# 依赖：Pillow、numpy、torch（bf16）。
import io
import math

import numpy as np
from PIL import Image, ImageOps

# token 类型（官方 image_processor.py 同款）
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)

# DeepSeek-V4.1-Flash-1214 的视觉几何（官方 config + vision.json）
PATCH = 14            # vision.patch_size
MERGE = 3             # vision.downsample_ratio（3×3 pixel-unshuffle）
MAX_TOKENS = 1024     # vision.max_image_tokens
MIN_PIXELS = 295936   # vision.min_pixels = 544²
IMAGE_TOKEN_ID = 129264
ROPE_THETA = 10000.0  # vision.rope_theta
MAX_WH_RATIO = None   # 1214 不做宽高比裁剪（V4-Flash-Vision-Exp 老模型才是 8）


def num_image_tokens(n_llm_h, n_llm_w):
    """一张图在 prompt 里占的 token 数：n_h*(n_w+1)+2。"""
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_h, best_w, patch=PATCH, merge=MERGE):
    """aligner 从 patch 网格产出的 token 网格。"""
    return math.ceil((best_h // patch) / merge), math.ceil((best_w // patch) / merge)


def solve_resize_ratio(height, width, patch=PATCH, merge=MERGE, max_n_token=MAX_TOKENS):
    """保持宽高比的最大像素尺寸，使 token 网格装进 max_n_token（官方解析解）。"""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch * merge
    if max_w_float < 1.0:  # 极扁：坍缩成单列
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # 极长：坍缩成单行
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch) * patch, math.floor(width * beta / patch) * patch


def safe_resize(height, width, best_h, best_w, patch=PATCH, merge=MERGE, max_n_token=MAX_TOKENS):
    """缩到图片最多花 max_n_token 个 LLM token。"""
    n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, merge)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_h, best_w = solve_resize_ratio(height, width, patch, merge, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, merge)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_h, best_w


def plan_image_grid(width, height):
    """给定原图尺寸的 resize 计划（纯函数）。-> (n_llm_h, n_llm_w, best_h, best_w)"""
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
    """span 的 token 类型序列（reading order，每行一个 IMAGE_NEW_LINE）。"""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return types


def _f32_to_bf16(x):
    """float32 -> bfloat16（round-to-nearest-even），返回 uint16 视图。纯 numpy，无 torch 依赖。"""
    u = x.astype(np.float32).view(np.uint32)
    # RNE：加 0x7FFF + (bit16)，再取高 16 位
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def load_image(data):
    """图像字节 -> (patches [N,3,14,14] uint16 bf16 视图, n_vit_h, n_vit_w, n_llm_h, n_llm_w)。官方 load_image 移植（纯 numpy）。"""
    with Image.open(io.BytesIO(data)) as source:
        image = source.convert("RGB")
    n_llm_h, n_llm_w, best_h, best_w = plan_image_grid(image.width, image.height)
    n_vit_h, n_vit_w = best_h // PATCH, best_w // PATCH
    if MAX_WH_RATIO is not None and image.width >= MAX_WH_RATIO * image.height:
        image = image.resize((best_w, best_h))
    else:
        image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))  # 灰边 letterbox，不拉伸
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0   # [3,H,W]
    x = (x - 0.5) / 0.5                                                  # [-1,1]
    xb = _f32_to_bf16(x)                                                 # bf16 uint16 [3,H,W]
    # patchify：[3, n_vit_h*14, n_vit_w*14] -> [n_vit_h*n_vit_w, 3, 14, 14]（官方 reshape/permute 同序）
    xb = xb.reshape(3, n_vit_h, PATCH, n_vit_w, PATCH)
    xb = xb.transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, PATCH, PATCH)
    return xb, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def expand_prompt(ids, pictures):
    """把 ids 里每个 image_token_id 占位符展开成对应图片的 span。
    ids: prompt 的 token id 列表（每图恰好 1 个占位符）；pictures: 图像字节列表（prompt 顺序）。
    -> (新 ids, image_inputs)；image_inputs = [(start, patches, n_vit_h, n_vit_w, types), ...]"""
    marks = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
    if len(marks) != len(pictures):
        raise ValueError(f"{len(marks)} 个 image 占位符但 {len(pictures)} 张图")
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