# -*- coding: utf-8 -*-
"""把商品图的灰底归一成纯白，让整页卡片看起来一致。

做法（保守，不动商品主体）：
  1. 取四角中位数当作背景色 bg；
  2. 只对「亮度接近背景」的像素做提亮（按亮度平滑加权），
     深色/彩色像素权重为 0，完全保持原样；
  3. 提亮倍数按 bg 归一到 255，并限幅 1.40 避免过曝。
原图先备份到 _bak_products/，可随时回退。
"""
import os, glob, shutil
import numpy as np
from PIL import Image

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)

DST = os.path.join(ROOT, 'static', 'products')
BAK = os.path.join(ROOT, '_work', '_bak_products')

K = 16            # 取样角块边长
WHITE_ENOUGH = 246  # 背景已够白就跳过
LO = 175          # 低于此亮度完全不动
MAX_GAIN = 1.40   # 提亮倍数上限


def corner_median(im):
    k = K
    return np.median(np.concatenate([
        im[:k, :k].reshape(-1, 3), im[:k, -k:].reshape(-1, 3),
        im[-k:, :k].reshape(-1, 3), im[-k:, -k:].reshape(-1, 3)]), axis=0)


def whiten(im):
    """im: float array HxWx3 (0-255)。返回白化后的 float array。"""
    bg = corner_median(im)
    if bg.min() >= WHITE_ENOUGH:
        return None                       # 背景已是白的
    scale = np.minimum(255.0 / np.maximum(bg, 1.0), MAX_GAIN)
    bg_lum = float(bg.mean())
    lum = im.mean(axis=2)
    w = np.clip((lum - LO) / max(bg_lum - LO, 1.0), 0.0, 1.0)
    w = (w ** 0.8)[..., None]             # 稍微提前起效，过渡更自然
    lifted = np.clip(im * scale, 0, 255)
    return im * (1 - w) + lifted * w


def main():
    os.makedirs(BAK, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DST, '*.jpg')))
    changed = []
    for p in files:
        name = os.path.basename(p)
        im = np.asarray(Image.open(p).convert('RGB')).astype(float)
        out = whiten(im)
        if out is None:
            continue
        bak = os.path.join(BAK, name)
        if not os.path.exists(bak):       # 只备份第一次，保证可回退到原图
            shutil.copy2(p, bak)
        Image.fromarray(out.round().astype(np.uint8)).save(
            p, 'JPEG', quality=88, optimize=True)
        changed.append((name, corner_median(im).min(),
                        corner_median(out).min()))

    print('处理 %d 张（其余背景本就纯白，未改动）' % len(changed))
    for n, a, b in changed:
        print('  %-24s 角部最暗 %3.0f -> %3.0f' % (n, a, b))


if __name__ == '__main__':
    main()
