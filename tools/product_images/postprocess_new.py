# -*- coding: utf-8 -*-
"""增量后处理：把 _gen2 里新出的图去水印、缩到 512、存进图库。

只补「图库里还没有」的变体，不动已有的图（与 _post_images.py 的全量重建区分开）。
步骤与会话前一致：匹配原始图 -> 居中裁 11.7%（去掉右下角水印带）-> 缩 512 -> 存 JPG。
"""
import os, re, json, glob
from PIL import Image

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)

GEN = os.path.join(ROOT, '_work', '_gen2')
DST = os.path.join(ROOT, 'static', 'products')
SPEC = os.path.join(HERE, '_img_spec.json')

MARGIN_RATIO = 0.117
OUT_SIZE = 512


def san(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')


def main():
    spec = json.load(open(SPEC, encoding='utf-8'))
    on_disk = set(os.listdir(DST))
    todo = [s for s in spec
            if os.path.splitext(s['file'])[0] + '.jpg' not in on_disk]
    print('图库应有 %d 张 | 待补 %d 张' % (len(spec), len(todo)))
    if not todo:
        return

    # 前缀 -> spec id（提示词开头唯一，用来把原始图认回来）
    prefixes = {}
    for s in todo:
        full = san(s['desc'])
        for L in range(12, min(len(full), 30) + 1):
            prefixes.setdefault(full[:L], s['id'])
    keys = sorted(prefixes, key=len, reverse=True)

    raw = glob.glob(os.path.join(GEN, '**', '*.png'), recursive=True)
    found = {}
    for p in raw:
        base = os.path.splitext(os.path.basename(p))[0]
        sid = next((prefixes[k] for k in keys if base.startswith(k)), None)
        if sid and sid not in found:
            found[sid] = p

    print('原始图匹配到 %d / %d' % (len(found), len(todo)))
    miss = [s['id'] for s in todo if s['id'] not in found]
    if miss:
        print('未匹配:', miss)

    ok, bad = 0, []
    for s in todo:
        src = found.get(s['id'])
        if not src:
            bad.append((s['id'], 'no raw'))
            continue
        im = Image.open(src).convert('RGB')
        if im.size != (1024, 1024):
            bad.append((s['id'], 'raw size %s' % (im.size,)))
            continue
        m = int(round(1024 * MARGIN_RATIO))
        out = im.crop((m, m, 1024 - m, 1024 - m)).resize((OUT_SIZE, OUT_SIZE),
                                                         Image.LANCZOS)
        out.save(os.path.join(DST, s['id'] + '.jpg'), 'JPEG',
                 quality=88, optimize=True)
        ok += 1

    print('生成 %d 张 | 异常 %d %s' % (ok, len(bad), bad[:5]))

    jpgs = sorted(glob.glob(os.path.join(DST, '*.jpg')))
    sizes = {Image.open(p).size for p in jpgs}
    print('图库 jpg %d 张 | 尺寸集合 %s | 体积 %.2f MB'
          % (len(jpgs), sizes, sum(os.path.getsize(p) for p in jpgs) / 1024 / 1024))


if __name__ == '__main__':
    main()
