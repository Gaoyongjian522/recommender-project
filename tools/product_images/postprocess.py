# -*- coding: utf-8 -*-
"""从 _gen 里的原始 1024 图重新做后处理（幂等、一次成型）。

步骤：匹配原始图 -> 居中裁 11.7% 去水印 -> 缩到 512 -> 存 JPG -> 同步映射表。
"""
import os, re, json, glob
from PIL import Image

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)

GEN = os.path.join(ROOT, '_work', '_gen')
DST = os.path.join(ROOT, 'static', 'products')
SPEC = os.path.join(HERE, '_img_spec.json')
MAP = os.path.join(HERE, '_img_map.json')

MARGIN_RATIO = 0.117
OUT_SIZE = 512

spec = json.load(open(SPEC, encoding='utf-8'))


def san(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')


# 1) 清空目标目录里旧的 p_*.png / p_*.jpg（保留其它无关文件）
for p in glob.glob(os.path.join(DST, 'p_*')):
    os.remove(p)

# 2) 建前缀表 -> 原始文件
raw = glob.glob(os.path.join(GEN, '**', '*.png'), recursive=True)
prefixes = {}
for s in spec:
    full = san(s['desc'])
    for L in range(12, min(len(full), 30) + 1):
        prefixes.setdefault(full[:L], s['id'])
keys = sorted(prefixes, key=len, reverse=True)

found = {}
for p in raw:
    base = os.path.splitext(os.path.basename(p))[0]
    sid = next((prefixes[k] for k in keys if base.startswith(k)), None)
    if sid and sid not in found:
        found[sid] = p

print('原始图匹配到 %d / %d' % (len(found), len(spec)))
missing = [s['id'] for s in spec if s['id'] not in found]
if missing:
    print('未匹配:', missing)

# 3) 处理
ok, bad = 0, []
for s in spec:
    src = found.get(s['id'])
    if not src:
        bad.append((s['id'], 'no raw')); continue
    im = Image.open(src).convert('RGB')
    if im.size != (1024, 1024):
        bad.append((s['id'], 'raw size %s' % (im.size,))); continue
    m = int(round(1024 * MARGIN_RATIO))
    out = im.crop((m, m, 1024 - m, 1024 - m)).resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
    s['file'] = os.path.splitext(s['file'])[0] + '.jpg'
    out.save(os.path.join(DST, s['file']), 'JPEG', quality=88, optimize=True)
    ok += 1

print('生成 %d 张，异常 %d %s' % (ok, len(bad), bad[:5]))

# 4) 落盘 spec + 同步 map
json.dump(spec, open(SPEC, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
mapping = json.load(open(MAP, encoding='utf-8'))
json.dump({c: os.path.splitext(os.path.basename(f))[0] + '.jpg' for c, f in mapping.items()},
          open(MAP, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# 5) 校验
jpgs = sorted(glob.glob(os.path.join(DST, '*.jpg')))
sizes = {Image.open(p).size for p in jpgs}
print('目录 jpg %d 张，尺寸集合 %s' % (len(jpgs), sizes))
print('总体积 %.2f MB' % (sum(os.path.getsize(p) for p in jpgs) / 1024 / 1024))
print('映射商品数:', len(json.load(open(MAP, encoding='utf-8'))))
