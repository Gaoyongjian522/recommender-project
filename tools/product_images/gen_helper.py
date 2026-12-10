# -*- coding: utf-8 -*-
"""图库生成辅助：准备输出目录 / 回收生成的图片 / 补出缺失清单。
用法:
  python _gen_helper.py prep          准备 _gen/<id> 输出目录，并写 _spec_list.txt
  python _gen_helper.py collect       把 _gen/<id>/*.png 归位到 static/products/<id>.png
  python _gen_helper.py missing       列出还没生成的图片 id
"""
import json, os, sys, shutil, glob

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)

SPEC = os.path.join(HERE, '_img_spec.json')
GEN = os.path.join(ROOT, '_work', '_gen')
DST = os.path.join(ROOT, 'static', 'products')

spec = json.load(open(SPEC, encoding='utf-8'))
cmd = sys.argv[1] if len(sys.argv) > 1 else 'missing'

if cmd == 'prep':
    os.makedirs(GEN, exist_ok=True)
    for s in spec:
        s['out'] = os.path.join(GEN, s['id'])
    json.dump(spec, open(SPEC, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    open(os.path.join(ROOT, '_spec_list.txt'), 'w', encoding='utf-8').write(
        '\n'.join('%3d %-22s %s' % (i + 1, s['id'], s['desc']) for i, s in enumerate(spec)))
    print('prep ok, total', len(spec))
    for i in range(0, len(spec), 10):
        grp = spec[i:i + 10]
        print('\n=== batch %d (%s ~ %s) ===' % (i // 10 + 1, grp[0]['id'], grp[-1]['id']))
        for s in grp:
            print('OUT  %s' % os.path.join(GEN, s['id']))
            print('PT   %s' % s['prompt'])

elif cmd == 'collect':
    # 出图工具会把多张图都堆到同一个目录，靠「文件名前缀 = 商品描述前 30 字符」来精确对应
    os.makedirs(DST, exist_ok=True)
    import re

    def san(s):
        return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')

    prefixes = {}
    for s in spec:
        for L in (30, 25, 20, 15):
            p = san(s['desc'])[:L]
            if p and p not in prefixes:
                prefixes[p] = s['file']
                break
    # 短描述（不足 30 字符）也要能对上：把所有长度都登记为候选
    for s in spec:
        full = san(s['desc'])
        for L in range(10, min(len(full), 30) + 1):
            prefixes.setdefault(full[:L], s['file'])
    keys_by_len = sorted(prefixes, key=len, reverse=True)

    pool = glob.glob(os.path.join(GEN, '**', '*.png'), recursive=True)
    used, unmatched = {}, []
    for p in pool:
        base = os.path.splitext(os.path.basename(p))[0]
        hit = next((prefixes[k] for k in keys_by_len if base.startswith(k)), None)
        if hit:
            if hit in used:
                unmatched.append((os.path.basename(p), 'duplicate of ' + hit))
                continue
            shutil.copy2(p, os.path.join(DST, hit))
            used[hit] = os.path.basename(p)
        else:
            unmatched.append((os.path.basename(p), 'no match'))
    print('归位 %d 张' % len(used))
    print('缺失 %d 张' % (len(spec) - len(used)))
    if unmatched:
        print('未能对应的文件 %d 个:' % len(unmatched))
        for b, r in unmatched:
            print('   ', r, '|', b)

elif cmd == 'missing':
    miss = [s['id'] for s in spec
            if not glob.glob(os.path.join(GEN, s['id'], '*.png'))
            and not os.path.isfile(os.path.join(DST, s['file']))]
    print('已完成 %d / %d' % (len(spec) - len(miss), len(spec)))
    for i in miss:
        print(' ', i)
