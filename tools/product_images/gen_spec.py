# -*- coding: utf-8 -*-
"""按「款式」规划商品实物图库：产出出图清单 _img_spec.json。

思路：数据集里商品上万、可达也有几千，逐件出图不现实；于是把商品按款式归到
60 个左右的「桶」（马克杯 / 购物袋 / 耳环 …），每桶出 1~4 张不同配色的白底
商品图，做成一张「代理图库」，同款共用。映射（谁用哪张）由 _fix_images.py 生成。

输出:
  _img_spec.json : [{id, file, bucket, desc, prompt}] —— 交给出图工具逐张生成
"""
import os, json, collections
import pandas as pd

from bucket_tables import BUCKETS, FALLBACK, bucket_of

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)


# 桶名 -> ASCII 文件名 slug（避免中文文件名带来的 URL 编码问题）
SLUG = {
    '茶烛台': 'tealight', '蜡烛': 'candle', '热水袋': 'hotwaterbag', '马克杯': 'mug',
    '杯碟套装': 'teaset', '蛋杯': 'eggcup', '酒杯': 'glassware', '午餐袋': 'lunchbag',
    '午餐盒': 'lunchbox', '夏洛特包': 'handbag', '购物袋': 'totebag', '收纳袋': 'basket',
    '钱包': 'purse', '丝带': 'ribbon', '包装纸': 'wrapping', '贺卡': 'greetingcard',
    '纸链彩旗': 'bunting', '花环': 'wreath', '纸巾餐巾': 'napkin', '门垫地垫': 'doormat',
    '桌垫': 'placemat', '项链': 'necklace', '耳环': 'earring', '手链': 'bracelet',
    '发饰': 'hairaccessory', '挂饰配饰': 'charm', '挂钟': 'clock', '夜灯': 'nightlight',
    '灯串': 'fairyLights', '灯具': 'lamp', '相框': 'frame', '铁盒': 'tinbox',
    '饰品盒': 'trinketbox', '果酱罐': 'jar', '存钱罐': 'piggybank', '蛋糕架': 'cakestand',
    '盘碗餐具': 'tableware', '烘焙': 'baking', '围裙': 'apron', '布艺抱枕': 'cushion',
    '人造花': 'flowers', '园艺浇水': 'wateringcan', '厨房秤': 'scale', '杂货工具': 'utensil',
    '沐浴皂碟': 'bath', '门牌标牌': 'wallsign', '拉手把手': 'knob', '书签文具': 'stationery',
    '玩具玩偶': 'plush', '磁铁贴纸': 'magnet', '圣诞树': 'xmastree', '圣诞装饰': 'xmasdeco',
    '复活节': 'easter', '香薰': 'aroma', '藤编饰品': 'wicker', '礼盒': 'giftset',
    '黑板': 'chalkboard', '家具': 'furniture', '摆件': 'ornament', '相机玩具': 'cameratoy',
    '通用': 'generic',
}

# 桶里商品越多 -> 出图张数越多（配色更丰富，避免同一页反复撞图）
SIZE_TO_VARIANTS = [(25, 4), (15, 3), (8, 2)]

# 少数桶在「同一页推荐流」里反复出现（如某用户首页 7 件都是餐具），
# 按商品数算出的 3 张变体不够，会连出好几张一模一样的图；这里显式加量。
HOT_VARIANTS = {
    '盘碗餐具': 7,   # 单页最多同桶 7 件
    '午餐袋': 4,     # 单页最多 4 件
    '夏洛特包': 3,
    '拉手把手': 3,
    '马克杯': 3,
    '耳环': 4,
    '手链': 3,
    '通用': 3,
}

# 出图提示词模板：统一白底电商商品图风格，方便和页面白色卡片融合
PROMPT = ('{desc}, professional e-commerce product photo, centred on a clean pure white '
          'seamless background, soft even studio lighting, subtle soft shadow, sharp focus, '
          'square composition, no text, no watermark, no people, no logo.')


def n_variants(size):
    for th, n in SIZE_TO_VARIANTS:
        if size >= th:
            return min(n, 4)
    return 1


def main():
    df = pd.read_csv(os.path.join(ROOT, 'date/raw/products.csv'),
                     encoding='utf-8').fillna('')
    df['StockCode'] = df['StockCode'].astype(str)
    reach_path = os.path.join(HERE, '_reachable.json')
    reach = set(json.load(open(reach_path, encoding='utf-8')))

    # 唯一品名 -> 桶（同款商品只算一次，决定每桶出几张）
    names = {}
    unhit = []
    for code in sorted(reach):
        nm = df.loc[df['StockCode'] == code, 'Chinese_Description']
        if len(nm) == 0 or not str(nm.iloc[0]).strip():
            unhit.append(code)
            continue
        nm = str(nm.iloc[0]).strip()
        names[nm] = bucket_of(nm)

    orphan = sorted(n for n, b in names.items() if b == FALLBACK[0])
    print('可达 code: %d | 其中查不到中文名: %d | 唯一品名: %d'
          % (len(reach), len(unhit), len(names)))
    print('未分到具体款式（落通用）的品名: %d' % len(orphan))
    for n in orphan:
        print('   通用:', n)
    print()

    size = collections.Counter(names.values())
    spec = []
    for key, kws, base, mods in BUCKETS + [FALLBACK]:
        if key in HOT_VARIANTS:
            n = HOT_VARIANTS[key]
        elif key == FALLBACK[0]:
            n = 1
        else:
            n = n_variants(size.get(key, 0))
        for i in range(n):
            mod = mods[i] if i < len(mods) else ''
            assert mod or i == 0, '桶 %s 缺第 %d 个变体描述，请补 mods' % (key, i + 1)
            desc = (mod + ' ' + base).strip()
            fid = 'p_%s_%02d' % (SLUG.get(key, 'x'), i + 1)
            spec.append({'id': fid, 'file': fid + '.png', 'bucket': key,
                         'desc': desc, 'prompt': PROMPT.format(desc=desc)})

    json.dump(spec, open(os.path.join(HERE, '_img_spec.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print('图库总张数:', len(spec))
    alloc = collections.Counter(s['bucket'] for s in spec)
    for k, v in alloc.most_common():
        print('  %-10s %d 张' % (k, v))
    print()
    print('下一步：逐张出图后运行 _post_images.py 做去水印裁切，'
          '再运行 _fix_images.py 生成 data/product_images.json')


if __name__ == '__main__':
    main()
