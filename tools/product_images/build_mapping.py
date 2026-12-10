# -*- coding: utf-8 -*-
"""补齐商品配图覆盖率。

背景：_bucket.py 只给「商品表里查得到中文名」的可达商品建了映射（640 条），
于是推荐流里那些「有购买人数、但全库都查不到名字」的真实商品码（如 20675、
84997A）拿不到图，页面回退成标签 emoji。

本脚本重建 data/product_images.json，做到：
  1) by_code  覆盖 CF 商品全集 + 商品表全集（剔除邮费/手续费类码）；
     无中文名的码用「同形近邻码」继承类目（20675 -> 20676 厨房用品）。
  2) by_category 覆盖全部 23 个类目（含工具/宠物用品等长尾类目）。
  3) fallback  最后的通用图，保证数字型商品码永远有图。
"""
import os, re, json, collections
import pandas as pd

ROOT = r'D:\recommender_project'
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)

SPEC = os.path.join(HERE, '_img_spec.json')          # 图库规格（含桶名与文件名）
OUT = os.path.join(ROOT, 'data', 'product_images.json')

# 与 _bucket.py 保持一致的关键词分桶表
from bucket_tables import BUCKETS, FALLBACK, bucket_of  # noqa: E402

# 长尾类目的人工指定（商品数极少、统计无法给出有意义的主桶）
CAT_OVERRIDE = {
    '宠物用品': 'p_tinbox_01.jpg',
    '办公用品': 'p_stationery_01.jpg',
    '工具':     'p_utensil_01.jpg',
    '花园用品': 'p_wateringcan_01.jpg',
    '浴室用品': 'p_bath_01.jpg',
    '洗浴用品': 'p_jar_01.jpg',
    '配饰':     'p_purse_01.jpg',
    '婴儿用品': 'p_plush_01.jpg',
    '类别':     'p_generic_01.jpg',
    '未标注':   'p_generic_01.jpg',
}

try:
    from config.settings import NON_PRODUCT_CODES
except Exception:
    NON_PRODUCT_CODES = {"POST", "POSTAGE", "DOT", "M", "C2", "PADS",
                         "BANK CHARGES", "AMAZON FEE", "CRUK", "D"}

PROD_SHAPE = re.compile(r'^\d{5}[A-Z]{0,2}$')      # 数据集里真实商品码的形状


def stable_pick(lst, code):
    """同桶内按 code 稳定选一张，避免相邻商品撞图。"""
    h = 0
    for ch in code:
        h = (h * 131 + ord(ch)) & 0x7FFFFFFF
    return lst[h % len(lst)]


def collect_pages():
    """把 Web 上「会同屏出现的一批商品」收集成页，用于按页去重。

    返回 (pages, n_primary)。前 n_primary 页是**主界面**——登录后的推荐流、用户页、
    首页样本，权重高；之后是商品详情页的两版相似列表，数量多、彼此高度重叠，
    只给低权重，避免它们把主界面的去重效果稀释掉。
    """
    from recommender.cf_engine import CFEngine
    from recommender.feed_engine import FeedEngine

    engine = CFEngine.load()
    feed = FeedEngine(engine)
    demo_uids = [16272, 14288, 12732]

    primary, feed_codes = [], set()
    for uid in demo_uids:
        for pg in range(1, 200):
            data = feed.page(uid, pg)
            items = [str(x["code"]) for x in data["items"]]
            if not items:
                break
            primary.append(items)
            feed_codes.update(items)
            if not data.get("has_more"):
                break

    # 用户详情页「近期购买（部分）」
    mat = engine.user_item
    for uid in demo_uids:
        if uid not in engine.user_index:
            continue
        row = mat[engine.user_index[uid]].toarray().ravel() > 0
        codes = [str(c) for c in engine.unique_items[row][:8]]
        if codes:
            primary.append(codes)

    # 首页「样本商品」卡片
    stats_path = os.path.join(ROOT, 'model', 'analysis_stats.json')
    if os.path.exists(stats_path):
        stats = json.load(open(stats_path, encoding='utf-8'))
        samples = [str(p['code']) for p in stats.get('samples', {}).get('products', [])]
        if samples:
            primary.append(samples)

    # 商品详情页：主商品大图 + 两版 Top-8 相似列表（同屏出现，一起参与去重）
    secondary = []
    for code in sorted(feed_codes):
        if code not in engine.item_index:
            continue
        for pen in (False, True):
            sim = engine.similar_items(code, k=8, penalized=pen)
            if sim:
                secondary.append([code] + [str(c) for c, _ in sim])

    return primary + secondary, len(primary)


PRIMARY_WEIGHT = 60     # 主界面重复 1 处 = 商品详情页重复 60 处
# 名称里的颜色和配图对不上，比「同一页撞一张图」更显眼（画面里会直接读出错配），
# 所以惩罚要压过权重：400 相当于宁可让主界面同一页多出 ~6 处重复。
SEM_PENALTY = 400

# 中文颜色词 -> 出图描述里的英文颜色词。名称点名了颜色时，尽量别配错色。
COLOR_WORDS = [
    ('黑', 'black'), ('白', 'white'), ('象牙', 'ivory'), ('米白', 'cream'),
    ('红', 'red'), ('粉', 'pink'), ('绿', 'green'), ('蓝', 'blue'),
    ('黄', 'yellow'), ('紫', 'purple'), ('金', 'gold'), ('银', 'silver'),
    ('橙', 'orange'), ('透明', 'clear'), ('灰', 'grey'),
]

# 含颜色字、但本身不是颜色的词（金属/闪粉…），先剔掉再判色，避免误判
NON_COLOR_WORDS = ['金属', '闪粉', '金粉', '水粉', '花粉', '奶粉', '面粉',
                   '彩粉', '五谷', '白开水']


def wanted_colors(name):
    """从中文品名里抽出被点到的颜色（英文词集合）。"""
    text = name or ''
    for w in NON_COLOR_WORDS:
        text = text.replace(w, '')
    return {en for cn, en in COLOR_WORDS if cn in text}


def color_aware_pick(lst, code, name, desc_of):
    """同桶里优先挑「颜色和品名对得上」的那张，对不上再按 code 轮转。"""
    want = wanted_colors(name)
    if want:
        hit = [f for f in lst if any(w in desc_of.get(f, '').lower() for w in want)]
        if hit:
            lst = hit
    return stable_pick(lst, code)


def spread_by_page(code_bucket, by_code, pool, passes=20, names=None):
    """加权坐标下降：把商品的图换成「本页还没用过」的变体，主界面优先。

    两层目标：
      1) 同一页里同款商品尽量用不同变体（主界面权重远高于商品详情页）；
      2) 品名点了颜色时，别配成别的颜色（软约束，拗不过去才让步）。
    返回优化前的主界面重复数，便于回归观察。
    """
    names = names or {}
    pages, n_primary = collect_pages()
    assign = {c: v["file"] for c, v in by_code.items()}
    weight = [PRIMARY_WEIGHT] * n_primary + [1] * (len(pages) - n_primary)

    desc_of = {
        os.path.splitext(s['file'])[0] + '.jpg': s['desc']
        for s in json.load(open(SPEC, encoding='utf-8'))
    }

    def mismatched(code, f):
        """品名点了颜色、而配图描述里没有该颜色 -> 算不匹配。"""
        want = wanted_colors(names.get(code, ''))
        if not want:
            return False
        d = desc_of.get(f, '').lower()
        return not any(w in d for w in want)

    code_pages = collections.defaultdict(list)
    for i, page in enumerate(pages):
        for code in set(page):
            code_pages[code].append(i)
    counts = [collections.Counter(assign.get(c) for c in page) for page in pages]

    def pair_dup(a, b):
        return (a - 1 if a > 1 else 0) + (b - 1 if b > 1 else 0)

    def dup_of(idx=None):
        rng = range(len(pages)) if idx is None else idx
        return sum(sum(v - 1 for v in counts[i].values() if v > 1) for i in rng)

    cur_mismatch = sum(1 for c, f in assign.items() if mismatched(c, f))
    before = (dup_of(range(n_primary)), dup_of(), cur_mismatch)
    for _ in range(passes):
        moved = 0
        for page in pages:
            for code in page:
                cands = pool.get(code_bucket.get(code, FALLBACK[0])) or []
                if len(cands) < 2:
                    continue
                cur = assign.get(code)
                if cur is None:
                    continue
                aff = code_pages.get(code, [])
                cur_bad = mismatched(code, cur)
                best, best_delta = cur, 0.0
                for f in cands:
                    if f == cur:
                        continue
                    d = SEM_PENALTY * (1 if mismatched(code, f) else 0) \
                        - SEM_PENALTY * (1 if cur_bad else 0)
                    for i in aff:
                        cc = counts[i]
                        d += weight[i] * (pair_dup(cc[cur] - 1, cc[f] + 1)
                                          - pair_dup(cc[cur], cc[f]))
                    if d < best_delta - 1e-9:
                        best, best_delta = f, d
                if best != cur:
                    for i in aff:
                        counts[i][cur] -= 1
                        counts[i][best] += 1
                    assign[code] = best
                    moved += 1
        if not moved:
            break

    for code, item in by_code.items():
        item["file"] = assign[code]
    after = (dup_of(range(n_primary)), dup_of(),
             sum(1 for c, f in assign.items() if mismatched(c, f)))
    print('按页去重：主界面重复 %d -> %d 处 | 全量（含商品页）%d -> %d 处 | '
          '颜色不符 %d -> %d 个商品'
          % (before[0], after[0], before[1], after[1], before[2], after[2]))
    return before[0]


def main():
    spec = json.load(open(SPEC, encoding='utf-8'))
    pool = collections.defaultdict(list)
    bucket_first = {}
    desc_of = {}
    for s in spec:
        jpg = os.path.splitext(s['file'])[0] + '.jpg'
        pool[s['bucket']].append(jpg)
        bucket_first.setdefault(s['bucket'], jpg)
        desc_of[jpg] = s['desc']
    generic = bucket_first[FALLBACK[0]]
    on_disk = set(os.listdir(os.path.join(ROOT, 'static', 'products')))
    for b, lst in pool.items():
        pool[b] = [f for f in lst if f in on_disk]
    assert all(pool.values()), '有桶的图不在磁盘上'

    df = pd.read_csv(os.path.join(ROOT, 'date/raw/products.csv'),
                     encoding='utf-8', dtype=str).fillna('')
    df['StockCode'] = df['StockCode'].astype(str)
    meta = {r['StockCode']: (str(r['Chinese_Description']).strip(),
                             str(r['Product_Category']).strip() or '未标注')
            for _, r in df.iterrows()}

    from recommender.cf_engine import CFEngine
    cf = set(str(c) for c in CFEngine.load().item_index)

    universe = sorted((cf | set(meta)) - set(NON_PRODUCT_CODES))

    # ---- 近邻码索引：按「前缀数字」分组，用于无名字的码继承类目 --------------
    base_of, by_base = {}, collections.defaultdict(list)
    for code in meta:
        m = re.match(r'^(\d+)', code)
        if not m:
            continue
        base = int(m.group(1))
        base_of[code] = base
        by_base[base].append(code)
    all_bases = sorted(by_base)

    def nearest_sibling(code):
        """找同数量级、前缀最接近的有名字商品码。"""
        m = re.match(r'^(\d+)', code)
        if not m:
            return None
        base = int(m.group(1))
        digits = len(m.group(1))
        cands = [b for b in all_bases if len(str(b)) == digits]
        if not cands:
            cands = all_bases
        # 先看 ±50 内，找不到再放宽到同位数全量
        near = [b for b in cands if abs(b - base) <= 50]
        pick = min(near or cands, key=lambda b: (abs(b - base), b))
        return by_base[pick][0]

    # ---- 类目 -> 主款式桶：给「品名关键词匹配不到」的商品一个像样的兜底 --------
    cat_bucket_votes = collections.defaultdict(collections.Counter)
    for code, (cn, cat) in meta.items():
        b = bucket_of(cn) if cn else FALLBACK[0]
        if b != FALLBACK[0]:
            cat_bucket_votes[cat][b] += 1
    cat_bucket = {c: v.most_common(1)[0][0] for c, v in cat_bucket_votes.items()}
    # 长尾类目的人工指定也回填到 cat_bucket（按文件反查桶）
    file_bucket = {}
    for b, lst in pool.items():
        for f in lst:
            file_bucket.setdefault(f, b)
    for cat, f in CAT_OVERRIDE.items():
        if f in file_bucket:
            cat_bucket.setdefault(cat, file_bucket[f])

    by_code, inferred, orphan = {}, 0, []
    code_bucket = {}
    for code in universe:
        if code in meta:
            cn, cat = meta[code]
            bucket = bucket_of(cn) if cn else FALLBACK[0]
            if not cn:
                # 全库都查不到名字的真实商品码（如 20675）：继承近邻码的款式
                sib = nearest_sibling(code)
                if sib:
                    bucket = bucket_of(meta[sib][0])
                    inferred += 1
            if bucket == FALLBACK[0] and cat in cat_bucket:
                # 品名没命中关键词，但类目明确 -> 用该类目的主款式桶，胜过一张通用图
                bucket = cat_bucket[cat]
        else:
            sib = nearest_sibling(code)
            bucket = bucket_of(meta[sib][0]) if sib else FALLBACK[0]
            inferred += 1
        code_bucket[code] = bucket
        lst = pool.get(bucket) or pool[FALLBACK[0]]
        by_code[code] = {'file': color_aware_pick(lst, code, meta.get(code, ('', ''))[0],
                                                  desc_of)}
        if bucket == FALLBACK[0]:
            orphan.append(code)

    # ---- 按「页面」择优分配：让同一页里同款商品尽量用不同变体 ----------------
    spread_by_page(code_bucket, by_code, pool,
                   names={c: cn for c, (cn, _) in meta.items()})

    # ---- 类目兜底表：按该类目下商品的主桶选首图 ----------------------------
    cat_counter = collections.defaultdict(collections.Counter)
    for code, (cn, cat) in meta.items():
        if code in NON_PRODUCT_CODES:
            continue
        b = bucket_of(cn) if cn else FALLBACK[0]
        f = by_code.get(code, {}).get('file')
        if f:
            cat_counter[cat][f] += 1
    by_cat = {}
    for cat, cc in cat_counter.items():
        by_cat[cat] = cc.most_common(1)[0][0]
    by_cat.update(CAT_OVERRIDE)

    payload = {'by_code': by_code, 'by_category': by_cat, 'fallback': generic}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print('universe(商品码): %d' % len(universe))
    print('by_code: %d 条 | 近邻继承类目的码: %d | 落到通用图: %d'
          % (len(by_code), inferred, len(orphan)))
    if orphan:
        print('  落到通用图的码示例:', sorted(orphan)[:15])
    print('by_category: %d 条 %s' % (len(by_cat), sorted(by_cat)))
    print('fallback:', generic)
    print('输出:', OUT, '%.0f KB' % (os.path.getsize(OUT) / 1024))


if __name__ == '__main__':
    main()
