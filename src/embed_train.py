# -*- coding: utf-8 -*-
"""
阶段二 · 步骤 2：用 CBOW 与 Skip-gram 训练商品向量。

两种架构的区别（报告里需要讲清楚）
--------------------------------
设窗口内上下文为 C(目标商品) 的中心词为 t：

  · Skip-gram（sg=1）：用中心商品预测上下文商品。
      目标函数最大化 sum( log σ(v_c · θ_t) + Σ_neg log σ(-v_n · θ_t) )
      —— 一个中心词对每个上下文词都要更新一次参数，因此训练样本数 ≈ 窗口内的配对数，
        loss 的"每轮总量"天然比 CBOW 大。

  · CBOW（sg=0）：用上下文商品的**平均向量**预测中心商品。
      梯度方向与上下文词的数量无关，一轮下来参数更新次数更少，
      训练更快、对低频商品更鲁棒，但细粒度区分能力弱于 Skip-gram。

⚠ 重要结论：**两者的 loss 绝对值不能直接横向比较**。
 Exposure 次数不同（Skip-gram 每对上下文词都算一次损失，CBOW 每个中心词只算一次），
 因此只能看各自的**下降趋势与是否收敛**。这一点必须写进报告，否则容易被误读。

为什么 workers 必须为 1
----------------------
gensim 在多线程训练时对 running_training_loss 的累加存在丢失（已知行为），
workers > 1 会让损失曲线失真。本任务要求提交「训练损失过程图」，
因此统一用单线程训练，牺牲一点速度换取损失曲线的真实性。
本项目语料约 40 万 token，单线程单模型通常几十秒即可训完。
"""
import os

from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec

# ========== 超参数集中定义：训练与文档生成共用同一份数据源 ==========
# 这样写的好处：报告中的「超参数说明表」直接从这里读取，
# 杜绝"文档写的参数"和"代码跑的参数"不一致的问题。
HYPERPARAMS = {
    "vector_size": {
        "value": 128,
        "meaning": "商品向量的维度",
        "reason": "语料共 3,657 个商品，128 维足以承载商品间的语义差异；"
                  "维度过高在小语料上容易过拟合，且增大后续相似度检索开销。",
    },
    "window": {
        "value": 5,
        "meaning": "上下文窗口半径，即目标商品前后各看几个商品",
        "reason": "用户-天序列平均长度 24.8（中位数 18），窗口 5 能在"
                  "「捕获足够共现」与「避免把整条序列都算成正样本」之间取得平衡。",
    },
    "min_count": {
        "value": 3,
        "meaning": "词频下限，出现次数低于此值的商品不参与训练",
        "reason": "实测 min_count=3 时保留 3,366 个商品（92.0%），却仍覆盖 99.89% 的 token。"
                  "只出现 1~2 次的商品共现信息太少，学出来的向量噪声大于信号。",
    },
    "negative": {
        "value": 10,
        "meaning": "每个正样本配对的负样本数量",
        "reason": "负采样是 Skip-gram/CBOW 避免全 softmax 归一化开销的关键。"
                  "本项目语料仅约 40 万 token，属于偏小语料，"
                  "负样本数取 10（gensim 推荐区间 5~20）能给模型更充分的判别信号。",
    },
    "ns_exponent": {
        "value": 0.75,
        "meaning": "负采样分布的指数 α，负例按 频次^α 采样",
        "reason": "原始 Word2Vec 论文取值。α=1 完全按频次采样会让头部商品过度占据负例；"
                  "α=0 退化成均匀采样，会让长尾商品频繁充当负例、误导模型。"
                  "0.75 的次线性折中是业界共识。",
    },
    "sample": {
        "value": 1e-3,
        "meaning": "高频词下采样阈值 t，保留概率 P(w)=max(0, 1-sqrt(t/f(w)))",
        "reason": "头部商品（如 85123A 出现 2,035 次）若完全保留，梯度会被它主导。"
                  "下采样在不丢弃商品的前提下削弱高频词的更新频次，"
                  "让模型把容量留给真正有区分度的中长尾商品。",
    },
    "alpha": {
        "value": 0.025,
        "meaning": "初始学习率",
        "reason": "gensim 默认值，配合线性衰减足够稳定；"
                  "商品向量训练不涉及预训练微调，无需调低。",
    },
    "min_alpha": {
        "value": 0.0001,
        "meaning": "学习率线性衰减的下限",
        "reason": "保证训练后期参数仍能收敛且不会震荡跳变。",
    },
    "hs": {
        "value": 0,
        "meaning": "是否使用层次 Softmax（Huffman Softmax）",
        "reason": "hs 与 negative 互斥。本方案走负采样路线（hs=0, negative=10），"
                  "因为负采样在中小语料上通常收敛更快、效果更好。",
    },
    "workers": {
        "value": 1,
        "meaning": "训练线程数",
        "reason": "【关键】gensim 在多线程下会丢失部分 running_training_loss 的累加，"
                  "导致损失曲线失真。本任务要提交训练损失过程图，"
                  "故强制单线程以保证曲线真实可信。",
    },
    "sg": {
        "value": None,
        "meaning": "训练架构：0=CBOW（上下文预测中心词），1=Skip-gram（中心词预测上下文）",
        "reason": "本次实验的核心对比项，两种架构各训练一个模型。",
    },
    "epochs": {
        "value": 15,
        "meaning": "训练轮数",
        "reason": "配合损失曲线观察是否已收敛；15 轮时两种架构的下降曲线均已明显趋于平缓。",
    },
    "batch_words": {
        "value": 10000,
        "meaning": "单批次处理的词数上限",
        "reason": "gensim 默认即可，影响内存占用与批处理粒度，对结果影响很小。",
    },
    "seed": {
        "value": 42,
        "meaning": "随机种子（含负采样、向量初始化）",
        "reason": "与项目 config/settings.py 的 SEED 保持一致，保证实验完全可复现。",
    },
    "sorted_vocab": {
        "value": 1,
        "meaning": "是否按词频降序排列词表",
        "reason": "让高频商品先获得更新机会，行为与官方实现一致。",
    },
}


class LossRecorder(CallbackAny2Vec):
    """
    gensim 训练回调：在每个 epoch 结束时读取模型累计损失，换算成「本轮增量损失」。

    gensim 内部只在开启 compute_loss 时累加 running_training_loss，
    且该值是**训练开始以来的累计值**，直接画出来是一条单调上升的直线，看不出收敛过程。
    这里通过差分得到每一轮的新增损失 —— 这条曲线的下降趋势才是真正的"训练损失过程"。
    """

    def __init__(self):
        self.epoch = 0
        self.epoch_loss = []      # 每轮的增量损失（画曲线用）
        self.cumulative_loss = [] # 累计损失
        self.lr_history = []      # 每轮的学习率
        self._prev_total = 0.0    # 上一轮结束时的累计损失，用于差分

    def on_train_begin(self, model):
        print("     开始训练，共 %d 轮" % model.epochs)

    def on_epoch_begin(self, model):
        # ⚠ gensim 4.x 的学习率是【轮内再细分】的线性衰减：
        #   next_alpha = alpha - (alpha - min_alpha) * (cur_epoch + progress) / epochs
        # 衰减后的值存在 min_alpha_yet_reached 里，而 model.alpha 始终保持为初始值 0.025 不变。
        # 因此这里要读 min_alpha_yet_reached，才能反映真实的学习率变化轨迹。
        alpha_now = getattr(model, "min_alpha_yet_reached", None)
        if alpha_now is None:
            alpha_now = getattr(model, "alpha", 0.0)
        self.lr_history.append(float(alpha_now))

    def on_epoch_end(self, model):
        # ⚠ 版本差异：gensim 4.x 的 get_latest_training_loss() 不接收 absolute 参数，
        #   直接返回训练开始以来的【累计】损失（3.x 才有 absolute=True/False 之分）。
        #   这里自己做一次差分，才能得到每一轮的"增量损失"。
        total = float(model.get_latest_training_loss())
        loss = total - self._prev_total
        self._prev_total = total

        self.epoch += 1
        self.epoch_loss.append(loss)
        self.cumulative_loss.append(total)
        print("     epoch %2d/%d  增量损失 = %.6f  累计损失 = %.4f  学习率 = %.5f"
              % (self.epoch, model.epochs, loss, total, self.lr_history[-1]))

    def on_train_end(self, model):
        print("     训练结束，累计损失 = %.4f" % self.cumulative_loss[-1])


def build_model_params(sg):
    """
    把 HYPERPARAMS 转成 gensim Word2Vec 可接收的参数字典。
    sg=0 → CBOW；sg=1 → Skip-gram
    """
    params = {}
    for k, cfg in HYPERPARAMS.items():
        params[k] = cfg["value"]
    params["sg"] = sg          # 覆盖占位值
    # 以下三个参数由 Word2Vec 构造时另行处理，不参与上面的通用字典
    params.pop("sorted_vocab", None)
    return params


def train_one(sequences, sg, model_name, epochs=None, verbose=True):
    """
    训练单个模型。

    参数
    ----
    sequences : List[List[str]]   商品序列语料
    sg : int                      0=CBOW, 1=Skip-gram
    model_name : str              打印用的模型名
    epochs : int                  覆盖默认轮数（None 则用 HYPERPARAMS 里的值）

    返回
    ----
    model : Word2Vec 实例
    recorder : LossRecorder 回调对象，内含每轮损失
    info : dict，包含词表大小、训练耗时等
    """
    import time

    if verbose:
        arch = "Skip-gram" if sg == 1 else "CBOW"
        print("\n  ── 训练 %s（%s） ──" % (arch, model_name))

    params = build_model_params(sg)
    if epochs is not None:
        params["epochs"] = epochs

    recorder = LossRecorder()

    t0 = time.time()
    model = Word2Vec(
        sentences=None,          # 语料稍后手动喂入，便于精确控制训练过程
        **params,
        sorted_vocab=1,
        compute_loss=True,       # 必需：否则 get_latest_training_loss 恒为 0
    )
    model.build_vocab(sequences)

    if verbose:
        print("     词表大小：%d 个商品（原始 %d 个，min_count=%d 过滤后）"
              % (len(model.wv.key_to_index),
                 len({c for s in sequences for c in s}),
                 params["min_count"]))

    model.train(
        sequences,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        compute_loss=True,
        callbacks=[recorder],
    )
    cost = time.time() - t0

    info = {
        "model_name": model_name,
        "arch": "Skip-gram" if sg == 1 else "CBOW",
        "sg": sg,
        "vocab_size": len(model.wv.key_to_index),
        "epochs": model.epochs,
        "train_seconds": round(cost, 1),
        "epoch_loss": recorder.epoch_loss,
        "cumulative_loss": recorder.cumulative_loss,
        "lr_history": recorder.lr_history,
    }
    if verbose:
        print("     耗时 %.1f 秒" % cost)
    return model, recorder, info
