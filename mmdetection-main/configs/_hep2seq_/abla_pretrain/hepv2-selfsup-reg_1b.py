import os

_base_ = [
    '../../_base_/_hep2seq_models_/hepv2-selfsup-reg_trans-base_nofpn.py',
    '../../_base_/_hep2seq_datasets_/abla_pretrain/hep2seq-fullana-top50x.py',
    '../../_base_/_hep2seq_schedules_/schedule_12e_selfsup_trans.py',
    '../../_base_/default_runtime.py',
]

# 继承 FP32 OptimWrapper，启动时省略 --amp。A100 同时关闭 TF32（原配置未指定）。
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'

model = dict(
    backbone=dict(
        embed_dim_engphithe=[1536, 768, 768],  # 原 [768, 384, 384]
        embed_dim=1536,  # 原 768
        depth=32,        # 原 12
        num_heads=24),   # 原 12
    head=dict(
        in_channels=1536,  # 原 768
        embed_dim=768))    # 原 384；沿用 8 层、12 个注意力头

# 8 卡，有效 batch = 8 × 单卡 batch × 累积次数 = 512。
# 跑完至少两次 AdamW 更新再看峰值显存和吞吐。显存不足时 2 → 1，有余量时试 4、8。
# 在此文件中改 batch_size，下面的累积次数和 warmup 会联动；单卡 batch 应能整除 64。
train_dataloader = dict(batch_size=2)  # 原 128
optim_wrapper = dict(
    accumulative_counts=512 // (8 * train_dataloader['batch_size']),  # 原 1，现为 32
    clip_grad=dict(max_norm=1.0),  # 原未裁剪
    paramwise_cfg=dict(num_layers=32, decay_rate=1.0),  # 原 12、0.7
    optimizer=dict(lr=3e-4))  # 原 4e-3；保持有效 batch 为 512 时沿用此值

# LinearLR 按 dataloader 迭代计数，覆盖前 1,000 次参数更新（原为第 1 个 epoch）。
_base_.param_scheduler[0].by_epoch = False               # 原 True
_base_.param_scheduler[0].convert_to_iter_based = False  # 原 True
_base_.param_scheduler[0].end = 1000 * optim_wrapper['accumulative_counts']  # 原 1
# 余弦曲线覆盖全部 12 个 epoch，起始段叠加上述线性 warmup。
_base_.param_scheduler[1].begin = 0  # 原 1
_base_.param_scheduler[1].T_max = _base_.train_cfg.max_epochs  # 原 11
