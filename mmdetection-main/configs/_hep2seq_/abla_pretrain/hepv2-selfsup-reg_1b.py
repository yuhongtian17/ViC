import os

_base_ = [
    '../../_base_/_hep2seq_models_/hepv2-selfsup-reg_trans-base_nofpn.py',
    '../../_base_/_hep2seq_datasets_/abla_pretrain/hep2seq-fullana-top50x.py',
    '../../_base_/_hep2seq_schedules_/schedule_12e_selfsup_trans.py',
    '../../_base_/default_runtime.py',
]

# 继承 FP32 OptimWrapper，启动时省略 --amp。以下 TF32 设置仅对 NVIDIA 后端生效。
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

# 8 卡 Ascend 910B，每次更新使用 8 × 64 = 512 个样本。若实测后调整单卡 batch，
# 按新的全局 batch 手动换算学习率。沿用基础调度的 1 epoch 线性 warmup 和后续余弦衰减。
train_dataloader = dict(batch_size=64)  # 原 128
optim_wrapper = dict(
    accumulative_counts=1,
    clip_grad=dict(max_norm=1.0),  # 原未裁剪
    paramwise_cfg=dict(num_layers=32, decay_rate=1.0),  # 原 12、0.7
    optimizer=dict(lr=1e-3))  # 原 16 × 128 对应 4e-3，按 4e-3 × 512 / 2048 换算
