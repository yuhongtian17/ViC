import os

_base_ = [
    '../../_base_/_hep2seq_models_/hepv2-ssd_trans-base_nofpn_trans-head.py',
    '../../_base_/_hep2seq_datasets_/abla/hep2seq-1m_detection.py',
    '../../_base_/_hep2seq_schedules_/schedule_1x_ssd_trans.py',
    '../../_base_/default_runtime.py',
]

# 继承 FP32 OptimWrapper，启动时省略 --amp。RTX 4090 同时关闭 TF32。
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'

model = dict(
    backbone=dict(
        embed_dim_engphithe=[1536, 768, 768],  # 原 [768, 384, 384]
        embed_dim=1536,  # 原 768
        depth=32,        # 原 12
        num_heads=24),   # 原 12
    bbox_head=dict(
        in_channels=1536,  # 原 768
        embed_dim=768))    # 原 384；沿用 8 层、12 个注意力头

# 填入由 1B 预训练权重转换的检测初始化文件。保留 backbone.*，
# 将 head.decoder* 改名为 bbox_head.decoder*；检测输出层由模型初始化。
# 基础配置 load_from=None；原微调实验在两个子模块中加载 work_dirs/selfsup_50x.pth。
load_from = 'work_dirs/hepv2-selfsup-reg_1b/ssd_init.pth'

# 8 卡 RTX 4090，每次更新使用 8 × 32 = 256 个样本。若实测后调整单卡 batch，
# 按新的全局 batch 手动换算学习率。沿用基础调度的 500 次迭代线性 warmup。
train_dataloader = dict(batch_size=32)  # 原 64
# 验证、测试的单卡 batch 按推理峰值显存独立调整，不影响训练有效 batch。
val_dataloader = dict(batch_size=2)  # 原 64
test_dataloader = dict(batch_size=val_dataloader['batch_size'])  # 原随验证取 64
optim_wrapper = dict(
    accumulative_counts=1,
    clip_grad=dict(max_norm=1.0),  # 原未裁剪
    paramwise_cfg=dict(num_layers=32, decay_rate=0.95),  # 原 12、0.7
    optimizer=dict(lr=1e-3))  # 原 8 × 64 对应 2e-3，按 2e-3 × 256 / 512 换算
