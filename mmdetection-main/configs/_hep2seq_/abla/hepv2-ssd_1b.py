import os

_base_ = [
    '../../_base_/_hep2seq_models_/hepv2-ssd_trans-base_nofpn_trans-head.py',
    '../../_base_/_hep2seq_datasets_/abla/hep2seq-1m_detection.py',
    '../../_base_/_hep2seq_schedules_/schedule_1x_ssd_trans.py',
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
    bbox_head=dict(
        in_channels=1536,  # 原 768
        embed_dim=768))    # 原 384；沿用 8 层、12 个注意力头

# 填入由 1B 预训练权重转换的检测初始化文件。保留 backbone.*，
# 将 head.decoder* 改名为 bbox_head.decoder*；检测输出层由模型初始化。
# 基础配置 load_from=None；原微调实验在两个子模块中加载 work_dirs/selfsup_50x.pth。
load_from = 'work_dirs/hepv2-selfsup-reg_1b/ssd_init.pth'

# 8 卡，有效 batch = 8 × 单卡 batch × 累积次数 = 256。
# 跑完至少两次 AdamW 更新再看峰值显存和吞吐。显存不足时 2 → 1，有余量时试 4、8。
# 在此文件中改训练 batch_size，下面的累积次数和 warmup 会联动；单卡 batch 应能整除 32。
train_dataloader = dict(batch_size=2)  # 原 64
# 验证、测试的单卡 batch 按推理峰值显存独立调整，不影响训练有效 batch。
val_dataloader = dict(batch_size=2)  # 原 64
test_dataloader = dict(batch_size=val_dataloader['batch_size'])  # 原随验证取 64
optim_wrapper = dict(
    accumulative_counts=256 // (8 * train_dataloader['batch_size']),  # 原 1，现为 16
    clip_grad=dict(max_norm=1.0),  # 原未裁剪
    paramwise_cfg=dict(num_layers=32, decay_rate=0.95),  # 原 12、0.7
    optimizer=dict(lr=1e-4))  # 原 2e-3；保持有效 batch 为 256 时沿用此值

# 原 warmup 为 500 次迭代（每次均更新参数）；梯度累积后仍覆盖 500 次参数更新。
_base_.param_scheduler[0].end = 500 * optim_wrapper['accumulative_counts']  # 原 500
