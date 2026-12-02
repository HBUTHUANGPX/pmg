# 训练日志

本轮只增加诊断，不改变模型、损失、采样、优化器或学习率。
正式Tokenizer配置每步记录主要指标，每100步记录FSQ统计。
损失、动作误差和FSQ指标只来自rank 0当前本地训练批次，不能作为验证集或生成质量结论。
梯度范数读取rank 0完成DDP梯度同步后的值；学习率、批次分配等读取现有训练状态。
这些日志不再触发跨卡指标汇总，训练梯度同步与模型标准化统计保持不变。

| 分类 | 定义 |
|---|---|
| `train/loss/*` | 原有未加权损失，保留名称便于接续旧曲线 |
| `train/loss_weighted/*` | Tokenizer各损失乘以实际权重；相加等于total |
| `train/joint/*_mae_deg` | 直接预测关节角的绝对误差，单位度；总体27关节，腰3、双臂12、双腿12 |
| `train/joint_detail/*_mae_deg` | 逐关节绝对误差，名称遵循URDF顺序 |
| `train/joint/limit_violation_fraction` | 预测关节角超过URDF上下限的比例，不裁剪预测 |
| `train/geometry/fk_mpjpe_mm` | 27个非Root物理link位置的欧氏距离均值，毫米；与训练的当前窗口同一参考系，包含Root误差 |
| `train/geometry/*rotation_mae_deg` | Root／非Root物理link旋转矩阵之间的测地角，度 |
| `train/dynamics/joint_velocity_mae_deg_s` | 预测q与真值q分别做相邻帧差分×25Hz后比较，度/秒，不使用独立速度头 |
| `train/dynamics/foot_slip_m_s` | 同支撑面、连续真值接触的足底点速度，先每样本平均再批平均；无接触的样本贡献0 |
| `train/dynamics/reference_foot_slip_m_s` | 真值按相同规则计算；用于区分真实运动与预测误差 |
| `train/contact/accuracy` | 四个足部预测通道反标准化后以0.5阈值二值化，与已有接触标签比较 |
| `train/contact/predicted_fraction`、`reference_fraction` | 预测／真值接触点比例 |
| `train/contact/true_positive_fraction` | 同时预测及标注为接触的比例 |
| `train/contact/precision`、`recall` | 先合并rank 0各微批比例，再计算TP/预测阳性、TP/真值阳性；分母为0时结果为0 |
| `train/fsq/level_usage_fraction` | rank 0当前本地批次每个标量维度实际使用等级数/64，再对128维平均 |
| `train/fsq/effective_levels` | 各维等级分布熵的指数，再对维度平均 |
| `train/fsq/saturated_scalar_fraction` | 量化后落在最低或最高等级的标量比例；64级网格端点为-1和31/32 |
| `train/fsq/scalar_variance` | 由rank 0本地等级计数计算每维方差，再对维度平均 |
| `train/optimization/*` | 裁剪前梯度范数和实际学习率 |
| `performance/*updates_per_second` | 本次启动累计／最近日志间隔步速；包含日志及运行等待，不是纯CUDA内核耗时 |
| `performance/samples_per_second` | 最近步速×全局batch |
| `performance/rank0_peak_allocated_gib` | rank0本进程启动以来PyTorch峰值分配显存，不是所有卡占用或设备总占用 |
| `train/sampling/*` | 当前帧数、rank 0本地样本数、已有分配表的最小／最大样本数；不通信 |

指标在无梯度上下文计算，复用损失已生成的关节FK。主指标按实际微批大小加权，
按rank 0本地样本数求均值，每10条日志合并一次CPU回传，保留每步独立记录。
FSQ每100步合并rank 0各微批的128×64计数，再计算使用率。
其他rank不计算诊断或FSQ统计。rank 0当步无样本时不写伪零指标。
相比旧全局统计，本地FSQ使用率可能降低、损失波动可能增大，不能将口径变化解释为模型退化。

JSONL每批日志刷新，首步、每100步、checkpoint前、最后一步均提前刷新。
每个主要日志步调用SwanLab记录，
网络传输由SDK处理，不将100步数据平均成一个点。
`train.swanlab_run_id`可指定已有run，续训用`resume="must"`，禁止静默新建。
新checkpoint会记录run ID；旧checkpoint可通过YAML/CLI显式补充。
切换时采用已完整保存的checkpoint，保持相同卡数恢复优化器和各rank随机状态。

## 2026-10-20 旧版跨卡汇总实现的验证（不代表当前单卡记录性能）

- 本地完整测试：132项通过，包含官方参考实现对照。
- 八卡实跑断点恢复：恢复后与连续训练的最大参数差为
  `1.1368683772161603e-13`；逐步日志和加权损失合计检查通过。
- 八卡ABBA对照，每次300步、排除前100步：原日志平均67.403 ms/step，
  新日志72.331 ms/step，步耗时增加7.31%。GPU与现有训练共享，
  测试关闭SwanLab上传，因此该结果不代表独占卡或云端日志开销。
- 原始记录位于开发机NAS：
  `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/logging-preflight-v3-20261020/benchmark.json`
  和 `logging-resume-check-20261020/verification.json`（同一父目录）。
