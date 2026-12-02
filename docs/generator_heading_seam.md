# Root/Body 朝向、接缝监督与日志

保留 joint_fk_v1 Tokenizer 100k 权重及统计量，全部冻结。网络、采样和原有损失保留。

## 两项监督

网络坐标为 Y-up。现有预测 FK 的左右髋位置差 d = p16 - p22；
实际朝向单位圆向量 u = normalize([-d.x, d.z])。
heading 是 u 与真值 Root 的 [cos(heading), sin(heading)] 的平方距离均值，
无量纲，范围0–4。监督最终身体朝向；原有 Root 分支朝向损失保留。
不覆盖 Decoder 的旋转，不增加 FK。

joint_seam 比较历史末帧到生成首帧的关节速度：

- 预测速度 = (预测首帧关节角 - 历史末帧关节角) × fps。
- 参考速度 = (真值首帧关节角 - 历史末帧关节角) × fps。
- joint_seam = SmoothL1(预测速度 - 参考速度)。

速度单位 rad/s，SmoothL1 转换点为1 rad/s。不把速度压向零。
真实历史相同时，历史项相消；此项相当于提高生成首帧的关节重建权重，
不能据此声称解决生成历史累积误差。没有叠加与它代数重复的首帧加速度损失。

## 日志

- train/loss/*：未加权损失；train/loss_weighted/*：对总损失的实际贡献。
- Root 系数20/148，latent系数128/148；body、goal系数1；其余使用YAML权重。
- 只有 velocity_consistency、sliding、penetration 乘以 min(1, step/auxiliary_warmup)。
  延迟提交日志仍使用该行原始step。
- train/geometry/actual_heading_mae_deg：实际FK身体朝向对真值的平均角误差。
- train/dynamics/joint_seam_velocity_mae_deg_s：接缝关节速度误差。
- 同时记录接缝预测、参考速度绝对值均值，单位deg/s。
- 实际身体朝向另记录角速度误差、角加速度误差、接缝角误差及接缝角速度误差；
  同时记录预测与参考角速度绝对值，避免把真实转动压低误判为改善。
- 复用关节分组/逐关节、FK位置、旋转、足部滑动、接触及梯度指标。

主要指标每步记录，十行批量从GPU搬到CPU，再分别写JSONL/SwanLab。
仅统计rank0本地batch，不跨卡汇总，不重复FK。训练指标不能替代生成质量评测。

## 小规模对照

scripts/compare_generator_weights.py 从既有缓存选择32条平地、32条楼梯训练轨迹，
另取8条平地、8条楼梯验证轨迹；保留已有场景扩增，仅写索引，不重建缓存。
先做三组500步筛查，再做五组2,000步对照，使用同一种子、初始化、
batch32和相同网络：

| 组 | heading权重 | joint_seam权重 |
|---|---:|---:|
| baseline | 0 | 0 |
| heading | 1 | 0 |
| heading_seam | 1 | 0.1 |
| seam_only | 0 | 0.1 |
| heading_low_seam | 0.1 | 0.1 |

2,000步、16个验证窗口、10步生成、预测Root结果：

| 组 | 身体朝向误差° | 接缝关节速度误差°/s | 关节角误差rad | Root位置RMSE m |
|---|---:|---:|---:|---:|
| baseline | 11.625 | 264.865 | 0.24061 | 0.18629 |
| heading_seam | 14.144 | 225.072 | 0.23524 | 0.18856 |
| seam_only | 11.542 | 212.661 | 0.23165 | 0.18806 |
| heading_low_seam | 12.585 | 202.451 | 0.23204 | 0.18865 |

正式配置选seam_only：接缝误差降低19.7%，关节角误差降低3.7%，
朝向基本持平，Root位置误差略增。新增heading监督保留但权重为0；
原有Root朝向、身体旋转监督保留。没有证据支持开启新增heading项能改善朝向。
预测接缝速度仍远高于参考速度30.94°/s，短测未解决接缝问题。
这不是已收敛性能或长时稳定性结论。

可复用运行记录（baidu_bd_a800 NAS）：
`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/heading-seam-weight-probe-2000-20261021`。
各组目录内保存checkpoint、训练日志和`evaluation-{4,10}/report.json`。

固定验证窗口和初始噪声，分别进行4步、10步生成，比较真实Root与预测Root。
逐张量核对冻结Tokenizer及统计量不变。短对照检验训练趋势与实现，
不代表模型已收敛或长时控制已合格。

scripts/benchmark_generator_diagnostics.py 交替测试开启/关闭指标的前向反向时间，
固定输入和噪声，不更新参数；共享GPU结果须注明资源干扰。
正式训练使用独立输出目录及新SwanLab run，不续写Tokenizer run。
