# Root 独立训练：2026-10-21

## 本轮决定

先训练 Root。Tokenizer 的 Encoder、Decoder、FSQ 和统计量全部冻结；不构建 Body，
不执行扩散、Tokenizer Decoder 或预测关节 FK。Root 验收前不提交 Body 训练，任务结束也不自动串接 Body。

本轮选择此前用户保留的 **F 组合 Tokenizer**：Z-up，64维×64级 FSQ，
共同参考 FK 位置／旋转各0.1、Root旋转4的1万步组合对照权重。
它只在32条动作上短训过，不能称作3812条数据的收敛Tokenizer。
旧正式10万步Tokenizer是Y-up／128维，与当前运行代码不兼容，本轮没有冒充兼容加载它。
这个选择使本轮不能成为“只改变分阶段训练”的严格消融。

## 输入、输出与计算

一个batch记为 `N` 条动作；历史长度 `H`、生成长度 `G`、窗口外条件范围 `F` 均以帧计。
25Hz，每4帧对应一个latent时间位置。

```text
真实历史关节角、去heading的Root旋转 [N,H,33]
    → 冻结Tokenizer Encoder → 历史latent [N,H/4,64]

历史Root [N,H,5] ───────────────┐
历史latent [N,H/4,64] ──────────┤
稀疏条件和掩码 [N,G+F,74] ──────┤→ Root：3层，512宽，16头，FFN1024
ERP深度＋有效掩码 [N,2,40,40] ──┘  每层交叉注意力读取独立ERP编码
                                  → 原始标准化Root [N,G,5]
                                  → 反标准化、heading单位化、已知值回填
                                  → 实际使用Root [N,G,5]
```

Root每帧5维为 `[x,y,z,cos(yaw),sin(yaw)]`。整段坐标参考历史首帧，首帧xyz和yaw归零。
只编码真实历史，不编码未来动作latent。未来GT仅用于监督及明确选择为已知的条件。
身体／四末端稀疏条件沿用现有74维接口。未来Root首尾各4帧的5个通道始终给出，
包括z；禁止“整段Root全已知”的复制训练模式。窗口外稀疏条件入口保留。

训练和独立推理共同调用 `resolve_root()`：先将预测heading单位化，再准确回填已知Root。
不做轨迹滤波或插值。报告同时保存原始预测与实际路径，防止回填掩盖原始输出误差。

## 训练目标

| 项 | 权重 | 监督对象 |
|---|---:|---|
| root | 1 | 原始标准化Root与真实Root的Huber误差；取消与Body latent维数绑定的权重分摊 |
| actual_path | 1 | 实际使用路径与真实路径的标准化Huber误差 |
| goal | 1 | 原始预测在已知Root通道上的Huber误差 |
| heading | 1 | 物理单位朝向向量与真值的平方误差／2 |
| heading_norm | 0.1 | 原始物理朝向向量的长度偏离1的平方 |
| velocity | 0.1 | 实际路径的线速度、heading角速度与真值的Huber误差 |
| acceleration | 0.01 | 实际路径的线加速度、heading角加速度与真值的Huber误差；误差除以10后计算 |
| penetration | 0.01 | 将缓存真值身体形状附着在预测Root上，查询实际场景的穿透代理损失 |

速度、加速度包括历史到未来的接缝，以及已知／自由区间交界，不以零速度、零加速度为目标。
导数按相邻有效帧屏蔽；每个生成帧都有对应导数，包括首帧和最后一帧，无需未来额外帧。
穿透项只修改Root，复用缓存真值link，不做GT FK。这是固定身体形状代理，不能证明未来Body无碰撞。

每步记录rank0的原始损失、总损失、梯度范数、原始／实际路径位置、朝向、速度、加速度、
自由帧误差、历史接缝和条件交界误差，以及真实运动的速度／加速度RMS。
位置／速度／加速度RMSE按坐标分量计算；速度／加速度RMS按向量长度计算，两者不可混用。
不做跨卡指标汇总。全局batch按合法采样质量分配给rank，允许每卡batch不同。

## 配置和运行

`configs/root_zup64.yaml`：100000步，全局batch512，microbatch64，FP32，
AdamAtan2，学习率2e-5，warmup1000，梯度裁剪1，每5000步保存。
历史4–48帧、步长4；当前正式生成长度52帧；模型仍支持其他4帧倍数的生成长度。
总窗口上限248帧，额外范围用于窗口外条件。初始Root从头训练，不从旧联合Root续训。

开发机 `root@172.21.0.134`，8张A800。独立部署目录：
`/root/md-pmg-root-independent-20261021`。
源码是未提交工作区的明确文件快照，不伪称已提交的Git SHA。

| 产物 | 路径 |
|---|---|
| Z-up缓存 | `/data/nas_ray/motion_datasets/md_pmg/small3812-25hz-zup-v3-20261021` |
| 冻结Tokenizer | `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-independent-zup64-20261021/assets/tokenizer-F-10000.pt` |
| Root输出 | `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-independent-zup64-20261021/root` |
| 启动日志 | `/root/md-pmg-root-independent-20261021/root.log` |

冻结Tokenizer SHA256：`577d5042df34e537cc40ae8d66ae9bca8fcd67529edda3ec83bc88259573ad0f`。
缓存含3812条动作（3735训练／77验证）、18752个场景变体。
只离线转换坐标及几何查询平面，原动作、旧缓存、ERP深度和观测索引不改，ERP引用继续复用。

### 实际启动状态

用户确认允许替换旧联合任务后，先注册新启动器18426，再向核实过命令行的旧启动器17015发送SIGTERM。
旧八卡联合任务已退出，旧80k checkpoint仍保留。新启动器只运行Root，不串接其他stage。
启动后核对到2126步、2126条JSONL记录，所有已记录数值有限；约12.9 updates/s。
八卡显存约4.9GiB／卡，单次GPU利用率抽样69%–87%；不是长时间性能profile结论。

SwanLab独立run：[p9e616v8](https://swanlab.cn/@Huangpx/md-pmg-rxp2-root-independent/runs/p9e616v8)。
模型源码和YAML已逐项核对本地／部署哈希；不是仅凭目录名判断同步。
Root主入口SHA256：`218e04024e6b155cf751e7d42d8c8dfd83883cc45ac6bf3d5c2f6a0685d75085`。
配置SHA256：`1c4a2cea4726ead2e1d6d9a1abe12c116ecffb9b0284397258c5849763f34794`。
本轮未commit、push，正式运行使用独立快照；原工作区及其他人的未提交内容未改动。

启动（开发机包根目录）：

```bash
MD_PMG_PYTHON=/opt/miniforge/envs/isaacray/bin/python MD_PMG_NPROC=8 \
  bash scripts/run_root_devpod.sh
```

单独评测（不加载Body）：

```bash
PYTHONPATH=src python scripts/evaluate_root.py \
  --checkpoint /actual/root/step-0005000.pt \
  --cache /data/nas_ray/motion_datasets/md_pmg/small3812-25hz-zup-v3-20261021 \
  --urdf /actual/rx_p2_27dof_1014_nohead.urdf \
  --output /actual/root-eval-5000 --cases 77
```

## 验证结果与限制

- 全包197项测试通过，3项官方源码对照因未提供参考checkout而明确跳过。
- 两rank CPU Gloo：3＋2不等量微批和0＋5空rank的Root梯度，均与单进程全局batch5对照通过。
- 真实32条训练动作、8条验证动作，batch32、microbatch16，单卡GPU训练1000步并续训到1002。
- 1002步后所有Tokenizer参数、buffer与来源checkpoint逐项完全相同；同样输入的条件重建差异为0。
- 训练checkpoint不含Body；新增恢复哈希检查，拒绝在续训中换用其他Tokenizer文件。
- 单卡短训约18 updates/s（共享RTX5880，不能外推A800或八卡加速比）。

| 同一8条验证动作 | 随机初始化 | 1000步 |
|---|---:|---:|
| 实际路径位置RMSE | 382.5mm | 92.5mm |
| 实际路径heading MAE | 14.97° | 6.07° |
| 实际速度向量RMS | 18.30m/s | 1.257m/s |
| 真值速度向量RMS | 0.502m/s | 0.502m/s |
| 实际加速度向量RMS | 846.16m/s² | 42.18m/s² |
| 真值加速度向量RMS | 3.234m/s² | 3.234m/s² |

这是从随机初始化到短训的执行／学习验证，不是优于旧联合模型的严格结论。
加速度仍明显不合格。未来验收必须检查自由区间、条件交界、平地／楼梯和连续重新规划，
并与同样动作真值比较动态；不能以loss下降或首尾回填后误差为零放行Body。
当前没有授权自动开始Body的代码或任务。

DeepSeek：三项前置独立审查、两项实现后审查，以及独立worktree编写四项对抗测试。
实际采纳：历史独立编码、原始／实际路径共同监督、导数邻域有效性、续训Tokenizer哈希绑定。
一项审查误判加速度长度为G−1；实际为G，已通过手算导数测试和GPU短训核验，未照单修改。
“恢复时统计量未加载”的附带判断也不成立：统计量注册于model，随load_state_dict恢复。
不采纳跨卡日志汇总、强制预训练／下游缓存相同等无关建议。

CI覆盖审计在仓根执行退出0；未推送、未触发远端CI，不声称CI通过。
