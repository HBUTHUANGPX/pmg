# Root 条件、短楼梯采样与 PBFM 数据准备（2026-10-22）

> 本文记录初次准备时的状态；后续PBFM动作、噪声及ERP缓存已接入，最新产物和验收见[PBFM接入记录](pbfm-root-ready-20261022.md)。下文“尚未合并”的描述只对应当时状态。

本轮只修改实现、准备数据并做本地功能验证；没有提交正式训练，没有停止既有任务。Tokenizer 权重和网络结构不变，ERP 相机及增强方案不改。

## 数据产物（baidu_bd_a800）

| 产物 | 准确目录 | 状态 |
|---|---|---|
| 同事原始交付 | `/data/nas_ray/motion_datasets/rx_p2_pbfm_demo/2026-10-20/PFBM_demo` | 已在保定，无需集群间传输 |
| PBFM 原始索引 | 上述目录的 `datasets/rx_p2_1016_erp_noise_pairs_fresh_20261020` | `parents.jsonl`、`pairs.jsonl`、`dataset_info.json` |
| 独立 reference 输入与噪声索引 | `/data/nas_ray/motion_datasets/md_pmg/pbfm-reference-inputs-20261022-v2` | 883 条原始 reference 已转换；26,490 条噪声已索引；原始 reference 和全部噪声 SHA 校验完成 |
| 清理后的既有动作缓存清单 | `/data/nas_ray/motion_datasets/md_pmg/clean-forward-stairs-head29-20261022` | 复用原动作、FK、场景及 ERP 文件，不重写原缓存 |

新清单从既有 3,488 条中再排除 356 条倒着下楼梯动作，保留 3,132 条：训练 3,069 条（平地 2,449／上楼 330／下楼 290），验证 63 条（51／8／4）。上轮已剔除的 324 条倒着上楼记录保留在追溯字段中。原始文件均未删除。

PBFM 读取入口为 `scripts/prepare_pbfm_references.py`、`src/md_pmg/pbfm_data.py`。原交付的 `load_pair.py` 采用 rollout 的 `selected_actual50` 作 clean target，本轮不调用。只从 parent 的 `reference` 读取真值；不读取 actual50、actual200 或 rollout 实测接触作为真值。

噪声中 24,724 条提供完整关节与 Root 状态，另 1,766 条只有身体目标，后者不能充当完整历史轨迹。R17 的时间映射保留，不假装噪声与 reference 按帧号直接对齐。噪声允许包含 rollout 残差来源；这不等于使用 rollout 状态作监督真值。导出的 `robot/*.npz` 保留原生 50 Hz，由已有 prepare 流程做后续转换；仅输出真实 Root 位姿和关节，完整 link FK 由当前骨架重算。

**新 PBFM reference／噪声尚未合并入 Root／Body 缓存，未生成其 ERP sidecar。** 上述新训练配置目前使用清理后的既有 3,132 条缓存，不能声称已经训练了新增 883 条或全部噪声。两个数据范围须分别记录；原始 PBFM 没有单独的验证划分，不应把噪声拆出去当独立验证集。

## 短楼梯与采样合同

- 全局 batch 目标份额：平地 50%、上楼 25%、下楼 25%；先确定类别数量，再按各 rank 对应类别的合法起点质量分配，微批合计不改变份额。
- 楼梯允许任一原始帧作为未来生成段的第一帧。历史越过开头则重播首帧，未来越过结尾则重播尾帧；q、Root、link、支撑及缓存观测使用同一端点索引。平地继续按原合法窗口采样。
- 重播段是用户要求的**静止延长训练目标**，参与注意力和 loss；`real_frame_mask` 仅区分原始帧与重播帧，不能据此删除重播监督。Root／Body 日志分别记录真实帧与重播占比；Root 额外记录只在原始帧上的位置误差。包含重播的总体指标标注 `generation_including_endpoint_holds`。
- DeepSeek 综合审查提出把所有重播帧从 loss 排除，此建议不采纳：它与静止延长的需求相反，也会再次使短楼梯失去完整目标。审查发现的 Body 日志将全部未来帧误记为 padding 的错误已修复。首尾覆盖与重播有效性有单独回归测试。

## Root／Body 新训练合同

| 项目 | 实现 |
|---|---|
| 起点来源 | 最近真实／恢复历史的末 4 帧；不再把真值未来首 4 帧当已知 Root |
| 终点来源 | 未来末 4 帧 xyz、heading 必须提供，包括 z；已知尾部可落在静止延长段 |
| 原始历史／恢复历史 | 50%／50%，按样本抽取；恢复历史由同一动作较早状态续写，无跨动作随机种子 |
| 观测 | 生成历史之后按实际采集时刻重扫原有 ERP；未变更 ERP 方案 |
| 动态监督 | 预测动态使用实际输入历史；真值动态使用未被替换的原参考历史，避免把恢复偏差当真值速度 |
| 实际使用路径 | 原始预测、约束回填后路径分别评价；位置、速度、加速度及接缝用实际解析路径监督 |
| 历史长度 H | 8、16、32 帧 |
| 生成长度 G | 28、52、80、96 帧；只采 H+G≤124 的 11 组，以匹配冻结 Decoder 容量 |
| 恢复预生成长度 A | 4、8、12、16 帧；只用于构造历史，不增加 Decoder 最终 H+G |
| 网络 | Root 单次预测 512 宽×3 层；Body 扩散 1024 宽×8 层；结构不改 |
| 阶段 | 先 Root 验收，固定 Root 及全部 Tokenizer 后再训 Body；Body 使用自己的感知分支 |

配置入口为 `configs/root_recovery_balanced.yaml`、`configs/body_recovery_balanced.yaml`。旧 checkpoint 保留其 `legacy_first_and_last` 条件合同；评测必须标明，不能把旧权重当作已学会新起点合同。

## 验证证据与限制

- 当前工作目录模块回归：286 项通过、3 项官方源码对照因未指定参考源码目录而跳过，包含重播帧仍为有效监督的回归。
- CUDA 采样：100 批×64 条，平地／上楼／下楼合计 3,200／1,600／1,600；5 帧短楼梯的每个原始帧均能作为生成首帧，包含首帧及末帧。采样探针约 4.96 ms／调用，峰值已分配显存约 56.6 MB。此为合成采样测试，不是完整训练吞吐。
- 真缓存 CUDA：3 个 Root 更新，全局 batch 16、微批 8，H=8、G=28、A=4，50% 生成历史，执行真实 ERP 重扫；每批类别数量 8／4／4，指标有限、最终 checkpoint 可读取。
- Body 真缓存 CUDA 功能探针：冻结上述测试 Root 与原 Tokenizer，仅执行 2 个更新，全局 batch 4、微批 2，类别数量 2／1／1；读取 checkpoint、重播占比日志均通过。此测试 Root 未通过生成质量验收，该探针不构成正式 Body 训练或质量结果。
- GPU 短跑查出了半批历史恢复时 ERP 行被重复索引的越界，已修复并补回归。CPU 单测此前未覆盖该路径。
- 以上证明采样、梯度及数据链路可运行；没有证明新模型生成质量已提高。尚未完成正式 Root 训练、Body 新合同训练、连续重规划质量对照及新 PBFM 感知缓存接入。

本机验证证据：`/home/jerry_huang/HPX_Loco/local_artifacts/md_pmg/root-revision-20261022/`；含 `full-tests-final.log`、`gpu-sampler-result.json`、`gpu-root-result.json` 和短跑脚本／日志。
