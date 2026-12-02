# PBFM 接入与 Root 独立训练准备

> 后续已提交、推送并固定训练源码SHA，在新开发机启动八卡Root；见[部署记录](pbfm-root-devpod-20261022.md)。本文“尚未commit／push、未启动训练”描述的是当时的准备状态。

本轮已完成实际缓存制作、合并和功能验收。**没有提交 Infra 任务，没有启动正式训练，没有启动 Body。** 下述路径均在 `baidu_bd_a800` 的 NAS；制作与 GPU 验收使用开发机 `root@172.21.1.116`。

## 可用产物

| 内容 | 目录 |
|---|---|
| 新训练缓存 | `/data/nas_ray/motion_datasets/md_pmg/pbfm-reference-combined-head29-20261022-v3` |
| 新 reference 的动作／FK／支撑缓存 | `/data/nas_ray/motion_datasets/md_pmg/pbfm-reference-cache-20261022-v2` |
| 新 reference 的 ERP | `/data/nas_ray/motion_datasets/md_pmg/pbfm-reference-erp-head29-20261022-v2` |
| 噪声历史缓存 | `/data/nas_ray/motion_datasets/md_pmg/pbfm-noise-history-25hz-20261022-v1` |
| 前一版清理缓存，保持不变 | `/data/nas_ray/motion_datasets/md_pmg/clean-forward-stairs-head29-20261022` |

新缓存共 **4,015 条动作：原有 3,132＋新增 883；训练 3,952、验证 63**。新增 reference 的倒着上下楼筛查结果均为 keep；动作分类均为 stair_up。旧数据的筛除结果不变，原文件不删除、不重写。

新增真值只读取交付目录 `PFBM_demo` 的原始 `reference` NPZ，重新按当前骨架计算 FK。**不读取 actual50、actual200、rollout 接触或旧 rollout FK 作为新增真值。** 原交付的 `load_pair.py` 不在本流程中调用。planned contact 不被当作本项目的四足点物理接触标签。

每条新 reference 对应 **28 份完整关节／Root 噪声，共 24,724 份**；原始另外 2 份仅有目标点的噪声不用于完整历史，共排除 1,766 份。噪声按显式时间映射与 reference 对齐到 25 Hz，Root 四元数缓存为 wxyz。噪声只替换历史，reference 的未来及原始历史动态监督保持真值来源。噪声不增加逻辑动作条目，避免把某动作采样权重放大 28 倍。

PBFM 新增部分保留原场景的七个独立台阶和真实沟隙，不用整体凸包填沟，也没有擅自增加地形。ERP 沿用 head29：头关节下俯29°，原光轴20°，名义合计49°；原40×40扫描、光学Z深度、采样节拍、双目、自遮挡、训练噪声及掩码不变。旧场景扩增全部保留。新参考动作只对应其原场景，不额外宣称拥有4份场景扩增。

## Root 数据与训练合同

| 项目 | 正式候选配置 |
|---|---|
| 模块 | 仅 Root；单次预测，512宽／3层／16头／FFN1024 |
| Tokenizer | 原256宽／4层／FFN512、64维×64级版本，Encoder及全部Decoder冻结；不重新统计或训练 |
| 预算 | 16卡，100,000更新，全局batch512，microbatch上限64；各rank数量按现有分配方式变化 |
| 学习率 | 2e-5；LR warmup1000步；FP32；原AdamAtan2及梯度裁剪1不变 |
| 起点 | 实际输入历史的末4帧；不把真值未来首4帧作为Root已知条件 |
| 终点 | 未来末4帧xyz＋heading强约束，包括z，保持必须提供 |
| 长度 | 历史8／16／32；生成28／52／80／96；只用H+G≤124的11组；恢复推进4／8／12／16帧 |
| 类别采样 | 全局每批平地256／上楼128／下楼128；这是动作类别配额，不是逐帧升降方向占比 |
| 短楼梯 | 越界重播首／尾帧，作为有效静止延长监督；另记重播比例，不全部屏蔽 |
| 历史恢复 | 前2000步使用原历史，之后50%真实、50%恢复；PBFM的恢复样本中50%优先选供应噪声，其余生成历史 |
| 噪声不可用 | 对齐区间无效时回到模型生成历史，不补造缺失状态；无供应噪声的旧动作维持真实／生成各50% |
| 日志 | 新SwanLab run，项目`md-pmg-rxp2-root-pbfm-balanced-20261022`；每步记录rank0指标，不做跨卡指标汇总 |

Root 原有位置、实际回填路径、朝向、速度、加速度、接缝与穿透目标及权重不变。恢复样本的接缝预测依据实际输入历史，真值动态依据原 reference 历史。Root验收后再讨论Body独立训练，本任务不自动进入Body。

噪声是固定输入：启动时按rank加载紧凑缓存，在GPU分块预计算固定噪声FK，训练时直接Tensor索引；不在每步读取NPZ或重复计算整段静态噪声FK。采集时刻插值后的FK、支撑查询和真实重扫仍沿用原GPU实现。生成历史的未改动seed允许复用对应缓存观测；**整段已改动的噪声prefix不允许借用clean ERP，即使观测延迟落在原seed区间。**

## 代码与入口

- `src/md_pmg/pbfm_cache.py`、`scripts/prepare_pbfm_cache.py`：GPU分片制作新缓存、合并索引，不改旧数据。
- `src/md_pmg/pbfm_history.py`、`scripts/prepare_pbfm_noise.py`：离线时间对齐、紧凑噪声缓存、GPU历史库。
- `src/md_pmg/erp_feed.py`、`erp_view_export.py`：旧case保留原raw-FK缓存；新case显式标注`pbfm_reference_npz`，重导出时在GPU算FK并按旧body_names重排。原始50Hz帧数及cache入口均保留。
- `configs/prepare_pbfm.yaml`：缓存配置。多卡制作需显式传入各进程的`--rank`、`--world 8`、`--device`；全部分片完成后用`--finalize --verify-final`。
- `configs/root_pbfm_balanced.yaml`：Root训练配置；`scripts/run_root_pbfm.sh`为开发机入口。
- `jobs/root_pbfm_16gpu.yaml`：Infra仅一个robot_trainer task，包含所需pip_directories和独立sensor源码；Python入口显式设置源码／sensor位置，避免pip安装后的相对路径失效。

**主工程本轮尚未commit／push。任务中的commit_sha保留`NOT_SUBMITTED_NO_FIXED_SHA`，提交前必须换成本轮实际推送的SHA，不能用旧HEAD假装包含新实现。** 缓存已可用，此限制只影响Git来源的正式任务提交。

## 验收结果与边界

- 完整缓存：4,015动作、16,291场景变体的结构、payload SHA、ERP SHA、有限值、观测索引、场景身份、训练／验证配对检查通过。
- 噪声：883父动作、24,724变体、8,406,468个25Hz对齐帧全部通过缓存SHA、形状、有效状态及四元数检查；不打开rollout payload。
- 模块回归：301通过，3项官方源码对照因未指定参考目录而跳过；不能称为官方对照已通过。
- 两卡真实缓存功能短训＋续训共3更新通过；包含一个完全没有供应噪声的rank；Tokenizer全部权重／buffer逐项完全不变。探针为覆盖分支将恢复／噪声概率设为1，**不代表正式训练的50%配比**。
- 既有ERP源读取／GPU重导出实测通过：同一新reference的148次采集，帧号和有效掩码完全相同，深度最大绝对差0.00024414m。
- 独立审查发现的首步日志缺键、噪声延迟图错误复用、motion_manifest读取不兼容均已修复并复测。DeepSeek余额不足后，由Codex接手修复，并完成额外独立只读审查。

这些证据说明数据与训练链路可用，**没有证明新Root生成质量已改善**。新增PBFM全部来自train组，原有63条验证不能被描述为独立PBFM测试集。未提交正式训练，未启动Body，未改变机器人、网络表示或ERP方案。

证据目录：本机`/home/jerry_huang/HPX_Loco/local_artifacts/md_pmg/pbfm-integrate-20261022/`；开发机`/root/md-pmg-pbfm-prepare-20261022/logs/`与`root-probe-validated/result.json`。
