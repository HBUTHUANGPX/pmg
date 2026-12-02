# md-pmg：ARDY 的 RXP2 适配

**2026-10-22 PBFM八卡Root部署**：训练源码已提交、推送，固定`3a5144ccd21f76392b9a44f43d2c9342ec03eb0e`，在`root@172.21.2.41`使用8卡、全局batch512、100k更新，独立SwanLab run；部署和日志见[运行记录](docs/pbfm-root-devpod-20261022.md)。下述“尚未提交代码／训练”均为准备阶段记录。

**2026-10-22 PBFM缓存已接入**：新候选`root_pbfm_balanced.yaml`使用4,015条动作（原3,132＋883原始reference），训练3,952／验证63；24,724份完整状态噪声只用于历史恢复，不用rollout作新增真值。ERP沿用head29方案，Tokenizer全部冻结。16卡Root-only配置与缓存路径、两卡功能验收见[PBFM接入记录](docs/pbfm-root-ready-20261022.md)。尚未提交正式训练；任务SHA待本轮代码提交、推送后固定。以下数据准备状态为历史记录。

**2026-10-22 数据与 Root 条件修订**：新候选配置 `root_recovery_balanced.yaml`／`body_recovery_balanced.yaml` 使用清理后的 3,132 条缓存，平地／上楼／下楼按 50%／25%／25% 采样，短楼梯重播首尾帧以覆盖全部原始区间。Root 起点只来自历史末 4 帧，终点 4 帧保留 xyz 和 heading。PBFM 的 883 条原始 reference 已在保定独立导出，26,490 条噪声已校验、索引，未使用 rollout 真值；新增 PBFM 尚未合并感知缓存。路径、实现、审查结论与验证限制见 [本轮记录](docs/root-recovery-data-20261022.md)。本轮没有提交正式训练；以下 3,488 条数据约定保留为历史记录。

**2026-10-21 Body独立训练准备**：新增`stage: body`，冻结最新256宽／4层Tokenizer与独立Root，只训练Body及其ERP编码器。真实／预测Root、真实／生成历史各约一半；生成历史按实际采集时刻在GPU重扫head29 ERP。代码、配置、本地短训与性能边界见[Body独立训练](docs/body-independent-20261021.md)。本轮不启动正式Body、不影响当前Root；Root评测通过后显式启动。

**2026-10-21 后续实验数据约定**：后续新实验的训练、验证与评测统一使用
`/data/nas_ray/motion_datasets/md_pmg/small3488-25hz-zup-no-backward-ascent-20261021`
（`baidu_bd_a800`）。保留3,417条训练动作、71条验证动作，共3,488条；已排除324条倒着上楼梯动作及其全部场景版本。
默认Tokenizer、Root、生成器和评测配置已切换；历史`small3812_*`、`devpod_*`配置只保留用于复现，启动新实验时必须覆盖其旧cache路径。
原始数据及已运行任务不变；旧实验结果继续保留原数据来源，不能与新验证集指标混标。

**2026-10-21 Root分阶段训练**：新增`stage: root`，只训练单次预测Root，冻结选定Z-up64 Tokenizer，不构建Body。Root验收前不训练Body；入口、损失、开发机任务与实测边界见[Root独立训练](docs/root-independent-20261021.md)。

**Z-up64候选**：运行代码现统一Z-up、默认64维×64级FSQ；新局部关节配置使用33维Encoder输入，不输入接触标签。旧v1/v2缓存需独立迁移为v3，旧checkpoint不可直接加载。详见[实现、对照与兼容边界](docs/zup64-tokenizer-20261021.md)。以下早期记录中的128维、旧坐标和联合训练描述只适用于对应历史版本。

五组各1万步的小规模对照见[结果与限制](docs/zup64-results-20261021.md)：增强直接Root旋转监督降低姿态误差，动态误差未改善；BCE接触候选本轮不采用。

新增候选 **joint_local_v2**：Encoder 直接输入关节角和去 heading 的 Root 旋转，
整窗位置/heading 参考首帧，FK 仅作辅助监督。旧配置仍为 joint_fk_v1，不自动转换权重。
设计见 [局部关节表示](docs/joint-local-v2-20261021.md)，
实测见 [短训对照](docs/joint-local-v2-results-20261021.md)。
下文描述旧版 joint_fk_v1。

当前代码：**joint_fk_v1——Decoder直接输出27个关节角，通过可微分FK生成link位姿并监督。旧link输出版checkpoint不兼容，需要重新训练Tokenizer。现有动作/ERP缓存可复用；本次修改未启动正式训练。** 本目录独立于 `algo/md_mogen`，不导入、不修改旧模型和训练器。

最新设计、输出通道、损失定义与验证见 [关节角Decoder](docs/joint-decoder-20261020.md)。
下列2026-10-20早期实现及训练报告记录的是旧link输出版，涉及389维输出与关节投影的描述已被新设计替代。

按以下顺序阅读：

1. [ARDY：数据、网络、训练和连续生成](docs/ardy-reference.md)：哪些内容由官方代码确认，哪些仅见于论文，哪些尚未公开。
2. [RXP2：输入输出及复现方案](docs/rxp2-design.md)：固定骨架、数据转换、张量尺寸、训练目标及机器人输出适配。
3. [本轮实现与测试](docs/implementation-20261020.md)：实际完成内容、测试证据和未验证范围。
4. [DeepSeek 修复与独立验收](docs/review-fixes-20261020.md)：ERP卸载、分卡采样、连续历史、几何显存、原子保存及开发机实测。
5. [开发机两阶段试跑](docs/devpod-training-20261020.md)：ERP索引更新、双卡各200步配置、checkpoint与SwanLab核验。
6. [前期设计审查](docs/review.md)：历史审查记录。原 draw.io 图仍为前期版本，Tokenizer 尺寸以当前代码和本文为准。
7. [Small3812正式训练准备](docs/small3812-training-20261020.md)：固定源码SHA、开发机8卡Tokenizer执行、完整缓存证据及16卡双阶段提案。

沿用 ARDY 的 **link位姿Encoder输入、4帧一块的因果Tokenizer、128维×64级FSQ、Body连续latent扩散、条件和连续解码**。Decoder改用137维关节输出合同，其他结构保持：

| 模块 | 本轮设计 |
|---|---|
| Tokenizer Encoder / Decoder | 各2层、宽128、4头、FFN256；跨4帧块因果注意力 |
| Root | 单次直接预测，3层、宽512、16头、FFN1024 |
| Body | 8层、宽1024、16头、FFN1024；保留官方扩散日程 |
| ERP | 两分支分别编码同一观测，每层用交叉注意力读取25个空间token |
| 接触 | 足点到实际支撑面距离0.03m、速度0.05m/s |
| 损失 | 保留官方主体；补Root真值动态监督、实际足点滑动、速度一致性与穿透监督 |

Tokenizer按用户要求缩小，保留4头和量化方式。Root/Body在同一生成器阶段训练，Tokenizer全部冻结。Encoder与稀疏条件继续使用link表示，Decoder预测关节角；机器人执行、几何监督使用同一q/FK，不再做旋转到关节角投影。

“完整复现”的证据边界：官方公开了模型、权重、统计量和推理代码，未公开完整训练器及全部采样、损失细节。文档分别标注**官方事实**与**本项目补全方案**，不声称存在可直接照搬的完整官方训练代码。

## 使用

在仓根运行；使用已有 Python 环境，不自动修改包版本。基础依赖见 `pyproject.toml`；训练另需 `adam-atan2-pytorch==0.4.1`、SwanLab，以及已验证的 `warp-lang==1.11.1`。通用 `prepare.yaml`、`tokenizer.yaml`、`generator.yaml` 保留占位路径；Small3812使用已填好绝对路径的对应配置文件。正式任务尚未提交。

```bash
export PYTHONPATH="$PWD/algo/md-pmg/src${PYTHONPATH:+:$PYTHONPATH}"

# 原始50Hz动作、同源ERP和场景 → 独立25Hz缓存。
python -m md_pmg.cli prepare --config algo/md-pmg/configs/prepare.yaml \
  --set motion_manifest=/actual/motion-manifest.json \
  --set erp_cache=/actual/erp-cache --set output=/actual/md-pmg-cache

# Tokenizer结束时计算当前权重对应的latent统计量。
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  -m md_pmg.cli train --config algo/md-pmg/configs/tokenizer.yaml \
  --set cache=/actual/md-pmg-cache --set output=/actual/tokenizer

# 冻结Tokenizer，联合训练单次Root和扩散Body。
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  -m md_pmg.cli train --config algo/md-pmg/configs/generator.yaml \
  --set cache=/actual/md-pmg-cache \
  --set tokenizer_checkpoint=/actual/tokenizer/step-4000000.pt \
  --set output=/actual/generator
```

上述步数是通用参考配置，不是Small3812正式预算。Small3812的待提交提案为Tokenizer与生成器各100000步，见 [正式训练准备](docs/small3812-training-20261020.md)。所有已列 YAML 参数可用 `--set a.b=value` 覆盖；恢复训练追加 `--resume /actual/checkpoint.pt`。精确续训保持卡数、总预算、数据、随机种子不变；CUDA非确定性归约下只保证恢复随机状态和优化器状态，不承诺逐位相同。

`prepare` 接收带 `train/validation` 记录、`id/path/relative_path` 的动作 manifest，及 `optical_z_m` ERP manifest。URDF与ERP的资产哈希必须相同；URDF引用的mesh必须是真实文件，不能是Git LFS占位文本。`include_variants: true` 只导入源ERP manifest中每条记录已列出的场景变体，不生成新场景或ERP。当前Small3812源清单中训练clip各有5个变体、验证clip各有1个；v2缓存共3735条训练clip加77条验证clip、18752个场景变体，不需要重新转换。

Tokenizer训练与统计读取动作、关节角和接触监督需要的支撑缓存，不创建ERP缓存或场景查询器。混合缓存以内存映射方式读取，不访问其中的深度张量；Tokenizer仍保留动作旋转增广。生成器才读取、搬运和增强ERP。

多卡先按轨迹分配存储，再按当前窗口长度的全局合法起点数抽取各rank的样本数；每步各rank的batch可以不同，总和等于配置的全局batch。没有样本的rank仅参与零权重同步，不补造训练目标。Checkpoint写到同目录临时文件，写完后原子替换最终文件。

2026-10-20修正了ERP延迟边界：使用原始50Hz整数帧判断60/80/100ms延迟与300ms观测有效期。`scripts/refresh_erp_indices.py`只用于将旧v1缓存复制到新目录并写入修正后的索引及哈希，不重算FK或ERP扫描，也不会把v1升级为v2。v2是`motion-once/scene-sidecar`独立schema（动作只存一次，场景变体存于sidecar），其准备流程直接采用同一修正规则；当前Small3812 v2缓存已包含修正后的索引。该脚本只接受v1输入，禁止在v2缓存上运行。4条真实动作的早期更新过程见开发机试跑历史记录。

## 代码入口

| 文件 | 职责 |
|---|---|
| `data.py`、`features.py`、`skeleton.py` | 离线FK/支撑缓存、GPU采样、动作表示及物理关节FK |
| `joint_motion.py` | 137维输出合同、q标准化、统一的可微分FK解码 |
| `tokenizer.py` | 因果Encoder、FSQ、条件Decoder |
| `generator.py`、`diffusion.py`、`erp.py` | Root一次预测、Body去噪、独立ERP编码 |
| `losses.py`、`geometry.py` | 主损失、真实动态对照、滑动与穿透 |
| `training.py` | 数据分卡、全局batch、微批累积、统计量、日志及续训 |
| `inference.py` | 条件写入、首次请求、保留已执行latent的连续请求、机器人输出 |
| `evaluation.py` | 重建、预测/真值Root配对测试；直接q、FK、旋转和关节越限指标 |

连续请求用 `continue_request(..., tokenizer=model.tokenizer)`，只保留已执行的4帧整数块；历史latent先经过Decoder使用的同一重新量化规则。调用方累计返回的水平坐标偏移，并提供新时刻ERP。首次请求的物理历史应已按历史末帧水平位置居中。没有新观测时显式给全零图，不借用真实未来视角。接口不负责模拟机器人或扫描场景。

验证入口：

- `scripts/verify_local.py`：单卡两阶段短训、分场景评测、冻结与续训。
- `scripts/verify_distributed.py`：两卡变动分配、不等量累积、零样本rank与续训。
- `scripts/verify_gradients.py`：同一批9个样本，单卡与双卡5+4的原始梯度和AdamAtan2更新对照。
- `scripts/benchmark_geometry.py`：真实缓存及受控复杂场景的查询显存、耗时与梯度对照。
- `scripts/verify_reference.py --ardy-reference /actual/ardy`：检查官方版本及文件哈希，再运行两项官方数值对照。

单元测试：`python -m pytest algo/md-pmg/tests -q -p no:cacheprovider`。官方数值对照需要本地ARDY源码及`einops`，完整验收追加`--ardy-reference /actual/ardy --require-official`；不提供参考源码时会明确显示跳过，不能声称官方对照已完成。
