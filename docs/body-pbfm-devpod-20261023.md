# 新 Root／PBFM 混合数据的 Body 独立训练

## 数据与固定依赖

- 开发机：`root@172.21.2.41`，8×A800 80GB；tmux：`pmg-pbfm-body-20261023`。
- 配置：`configs/body_pbfm_devpod8.yaml`，Body 从头训练100,000步，全局batch512、microbatch上限64、学习率2e-5，保持fp32。
- 冻结Root：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-pbfm-devpod8-20261022-r3/root-pbfm-devpod8-20261022-r3/step-0100000.pt`。
- 冻结Tokenizer：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/tokenizer-3488-w256-l4-20261021/tokenizer/step-0100000.pt`，Encoder及全部Decoder均不更新。
- 混合缓存：`/data/nas_ray/motion_datasets/md_pmg/pbfm-reference-combined-head29-20261022-v3`，4,015条：3,952训练、63验证；新增883条全部为原始reference，不使用rollout作真值。
- 平地／上楼／下楼采样份额50%／25%／25%；保持楼梯首尾重播与现有ERP head29缓存。
- 真实／预测Root路径各50%；前2,000步真实历史，之后真实／模型生成历史各50%，生成历史按实际状态重新扫描ERP。该Body实现不读取PBFM供应噪声历史；供应噪声此前仅在Root阶段使用。生成与预测比例在微批整数取整后可有当步波动，日志只上报rank0。
- 历史8／16／32帧，未来28／52／80／96帧；实际11组`time_pairs`排除32+96，保持冻结Decoder容量。历史推进4／8／12／16帧。25Hz、四步Body采样，Root单次预测。
- 起点采用`measured_history`，尾4帧提供Root条件，包括高度；关闭窗口外未来条件，与本轮Root一致。

## 源码与最小修复

复用Root部署的Git快照`3a5144ccd21f76392b9a44f43d2c9342ec03eb0e`，不改变该原部署目录。独立Body部署：`/data/nas_ray/home/jerry.huang/devboxes/md-pmg-body-pbfm-20261023`。

本轮仅为Body日志复用已有`root_cloud_metrics`：本地JSON保留说明字段，SwanLab仅接收数值并展开采样配额。没有改训练目标、网络或冻结策略。通过真实训练入口的数值日志回归测试复现旧问题后修复。

该次训练启动时采用上述基线SHA加明确补丁，后续将本轮代码、测试及配置归档提交。不能将运行中的任务称为仅由基线SHA或后续归档提交SHA复现；部署未随本次提交改动。独立部署198个文件逐项SHA256核对，`deployment.json`记录全部文件哈希；`source.patch`记录源码和测试差异，新配置单独记录哈希：

- `source.patch`：`429955e748a38a116a6a9829371595b527091c18b08ab810c9a203d1e55dd1e0`。
- `body_stage.py`：`84129bbf53d84e4c0a7f9043e35dd1ddc19fd0f2ebd2973b7aa6cf8454e69c44`。
- 配置：`41d80cae4aae107b4addee4c96da7cc4c0acac44748d2b72ad5068c9b74161a2`。

## 验证与产物

本地303项模块测试通过，3项官方ARDY对照因未提供独立checkout而跳过。CI覆盖审计命令退出0，未改CI路由与覆盖基线；未触发服务端CI。DeepSeek只读审查因接口402余额不足未完成；替代独立审查未发现P1／P2启动阻塞。

八卡使用全部混合缓存执行6步独立短测，batch16、microbatch2、历史8＋未来96，显式关闭恢复warmup以覆盖生成历史、ERP重扫和预测Root。全部标量及模型浮点权重有限；训练后Root和Tokenizer权重逐项与原checkpoint相同。短测不计入正式训练，不能据此声称生成质量改善。

运行目录：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/body-pbfm-devpod8-20261023`。

- 控制台：`train.log`。
- 正式checkpoint及逐步指标：`body/step-XXXXXXX.pt`、`body/metrics.jsonl`。
- 每5,000步及最后一步保存checkpoint。
- 启动器：`run_formal.sh`，复用现有FileStore多进程入口，不新增监听端口。
- 审计：`deployment.json`、`source.patch`、`smoke-audit.json`；短测checkpoint留在`smoke/`。
- SwanLab新项目：`md-pmg-rxp2-body-pbfm-balanced-20261023`，每步记录rank0指标，与Root run分开。

正式训练已进入更新阶段，确认连续记录指标、预测Root混合生效；恢复历史在正式第2,001步启用。SwanLab独立run：[Body PBFM](https://swanlab.cn/@Huangpx/md-pmg-rxp2-body-pbfm-balanced-20261023/runs/titmxpkp)。启动时刻状态保存在运行目录`startup-audit.json`，不代表后续持续无故障或模型已达到质量要求。
