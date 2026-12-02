# PBFM Root 八卡开发机训练

## 固定来源与启动合同

- 分支：`hpx_codex/base`，训练源码SHA：`3a5144ccd21f76392b9a44f43d2c9342ec03eb0e`，已推送。
- 该SHA包含本轮PBFM接入及其必要的局部关节／Root／ERP运行依赖。其他项目和未选中的历史配置修改未纳入提交。
- 开发机：`ssh root@172.21.2.41`，8×A800-SXM4-80GB。
- 部署目录：`/data/nas_ray/home/jerry.huang/devboxes/md-pmg-pbfm-3a5144ccd2`。由`git archive`从该SHA导出；197份源码／配置文件的Git blob哈希逐项匹配，不从脏工作区同步运行文件。
- 训练配置：`configs/root_pbfm_devpod8.yaml`；单机入口：`scripts/run_root_pbfm.sh`。8个进程使用FileStore会合，NCCL传输使用库分配的临时端口，不额外开应用监听端口。
- 预算：Root从头训练100,000更新，全局batch512、microbatch上限64；平地／上楼／下楼50%／25%／25%；学习率2e-5。卡数由候选16卡改为开发机8卡，全局预算不变。
- Tokenizer：冻结原256宽／4层／FFN512的100k checkpoint；不启动Body。
- 数据：混合缓存4,015条，仅原始reference作新增真值；24,724份完整噪声只用于历史恢复；ERP沿用head29方案。准确数据路径见[pbfm-root-ready](pbfm-root-ready-20261022.md)。
- 前2,000步真实历史，之后启用50%历史恢复；其中符合条件的PBFM恢复样本，50%使用供应噪声，其余使用生成历史。噪声缓存不增加动作条目采样权重。

## 运行位置

- tmux会话：`pmg-pbfm-root-r3`，SSH断开不影响训练。
- 控制台日志：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-pbfm-devpod8-20261022-r3/train.log`。
- checkpoint／配置／逐步指标目录：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-pbfm-devpod8-20261022-r3/root-pbfm-devpod8-20261022-r3`。
- 每5,000步及最后一步保存checkpoint；每步上传rank0数值指标，SwanLab新run，项目`md-pmg-rxp2-root-pbfm-balanced-20261022`。
- SwanLab：[root-pbfm-devpod8-20261022-r3](https://swanlab.cn/@Huangpx/md-pmg-rxp2-root-pbfm-balanced-20261022/runs/gg6ioy7b)。历史恢复从2,001步开始。

启动验收完成至2,064步：rank0当步恢复历史占49.18%（生成44.26%＋供应噪声4.92%，整数样本取整），噪声历史关节输入RMSE为0.1572rad。该比例是rank0当步读数，不能当作全局长期占比。实际执行过八卡ERP重扫内核，全部标量有限；日志没有SwanLab指标类型错误、Warp编译失败。此验收只证明训练分支已运行，不代表生成质量改善。

首轮启动发现`future_metric_scope`说明字符串被当作数值指标传入SwanLab。修复后保留JSON标注，将类别配额展开为数值曲线。第二轮在2,001步首次执行历史恢复时，八进程共用Warp PCH文件发生并发删除／编译冲突。现在启动器按运行及rank隔离`WARP_CACHE_PATH`；八卡同时冷编译扫描、几何内核全部通过，303项模块测试通过、3项官方对照跳过。

前两轮日志保留在不带后缀及带`-r2`的目录，其步数不算入本轮100k训练；只停止了本轮自行启动的进程，开发机及其他任务未停止。当前`-r3`是从头训练，未偷偷更改warmup、损失、采样比例或模型。

本次未提交Infra训练，16卡候选job仅固定为同一源码SHA，未做本轮Infra冷启动验收；当前实际运行的是开发机八卡配置。以上启动与功能证据不代表生成质量已改善。CI服务端状态未验证；本地模块测试、入口语法及源码哈希检查通过，已执行CI覆盖审计，未改CI路由或覆盖基线。
