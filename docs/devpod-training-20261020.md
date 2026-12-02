# 开发机两阶段试跑：2026-10-20

本轮只提交md-pmg代码、更新4条验证动作的ERP索引，再在
`root@172.21.0.134:22`使用2张A800依次试跑Tokenizer与Root／Body。
不提交Infra正式训练，不修改其他任务。

数据范围沿用上一轮真实小样本：2条训练、2条验证，各含平地与楼梯。
3812条“楼梯、走、跑、弯腰”数据尚未转换成md-pmg缓存，不属于本次4条试跑。

## 执行

1. 提交并推送已经完成的独立工程及审查修复。
2. `scripts/refresh_erp_indices.py`读取旧缓存及同源ERP的capture帧号，
   只更新观测索引与相应哈希，写新目录；不重算FK、场景或深度。
3. 为两阶段各准备独立YAML，用`torch.distributed.run`的2个rank顺序训练。
   第二阶段读取第一阶段最终Tokenizer checkpoint与latent统计量；
   Tokenizer全部冻结，Root和Body联合训练。
4. 验证checkpoint步数、有限损失、冻结状态、评测输出和SwanLab阶段日志。
5. 提交、推送新增脚本、配置与试跑记录。

两阶段已完成，结果见下方。试跑用于验证执行链路，
不以短训重建误差宣称生成质量已合格。

## 两阶段配置

`configs/devpod_tokenizer.yaml`：200步，全局batch128，microbatch32。
`configs/devpod_generator.yaml`：200步，全局batch32，microbatch8。
两阶段使用FP32；网络、优化器及损失权重不变，短训warmup为10步。
四条缓存共959帧训练、1726帧验证；长窗口可能只分到较长的平地轨迹。
这些数据不能代表正式小数据集的动作/场景分布。

开发机任务不具备SwanLab云端凭据，显式使用offline模式，各阶段独立run，
同时保存JSONL。不会把日志静默丢弃或声称已上传云端。

```bash
# 在仓根运行。
export PYTHONPATH="$PWD/algo/md-pmg/src${PYTHONPATH:+:$PYTHONPATH}"

# 先更新索引；output必须为新目录。
python algo/md-pmg/scripts/refresh_erp_indices.py \
  --cache /actual/old-md-pmg-cache \
  --erp-cache /actual/original-erp-cache \
  --output /data/nas_ray/motion_datasets/md_pmg/smoke4-25hz-erp-index-20261020

# 顺序试跑；Tokenizer失败时不会启动Root/Body。
CUDA_VISIBLE_DEVICES=0,1 MD_PMG_PYTHON=/opt/miniforge/envs/isaacray/bin/python \
  bash algo/md-pmg/scripts/run_devpod.sh
```

直接调用单阶段时，沿用README的`--set`覆盖参数；`run_devpod.sh`只读取上述两份
YAML，不引入另一套参数定义。试跑依赖放在测试目录的`deps/`并加入`PYTHONPATH`，
不升级或降级开发机已有包。

## 实际结果

开发机使用GPU 0、1，两阶段均正常退出，未占用其余GPU。网络尺寸使用上述正式设计，
仅数据量和训练预算缩小。

| 阶段 | 完成步数 | 全局batch / microbatch | 最终训练总损失 | SwanLab独立run |
|---|---:|---:|---:|---|
| Tokenizer | 200 | 128 / 32 | 7.02720 | `t63llhy4` |
| Root／Body联合训练 | 200 | 32 / 8 | 4.22781 | `6az3fkeo` |

损失来自不同训练目标，不能跨阶段比较优劣。200步不足以判断生成质量。

- 两阶段均保存100、200步checkpoint，最终文件中的`step`均为200。
- Tokenizer最终checkpoint包含可用latent统计量。Root／Body训练后，
  Tokenizer全部参数和buffer与该checkpoint逐项完全相同。
- 每阶段有21次JSONL记录（第1步及每10步）。直接解析SwanLab二进制日志：
  两个run均已结束，Tokenizer的7项、生成器的14项训练/性能指标均记录至第200步。
  日志为offline，未上传云端。
- 两阶段分别评测8个平地／楼梯样例，汇总指标均为有限值。
  `quality_acceptance: false`表示未进行生成质量验收。
- ERP索引缓存共4条轨迹、2685帧、8055个索引，修正254项。
  逐项比较确认：除`observation_index`外所有payload内容保持一致，
  原缓存文件哈希未变，新缓存记录的文件哈希正确。
- 本地86项测试通过，包含固定官方ARDY版本的数值对照。
  DeepSeek只读审查未发现明确缺陷；其沙箱无法创建临时文件，测试由主进程另行执行。
  CI覆盖登记审计通过；未据此宣称远端CI通过。

原始缓存的观测时间使用浮点运算，边界处可能错选前一帧或误判失效。本次更新使用
50Hz整数帧号：延迟分别为3／4／5帧，观测有效年龄不超过15帧。
原始扫描和动作不重算。

## 产物位置

以下绝对路径均位于上述开发机可访问的`baidu_bd_a800` NAS：

| 内容 | 路径 |
|---|---|
| 更新后的4条缓存 | `/data/nas_ray/motion_datasets/md_pmg/smoke4-25hz-erp-index-20261020` |
| 试跑根目录 | `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/devpod-smoke-20261020` |
| Tokenizer最终权重 | 试跑根目录下`tokenizer/step-0000200.pt` |
| Root／Body最终权重 | 试跑根目录下`generator/step-0000200.pt` |
| 产物核验记录 | 试跑根目录下`verification.json` |
| 分阶段日志 | 各阶段目录下`metrics.jsonl`、`swanlog/` |
| 两阶段评测 | 试跑根目录下`eval-tokenizer/report.json`、`eval-generator/report.json` |

开发机源码与隔离依赖位于`/tmp/md-pmg-devpod-28zle1`，属于临时工作目录。
可复用配置和脚本已保存在Git；权重与缓存保存在上述NAS目录。
本轮未提交Infra正式训练，3812条数据的完整转换仍未执行。
