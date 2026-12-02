# joint_local_v2 顺序训练

## 最新状态：Tokenizer完成，Root/Body修复后已运行

Tokenizer最终100000步权重可加载，`latent_stats_ready=True`。
原顺序任务第二阶段在SwanLab初始化返回401，rank0失败，其他rank在第一次
梯度ALLREDUCE等待600秒后超时。没有生成器checkpoint，不是从中断步数续训。
本次修复每阶段cloud登录强制重新认证，并在开始训练前广播日志初始化异常，
避免其他rank进入梯度同步后才发现rank0退出。未修改模型、loss或训练预算。
401的具体服务端原因（如会话过期）未确认，不将其写成结论。

已使用本次Tokenizer的100k权重单独重启八卡Root/Body，启动器PID17015。
检查到340步、340条主要指标记录，数值全部有限，GPU利用率76%–100%。
SwanLab新run：https://swanlab.cn/@Huangpx/md-pmg-rxp2-joint-local-v2/runs/rwgaacaw
新日志：`/root/md-pmg-local-v2-formal-20261021/root-body-restart.log`。
原日志和已有Tokenzier权重保留。部署中的training.py与本地哈希一致：
`03d91d44e895df6eb39f8bec5be564703102ab9542954dbc54c0c5b4057c3689`。
修复相关测试及全包回归：168通过、3项官方引用测试跳过。

以下为首次提交时的记录。

部署位置：`root@172.21.0.134:/root/md-pmg-local-v2-formal-20261021`。
2026-10-21 已启动后台等待进程15903，等待旧Root/Body启动器15161退出。
旧训练启动时检查约36.8k/100k，仍占用八卡；没有停止旧任务或并发争抢GPU。
等待进程每30秒检查一次。旧进程退出后启动八卡顺序训练。

## 固定内容

源码是当前未提交候选的独立部署快照，不是声称已提交的Git SHA。
基线HEAD：`c94e7e01d8308087d82579cdd245fec5b5b21c36`。
部署归档：`/tmp/md-pmg-local-v2-formal-20261021.tar.gz`。
本机与开发机SHA256一致：
`0df5941421b5efa3df079d12d75222fbd45aaaa89f65eeae16a12111a93ad607`。
运行目录不覆盖旧训练源码。

| 阶段 | 配置 | 步数 | 全局batch | microbatch上限 |
|---|---|---:|---:|---:|
| Tokenizer从头训练 | `configs/small3812_local_v2_tokenizer.yaml` | 100000 | 128 | 32 |
| Root/Body从头训练 | `configs/small3812_local_v2_generator.yaml` | 100000 | 512 | 64 |

数据：`/data/nas_ray/motion_datasets/md_pmg/small3812-25hz-v2-20261020`。
输出根目录：
`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-joint-local-v2-20261021`。
第二阶段加载本次`tokenizer/step-0100000.pt`，包含最终冻结权重对应的latent统计量。
Tokenizer冻结；Root和Body在生成器阶段训练。

沿用`train_sequence.py`在同一八卡分布式作业中按序执行；第一阶段异常时不启动第二阶段。
每阶段完成调用SwanLab finish，下一阶段新建run，不沿用第一阶段step轴。
SwanLab项目`md-pmg-rxp2-joint-local-v2`，cloud模式，run名称为tokenizer/generator；
实际run URL在开始阶段后写入日志，目前等待期间尚无run。

日志：开发机`/root/md-pmg-local-v2-formal-20261021/sequence.log`。
启动命令（等待结束后执行）：

```bash
/opt/miniforge/envs/isaacray/bin/python -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 scripts/train_sequence.py \
  --config configs/small3812_local_v2_tokenizer.yaml \
  --config configs/small3812_local_v2_generator.yaml
```

复用旧环境的依赖目录，未安装或升级依赖。配置合同、缓存/URDF路径及最终权重路径已检查。
顺序执行和v2接口相关17项本地测试通过。此记录仅说明已部署等待，不能视为训练已开始或完成。
