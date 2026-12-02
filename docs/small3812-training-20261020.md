# Small3812 正式训练准备

状态：**2026-10-20 20:57（北京时间），开发机8卡Tokenizer正式训练已启动**。本轮未提交Infra任务，也未启动Root／Body。不作任何训练后模型质量声明。

## 本轮开发机执行

- 开发机：`root@172.21.0.134`，8张A800 80GB。
- 固定训练代码：`09d98544a643bf8d0b71725192f4945ed485c46a`；从该commit导出源码，不同步未提交工作区。
- 配置：`configs/small3812_tokenizer.yaml`；从头训练100,000步，全局batch128，microbatch上限32。微批和总batch的区别见下文。
- SwanLab：`Huangpx/md-pmg-rxp2-small3812`，云端模式；凭据仅置于开发机用户私有配置，已验证账号认证。
- 本次run：[tokenizer / 5qsjhmjh](https://swanlab.cn/@Huangpx/md-pmg-rxp2-small3812/runs/5qsjhmjh)。启动检查确认8个训练rank存活，已进入梯度更新；早期吞吐约48步/秒，不代表完整训练平均速度。
- 输出：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-v2-20261020/tokenizer`；启动记录、完整日志与checkpoint放在同一目录。
- 输出内的`launch.json`记录完整源码SHA、源码归档哈希、配置哈希、缓存manifest哈希、进程及SwanLab run；`source-09d98544a643.tar`保存本次运行的源码，`run_tokenizer_8gpu.sh`保存启动命令，`train.log`为完整进度日志。
- 下文16卡双阶段YAML保留为未来提案，已固定到同一源码SHA；它不是本次开发机运行入口。

在固定源码快照的`algo/md-pmg`目录运行：

```bash
PYTHONPATH="$PWD/src:/tmp/md-pmg-devpod-28zle1/deps:/tmp/md-pmg-test-8XZ3fM/deps" \
  /opt/miniforge/envs/isaacray/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 \
  -m md_pmg.cli train --config configs/small3812_tokenizer.yaml
```

## 数据与证据

完整缓存：
`/data/nas_ray/motion_datasets/md_pmg/small3812-25hz-v2-20261020`。源输入只读，并与输出分离：

- 动作源：`/data/nas_ray/motion_datasets/md_mogen/stairs-walk-run-bend-20261019/cache/manifest.json`
- ERP源：`/data/nas_ray/motion_datasets/md_mogen/stairs-walk-run-bend-20261019/erp`
- 转换输出：上述`small3812-25hz-v2-20261020`路径

缓存含3812条clip（3735条训练、77条验证）、1,370,954帧25Hz动作、18,752个场景变体和2,693,590个ERP capture，缓存payload为9,798,671,430字节。每条clip只存一次FK；各场景变体分别存支撑、几何和ERP索引。原始ERP深度采用绝对引用复用，不复制深度payload。

缓存manifest的SHA-256为
`d8ae4e4b2b84c52371e67d4b506d842d5d4e34989662f64b155ae4830b91c175`。缓存内`validation.json`的全量审计已通过全部clip、文件、哈希和映射检查。累计2612个非水密或非凸mesh组件未参与穿透检查，但仍保留在扫描和支撑数据中；该计数按变体累计，不是唯一场景对象数。

`include_variants: true`只导入源ERP manifest中每条记录已列出的场景变体，不生成新场景或ERP。当前源中选择的训练clip各有5个变体，验证clip各有1个，故场景变体总数为3735×5+77。

ERP索引修正使用原始50Hz整数帧计算60/80/100ms延迟及300ms观测有效期。`scripts/refresh_erp_indices.py`只将旧v1缓存复制到新目录，更新`observation_index`及哈希后仍写出v1 schema，不重算FK或ERP扫描，也不会升级为v2。v2是`motion-once/scene-sidecar`独立schema（动作只存一次，场景变体存于sidecar），其准备流程直接采用同一修正规则。当前v2缓存已含修正索引；该脚本只接受v1输入，禁止在v2上运行。

## 16 GPU提案

| 阶段 | 步数 | 全局batch / 微批 | 输出 |
|---|---:|---:|---|
| Tokenizer | 100,000 | 128 / 32 | `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-v2-20261020/tokenizer` |
| Generator（Root＋Body） | 100,000 | 512 / 64 | `/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-v2-20261020/generator` |

两阶段均使用FP32、AdamAtan2、学习率`2e-5`，模型和损失配置相同。生成器读取
`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-v2-20261020/tokenizer/step-0100000.pt`；文件名对应Tokenizer的100,000步最终checkpoint。生成器加载冻结Tokenizer，并在运行时检查相关模型合同。

提案是在16个GPU上运行一个`robot_trainer`任务；同一组分布式训练进程通过`scripts/train_sequence.py`顺序执行Tokenizer和Generator，两个阶段之间不释放GPU。`train()`每阶段各初始化并结束一次日志，且两阶段输出目录名不同，因此各自产生独立SwanLab run。提交时由现有Infra注入凭据，仓库中不得写入SwanLab secret。

微批是每次前向、反向计算的样本上限，不是每卡固定batch。每步按各rank合法窗口数量分配样本，总和仍为128或512；局部样本超过微批上限时累积梯度。

## 准备与依赖

已完成的缓存无需重跑CPU转换。如确需完整重建，`configs/prepare_small3812.yaml`使用CPU、32个worker、每worker一个线程，并须保持上述源/输出分离。

正式任务安装`adam-atan2-pytorch==0.4.1`、`swanlab==0.9.4`和`warp-lang==1.11.1`。固定Warp是因为完整数据开发机验证使用1.11.1，不能假定镜像已自带该包。

缓存审计可只读复验。输出JSON必须位于缓存外，其父目录须预先存在；脚本不会自动重建缓存：

```bash
PYTHONPATH=algo/md-pmg/src python algo/md-pmg/scripts/validate_cache.py \
  --cache /data/nas_ray/motion_datasets/md_pmg/small3812-25hz-v2-20261020 \
  --workers 16 --output /an/existing/report-directory/cache-validation.json
```

## 提交前条件

1. 审查最终diff和测试。
2. `algo/md-pmg/jobs/small3812_16gpu.yaml`已固定到上文源码SHA；提交前确认远端存在该commit，不得改回分支名。
3. 确认现有Infra注入云端SwanLab凭据，且不写入仓库。
4. 只提交一个`md-pmg-small3812-tokenizer-generator`任务。

此处仅指未来Infra双阶段任务，本次按上文开发机方式运行Tokenizer。

## 执行验证边界

完整数据开发机验证使用172.21.0.134上的8张A800：在同一`torchrun`进程中先以128/32运行Tokenizer 100步，再以512/16运行Generator 20步。两阶段损失均保持有限；各阶段均完成独立的离线SwanLab run并记录到最终步；生成器训练未改变Tokenizer状态。验证覆盖平地和楼梯条件下8个Tokenizer重建案例，以及4步和10步生成器评测。这些结果只证明执行与数据链路可运行，不证明模型质量。

最终合入条件复用修改、将生成器微批上限改为64后，又完成同样的8卡Tokenizer 100步＋Generator 20步；两阶段日志与冻结状态再次通过核验。

运行证据归档目录：
`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-validation-20261020/`。

- `full-check/verification.json`：初次8卡训练、冻结和评测核验。
- `full-check-final/verification.json`：最终代码、微批64的8卡复验。
- `full-check/cache-validation.json`：独立脚本对全部3812条、18752个配对的只读复验。
- `full-check/gradient-comparison.json`：同一批9个样本，单卡与双卡5＋4分配、微批4的梯度对照。
- `full-check/geometry-differential.json`：独立旧CUDA实现与融合CUDA实现的数值、梯度、耗时和显存对照。
- `full-check/micro-{16,32,64}/performance.json`：完整生成器训练步的微批探针。
- `full-check/eval-tokenizer/report.json`、`eval-generator4/report.json`、`eval-generator10/report.json`：8个平地／楼梯样例，检查有限值及评测链路，不作为质量达标证据。

## 实际优化与测量

| 改动 | 原有开销或缺陷 | 本次处理 |
|---|---|---|
| 完整场景导入 | 原转换只处理基础场景，未读取源清单中的扩增配对 | 按原清单读取各变体的几何、支撑、ERP及索引；动作FK只计算、保存、驻留一份 |
| 离线准备 | 单进程依次解析与查询支撑面 | 32个CPU进程、每进程1线程；支撑查询先剔除水平范围外的三角面 |
| 训练加载 | 逐片搬入GPU后再拼接导致额外显存峰值 | CPU拼接后批量搬入GPU；Tokenizer不加载ERP、扩增场景与几何查询器 |
| 穿透监督 | 构造点×物体×面的稠密中间张量，并保留归约反向图 | 融合Warp CUDA查询，保存获选平面法向量供一阶反向；保持原距离定义和梯度边界规则 |
| Root条件 | 同一前向中为Body和Decoder重复构造 | 复用结果；Body继续读取detach值，Decoder保留对Root的梯度；引导混合Root后仍重新构造 |

同128条基础动作的准备探针：8／32／64进程分别22.70／10.05／11.37秒，因此选32进程。全部3812条转换用时142.5秒，最终只读全量复验19.17秒。ERP直接复用，无重新扫描。

几何查询对照均为16段×52帧×896个机器人表面点，包含前向和反向，排除加载、FK及网络计算：

| 场景 | 旧CUDA | 融合CUDA | 最大距离差 | 点梯度差 |
|---|---:|---:|---:|---:|
| 实际扩增场景，最多54个凸块、每块321个面 | 3600.05 ms | 1.76 ms | 2.38×10⁻⁷ m | 0 |
| 受控复杂场景，76个凸块、每块最多321个面 | 5843.38 ms | 7.29 ms | 1.19×10⁻⁷ m | 0 |

上述数值是查询内核加速，不能换算成整步训练的同倍加速。全局batch64的完整生成器训练探针，每组50步，采用第20至50步的热身后平均值：

| 微批上限 | 平均整步耗时 | 峰值已分配显存 |
|---|---:|---:|
| 16 | 236.25 ms | 25.18 GiB |
| 32 | 165.11 ms | 25.87 GiB |
| 64 | 141.26 ms | 26.80 GiB |

三组分别在独立A800上并行执行，使用同一数据、模型、全局batch和长度采样种子；微批划分改变了随机数调用顺序，样本不是逐个相同。这是吞吐比较，不是精度消融，也不能据此承诺16卡吞吐。正式生成器全局batch仍为512。

双卡原始梯度的相对L2误差：Tokenizer为2.93×10⁻⁷，Generator为7.05×10⁻⁷。AdamAtan2首步对接近零梯度的符号敏感，更新不是逐位相同；有显著梯度的参数最大更新差为7.28×10⁻¹²。优化器未改。

集成后CPU测试110项通过，5项CUDA测试在CPU环境跳过；开发机GPU测试8项通过，包含这5项。官方参考数值对照已在固定ARDY版本上执行。仓库覆盖审计命令通过；未提交远程CI，也未验证16卡跨节点运行或云端SwanLab凭据。
