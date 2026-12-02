# Body独立训练准备（2026-10-21）

状态：代码、配置和本地验收已完成；**未启动开发机或Infra正式Body训练，也未停止、重启或改动当前Root训练**。Root通过质量评测后才能启动Body。本轮未commit、push。

## 1. 固定依赖与训练边界

| 对象 | 本轮行为 |
|---|---|
| Tokenizer | 冻结全部Encoder、Decoder、FSQ及统计量；256宽、4层、4头、FFN512，64维×64级FSQ |
| Root | 加载独立训练权重，冻结整个Root及其ERP编码器；3层、512宽、16头、FFN1024 |
| Body | 从头训练；8层、1024宽、16头、FFN1024，拥有自己的ERP编码器 |
| 优化器 | 只接收`model.body.parameters()`；AdamAtan2，FP32 |
| Decoder反传 | 保留输入latent的梯度；不更新Decoder参数 |

正式配置`configs/body_head29_w256.yaml`绑定：

- 缓存：`/data/nas_ray/motion_datasets/md_pmg/small3488-25hz-zup-head29-20261021`。
- Tokenizer：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/tokenizer-3488-w256-l4-20261021/tokenizer/step-0100000.pt`。
- Tokenizer SHA256：`207abf60138ca6b363f8202fb7a2f695919c66eb2a27dd05e4038ea1c334fe1c`。
- 待验收Root：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/root-head29-tokenizer-w256-20261021/root/step-0100000.pt`。
- Body输出：`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/body-head29-tokenizer-w256-20261021/body`。

加载时检查Root阶段、URDF、关节顺序、Root尺寸和Tokenizer文件哈希。拒绝混用另一版Tokenizer对应的Root。Body checkpoint自带冻结依赖和来源哈希，不需要推理时另行猜测Root版本。

## 2. 输入、输出与训练样本

`N`为样本数，`H`为历史帧数，`G`为生成帧数，`F`为窗口外条件帧数；25Hz，每4帧一个latent位置。Body保留变长接口，正式配置沿用`H=4,8,…,48`、`G=52`，总采样范围不超过248帧；本地另测了`G=12/16`等长度，不能据此宣称这些长度已充分训练。

| 输入 | 尺寸／含义 |
|---|---|
| 实际历史Root | `[N,H,5]`，`xyz,cos(yaw),sin(yaw)` |
| 实际历史latent | `[N,H/4,64]`，冻结Encoder重新编码当前输入历史 |
| 本次使用的完整Root路径 | `[N,G,5]`，真值或冻结Root的实际执行输出 |
| 稀疏条件及已知掩码 | 各`[N,G+F,74]`：Root5＋关节／去heading旋转33＋四末端Root相对位姿36 |
| ERP | `[N,2,40,40]`，相机系米制光学深度归一化值＋有效性；不输入相机世界位姿或观测年龄 |
| 带噪未来latent与扩散时间 | `[N,G/4,64]`及`[N]`；训练基础时间步10 |

输出：标准化的干净未来latent`[N,G/4,64]`。冻结Decoder读取**全部历史latent＋未来latent**和逐帧Root条件，输出未来`[N,G,37]`：关节角27、去heading的Root旋转6、足点接触4。保留原Tokenizer的重新量化规则。

Root条件由“历史＋实际使用的未来Root”统一差分得到，顺序为`heading角速度、当前heading系vx、vy、局部z`。位置和heading均参考当前窗口首帧。首尾各4帧Root约束始终提供，包括z；禁止整段Root已知的复制模式。冻结Root不在Body扩散循环中重复执行。

每个microbatch独立随机选约一半样本使用真值Root，另一半使用冻结Root预测，并调用同一个`resolve_root()`得到单位heading和准确回填的实际路径。优化器不更新Root。

历史同样约一半真实、一半生成：从**同一条动作**的较早真实历史启动，使用冻结Root和当前Body四步生成，执行`A=4/8/12/16`帧，将末段作为新历史；不使用其他动作的随机身体种子。生成过程不保留反向图。原参考未来和原参考接缝状态单独保留。关闭生成历史的对照模式不平移窗口，ERP仍与当前采样时刻一致。

## 3. ERP和几何链路

启动时加载轨迹、支撑、ERP及场景，按rank常驻GPU；机器人和各场景BVH只建立一次。每步按GPU场景编号批量选取BVH，不逐样本切换场景或重建mesh。

缓存同时取得旧、新历史末端对应的ERP及**原50Hz采集时刻**。真实历史使用新末端缓存；生成历史在同一采集时刻重扫：关节角／Root位置线性插值，Root旋转最短弧SLERP，只为采集姿态做一次批量FK。相机使用`CameraMount(29°)`，叠加既有光轴下俯20°，水平腰部时总下俯49°。

完全位于真实段的观测保留缓存。最后真实帧与第一生成帧之间的半帧观测也重扫。局部到场景的旋转为`yaw转置 × 局部旋转`；场景坐标仅供射线、支撑和穿透查询，不作为网络输入。

逐sidecar读取时比较相机／标定元数据；启动时核对相机安装定义和5个活动传感器文件哈希。复用既有缓存完整性验收，不在每次训练启动额外重读9GB缓存做全量哈希。

## 4. 损失与梯度

| 项 | 权重 | 对象 |
|---|---:|---|
| latent | 1 | 标准化干净latent的Huber误差 |
| joint | 1 | 标准化关节角MSE |
| root_rotation | 4 | 去heading的Root旋转矩阵误差 |
| fk_position／fk_rotation | 各0.5 | 非Root link相对**完整Root**的位姿；真值来自缓存 |
| joint_velocity | 0.1 | 生成区间内关节角差分速度与真值的Huber误差 |
| reconstruction | 1 | 四个足点接触的MSE；沿用当前Tokenizer的raw_mse定义 |
| goal | 0.1 | 已知身体／末端通道误差；排除Root5通道 |
| joint_seam／tilt_seam | 各0.1 | 实际输入历史到生成首帧的关节／去heading姿态增量变化，与原参考动作对应变化比较 |
| sliding | 0.01 | 实际执行路径上的足点速度；以真值接触、同一支撑物作为门控 |
| penetration | 0.01 | 实际执行机器人表面相对场景的穿透；5mm容差、50mm尺度 |

除latent外的辅助项在1000步内线性增加。滑动和穿透只作用于扩散时间0、1、2的低噪声样本。通过分层均匀时间采样，预先获得固定长度GPU索引，只为低噪声子集生成表面点和查询几何；不使用`nonzero`或布尔压缩引入主机同步。各时间步的边缘概率仍为均匀分布，低／高噪声样本在批内分层。

接缝不以零速度、零加速度为目标。关节接缝比较
`(预测首帧−实际历史末帧)−(实际历史末帧−前一帧)`
与原参考动作的同一二阶差分。预测端只做一次完整FK；先用于Root相对监督，再刚性搬到实际Root路径用于滑动、穿透。生成历史还需要执行前缀FK和采集姿态FK，两者用途不同；不重复计算真值FK。

Root路径停止梯度；Body ERP编码器只接收Body损失梯度。冻结模块不会因`train()`切换或优化器step改变参数／统计量。

## 5. 配置与运行边界

准备预算：100000步，全局batch512、microbatch64，学习率2e-5、warmup1000、梯度裁剪1。按rank合法窗口数分配样本，允许每卡batch不同；零样本rank只做零权重同步。只记录rank0指标，每步一次打包回传，不跨卡聚合指标。

独立SwanLab项目：`md-pmg-rxp2-body-independent`。新训新run；续训保留原run。每5000步原子保存checkpoint及每rank随机状态。每rank独立Warp编译缓存，避免此前的PCH竞争。

Root评测通过后，在已固定源码、依赖和资产的开发机环境中显式运行：

```bash
bash /absolute/checkout/algo/md-pmg/scripts/run_body_devpod.sh
```

脚本不等待后自动开训、不停止Root。环境仍需包含原ERP独立sensor模块及真实mesh资产。当前准备并未部署到运行Root的隔离目录。

## 6. 本地验收和审查

三项实现由DeepSeek Flash分别完成：模型／历史构造、损失、GPU批量重扫；Codex验收集成。另有三个独立只读审查：冻结／DDP、几何／相机、热点。

审查处理：

- 修复历史Root旋转张量的link维混入问题、局部到场景旋转顺序、跨真假历史半帧ERP、零生成历史对照的观测时刻。
- 删除给Request动态挂统计量的做法，统计量由模型持有。
- 将穿透查询前移到低噪声子集；CPU和GPU数值路径、梯度等价性测试通过。
- 增加活动标定与缓存元数据核对，无额外逐文件全量哈希。
- “head29缓存仍用旧零俯角导出器”的审查结论不成立：当前缓存由`erp_view_export.py`第127行调用`CameraMount`导出，非旧`md_mogen.erp_cache._export`。
- 未为很小的临时clone／布尔掩码额外改造公共扫描API；GPU实测主要耗时是生成历史的四步模型前向，未观察到逐样本CPU瓶颈。

本地实际使用最新Tokenizer100k和读取时的Root95k，原始平地、楼梯各1条训练／验证动作，训练动作还各含1个物体扩增场景；使用新head29缓存，未冒用旧视角数据。完整Body尺寸短训16步，然后从第8步按同一预算恢复到16步：冻结参数／缓冲和Tokenizer条件重建逐位不变；随机状态恢复一致。续训Body参数最大绝对差约`1.17e-5`，不声称CUDA浮点训练逐位一致。

完整64样本microbatch的本地前向／损失／反向验证通过，GPU热张量路径未发现CUDA标量回读或GPU→CPU拷贝；日志、配置、checkpoint和启动加载按原工程在CPU处理。代表性阶段耗时：采样2.8ms、生成历史与重扫41.1ms、请求和Root混合8.4ms、Body／Decoder前向12.6ms、目标6.8ms、反向34.1ms。该profile不包含优化器、日志、checkpoint，也不代表A800多卡吞吐；完整脚本峰值约1.90GiB，不包含全量数据常驻。

可复用验收脚本：`scripts/verify_body.py`。结果：`/home/jerry_huang/HPX_Loco/local_artifacts/md_pmg/body-independent-20261021/verification5/report.json`；成对真值／预测Root评测入口也已实际跑通，输出在同级`evaluation-smoke/`。这些是流程验收，16步结果不能证明动作自然性或长期稳定性。

正式多卡Body运行尚未执行；必须先完成Root质量验收，再做首次多卡运行检查。正式Root100k的生成质量和Body长时序稳定性均不由本轮单元／短训通过替代。

验证记录：包内pytest最终254通过、3跳过（未提供官方ARDY对照源码）；Shell语法、相关Python AST、`git diff --check`通过。CI覆盖审计对照现有baseline通过，无本轮md-pmg新增缺口；未运行远端CI，不将本地测试等同于CI通过。
