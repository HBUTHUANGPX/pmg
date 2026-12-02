# md-pmg：RXP2 的 ARDY 适配方案

## 1. 本轮采用什么

新工程为 `algo/md-pmg`。本设计以 ARDY 为基线，按用户2026-10-20的要求加入 ERP、单次预测 Root、小网络及损失适配。官方事实见 [ARDY参考文档](ardy-reference.md)；该文档保留官方原值，不用本项目数值覆盖。官方 G1 权重只能用于验证官方路径，不能直接变成 RXP2 权重。

| 项目 | 本轮确定的设计 |
|---|---|
| 动作表示 | link 位置、世界旋转、世界线速度、4点接触；由 RXP2 原始关节角经 FK 构造 |
| Tokenizer | 单 Encoder、单 Decoder；各2层、宽128、4头、FFN256；每4帧一块；跨块因果 Transformer；FSQ 128维、每维64级 |
| Root | 单次直接预测；3层、宽512、16头、FFN1024；不输入未来带噪 latent 或扩散时间步 |
| Body | 保留 ARDY 连续 latent 扩散；8层、宽1024、16头、FFN1024 |
| ERP | Root、Body 每层增加交叉注意力；同一观测、两套独立小型编码器，详见第4节 |
| 接触标签 | 足点距实际支撑面小于0.03m、三维速度小于0.05m/s；平地和楼梯使用同一距离定义 |
| 训练阶段 | 先训练 Tokenizer；冻结全部 Tokenizer，再联合训练 Root、Body |
| 时间 | 25 Hz；默认单次生成52帧，13个 latent；历史和窗口外条件按4帧对齐 |
| 条件 | 与官方相同的显式动作通道＋逐通道掩码＋真实时间位置 |
| 文本 | 保留官方4096维文本入口；当前无文本训练时输入零向量，不宣称获得文本控制能力 |
| 保持官方的梯度边界 | Root→Body 条件停止梯度；冻结 Tokenizer 参数，保留解码对输入的梯度 |
| 本轮不改 | link表示、官方坐标和Root条件、Tokenizer因果/量化形式、Body去噪形式、历史与窗口外条件、连续解码 |
| 不引入 | 关节角专用重建头、双 Decoder、历史恢复混训、latent插值/recycle损失、额外地形预测任务 |

25 Hz、4帧压缩和52帧单次生成均取官方 G1-Horizon52 配置。它们替代旧工程的50 Hz、8帧压缩、最长96帧。未公开训练细节采用第6节明确列出的补全值。**“16头”用于本次调整的 Root、Body 及其 ERP 交叉注意力；Tokenizer 保留官方4头。**

用户授权改动之外的模型接口保持 ARDY。单次 Root 带来的必要连带变化有三项：去掉未来噪声输入和时间步前缀；只对 Body latent 加噪；Root/Body 宽度不同，窗口外条件改为各自投影，不能继续共用同一个输出宽度的线性层。历史末帧的速度边界按官方在线可见长度处理，训练采样补全也遵守该边界，详见第6节。没有额外改成 Root 先训、Body 后训的课程。

对应代码已实现；实际运行范围和未完成验证见 [实现记录](implementation-20261020.md)。下文的正式预算和完整验收项目不表示已经执行。

本文统一称身体生成网络为 **Body**，对应此前所称的 Pose。Tokenizer Decoder 负责将 latent 解为动作，Body 负责生成 latent，两者不混用。

## 2. RXP2 骨架与数据

### 2.1 骨架唯一来源

使用 [rx_p2_27dof_1014_nohead.urdf](../../../infra/md-assets/robots/rx/rx_p2_27dof_1014/rx_p2_27dof_1014_nohead.urdf)：27个单轴转动关节、28个物理 link，根为 `base_link`。`waist_pitch_link` 是躯干 link，不充当 Root。

在28个物理节点后增加4个固定足底标记，网络节点总数 $J=32$。其中 $J$ 包括 Root 和虚拟标记；执行器仍为27个。

| 索引 | 标记 | 父 link | 父坐标系偏移，单位m |
|---:|---|---|---|
| 28 | `left_heel` | `l_ankle_roll_link` | $(-0.03855,0,-0.047000244)$ |
| 29 | `left_toe` | `l_ankle_roll_link` | $(0.09275,0,-0.047000244)$ |
| 30 | `right_heel` | `r_ankle_roll_link` | $(-0.03855,0,-0.047000244)$ |
| 31 | `right_toe` | `r_ankle_roll_link` | $(0.09275,0,-0.047000244)$ |

偏移由当前 URDF 鞋底碰撞几何导出，现有 [sole_points](../../md_mogen/src/md_mogen/geometry.py) 可作数值核对依据；新工程不导入旧工程模块。它们是几何采样点，不是实测压力中心。标记位置为 $p_m=p_f+Q_f d_m$，旋转为 $Q_m=Q_f$；$f$ 是父脚 link，$d_m$ 是表中偏移。按本文节点顺序，4个 marker 的父索引为 `[27,27,21,21]`；不能复用旧缓存的 foot index。

物理节点0固定为 Root，其余27节点按“关节对应的 child link”排序。关节顺序：

```text
waist_yaw, waist_roll, waist_pitch,
r_shoulder_pitch, r_shoulder_roll, r_shoulder_yaw, r_elbow, r_wrist_roll, r_wrist_pitch,
l_shoulder_pitch, l_shoulder_roll, l_shoulder_yaw, l_elbow, l_wrist_roll, l_wrist_pitch,
r_hip_pitch, r_hip_roll, r_hip_yaw, r_knee, r_ankle_pitch, r_ankle_roll,
l_hip_pitch, l_hip_roll, l_hip_yaw, l_knee, l_ankle_pitch, l_ankle_roll
```

实际 joint 名在这些词后加 `_joint`，child link 名加 `_link`。原始 NPZ 列序与此顺序可能不同，转换必须按 `joint_names/body_names` 对应。4个标记没有独立关节角。

### 2.2 原始数据到官方坐标

每帧原始输入是关节角 $q_t\in\mathbb R^{27}$、世界 Root 位置 $p_t^R\in\mathbb R^3$、世界 Root 旋转 $Q_t^R\in\mathbb R^{3\times3}$。上标 $R$ 表示机器人外部的右手 z-up 坐标；原始四元数按 `wxyz` 读取。

NPZ 读取合同：`fps`、`joint_names`、`joint_pos[T,27]`、`body_names`、`body_pos_w[T,J_raw,3]`、`body_quat_w[T,J_raw,4]`；$J_{\rm raw}$ 是文件中的 link 数，只用同名 `base_link` 提取 Root。其余 link 真值统一由选定 URDF 重算。原始速度列和两路接触意图不直接替代本设计的线速度和四点接触。

先根据关节名重排，使用同一 URDF 做 FK，获得所有 link 的世界位置与旋转，再附加4个足底点。原始50 Hz 数据抽取每隔一帧作为25 Hz；速度在抽帧后按25 Hz重算，不直接抽取原速度列。

网络内部沿用官方 y-up 代码，使用固定旋转：
$$
A=\begin{bmatrix}1&0&0\\0&0&1\\0&-1&0\end{bmatrix},\quad
p^A=A p^R,\quad Q^A=AQ^R.
$$
$A$ 将机器人世界 z 轴转为网络世界 y 轴；$\det A=1$，无镜像。这里仅改变**世界参考基**；URDF link 局部坐标、joint axis 和 joint origin 保持不变，所以旋转使用左乘 $A$，不再右乘 $A^\top$。

生成训练与推理均以**所保留历史的最后一帧**为水平位置原点，符合官方连续生成的居中方式；不去除高度和 heading。设保存的网络系水平平移为 $o^A=(p^x_{\rm ref},0,p^z_{\rm ref})$，则
$$
p^{A,c}=Ap^R-o^A,\qquad
p^R=A^\top(p^{A,c}+o^A),\qquad Q^R=A^\top Q^A.
$$
上标 $c$ 表示已居中；`ref` 指最后历史帧。连续生成要累计保存该平移。RXP2 heading 选择右/左 `hip_pitch_link` 作为髋节点，按官方髋连线公式计算；前缀 heading 取**所保留历史的第一帧**，不与位置原点帧混淆。

自由旋转骨架的静态 `neutral_joints` 由 `Root位置=0、Root旋转=单位阵、q=0` 的原始 URDF FK 构造，**不乘 $A$**。本资产的 joint-origin 旋转全部为单位阵，零姿态父子位置差就是父 link 局部偏移。世界旋转入口再左乘 $A$；若静态偏移也乘 $A$，FK 会重复旋转偏移。

已有缓存中的 `link_position/link_rotation` 是**完整 Root 系相对量**，不能直接拼入官方 Body。它们必须先恢复世界位姿，再做上述转换。新数据产物独立命名、绑定 URDF 哈希、25 Hz、节点顺序和特征统计；不覆盖旧缓存。

### 2.3 四点接触：0.03m、0.05m/s

四通道顺序固定为左后、左前、右后、右前。设 $h_{\mathcal S}(p^x,p^z)$ 是场景 $\mathcal S$ 在足点水平位置的支撑面高度，$d_{t,j}=p^y_{t,j}-h_{\mathcal S}(p^x_{t,j},p^z_{t,j})$，则
$$
a_{t,j}=\mathbf1\{|d_{t,j}|<0.03\ {\rm m}
\ \land\ \|v_{t,j}\|_2<0.05\ {\rm m/s}\}.
$$
$\mathbf1$ 为条件成立取1、否则取0；$j$ 遍历4个足底点，速度使用25 Hz后的三维差分。支撑集合包含实际平面、台阶和平台。平地 $h_{\mathcal S}=0$；楼梯查询配对的原始几何，不能用世界高度阈值替代。无支撑交点的标签为0，不补造平地。接触仅允许3cm内的几何容差；严重穿透不会被标为正常接触。

这是用户指定的阈值及其楼梯适配，区别于官方单侧世界高度判据。两路 `contact_intent` 不复制成四路标签。原始动作、场景编号、支撑高度和标签生成参数一起保存。阈值收紧后必须统计各数据源接触占比与缺失比例；旧标签不能沿用。

## 3. 输入、输出：RXP2 的精确尺寸

符号：$N$ 为批量动作数，$T$ 为帧数，$K=T/4$ 为 latent 数；$H,G,F$ 分别为历史、当前生成段、生成段之后的条件范围帧数。$p_{t,j},Q_{t,j}$ 为转换到网络世界系后的第 $t$ 帧、第 $j$ 个节点位姿；$v_{t,j}$ 为其前向差分线速度；$\psi_t$ 为 heading；$a_t$ 为4点接触。帽号表示预测，上标 $*$ 表示真值；`hist/new` 表示历史/新生成段。整个 $b$，**包括二值接触通道**，都按训练集各通道统计量标准化；Root 状态及运动条件同样标准化，条件掩码不标准化。

| 名称 | 定义 | 每帧维数 |
|---|---|---:|
| 显式 Root $g_t$ | $[p^x_{t,0},p^y_{t,0},p^z_{t,0},\cos\psi_t,\sin\psi_t]$ | 5 |
| 身体 $b_t$ | 非 Root 水平去平移位置 $31\times3$；世界 rot6D $32\times6$；世界线速度 $32\times3$；接触4 | 385 |
| 完整动作 $x_t$ | $[g_t,b_t]$ | 390 |
| Root 条件 $r_t$ | $[\omega_t,v^x_{t,0},v^z_{t,0},p^y_{t,0}]$ | 4 |
| 稀疏条件 $c_t,m_t$ | 已知的 $x_t$ 通道值、同宽已知掩码 | 各390 |
| Decoder 目标 | $[r_t,b_t]$ | 389 |

`rot6D` 是旋转矩阵前两列的6个数。$\omega_t$ 是相邻 heading 的最短角差乘帧率；最后一帧线/角速度均复制末个有效差分。$c_t$ 未知通道在标准化空间填0，$m_t=0$；已知通道 $m_t=1$。

以80帧为示例，**80是举例，不是模型最大容量**：

| 环节 | 数据变化 |
|---|---|
| Body 输入 | `[N,80,385]` |
| 4帧拼接与投影 | `[N,20,1540] → Linear(1540→128)` |
| Encoder | 2层因果 Transformer，`128宽/4头/FFN256` |
| latent | `128→128 → FSQ(每维64级) → 标准化`，得到 `[N,20,128]` |
| Decoder 条件入口 | latent `128→128`；与 Root 条件 `4×4=16` 拼成144维；`144→128 + ReLU` |
| Decoder 主干 | 2层因果 Transformer，`128宽/4头/FFN256` |
| Decoder 输出 | `128→1556`，因为 $4\times389=1556$；展开成 `[N,80,389]` |

FFN 是注意力层内的两层前馈网络。两个主干均为 GELU、post-norm、dropout0，使用正弦时间编码。每块共用投影权重；第 $k$ 块可读取第0到第 $k$ 块。不存在另一个大窗 Encoder/Decoder。

## 4. Root、Body 和条件路径

### 4.1 Root 一次预测，Body 保留扩散

$k$ 为块索引，$z_k$ 是标准化128维身体 latent。一块4帧。历史仍表示为
$$
y^{\rm hist}_k=[g_{4k},g_{4k+1},g_{4k+2},g_{4k+3},z_k]\in\mathbb R^{148}.
$$
Root 的未来输入只包含**已知条件值及掩码**，不包含真值未来、带噪未来、占位噪声或扩散步。全部条件未知时，仍有时间位置编码及历史、ERP；这时 Root 是确定性预测，不能宣称具备官方随机 Root 的多模态分布。

| 输入位置 | Root：投影到512维 | Body：投影到1024维 |
|---|---|---|
| 历史 | Root块20＋历史latent128＝148 | Root运动条件16＋历史latent128＝144 |
| 当前生成 | 已知Root20＋已知Body1540＋完整掩码1560＝3120 | 预测Root运动条件16＋带噪latent128＋已知Body1540＋完整掩码1560＝3244 |
| 窗口外条件 | 已知完整动作1560＋掩码1560＝3120 | 同样3120维，单独投影 |
| 前缀 | 文本、首个历史heading；无扩散步 | 文本、扩散步、首个历史heading，保留官方顺序 |
| 主干 | 3层，宽512，16头，FFN `512→1024→512` | 8层，宽1024，16头，FFN `1024→1024→1024` |
| 输出投影 | `512→20`，展开为4帧×5维 | `1024→128`，一块一个latent |

两者保留 ARDY 的非因果自注意力、GELU、post-norm、dropout0、相对生成起点的正弦时间编码。Body 的前缀仍为“文本、扩散步、首个heading”；Root 删除中间的扩散步前缀。当前生成与窗口外条件的输入投影不共用参数；Root/Body 也不共用投影，因为输出宽度不同。

设 $E_R,E_B$ 分别为供 Root、Body 读取的 ERP 特征，第4.4节给出其计算。一次训练前向为
$$
\begin{aligned}
(\text{干净历史},c,m,E_R)
&\xrightarrow{\rm Root}\widehat g:[N,G,5],\\
r^{\rm pred}&=\operatorname{convert}([g_{\rm hist},\widehat g]),\\
(z^{(s)},\text{历史},c,m,\operatorname{stopgrad}(r^{\rm pred}),E_B,s)
&\xrightarrow{\rm Body}\widehat z:[N,G/4,128].
\end{aligned}
$$
$G=52$ 是本次生成帧数；`convert` 按第3节差分得到4维 Root 运动条件；`stopgrad` 表示切断这条条件边的反传。上标 $(s)$ 表示第 $s$ 个扩散步的带噪 latent：
$$
z^{(s)}=\sqrt{\bar\alpha_s}\,z^*
+\sqrt{1-\bar\alpha_s}\,\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),\quad s\in\{0,\ldots,9\}.
$$
$z^*$ 为真值 latent，$\bar\alpha_s$ 为官方10步 cosine 日程的累计信号比例，$\epsilon$ 为同形状标准高斯噪声，$I$ 为单位协方差矩阵。只有 Body 的未来 latent 加噪。Root、Body 在同一阶段更新；Tokenizer 全部冻结。

### 4.2 条件如何给

外部请求用“帧索引、节点、字段、目标值”表达。适配器统一转成 $c,m$；训练、离线评测、网页必须调用同一转换。

| 用户条件 | 放入的显式通道 |
|---|---|
| Root 位置 | $g$ 的指定位置通道；包括高度时显式设置对应掩码 |
| Root heading | $g$ 的 cos、sin 两通道一起给 |
| 身体关键帧 | 指定帧的各 link 位置/旋转；只标记真正已知的通道 |
| 手/脚位姿 | 对应物理 link 的位置/旋转；给世界位置时必须同帧给 Root 水平位置；腕原点不等于夹爪工具中心点 |
| 窗口外目标 | 保持原始到达时间，投影为未来条件 token，不挪到52帧终点 |

由单帧关节角和 Root 位姿构造关键帧时，可以得到 link 位姿；**不能凭单帧补出真实线速度或真实接触**，这些通道保持未知。只有相邻帧或明确标签支持时才提供。沿用官方位置约束转换时，同帧 Root 的水平位置必须显式已知；训练不得隐取真值做换算、推理却假设它无需提供。

本轮不额外规定“首尾高度永远已知”。它属于旧 Root 的任务合同。ARDY 通过条件掩码支持不同已知通道；有高度的任务提供高度，无高度的任务不能伪造地面查询值。首段历史、目标和缺失掩码必须在测试报告中写明。

### 4.3 推理和连续解码

先运行一次 Root，得到整段 $\widehat g$；转换成 $r^{\rm pred}$ 并缓存。Body 使用基础10步日程、10步 DDIM、`eta=0`；每步只更新128维身体 latent，Root 不重算、不参与 DDIM。4步作为单独速度/质量对照，使用官方 `9→6→3→0`。

保留官方分离式条件引导（CFG），但把 Root 计算移到循环外：无条件、仅文本、仅空间条件三支的 Root 预测各计算一次，可合并为一个3倍批量的前向；各支 Body 使用各自 Root 条件。最后按同一引导权重组合 Root 和 latent。ERP 与真实历史在三支中保持相同，不用“无文本/无目标”表示“失明”。因此“单次 Root”指无递归去噪；启用 CFG 时仍有多个条件分支的算量。无需引导时只计算一支。

若用 $u,t,c$ 下标表示无条件、文本条件、空间条件三支，$w_t,w_c$ 是引导权重，则组合为
$$
\widehat g=\widehat g_u+w_t(\widehat g_t-\widehat g_u)+w_c(\widehat g_c-\widehat g_u).
$$
Body 在每个去噪步对 $\widehat z$ 使用同一组合式。Root 的组合只做一次；最终 Decoder 使用组合后的 Root。公式保留官方引导语义，不声称大引导权重仍能保证路径自然。

得到新 $g,z$ 后，解码全部保留历史 latent 与新 latent：
$$
[\widehat r,\widehat b]
=D([z_{\rm hist},z_{\rm new}],
   [r_{\rm hist},r_{\rm new}]).
$$
`hist/new` 分别指历史和当前生成段，$D$ 是冻结 Decoder。最终路径取生成器的 $g$，身体取 $\widehat b$；Decoder 自己预测的 $\widehat r$ 不替换该路径。随后去掉历史输出，追加52帧。

计算式中的 $r$ 时，必须**先拼接历史和新段的显式 Root，再以有效长度 $H+G$ 统一差分**，最后切出两段。不能将历史独立差分时复制的末帧速度原样拼上；接缝速度需要使用新段第一帧位置。

默认历史上限48帧；窗口外条件上限148帧，使总输入不超过248帧（25 Hz下约10秒）。它们是本项目默认裁剪参数；官方网络支持其他配置。**本轮启动接口要求至少4帧真实历史**，不声称已覆盖零历史启动。实际历史不足48帧时使用已有完整块；不要伪造历史。默认一次52帧；改变长度需要与训练采样范围一致，不凭网络能接收变长张量宣称任意长度质量相同。

**本轮不在 Root 输出后硬回填已知帧，也不另做低通滤波。**训练及无CFG推理中，给Body、给Decoder、计算损失、输出执行使用同一条预测路径。CFG时各支Body读取各支路径，最终Decoder和执行读取组合路径；报告必须标出CFG权重，不能混称所有分支使用同一路径。条件误差通过损失监督并单独报告；“输入已知”不等于“输出精确满足”。

### 4.4 ERP：图像输入、空间 token、每层交叉注意力

ERP 在本文指已有感知链路输出的深度观测。复用 [md_mogen 的输入编码](../../md_mogen/src/md_mogen/erp_observation.py) 和 [TerrainEncoder](../../md_mogen/src/md_mogen/perceptive_networks.py) 的尺寸与缺失处理，**不复制旧生成器的 PreNorm、AdaLN 或8帧打包**。

设 $d$ 为光学深度（m），$v$ 为逐像素有效标记，$e$ 为网络图像输入：
$$
e=\left[\operatorname{where}(v,\operatorname{clip}(d,0,8)/8,0),v\right]
\in\mathbb R^{N\times2\times40\times40}.
$$
`where` 按有效标记取值，`clip` 截断到指定范围。缺测值不填成平地，非法深度必须在进入 CNN 前被掩码排除。光学深度不等于射线距离；已有扫描器的相机模型、外参和深度定义一起复用，不能只拿一个40×40数组替代该合同。

Root 与 Body 读取同一张观测，但编码器参数独立；每个编码器执行：
$$
\begin{aligned}
[N,2,40,40]&\to[N,32,20,20]\to[N,64,10,10]\to[N,128,5,5]\\
&\to[N,25,128]\xrightarrow{\operatorname{Linear}(128\to W)+PE_{2D}}[N,25,W].
\end{aligned}
$$
三层卷积均为3×3、步长2、padding1，后接 GELU；$W=512$ 用于 Root，$W=1024$ 用于 Body。$PE_{2D}$ 是5×5网格行列的正弦位置编码；25个空间位置保留下来，不全局池化为一个向量。整张无效时，用一个可学习的缺测特征广播到25个位置，再加位置编码。按卷积、投影和缺测向量逐项计数，两套编码器分别159,520和226,080参数，合计385,600，不含生成器交叉注意力；选择独立参数是接口简化，尚无质量消融证明优于共享。

每层的顺序为自注意力、ERP交叉注意力、FFN，均采用 ARDY 的残差后 LayerNorm：
$$
\begin{aligned}
h_1&=\operatorname{LN}(h+\operatorname{SA}(h)),\\
h_2&=\operatorname{LN}\!\left(h_1+
\operatorname{MHA}(Q=h_1,\ K=E,\ V=E)\right),\\
h_3&=\operatorname{LN}(h_2+\operatorname{FFN}(h_2)).
\end{aligned}
$$
$h$ 是本层动作隐藏序列，$h_1,h_2,h_3$ 是三个子层后的结果；`LN` 为 LayerNorm，`SA` 为非因果自注意力，`MHA` 为多头注意力。交叉注意力的 Query 来自动作，Key/Value 来自本分支的 ERP 特征 $E$。Root 每头32维，Body每头64维；均为16头。ERP只编码一次，所有层复用；Body各去噪步复用同一份ERP，不重复跑CNN。

观测取**历史末帧时已经到达的最近一张**，不取未来真值视角。沿用旧缓存的采集和到达时间时按秒换算：旧50 Hz下每5帧采集、3–5帧延迟，分别是0.1s、0.06–0.10s；不能在25 Hz下照抄这些帧数。评测固定0.08s延迟，超过0.30s的旧观测视为缺失。保留旧数据增强：深度均匀扰动±0.05m；10%整图缺失、20%矩形缺失、70%不额外遮挡；矩形边长各抽10–32像素、起点在合法位置均匀抽样。上述是沿用旧ERP的数据适配参数，不属于 ARDY 官方设置。

网络不额外接收相机世界位置、姿态或观测年龄。每条样本绑定一个场景实例；ERP、接触标签、穿透查询使用同一场景及同一扩增变换。只平移/旋转动作、不变换环境或相机，会破坏这种配对。全局旋转增广时，动作、目标、场景同步旋转；相机坐标的深度图保持相同。

当前实现只导入每条原轨迹的原始场景缓存；楼梯宽度/平移和周围物体变体尚未接入转换器。输入增强已实现上述均匀扰动和遮挡，旧传感器的双目Gaussian mismatch模型未迁移。这里的ERP编码适配不等于复用了旧传感器的全部误差模型。

## 5. 网络动作 → 可执行27关节轨迹

网络预测每个 link 的自由3D旋转，RXP2 每个物理关节只允许绕一根轴转动。必须输出两个可区分的结果：

1. `network_motion`：网络直接预测的位置、旋转、速度、接触。
2. `robot_motion`：Root 位姿＋投影后的27个关节角，再统一 URDF FK 得到的动作。

投影依据固定 URDF。对第 $i$ 个关节，$a_i$ 为其单位轴，$O_i$ 为 joint origin 旋转，$\widehat Q_p,\widehat Q_c$ 为父/子 link 的预测世界旋转：
$$
D_i=O_i^\top\widehat Q_p^\top\widehat Q_c,\qquad
q_i=\arg\min_{\ell_i\le q\le u_i}
\|D_i-\operatorname{Rot}(a_i,q)\|_F^2.
$$
$\ell_i,u_i$ 是 URDF 下/上限；$\operatorname{Rot}(a,q)$ 表示绕轴 $a$ 转角 $q$ 的旋转矩阵；$\|\cdot\|_F$ 是矩阵元素平方和的平方根。

无约束主值可直接计算：
$$
\begin{aligned}
C_i&=\operatorname{tr}(D_i)-a_i^\top D_i a_i,\\
S_i&=a_i^\top(D_{32}-D_{23},D_{13}-D_{31},D_{21}-D_{12})^\top,\\
\theta_i&=\operatorname{atan2}(S_i,C_i).
\end{aligned}
$$
`tr` 为对角元素之和；式中 $D_{ab}$ 为矩阵第 $a$ 行、第 $b$ 列。输入先反标准化，并按官方 rot6D 正交化得到旋转矩阵。比较限位内的 $\theta_i+2\pi n$ 及两个限位端点，取误差最小者；$n$ 为使角度进入限位的整数。并列时取最接近调用方参考角度者，未提供参考时以0为参考；仍并列按候选顺序选取。若 $C_i^2+S_i^2<10^{-12}$，沿用上一帧有效角度；第一帧无有效角度时使用限位内的参考角度或0，并返回退化掩码。本资产各关节限位均包含0。

Root 位置取生成的 $g$，Root 完整旋转取 Body 的 Root rot6D。显式 heading 与该旋转可能不完全一致，单独报告差异；不悄悄覆盖旋转。全部 link 和足底标记的位置、旋转随后从这套 Root＋$q$ 重新 FK，避免拼出互不一致的骨架。

这项投影能产生满足单轴和限位的关节角，**不保证足部目标、接触、碰撞或动力学可行**。本轮不添加 $L_q$ 或额外 IK 训练项；投影残差必须与生成质量一起评价，后续确需改目标时另立机器人适配实验。

## 6. 训练：公开公式＋明确补全值

下述损失归约、条件采样和短片处理是本项目的**补全方案**，不冒称官方未公开实现。`mean_valid` 表示只对有效帧及指定通道取平均；帽号表示预测，星号表示真值；所有比较对象必须处于同一标准化/物理空间。

### 数据顺序与统计量

固定顺序为：原始动作转25 Hz → 截取有效窗口 → URDF FK和换基 → 动作与场景同步做水平平移/随机 heading 增广 → 在可见长度内前向差分并复制末个有效差分 → 构造特征和接触 → 标准化。FK位姿、场景几何和ERP可以预存；**有效边界的速度及其接触标签必须重算**。

阶段二先用 $H$ 帧历史构造 $b_{\rm hist}$，其末帧速度复制历史倒数第二帧速度，不读取首个未来真值；未来 $G$ 帧独立构造 $b_{\rm future}$。将两段已经构造好的Body特征拼接，一次因果编码
$$
E([b_{\rm hist},b_{\rm future}])=[z_{\rm hist},z_{\rm future}^*].
$$
$E$ 表示标准化、Encoder、FSQ及latent标准化组成的编码过程。由于因果块注意力，前 $H/4$ 个latent应与 $E(b_{\rm hist})$ 完全相同。未来目标仍读取全部历史上下文；没有把未来各块独立编码。只编码 $H+G$，不编码窗口外 $F$ 的未知身体。窗口外条件按真实到达时间构造。

阶段一训练前固定 motion stats，布局为 `[g:5,r:4,b:385]`，合计394维；显式动作390维是其中的 `g+b` 切片。补全规则：固定随机种子20261020，按阶段二的 $H$、52帧生成段和合法起点分布，全局抽取128,000个训练集窗口；heading 增广从 $[-\pi,\pi)$ 均匀抽取。Body统计采用上述历史/未来边界；Root条件统计仍使用整段Root的官方转换。统计全部有效帧的通道均值和标准差，重叠帧按其抽样出现次数计权；不使用验证集。

阶段一直接使用原始 FSQ 值 $u$ 解码，**不依赖尚未产生的 latent stats**。权重冻结后，使用相同种子、完整 $H+G$ 因果编码上下文，统计有效量化 token 的128通道均值和标准差；阶段二启用 $z=\mathcal N_z(u)$ 及解码前的逆变换。$\mathcal N_z$ 使用官方 $\sqrt{\sigma^2+10^{-5}}$ 分母。保存数据manifest哈希、配置、卡数、采样种子及权重；相同分片和卡数可复现抽样，不额外保存128,000个窗口张量。

这是未公开训练器的边界补全：若直接在原始 $H+G$ 帧上先差分再切历史，历史最后一帧会通过速度读取未来真值。上面的构造按官方在线“可见段末帧复制速度”的规则排除此泄漏，未改变网络或前向差分定义。必须用“固定历史、任意替换未来真值”的测试确认 $z_{\rm hist}$ 和Root输出不变。条件本身指定了未来目标时不适用该不变性测试；测试需固定所有已知条件。

### 阶段一：训练 Tokenizer

1. 在一批中随机抽取同一片段长度：28–248帧、4帧递增；不足该长度的动作不被补成静止尾帧。先抽长度，再从可容纳的轨迹中按合法起点数抽窗口。
2. 从原始关节角和 Root 经 FK 构造 $g,b,r$，做统一水平平移及随机全局 heading 旋转，所有向量/旋转同步变换。每4帧拼块，整个块序列一次经过因果 Encoder。
3. FSQ 后由同一个 Decoder 重建；Decoder 条件用真值 $r$。
4. 本项目重建项取标准化 $[r,b]$ 的有效元素 MSE：
   $$
   L_{\rm rec}=\operatorname{mean}_{valid}
   \left(\widehat{[r,b]}-[r,b]^*\right)^2.
   $$
   不另加关节角头、commitment、EMA、latent 插值或 recycle。
5. 保留0.01滑动项，改为第6.2节的**真值接触门控＋实际 FK 足点差分**，不使用可被网络压低的预测接触作为门控，不用独立预测速度代替实际运动。另加0.1倍速度一致性项，使输出速度与输出姿态对应。总目标为
   $$
   L_{\rm tok}=L_{\rm rec}+0.01L_{\rm slide}+0.1L_{\rm velcons}.
   $$
   Tokenizer 的Root位姿使用真值 $g$ 恢复；计算滑动与速度一致性时不使用 Decoder 预测的 $\widehat r$ 重积分另一条路径。接触输出仍由 $L_{\rm rec}$ 监督；不新加接触分类头或改变 Decoder 输出维数。此处两个辅助项是本项目改动，不能再称为官方原式。
6. 训练后固定权重，重新统计该 Encoder＋FSQ 的逐通道均值/标准差，冻结 Encoder、Decoder。统计量必须绑定同一骨架、帧率、权重。

权重交付保存配置、动作统计量、量化后统计量、数据manifest哈希及Tokenizer权重；manifest保存URDF哈希、骨架/关节顺序。当前未单独统计量化前连续特征。Root和Body都读取该Tokenizer的latent；之后更换Encoder/FSQ时，两个生成分支都需要重新训练或明确做适配实验，不能仅凭128维尺寸相同判为兼容。

优化器与论文预算作为参考配置：AdamAtan2，学习率 $2\times10^{-5}$，batch128，10k线性预热＋cosine，4M更新。实际 RXP2 预算在提交训练前另定；本轮未提交任务。

### 阶段二：冻结 Tokenizer，联合训练 Root、Body

1. 固定 $G=52$，从同一真实轨迹抽连续历史、当前段、后续条件范围；没有跨轨迹历史拼接，也没有生成历史恢复课程。历史 $H$ 从 `4,8,…,48` 抽取；未来范围 $F$ 从 `0,4,…,248-H-52` 抽取。
2. 冻结 Encoder 编码同一上下文中的 Body；不要单独编码未来片段。保存真值 $g^*,z^*$。Root 只读取其中历史部分；未来真值只能进入监督，不能漏入 Root 查询。
3. 生成段和之后的时间范围中采样已知条件。五种模式等概率：无空间条件、稀疏 Root 点、完整 Root 路径、身体关键帧、稀疏手脚位姿。Root 点/关键帧抽1–4个不重复时刻；稀疏手脚条件抽1–4个物理末端及1–4个时刻。包含世界位置的身体/手脚条件同时提供同帧 Root 水平位置，与官方调用要求一致。真实历史始终保留。
4. 有文本标签时使用冻结 LLM2Vec 并以10%概率丢文本；空间条件也以10%概率独立丢弃。无文本标签的运行配置始终使用零文本向量，只训练空间控制；不得用文件名自行编造文本标签。
5. 选择已经到达的ERP并做一次输入增强。Root直接预测 $\widehat g$；每个样本均匀抽一个基础扩散步 $s\in\{0,\ldots,9\}$，只给当前段 $z^*$ 加噪。Body读取预测Root条件，预测干净latent。训练不是每样本连续反传10次网络。
6. 冻结 Decoder 解码“干净历史＋预测未来”，计算下表损失。只监督当前生成段及其与历史相接的差分；窗口外条件只用于输入，尚未生成的未来没有预测值可参与重建。Body训练始终读取本次Root预测，不混入额外的真实Root课程。

历史/生成 token 要求对应4帧均在该有效区间。未来 token 还要求块内至少一个条件通道已知；条件丢弃后重新计算，不把整个 $F$ 范围当成有效观测。padding 不参与注意力 key 或损失。Root 差分、Decoder 有效长度均为 $H+G$，不含 $F$。

| 损失 | 本项目明确采用的计算 |
|---|---|
| $L_{\rm root}$ | 标准化预测Root与真值Root的Smooth-L1，阈值1；每块20维 |
| $L_{\rm latent}$ | Body预测的干净标准化latent与真值latent的Smooth-L1，阈值1；每块128维 |
| $L_{\rm body}$ | 标准化解码 Body 与真值 Body 的平均绝对误差 |
| $L_{\rm goal}$ | 标准化显式通道中的当前段条件误差；每条样本按其已知元素数归一化，再对样本平均；无已知条件的样本取0 |
| $L_{\rm fk}$ | 非 Root 直接预测位置与预测旋转经骨架 FK 得到的位置之差的平均欧氏距离，单位m |
| 官方主体对应项 $L_{\rm base}$ | $\frac{20}{148}L_{\rm root}+\frac{128}{148}L_{\rm latent}+L_{\rm body}+L_{\rm goal}+L_{\rm fk}$ |

原来的混合表示损失按20维Root、128维latent拆开，保留148维均值对应的相对权重；Root这一部分改为直接回归，不再命名为Root去噪损失。新增项见第6.1–6.3节。

骨架 FK 此处沿用 ARDY 的自由旋转骨架计算，**不偷换为投影后的机器人 FK**。物理关节投影在第5节的独立输出适配器中执行；两者差异必须报告。所有几何损失都使用同一份自由骨架 FK 位姿；单轴投影后的穿透另作评测。

计算 $L_{\rm fk}$ 时先反标准化并将 rot6D 转成旋转矩阵。直接预测的非 Root 位置恢复为
$$
\widehat P^{\rm direct}_{t,j}
=\widehat b^{\rm pos}_{t,j}
+(\widehat g_t^x,0,\widehat g_t^z).
$$
$\widehat b^{\rm pos}$ 表示 Body 的位置通道，$\widehat P^{\rm direct}$ 表示恢复的世界位置；与使用**同一预测 Root**、同一静态局部骨偏移计算的世界 FK 位置比较。所有生成样本、有效帧、非 Root 节点共同求平均。

两份 Root 条件数值相同、计算图不同：`r_body = convert(g).detach()` 给 Body 网络；`r_decode = convert(g)` 给冻结 Decoder。解码前向不能包在 `no_grad` 中，也不能复用已 detach 的 `r_body`。

梯度路径固定如下：

| 路径 | 是否反传 |
|---|---|
| Body 网络经 Root 条件转换回 Root 网络 | 否，按官方训练态 `stopgrad` |
| 解码动作/条件/FK 损失经冻结 Decoder 回预测 latent | 是 |
| 上述解码损失经 Decoder 的 Root 条件回预测 Root | 是，采用公开 converter 的可微路径；未声称已核实官方训练器相同 |
| 直接 Root 回归、动态监督及Root条件误差回 Root | 是 |
| 任意损失更新 Tokenizer 参数 | 否 |
| Root、Body 更新自己的条件投影及ERP编码器 | 是，参数不共享 |

生成器参考预算：AdamAtan2，学习率 $2\times10^{-5}$，batch512，1M更新；warmup、cosine 等未公开细节先与阶段一一致，配置中标注为本项目补全值。禁止恢复旧工程的 Decoder 联训。

### 6.1 Root动态：监督真实变化，不奖励静止

令 $p_t,\psi_t$ 为Root位置和heading，$f=25$。在预测未来前拼入最后两帧真实历史，再计算
$$
v_t=f(p_t-p_{t-1}),\quad
\omega_t=f\,\operatorname{wrap}(\psi_t-\psi_{t-1}),\quad
\alpha_t=f(v_t-v_{t-1}),\quad
\beta_t=f(\omega_t-\omega_{t-1}).
$$
$v,\omega,\alpha,\beta$ 分别为线速度、角速度、线加速度、角加速度；`wrap` 将角差放入 $(-\pi,\pi]$。这里使用后向差分以覆盖接缝；**不改变官方输入特征及Decoder条件所用的前向差分**。

记 $\rho(e)$ 为阈值1的逐元素Smooth-L1再取有效均值，定义
$$
\begin{aligned}
L_v&=\rho((\widehat v-v^*)/(1{\rm\,m/s}))
+\rho((\widehat\omega-\omega^*)/(1{\rm\,rad/s})),\\
L_a&=\rho((\widehat\alpha-\alpha^*)/(10{\rm\,m/s^2}))
+\rho((\widehat\beta-\beta^*)/(10{\rm\,rad/s^2})).
\end{aligned}
$$
真值有加速时，预测相同加速应得零误差；禁止替换成 $\|\widehat\alpha\|^2$。第一未来帧也参与速度、加速度监督。沿用旧候选系数0.1、0.01，迁移时将硬编码50 Hz改为25 Hz。

证据：[md_mogen轨迹损失](../../md_mogen/src/md_mogen/root_trajectory.py)；[4000步控制变量试验](../../md_mogen/docs/2026-10-19-staged-root-pose-report.md)中，仅增加0.01加速度项，位置RMSE由0.09848降至0.07439m，加速度误差RMS由103.00340降至83.24062m/s²。该小规模试验仍有严重动态误差，**只支持保留此候选，不能证明本设计生成质量或最优系数**。不迁移旧QR路径修正、强制尾帧高度或额外平滑后处理。

### 6.2 身体速度和足部滑动：从解码位姿计算

记 $\widehat P_{t,j}^{FK}$ 为由预测旋转、静态骨架及当前Root算出的节点世界位置。按官方前向差分和末帧复制规则计算
$$
\widehat v^{FK}_{t,j}=f(\widehat P^{FK}_{t+1,j}-\widehat P^{FK}_{t,j}),\qquad
L_{\rm velcons}=\rho((\widehat v^{\rm channel}-\widehat v^{FK})/(1{\rm\,m/s})).
$$
$\widehat v^{\rm channel}$ 为Decoder独立输出的速度通道，均先反标准化。此项使两个输出表达同一动作，防止“位姿在动、速度通道接近零”。沿用 FK 张量，不重复算一遍真值或预测 FK。

足部滑动仅取4个足底标记。设 $a^*$ 为第2.3节生成的真值接触；相邻两帧都接触**同一个支撑物**且帧有效时，权重 $w_{t,j}=1$，否则为0。静态场景下：
$$
L_{\rm slide}=\frac1N\sum_{n=1}^N
\frac{\sum_{t,j}w_{n,t,j}
\left\|f(\widehat P^{FK}_{n,t,j}-\widehat P^{FK}_{n,t-1,j})/(0.1{\rm\,m/s})\right\|_2^2}
{\max(1,\sum_{t,j}w_{n,t,j})}.
$$
这里$N$是样本数量，$n$为样本编号。Body生成段的第一条差分接上真实历史末帧的足点；Tokenizer只使用自身有效序列中的相邻帧。动态支撑物需要减去表面物质点位移，本轮数据按静态场景处理，不宣称已覆盖移动平台。

实现归约修订：上式的分子、分母先在**每条样本内部**求和，再对批量样本平均；无有效接触的样本贡献0。$L_{\rm goal}$采用相同原则。这样，卡数或微批拆分不改变这两项的样本权重。未改成跨rank按接触点总量加权的目标。

接触门控不依赖预测接触，也不依赖预测速度。此项只约束参考接触阶段，不能保证摆动脚永不穿透、接触脚绝不悬空；仍需报告足底支撑距离。该更改改变了官方滑动项语义与尺度，0.01只是本轮初始系数，不是官方等效权重。

参考 [md_mogen几何损失](../../md_mogen/src/md_mogen/perceptive_geometry_loss.py) 的实际足点差分路径；其旧门控来自预测几何的近支撑度，本轮改用真值接触，避免把旧行为写成已经验证的新行为。

### 6.3 穿透：同一场景几何、固定机器人采样点

从URDF每个物理link的mesh固定采样32个表面点，并记录父link；缓存局部坐标和link均衡权重。虚拟足底标记不新增mesh。对预测自由骨架位姿做刚体变换，得到采样点 $\widehat s_i$。令 $\delta_{\mathcal S}(\widehat s_i)$ 为同一场景实体的有符号距离，外部正、内部负，采用旧实现的5mm容差和5cm尺度：
$$
L_{\rm pen}=\operatorname{mean}_{n,t}
\sum_i\eta_i
\left[\frac{\max(-\delta_{\mathcal S}(\widehat s_{nti})-0.005,0)}{0.05}\right]^2.
$$
$n,t,i$ 分别为样本、帧和表面点索引，$\eta_i$ 使每个有mesh的link总权重相同、所有点权重和为1。不把稀疏ERP像素当作完整碰撞几何；扫描和距离查询绑定同一个场景编号。沿用几何查询的内部负距离做惩罚，不宣称凸体并集的查询是任意场景的精确欧氏距离。非封闭、无法可靠判定内部的mesh仍可扫描，不能伪造有符号距离；排除数量必须写入日志和报告。

该项作用于**解码后的实际生成身体**，经预测latent、Decoder输入Root条件和FK位置回传至Body与Root。保留Root→Body条件边的 `stopgrad`；不另加一套真值身体承载预测Root的代理损失，以免本轮同时引入两种几何目标。Tokenizer阶段不加穿透项，保持其任务聚焦于重建。

阶段二总目标为
$$
L_{\rm gen}=L_{\rm base}+0.1L_v+0.01L_a+
\gamma(i)\bigl(0.1L_{\rm velcons}+0.01L_{\rm slide}+0.01L_{\rm pen}\bigr),
\qquad \gamma(i)=\min(1,i/1000).
$$
$i$ 为优化更新数，$\gamma$ 为前1000步辅助项线性预热。保持官方主损失，不额外添加SNR加权或多步展开反传。系数是待验证的RXP2初值；不是新结果。

穿透减少可能由悬空造成；评测必须同时看接触足底高度、Root高度误差和真实动作本身的穿透。采样点无穿透不构成完整mesh或动力学安全保证。引用 [RobotSurface.from_link_poses](../../md_mogen/src/md_mogen/perceptive_geometry.py) 与上述几何损失即可复用计算方法；不导入旧关节角模型、旧50 Hz常量或整套旧训练器。

### 6.4 从旧项目取什么，不取什么

| 旧实现证据 | 本轮采用 | 不直接搬入 |
|---|---|---|
| [EMA-VQ Root目标](../../md-gmt-lab-6-0/mimic_baseline/source/motionbricks_rx/terrain/objectives.py)：全局Root＋局部速度/高度监督 | 保留直接路径回归，补实际使用路径的速度与加速度监督 | 时长分类头、两段各3层Transformer、时间卷积Decoder |
| [EMA-VQ足点标签](../../md-gmt-lab-6-0/mimic_baseline/source/motionbricks_rx/terrain/geometry.py)：实际支撑面＋足点速度 | 同源场景、接触距离与速度联合判断 | 旧负间隙3mm/正间隙2cm/速度0.15m/s；区域`any`标签复制到所有点 |
| [EMA-VQ Tokenizer](../../md-gmt-lab-6-0/mimic_baseline/source/motionbricks_rx/terrain/tokenizer.py)：q经FK获得位置和速度 | 让实际解码运动参与滑动和速度一致性监督 | q直接输出头、EMA码本、旧速度通道尺寸和归一化 |
| [EMA-VQ穿透](../../md-gmt-lab-6-0/mimic_baseline/source/motionbricks_rx/terrain/objectives.py)：固定mesh点、实际场景、link均衡 | 相同几何思路；使用新自由骨架位姿 | 分类编号的直通one-hot、由Decoder速度重新积分Root、旧0.1系数直接照搬 |
| [md_mogen ERP](../../md_mogen/src/md_mogen/perceptive_networks.py)：深度＋有效掩码、25空间token | 小CNN、缺测处理、每层交叉注意力 | 旧AdaLN、PreNorm、8帧块和额外位置/年龄元数据 |

旧 [ERP完整评测](../../md-gmt-lab-6-0/docs/research/motionbricks-rays-final-57141-20260926.md)中，真实Root条件下关节误差4.098°→3.927°，完整链路却为5.057°→5.122°，楼梯悬脚比例13.05%→18.99%。该次同时改变观测与场景分布，没有分离各损失的贡献；因此只复用已核验的方法，不写成“这些改动已证明生成更好”。新增速度一致性、真值接触门控和新网络下穿透收益均待验证。

## 7. 独立工程的接口与验收

实际代码分为：`skeleton/data/features`（URDF、时间与特征），`tokenizer`（单编码器/解码器），`generator/diffusion/erp`（Root/Body、扩散与感知），`inference`（条件、连续请求及单轴投影），`training/losses/geometry`（训练和监督），`evaluation`（自由骨架与机器人投影两套指标）。

必须先完成以下可重复检查，再声称复现成立：

| 检查 | 对照对象与判据 |
|---|---|
| 官方未改部分复现 | 同一官方G1权重、统计量、输入；比较数据转换、Encoder、量化、Decoder、扩散日程。改过的Root/Body不要求与官方整网输出相等 |
| 机器人数据往返 | 真实 $q$→URDF FK→坐标转换→反转换→关节投影；应回收原始合法姿态及同名关节 |
| 因果和变长解码 | 在固定已构造特征上修改后续块，前面块输出不变；4、8、20块及padding对照；单独测速度前视边界 |
| 条件坐标 | Root、手脚、完整关键帧分别检查；平移/旋转同一场景后，输入条件与输出还原一致 |
| 单次Root | 固定历史、条件和ERP，改变Body噪声及去噪步数，Root输出完全相同；运行计数在无CFG时为1、有CFG时为一次合批3支，不随Body步数增长 |
| ERP | 有效/缺测/部分遮挡；改无效像素不影响结果；跨帧率观测按时间对齐；两分支参数独立、每层ERP路径有梯度；无未来真值视角 |
| 训练梯度 | Root→Body条件无梯度；Decoder参数无梯度但输入latent有梯度；解码/几何损失可回传到Root；独立条件投影与ERP分别有梯度 |
| Root动态损失 | 预测=真值时，匀速、加速及转向样例均零误差；首个未来帧抖动必须被检测；训练及无CFG推理的损失/使用路径逐元素相同，CFG另列组合路径 |
| 接触/滑动 | 四点阈值边界、楼梯支撑、负间隙；预测接触或独立速度改成0不能关闭滑动损失；滑动脚与静止脚对照 |
| 穿透 | 平面、台阶、封闭物体的内外点及梯度；ERP与几何共用场景；统计被排除mesh和原始动作本身穿透 |
| 重建与投影 | q误差、旋转误差、位置误差、足部误差；原始 link 输出与单轴投影后的结果同时给出 |
| 生成 | 无空间条件、Root路径、身体关键帧、稀疏末端、窗口外目标；Body10步与4步分列；分别测真值Root和预测Root |
| 连续生成 | 接缝位置/速度/旋转突变、足部滑动、Root漂移；均与相同任务的真实动作动态范围对照 |

新增损失的效果用相同初始化、样本顺序和预算逐项对照：先只保留 $L_{\rm base}$，再单加Root动态、再比较速度一致性/滑动、再单独检查穿透。Tokenizer改损失会改变latent，生成器对照必须锁定同一Tokenizer，不能混算贡献。这是后续验证要求，本轮不提交训练。

不以重建误差证明生成自然；不以自由骨架可视化证明 RXP2 关节可执行；不以低速度、低加速度单独证明平滑。新增损失的收益未验证，改小网络也不等于已测得推理提速。

### 尚未由公开材料决定的内容

训练损失的精确官方权重/归约、官方条件采样概率、G1权重的完整训练日志没有公开。本设计给出补全规则及用户指定的改动；不能承诺与未公开训练器逐位相同。当前未接文本标注。新接触标签、ERP注入与辅助损失已有短训和功能验证，其生成质量收益尚未验证。
