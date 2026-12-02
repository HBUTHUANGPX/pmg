# ARDY：数据、网络、训练和连续生成

## 0. 版本、证据与阅读规则

核对日期：2026-10-20。源码基线：[`nv-tlabs/ardy@693f74d`](https://github.com/nv-tlabs/ardy/tree/693f74d13b3d04a0a22ce127ee79c929dd89756b)。本地只读核对检出位于 `/tmp/ardy-size.XWTdeR/ardy`；其 `HEAD` 为 `693f74d13b3d04a0a22ce127ee79c929dd89756b`，下方两个官方源码文件在该检出中干净。数值尺寸以公开的 [G1、25 Hz、Horizon8 配置](https://huggingface.co/nvidia/ARDY-G1-RP-25FPS-Horizon8/blob/main/config.yaml) 为准；已核对 [Horizon52 配置](https://huggingface.co/nvidia/ARDY-G1-RP-25FPS-Horizon52/blob/main/config.yaml)，网络尺寸相同，单次生成长度不同。论文是 [A Generative Motion Rig for Artist-Driven Motion Authoring](https://research.nvidia.com/labs/sil/projects/ardy/assets/ardy_paper.pdf)。

本地检出的关键源码哈希为：`ardy/model/diffusion.py` = `783122d3d2782043e956f106ac420d601fcfb653ae4d60e0937f9b41b9887d70`；`ardy/model/autoencoder/transformer.py` = `245a9041f67a26c38d307d55568427773a0e3da477cd0b827b0dae0b42e00407`。`algo/md-pmg/scripts/verify_reference.py` 可用同一检出的绝对路径运行两处源码奇偶校验并输出这两个哈希；它不克隆仓库、不访问网络。

- **代码事实**：可从固定版本的函数、配置直接确认。
- **论文事实**：公开代码没有完整训练入口，只能确认论文写明的目标或预算。
- **补全方案**：为 RXP2 落地而指定的细节；集中写入另一份文档。

`Horizon8` 指一次生成 **8帧**，25 Hz 下为0.32秒；它不表示8个 latent。官方也发布了 G1 `Horizon52`，一次52帧、2.08秒。不同 horizon 是不同训练模型，不能把修改运行时长度当成已验证的变长生成。

## 1. 统一符号

| 符号 | 意义 |
|---|---|
| $N,T,J$ | 批量中的动作数、动作帧数、骨架节点数；节点0为 Root |
| $f,\Delta t$ | 帧率与帧间隔；G1 为 $f=25,\Delta t=1/f$ |
| $P,K$ | 每块帧数与块数；$P=4,\ K=T/P$，一个块对应一个 latent |
| $p_{t,j},Q_{t,j}$ | 第 $t$ 帧、第 $j$ 个节点的世界位置和世界旋转矩阵 |
| $\psi_t$ | 水平朝向角；官方从左右髋位置计算 |
| $b_t,g_t,r_t$ | 身体特征、显式 Root 状态、供 Decoder/Body 使用的 Root 运动条件 |
| $x_t=[g_t,b_t]$ | 完整显式动作特征；方括号表示沿特征维拼接 |
| $c_t,m_t$ | 已知动作条件及其逐通道掩码；$m=1$ 表示该值已知 |
| $u_k,z_k$ | 第 $k$ 块的原始 FSQ 数值、标准化后的 latent |
| $H,G,F$ | 历史、当前生成段、生成段之后的条件范围，各自的帧数 |
| $s,S$ | 扩散时间步及基础步数；$S=10$。$s$ 与动作帧索引 $t$ 无关 |
| 帽号 $\widehat{\cdot}$、上标 $*$ | 网络预测、训练数据真值 |

张量尺寸统一写为 `[动作数, 时间长度, 特征宽度]`。`Linear(a→b)` 是共享于所有时间位置的仿射层；它将末维从 $a$ 变为 $b$。`PE` 表示时间位置编码。`FK` 表示按骨架变换树计算各节点位置与旋转的前向运动学。

本文的 **Body** 指身体生成器，对应此前讨论中的 **Pose**；它与 Tokenizer Decoder 是两个网络。FSQ 指逐标量有限级量化；$\mathbb R^d$ 表示由 $d$ 个实数组成的向量。

## 2. 原始骨架动作 → 三种特征

官方内部使用右手 **y-up** 坐标：$y$ 竖直，$x,z$ 水平。以下“世界系”指同一个动作参考系；不等于每帧跟着 Root 旋转的坐标系。

### 2.1 显式 Root 状态：每帧5维

$$
g_t=[p_{t,0}^{x},p_{t,0}^{y},p_{t,0}^{z},\cos\psi_t,\sin\psi_t]\in\mathbb R^5.
$$

朝向通过髋部连线计算。令 $d_t=p_{t,\mathrm{右髋}}-p_{t,\mathrm{左髋}}$，则
$$
\psi_t=\operatorname{atan2}(d_t^z,-d_t^x).
$$

一次连续生成会以选定参考帧平移 Root 的 $x,z$ 原点；**高度不归零，heading 不归零**。Body 中的高度、旋转和速度也不做逐块 heading 归零。

### 2.2 身体特征：每帧 $12J+1$ 维

$$
b_t=\left[
\underbrace{\{p_{t,j}-(p_{t,0}^{x},0,p_{t,0}^{z})\}_{j=1}^{J-1}}_{3(J-1)},
\underbrace{\{\operatorname{rot6D}(Q_{t,j})\}_{j=0}^{J-1}}_{6J},
\underbrace{\{v_{t,j}\}_{j=0}^{J-1}}_{3J},
\underbrace{a_t}_{4}
\right].
$$

- 非 Root 位置：减去本帧 Root 的**水平位置**，保留世界高度；不除去 heading。
- 旋转：所有节点的**世界旋转**。`rot6D` 按顺序拼接旋转矩阵的前两列。
- $v_{t,j}=f(p_{t+1,j}-p_{t,j})$：世界系线速度。有效序列最后一帧复制倒数第二帧的速度；不置零。
- $a_t$：左脚两点、右脚两点的4个接触标记。G1 实际选择 ankle-roll 节点与 toe-base 节点；不能把 ankle-roll 原点称为真实脚跟接触点。

公开特征构造中的接触判据是：
$$
a_{t,j}=\mathbf1\{\|v_{t,j}\|_2<0.15\ {\rm m/s}\ \land\ p^y_{t,j}<0.10\ {\rm m}\}.
$$
这里 $\mathbf1\{\cdot\}$ 表示条件成立为1，否则为0。这是平地高度启发式，不是碰撞力标签。

### 2.3 Root 运动条件：每帧4维

$$
r_t=[\omega_t,v^x_{t,0},v^z_{t,0},p^y_{t,0}],\qquad
\omega_t=f\,\operatorname{wrap}(\psi_{t+1}-\psi_t).
$$

`wrap` 将角差放入 $(-\pi,\pi]$；最后一帧角速度同样复制前一帧。代码名为 `local_root`，其中的水平速度实际仍沿世界 $x,z$ 轴，**没有旋转到逐帧 heading 系**。

G1 的 $J=34$，因此 $b_t:409$ 维，$g_t:5$ 维，$r_t:4$ 维，$x_t:414$ 维。

各类连续特征使用训练数据统计量：
$$
\mathcal N(v)=\frac{v-\mu}{\sqrt{\sigma^2+10^{-5}}}.
$$
$\mu,\sigma$ 分别为对应通道的均值、标准差。显式 Root、Root 运动条件、Body、量化后的 latent 使用各自的统计切片/文件；不要混用。

证据：[特征布局及构造](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/motion_rep/reps/ardy_motionrep.py)、[Root 条件转换](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/motion_rep/reps/base.py)、[差分与 heading](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/motion_rep/tools.py)、[足部判据](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/motion_rep/feet.py)、[标准化](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/motion_rep/stats.py)。

## 3. Tokenizer：动作 → latent → 动作

### 3.1 Encoder

以80帧 G1 动作为例，$T=80,K=20$：

$$
\begin{aligned}
[N,80,409]
&\xrightarrow{\text{相邻4帧拼接}}[N,20,1636]\\
&\xrightarrow{\operatorname{Linear}(1636\to512)+PE}[N,20,512]\\
&\xrightarrow{\text{8层因果 Transformer}}[N,20,512]\\
&\xrightarrow{\operatorname{Linear}(512\to128)}[N,20,128]\\
&\xrightarrow{\text{FSQ}}u\in\mathbb R^{N\times20\times128}\\
&\xrightarrow{\text{量化后统计标准化}}z\in\mathbb R^{N\times20\times128}.
\end{aligned}
$$

Transformer 每层：隐藏宽512、4注意力头、前馈层 `512→1024→512`、GELU、残差、后置 LayerNorm。注意力矩阵的第 $k$ 行只允许读取块 $0\ldots k$。**一个块内的4帧先拼接；因果屏蔽作用于块之间。** 第2块的 latent 可以依赖第1块，不能把20块分别独立编码再声称计算相同。

一层的计算可写为：
$$
h'=\operatorname{LN}\!\left(h+\operatorname{MHA}(h,\mathcal A)\right),\qquad
h''=\operatorname{LN}\!\left(h'+W_2\,\operatorname{GELU}(W_1h'+b_1)+b_2\right).
$$
$h,h',h''$ 分别是输入、注意力后、整层后的隐藏序列；`LN` 为逐位置 LayerNorm，`MHA` 为多头自注意力；$W_1,W_2,b_1,b_2$ 是前馈层的权重和偏置。$\mathcal A$ 是注意力屏蔽：未来块和无效 key 不可读取。4个注意力头各处理128维，合并后回到512维。

FSQ 使用128个标量，每个标量64级，没有 EMA 码本。配置中的 `num_fsq_levels=128` 实际控制标量数；`fsq_level_list=64` 控制每标量级数。模型传递的是128维量化数值，不做 $64^{128}$ 类分类。

依赖 `vector-quantize-pytorch>=1.25,<1.26` 的默认偶数网格为
$$
u_{k,d}\in\{-32,-31,\ldots,31\}/32,\quad d=0,\ldots,127.
$$
$d$ 是 latent 的标量通道索引；编码值范围为 $[-1,0.96875]$，间距为 $1/32$。标准化后的 $z$ 不受这个数值区间限制。

### 3.2 Decoder：Root 条件只在入口拼接一次

输入标准化 latent $z:[N,K,128]$ 和标准化条件 $r:[N,4K,4]$：

$$
\begin{aligned}
z&\xrightarrow{\text{反标准化、网格取整}}u
 \xrightarrow{\operatorname{Linear}(128\to512)}h,\\
r&\xrightarrow{\text{每4帧拼接}}r_{\rm block}:[N,K,16],\\
[h,r_{\rm block}]&:[N,K,528]
\xrightarrow{\operatorname{Linear}(528\to512)+\operatorname{ReLU}+PE}[N,K,512]\\
&\xrightarrow{\text{8层因果 Transformer}}
[N,K,512]\\
&\xrightarrow{\operatorname{Linear}(512\to1652)}
[N,K,4(409+4)]\\
&\xrightarrow{\text{展开时间}}[N,4K,413]
=[\widehat r,\widehat b].
\end{aligned}
$$

$h$ 是 latent 的512维隐藏表示。Decoder 的层数、宽度、注意力头和前馈宽度与 Encoder 相同。源码注释提及“每层合并条件”，实际 `forward()` 在 Transformer **之前合并一次**。

当前公开版本没有训练或启用 Decoder 身体关键帧条件分支。身体条件通过生成器影响 latent；公开 Decoder 直接读取的外部条件只有 $r$。

生成时，最终显式动作使用 **Root 网络输出的 $g$** 和 Decoder 的 $\widehat b$ 拼接。Decoder 返回的 $\widehat r$ 不用于替换 Root 路径：
$$
\widehat x=[\widehat g,\widehat b].
$$

公开解码函数的再次量化为 `round(clamp(u,-1,1)*32)/32`，采用直通梯度。该公式允许额外端点 `+1`，例如输入0.99会取整到1；编码端64级网格没有该端点。这是已确认的实现边界，尚未测量其在生成输出中的出现率。复现时保留并记录，不能擅自把配置64改成65，也不能用一次新的 FSQ 非线性压缩替代取整。

### 3.3 变长和历史

Encoder/Decoder 的线性层不绑定总块数 $K$。输入20块可输出80帧，输入10块可输出40帧。有效长度必须按4帧对齐；注意力屏蔽无效 key，训练损失需要排除无效帧。官方块有效性由4帧的有效掩码取 `all` 得到，因此末尾不足4帧不能作为完整有效块；被屏蔽位置的 query 输出并不自动为零。

因果性还有一个数据边界：输入速度使用前向差分，一块最后一帧的速度可能用到下一块第一帧。因果 Transformer 保证不读取未来**特征块**，不等于原始姿态预处理完全没有一帧前视。在线历史的最后一帧按复制末个有效差分处理。

连续生成的解码输入是
$$
D([z_{\rm history},\widehat z_{\rm generation}],
  [r_{\rm history},\widehat r_{\rm generation}]).
$$
这里 $D$ 是同一个 Decoder；`history` 是保留的历史块，`generation` 是本次生成块。输出后裁掉历史部分，只执行新段。保留多少历史会改变新段可读取的上下文。

证据：[Tokenizer](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/autoencoder/fsq.py)、[Encoder/Decoder 计算](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/autoencoder/transformer.py)、[混合表示与连续解码](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/latent_utils.py)。

## 4. 生成器：一个扩散时间步内部的计算

### 4.1 时间和条件

每次输入分为三段：已发生的 $H$ 帧历史、本次生成的 $G$ 帧、之后 $F$ 帧范围内的约束。历史与未来约束不被当成本次生成目标。约束可在当前段内，也可在当前段之外。

例如25 Hz 下，历史32帧、生成52帧，150帧之后到达的目标仍放在其真实时间位置；不能移到第52帧。网络时间编码以**当前生成段第一块为0**，历史为负索引，后续目标为正索引。

Body 条件取完整动作中的已知通道。$m_t$ 与 $x_t$ 等宽；未知值在标准化空间置0，并保留 $m_t$ 以区分“未知”与“数值为0”。稀疏条件是 link 位姿/Root 信息，不是 FSQ 编号。

**世界位置条件的公开接口限制：**给某帧的非 Root 节点位置时，同帧必须提供 Root 的水平 $x,z$ 位置。`_fill_global_position_constraints()` 用该位置减去水平原点，得到 Body 的位置通道；缺少时会报错。旋转条件无需这一位置换算。因此，“仅给一个手的世界位置、同帧 Root 水平位置完全未知”不属于该公开接口直接支持的调用。

### 4.2 加噪对象

每4帧组成一个混合 token：
$$
y_k=[\operatorname{flatten}(g_{4k:4k+4}),z_k]\in\mathbb R^{20+128}
=\mathbb R^{148}.
$$
`flatten` 仅展开该4帧的特征维。训练随机抽一个扩散步 $s$，对当前生成段加高斯噪声：
$$
y^{(s)}=\sqrt{\bar\alpha_s}\,y^{(0)}
+\sqrt{1-\bar\alpha_s}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$
$y^{(0)}$ 为干净目标，$\epsilon$ 为同形状独立标准高斯噪声，$I$ 为单位协方差矩阵，$\bar\alpha_s$ 为截至第 $s$ 步保留的信号比例。历史保持干净。基础日程为10步 cosine，网络预测干净的 $y^{(0)}$，不是分类编号。

### 4.3 Root 网络

各类 token 通过不同输入投影变为1024维：

| 位置 | 投影前的输入 | G1宽度 |
|---|---|---:|
| 历史 | 干净 Root 块20 + 历史 latent128 | 148 |
| 当前生成 | 带噪 Body latent128 + Root块20 + 已知 Body $4\times409$ + 完整条件掩码 $4\times414$ | 3440 |
| 窗口外约束 | 已知完整动作 $4\times414$ + 同宽掩码 | 3312 |

Root 块中已知的通道在网络入口用条件值覆盖带噪值。再加入时间编码，以及扩散步、文本、首个 heading 的前缀 token，送入 **8层、宽1024、8头、前馈宽2048** 的 Transformer，输出每个生成块的20维 Root 状态，展开为 `[N,G,5]`。

文本先由冻结的 LLM2Vec 得到4096维向量，再投影到1024维。首个 heading 使用 $(\cos\psi,\sin\psi)$ 投影。生成器使用允许各有效输入位置互相读取的自注意力，**没有 Tokenizer 的因果屏蔽**，也没有 ERP 网络。

### 4.4 Body 网络

将干净历史 Root 与本步 Root 预测拼接，再由第2.3节的差分得到 $r$。**此条件转换在训练模式下停止向 Root 回传梯度。**

Body 的输入为：

| 位置 | 投影前的输入 | G1宽度 |
|---|---|---:|
| 历史 | Root运动条件 $4\times4$ + 干净 latent128 | 144 |
| 当前生成 | 预测Root导出的条件16 + 带噪 latent128 + 已知Body1636 + 完整条件掩码1656 | 3436 |
| 窗口外约束 | 与 Root 相同的已知完整动作及掩码；复用该投影 | 3312 |

Body 也采用 **8层、宽1024、8头、前馈宽2048**，输出 `[N,G/4,128]` 干净 latent。它在训练前向中读取 Root 的预测路径；Root 与 Body 在同一生成器训练阶段更新。

本步干净预测重新拼接为：
$$
\widehat y^{(0)}=[\operatorname{flatten}(\widehat g),\widehat z].
$$

停止 Root→Body 条件梯度只切断这一条路径；不要据此推断所有解码损失均与 Root 无关。完整训练损失的反传范围需在训练器里明确，官方公开推理仓库不能证明其未公开训练器的每条路径。

证据：[两段去噪网络](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/auto_latent_twostage_denoiser.py)、[Transformer 与位置编码](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/backbone.py)。

## 5. 训练目标：已公开到什么程度

### 5.1 阶段一：Tokenizer

编码真值 Body，解码时提供真值 $r$，重建 $[r,b]$。论文给出重建训练与权重0.01的足部滑动正则；公开仓库没有完整重建项权重、归约方式和接触输出处理。不能将旧 `md_mogen` 的 $L_q$、插值、recycle 等目标称为 ARDY 官方目标。

论文的滑动项形式为：
$$
L_{\rm skate}=\frac{\sum_{t,j} \widehat a_{t,j}\|\widehat v_{t,j}\|_2}
{\sum_{t,j}\widehat a_{t,j}},
$$
其中 $j$ 只遍历4个足部点，$\widehat a$ 是预测接触，$\widehat v$ 是预测足部速度。分母为0、接触范围约束等实现细节未完整公开。

### 5.2 阶段二：冻结 Tokenizer，联合训练 Root/Body

论文列出四项：

| 目标 | 比较对象 |
|---|---|
| 混合表示去噪 $L_{\rm diff}$ | 干净预测 $\widehat y^{(0)}$ 与真值 $y^{(0)}$，Smooth-L1 |
| 解码动作 $L_{\rm body}$ | 冻结 Decoder 解出的身体与真值身体 |
| 条件满足 $L_{\rm goal}$ | 预测显式动作与已知条件，仅在 $m=1$ 的通道计算 |
| 运动学一致性 $L_{\rm fk}$ | 直接预测的节点位置与预测旋转经 FK 得到的位置 |

论文的总式为四项相加。代码没有公开其完整训练归约、分项权重和所有梯度边界。`冻结 Decoder 参数`仍允许损失穿过 Decoder 更新输入 latent 和生成器。

论文报告 Tokenizer 4M步、batch128；生成器1M步、batch512；均使用 AdamAtan2，初始学习率 $2\times10^{-5}$。这是论文训练预算，不能自动等同于公开 G1 权重的完整训练日志。训练包含随机朝向、变长历史/条件范围及条件丢弃。详细分布未完整公开。依据：论文§3.5、§4.1。

## 6. 使用：多步去噪、解码、续写

1. 将保留历史转换为混合 token；设置本次 $G$ 帧及带真实时间位置的条件。
2. 本次未来初始化为高斯噪声。每个反向扩散步执行一次 **Root→条件转换→Body**。
3. DDIM（确定性采样）利用本步干净预测更新下一步带噪表示。默认基础训练步与采样步均为10；论文另展示4步实时方案，缩步必须使用相应采样时间表。
4. 将全部保留历史 latent 与新 latent 一起送入冻结 Decoder，Root 条件覆盖同一段时间。裁去 Decoder 的历史输出，保留 $G$ 帧。
5. 拼接预测 Root 与身体，转换为骨架动作；保留新历史，推进条件时间位置，再生成下一段。

第3步的数值更新为：
$$
\widehat\epsilon_s=
\frac{y^{(s)}-\sqrt{\bar\alpha_s}\widehat y^{(0)}}{\sqrt{1-\bar\alpha_s}},
\qquad
y^{(s')}=\sqrt{\bar\alpha_{s'}}\,\widehat y^{(0)}
+\sqrt{1-\bar\alpha_{s'}}\,\widehat\epsilon_s.
$$
$s'<s$ 是采样表中的下一个较低噪声步；$\widehat\epsilon_s$ 是由当前状态与干净预测反算的噪声。最终输出令 $\bar\alpha_{s'}=1$，得到 $\widehat y^{(0)}$。不在每步另加随机噪声。

分离式无分类器引导（CFG）调用三种条件组合：
$$
\widehat y=y_{\varnothing}
+w_{\rm text}(y_{\rm text}-y_{\varnothing})
+w_{\rm cond}(y_{\rm cond}-y_{\varnothing}).
$$
$y_{\varnothing}$ 保留历史但去掉文本与空间条件；$y_{\rm text}$ 只加文本；$y_{\rm cond}$ 只加空间条件。两个 $w$ 是运行时引导权重。这会增加网络调用量。

Root 的条件覆盖只发生在网络入口；Root 预测、CFG 合成、采样末步与最终解码均没有把这些条件再次硬回填。因此，约束输入和目标损失不保证精确通过每个条件。官方另有可选运动后处理；原始网络结果与后处理结果必须分开评价。

证据：[采样与连续生成](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/ardy_model.py)、[扩散日程](https://github.com/nv-tlabs/ardy/blob/693f74d13b3d04a0a22ce127ee79c929dd89756b/ardy/model/diffusion.py)、[公开模型和交互说明](https://github.com/nv-tlabs/ardy/tree/693f74d13b3d04a0a22ce127ee79c929dd89756b)。

## 7. 复现时不得混淆的六件事

| 对象 | 已核实定义 |
|---|---|
| 4帧块与整段动作 | 每块4帧，整个 Tokenizer 可以处理多个块 |
| Tokenizer 因果性 | 前块影响后块；4帧块内没有逐帧注意力 |
| Root 两种表示 | 生成 $g:5$ 维；Body/Decoder 使用差分得到的 $r:4$ 维 |
| Body 生成目标 | 标准化的128维连续 latent，解码前回到 FSQ 网格 |
| Decoder 条件 | 逐帧 $r$；没有启用的身体关键帧分支 |
| 连续生成长度 | 单次长度由所训练模型确定；长期长度通过多次续写获得 |
