# Tokenizer：Z-up、64×64 FSQ、小规模监督对照

范围：独立开发候选。未修改开发机正在运行的正式训练、原缓存或其 checkpoint；没有提交 Git 或训练任务。

## 输入、输出及坐标

每帧 Encoder 输入为27个关节角和6维去heading的Root旋转，共33维；不输入接触标签。每4帧组成一个时间位置，Encoder/Decoder保持各2层、宽128、4头、FFN256。FSQ改为64个标量，每标量64级，没有EMA。Decoder输出每帧27个关节角、6维Root倾斜和4个接触值，共37维。

Root路径仍作为Decoder条件。身体重建不额外预测Root路径。本轮没有更改帧率、时间压缩率、采样窗口机制或引入ERP输入Tokenizer。

运行链路统一Z-up：XY水平面、Z高度、绕Z轴heading，URDF局部轴保持原样。窗口原点与heading清除、Root条件、FK、支撑高度、地面距离和CUDA距离梯度均遵循此约定。

原缓存单独转存为`md_pmg.positions.v3`。旧坐标位置`(x,y,z)`变成`(x,-z,y)`；旋转矩阵仅左乘逆基变换，因为URDF的link局部轴没有转换。q、支撑高度、支撑编号、ERP像素和观测索引保持不变，外部ERP引用仍指向原像素缓存。不重新扫描ERP。

```bash
PYTHONPATH=algo/md-pmg/src python -m md_pmg.cache_migration /old/cache /new/zup-cache
```

旧权重不能通过修改配置冒充Z-up权重。新checkpoint记录`coordinate_frame`与`contact_head`；加载生成器时也检查Tokenizer的这两项合同。旧正式训练需要继续使用原固定源码，不应切换到这个候选工作区。

## 原有监督与新增候选

保留：标准化q重建、Root倾斜矩阵误差、每帧Root相对link位置/旋转误差、关节速度误差、GT接触与支撑编号约束的足点滑动。

设第t帧第i个link的窗口坐标位置为p(t,i)，旋转矩阵为Q(t,i)，预测量带帽。Root相对FK会消除每帧Root的整体旋转，单独这两项不能监督Root倾斜；原有直接Root倾斜损失仍然存在。

新增候选使用同一个真值首帧参考变换，对预测和真值一起变换。欧氏距离与矩阵Frobenius距离在这个共同刚性变换下不变，因此直接复用当前窗口坐标的FK结果：

- 固定参考位置损失：所有有效帧、27个非Root实体link和XYZ通道上，平均`((p_hat-p)/0.1m)^2`。
- 固定参考旋转损失：所有有效帧、27个非Root实体link上，平均`||Q_hat-Q||_F^2/6`。

两项默认权重为0，可分别设置`loss.anchor_position`、`loss.anchor_rotation`。每次前向仍只有一次预测FK。真实FK直接读取缓存。这两项提供Root倾斜及关节姿态的共同几何监督；不等价于新增Root路径预测或时间连续性损失。

接触候选`model.contact_head: logit_bce`：损失直接对4个原始logit计算BCEWithLogits；物理输出时只做一次sigmoid。`raw_mse`保留旧MSE行为。两者都不向Encoder输入接触标签。BCE与MSE系数相同不表示梯度尺度相同，应以验证指标比较，不能比较两者总loss高低。

## 小规模对照

入口：`scripts/compare_zup64.py`；详细评测：`scripts/evaluate_zup64.py`。

| 组 | 相对A唯一变化 |
|---|---|
| A | Z-up、64×64 FSQ，原有损失 |
| B | 增加固定参考位置/旋转损失，各权重0.1 |
| C | 直接Root旋转损失权重1→4 |
| D | 接触MSE→BCE，物理输出sigmoid |
| E | B与D组合，用于检查组合效果 |

32条训练动作（16平地、16楼梯），8条选型动作（4+4），另外8条测试动作（4+4）。额外测试集与前40条的原始文件哈希无交集；楼梯源动作家族实际重叠（upstairs01、upstairs08的不同派生轨迹），不能声称独立楼梯泛化。训练按同一初始化、同一批采样窗口、同一随机种子、同一学习率和步数比较。先各2000步，再各10000步从相同初始化重跑；原2000步结果保留。

每组batch32，窗口28/52/80/124帧；FP32、AdamAtan2、学习率2e-5、50步warmup、梯度裁剪1。无ERP读取，无跨卡通信。采样与归一化统计一致。

评测每条动作固定8个窗口，先对动作内平均，再对动作等权平均。报告q MAE、Root旋转误差、实际旋转动态与GT对照、4帧块边界速度误差、两类FK误差、接触整体/切换/稳定期F1及四足点指标、GT接触段滑动。接触F1是逐窗口再逐动作的宏平均，不能与全数据池化F1混用；无阳性窗口按0计。

这些是带真实Root条件的Tokenizer重建测试，不代表Root/Body动作生成、连续重规划或真实跟踪已经改善。小数据、单种子只能用于筛选下一步候选。

## 验收入口

- `scripts/check_zup_migration.py`：旧文件哈希不变、全量q/ERP守恒、FK一致、接触标签一致、采样支撑几何一致。
- `tests/test_zup64.py`：坐标、头语义、共同参考变换不变性、一次FK及CPU/CUDA地面梯度。
- `tests/test_cache_migration.py`、`tests/test_cache_validation.py`、`tests/test_refresh_indices.py`：各场景变体迁移、内嵌/外部ERP、观测索引。
- 官方ARDY参考测试需要`--ardy-reference`；未提供时跳过，不能当作已通过。

性能：本轮没有增加逐步CPU场景处理；同一预测FK复用到所有几何损失。对照耗时在共享本地GPU上测量，只表示本次短训，不代表正式多卡吞吐。
