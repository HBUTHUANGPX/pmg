# 新版Tokenizer 100k验证集评测

两版均训练100k步，全局batch128，lr2e-5，warmup10k。
旧版训练seed20261020，新版20261021；表示与loss也不同，属于版本对比而非严格单因素消融。
使用同一缓存的验证划分（77条动作），固定seed7抽128个窗口，包含平地和楼梯。
程序逐项验证两次评测的clip_id/start_frame完全一致。每窗60帧，25Hz。

| 指标 | 旧joint_fk_v1 100k | 新joint_local_v2 100k |
|---|---:|---:|
| 关节角MAE，rad | 0.04072 | 0.01317 |
| 完整Root相对link位置误差，mm | 6.53 | 3.43 |
| Root完整旋转误差，rad | 0.03515 | 0.04785 |
| 关节角速度MAE，rad/s | 0.61325 | 0.22574 |
| 接触区间足速RMS，m/s | 0.19090 | 0.13326 |
| 接触F1 | 0.92335 | 0.89492 |
| 关节超限比例 | 0.46875% | 0.28598% |
| 首个未来帧接缝关节速度误差，deg/s | 60.28 | 17.27 |

新版关节角误差下降约67.7%，Root相对link位置误差下降约47.5%，
关节速度误差下降约63.2%。Root完整旋转和接触F1退步，不应只报告改善项。
新版腰、臂、腿关节MAE分别0.00684、0.01662、0.01130 rad。
新版关节速度RMS1.17665 rad/s，真值1.18342 rad/s，未通过压平运动幅度获得上述改善。

真实接触区间足速RMS约0.01777 m/s，新版仍为其约7.5倍，滑动还未解决。
新版平均几何穿透约0.0031 mm、穿透样本比例0.0929%，该指标是采样表面点的代理几何查询，
不是完整连续碰撞检测，也不是物理跟踪验收。
Root位置与heading在Tokenizer评测中来自真值；零路径误差及近零heading误差不代表生成能力。

## 产物

NAS目录（开发机172.21.0.134可读）：
`/data/nas_ray/md-ai-kit/jerry.huang/logs/md_pmg/small3812-joint-local-v2-20261021/tokenizer/`

- `evaluation-100k-128cases/report.json`及`motion.pt`：新版完整指标和回放数据。
- `evaluation-baseline100k-128cases/report.json`及`motion.pt`：同窗口旧版对照。
- `step-0100000.pt`：新版最终权重。

本机报告副本：
`/home/jerry_huang/HPX_Loco/local_artifacts/md_pmg/local-v2-100k-20261021/`
内有`local-report.json`、`baseline-report.json`。

结论：关节表征和关节动态重建明显改善，可以继续作为本轮Root/Body冻结Tokenizer。
尚不能将此结论外推为长时动作生成、接触稳定或摔倒恢复能力改善。
