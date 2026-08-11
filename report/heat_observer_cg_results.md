# 热方程观察器的约束共轭梯度结果

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-08-11
- Verification Status: VERIFIED
- Version Label: heat_observer_v4_cg
- Evidence Commit: `8c27764`

## 数学问题

在固定的 31 维热方程离散系统上，寻找 \(S\in\mathbb R^{31\times31}\) 和 \(K_d\in\mathbb R^{1\times31}\)，满足

\[
SA^\mathsf T+C^\mathsf T K_d=A_\lambda^\mathsf T S,
\qquad SC^\mathsf T=C^\mathsf T,
\]

其中 \(A_\lambda=A-\lambda I\)。随后令

\[
P=S^\mathsf T,
\qquad L=-K_d^\mathsf T,
\]

便有

\[
(A-LC)P=PA_\lambda.
\]

因此只要 \(P\) 可逆，误差系统 \(A-LC\) 就与目标矩阵 \(A_\lambda\) 相似。

## 共轭梯度形式

令 \(\bar A=A/\lVert A\rVert_2\)、\(\bar A_\lambda=A_\lambda/\lVert A\rVert_2\) 和 \(G=K_d/\lVert A\rVert_2\)。优化目标为

\[
F(S,G)
=
\left\|S\bar A^\mathsf T+C^\mathsf T G
-\bar A_\lambda^\mathsf T S\right\|_F^2,
\]

满足仿射约束 \(SC^\mathsf T=C^\mathsf T\)。记 \(D=C^\mathsf T\)，约束切空间的正交投影为

\[
Q=I-D(D^\mathsf TD)^{-1}D^\mathsf T.
\]

所有搜索方向满足 \(\Delta S=\Delta S Q\)，从而

\[
\Delta S C^\mathsf T=0.
\]

若

\[
R=S\bar A^\mathsf T+C^\mathsf T G-
\bar A_\lambda^\mathsf T S,
\]

则约束子空间中的梯度为

\[
\nabla_S F=2(R\bar A-\bar A_\lambda R)Q,
\qquad
\nabla_G F=2CR.
\]

共轭梯度使用该二次型的 Hessian–向量积和精确线搜索，不使用确定性 Sylvester 解。随机种子只决定初始点。

## 收敛结果

每个谱移比率使用 20 个随机初值。下表中的误差均取 20 次运行的最大值。

| \(\lambda/|\alpha(A)|\) | 迭代数范围（中位数） | 最大动力学残差 | 最大谱误差 | 最大 \(P\) 相对误差 | 最大 \(L\) 相对误差 |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 3525–3550（3550） | 9.95e-13 | 1.32e-10 | 5.68e-10 | 3.75e-9 |
| 0.5 | 3575–3650（3600） | 1.01e-12 | 1.47e-10 | 2.11e-10 | 7.09e-10 |
| 1.0 | 3600–3675（3675） | 9.34e-13 | 1.42e-10 | 1.42e-10 | 2.49e-10 |

60/60 次运行全部通过原有验收门槛。实现的附加谱移比例分别落在

\[
[0.9999999925,1.0000000048],
\quad
[0.9999999991,1.0000000009],
\quad
[0.9999999996,1.0000000002].
\]

因此随机初值经过共轭梯度后都收敛到同一个确定性解，差异只剩浮点误差。

## 与 Adam 的比较

| 比率 | Adam 动力学残差中位数 | CG 动力学残差中位数 | Adam 谱误差中位数 | CG 谱误差中位数 |
|---:|---:|---:|---:|---:|
| 0.1 | 8.89e-5 | 6.68e-13 | 1.45e-3 | 6.41e-11 |
| 0.5 | 8.11e-5 | 8.00e-13 | 1.45e-2 | 1.03e-10 |
| 1.0 | 8.19e-5 | 6.75e-13 | 5.93e-2 | 7.07e-11 |

Adam 在 80,000 步后为 0/60 通过；共轭梯度在不超过 3,675 次迭代时为 60/60 通过。正式运行总时间也从约 192 秒降至约 14.3 秒。

这表明此前的失败不是方程无解，也不是随机初始化导致不同局部极小值。当前目标是约束线性残差的凸二次函数；共轭梯度利用了固定 Hessian 和共轭方向，而 Adam 没有充分利用这一结构。迭代数超过自由变量维数是有限精度下共轭性逐渐损失的表现，不改变最终收敛结论。

## 结论边界

确定性构造和轨迹数据与 v3 相同；最弱观测快模态的有限时间积分误差仍可能高于 \(L=0\) 基线。新的结论只说明：对当前固定离散系统和三个目标谱移，约束共轭梯度能从所有 60 个预注册随机初值恢复确定性观察器解。

它仍不证明网格细化时 \(P_n\)、\(P_n^{-1}\) 和 \(L_n\) 一致有界，也不覆盖观测噪声、传感器变化或连续无限维热方程。

## 复现证据

- [正式运行汇总](../out/2026-08-11-16-59-heat-observer-cg-formal/summary.json)
- [60 次共轭梯度结果](../out/2026-08-11-16-59-heat-observer-cg-formal/training.csv)
- [正式运行配置](../out/2026-08-11-16-59-heat-observer-cg-formal/config.json)
- [独立复现比较](../out/2026-08-11-16-59-heat-observer-cg-formal-repro/comparison.json)

两次运行使用同一提交 `8c27764`，开始和结束时工作树均干净，源码清单未变化。比较清单中的 128/128 个产物 SHA-256 完全一致。
