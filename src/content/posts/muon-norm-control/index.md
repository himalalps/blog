---
title: "范数控制与角步长调度：从 Muon 到 Hyperball"
description: "从 Muon 的更新几何出发，梳理 Muown 的行范数分解、AngularMuown 的显式角步长、有效学习率对齐实验，以及 Hyperball 的调度分析，理解范数控制如何通过有效步长影响训练动态。"
date: "2026-12-11"
lang: "zh-CN"
author: "Haoyu Tang"
bibliography: "ref.bib"
---

# 范数控制与角步长调度：从 Muon 到 Hyperball

在语言模型预训练的优化器配置中，名义学习率往往不等于参数实际迈出的有效步长。权重范数的漂移、优化器内部的隐式状态以及参数与更新方向之间的夹角，都会改变每一步真实的更新尺度。本文整理近期几篇紧密衔接的论文，从 Muon 的更新几何出发，理解范数控制与角步长调度之间的关系。

## 1. Muon 的更新几何与谱范数漂移

记 $\bm W$ 为模型实际使用的权重矩阵，$L(\bm W)$ 为损失函数，$\bm G=\nabla_{\bm W}L(\bm W)$ 为梯度。考虑一步更新的一阶泰勒展开：
$$
L(\bm W+\Delta\bm W)\approx L(\bm W)+\langle\bm G,\Delta\bm W\rangle.
$$
要让损失下降最快，就等价于最小化内积 $\langle\bm G,\Delta\bm W\rangle$。现在给更新施加一个尺度约束：令 $\Delta\bm W=-\eta\bm T$，其中 $\eta$ 为学习率，方向矩阵 $\bm T$ 满足谱范数约束 $\|\bm T\|_2\le1$。代入上式后，最速下降问题转化为
$$
\bm O\in\underset{\|\bm T\|_2\le1}{\arg\max}\;\langle\bm G,\bm T\rangle.
$$
这就是谱范数约束下的最速下降。该问题的闭式解恰好是 Muon 所使用的谱正交化算子
$$
\bm O=\operatorname{msign}(\bm G).
$$
$\operatorname{msign}$ 保留矩阵的左右奇异向量，并将所有非零奇异值归一化为 1，一般实际会使用 Newton–Schulz 迭代。真实场景一般还会带有系数为 $\lambda$ 的 decoupled weight decay，Muon 的更新形式可写作
$$
\bm W_{t+1}=(1-\eta_t\lambda)\bm W_t-\eta_t\bm O_t.
$$
$\operatorname{msign}$ 约束的是“更新方向”的谱范数，而不是权重 $\bm W$ 自身的谱范数。即便加入 weight decay，它也只是对权重做整体收缩，并没有把权重投影回指定的谱范数球，更不能保证 $\|\bm W\|_2$ 逐步下降。在多步累积更新下，权重自身的谱范数依然可能持续增长。

Muown [@lion2026muown] 在一个 500M 模型的 MLP 与 Attention 输出投影层上观测了这一现象：即使引入了 0.1 的 weight decay，权重的最大行范数与谱范数依然会在前期出现爬升，虽然相比完全不做 weight decay 来说已经可控很多。

:::figure
![Muown 论文 Figure 1 左两栏：MLP 层与 attention 输出投影层的谱范数与最大行范数随训练步数的变化，对比 Muon（λ=0、0.1）、Muown（λ=0）与固定行幅值的 Muown](./assets/fig1.png)

图 1：MLP 层（a）与 attention 输出投影层（b）的谱范数（圆点）和最大行范数（方块）随训练步数的变化，对比 Muon（λ=0、0.1）、Muown（λ=0）与固定行幅值的 Muown [@lion2026muown]。
:::


为了定位漂移来源，作者给出了一个精确的代数分解。假设 $\bm W$ 的每一行均非零，提取每行长度构成向量 $\bm g$，并将每行归一化得到单位行方向矩阵 $\bm D$，则有
$$
\bm W=\operatorname{Diag}(\bm g)\bm D,\qquad \|\bm D_i\|_2=1.
$$
由于 $\|\bm W\|_2^2=\lambda_{\max}(\bm W\bm W^\top)$，而
$$
\bm W\bm W^\top
=\operatorname{Diag}(\bm g)\bm D\bm D^\top\operatorname{Diag}(\bm g)
=\|\bm g\|_\infty^2\,\bm P\bm C\bm P,
$$
谱范数的平方可以精确拆成两个因子的乘积：
$$
\|\bm W\|_2^2=\|\bm g\|_\infty^2\,\lambda_{\max}(\bm P\bm C\bm P).
$$
其中第一项 $\|\bm g\|_\infty^2$ 是最大行幅值的平方；第二项 $\lambda_{\max}(\bm P\bm C\bm P)$ 可称为加权相干因子：$\bm C=\bm D\bm D^\top$ 描述单位行方向之间的内积相关性，$\bm P=\operatorname{Diag}(\bm g)/\|\bm g\|_\infty$ 保留了各行相对幅值的分布。如果所有行同比例放大，$\lambda_{\max}(\bm P\bm C\bm P)$ 保持不变，谱范数的变化完全由第一项承担。

代数恒等式本身无法判断哪个因子主导了训练中的漂移，论文的干预实验给出了答案：主导项是最大行幅值。从行幅值中分离出的相干因子（原论文纵轴绘制其平方根）在训练早期变化后便趋于稳定，并未随训练持续上升。将每一行的幅值固定在初始化值，仅允许方向继续更新，谱范数的系统性上升随即消失。

:::figure
![Muown 论文 Figure 1 右两栏：MLP 层与 attention 输出投影层的加权相干因子平方根随训练步数的变化，对比固定行幅值的 Muown、Muown（λ=0）与 Muon（λ=0.1、0）](./assets/fig2.png)

图 2：MLP 层（c）与 attention 输出投影层（d）的加权相干因子平方根 $\sqrt{\lambda_{\max}(\bm P\bm C\bm P)}$ 随训练步数的变化。四种设置都在早期变化后走平，没有随训练持续上升：固定行幅值的 Muown（蓝）稳定在 2.2–2.3，其余三种下降到 1.1–1.3 [@lion2026muown]。
:::

这为算法改造指明了直接的干预对象：显式分离行幅值。

## 2. Muown：将行幅值与方向解耦优化

基于上述诊断，Muown [@lion2026muown] 将第 $i$ 行权重参数化为幅值与归一化方向的乘积：
$$
\bm W_i=\bm g_i\frac{\bm R_i}{\bm r_i},\qquad
\bm r_i=\|\bm R_i\|_2,\qquad
\bm U_i=\frac{\bm R_i}{\bm r_i}.
$$
这里 $\bm g_i$ 是前向传播实际使用的每行权重幅值，$\bm R_i$ 是未归一化的方向变量。根据链式法则，损失对 $\bm g_i$ 与 $\bm R_i$ 的梯度分别为
$$
\begin{aligned}
\nabla_{\bm g_i}L&=\langle\bm G_i,\bm U_i\rangle,\\
\nabla_{\bm R_i}L&=\frac{\bm g_i}{\bm r_i}\left(\bm G_i-\langle\bm G_i,\bm U_i\rangle\bm U_i\right).
\end{aligned}
$$
幅值梯度是原始梯度在单位方向上的径向投影；方向梯度是剔除径向分量后的切向分量，再乘以尺度因子 $\bm g_i/\bm r_i$。

在更新阶段，幅值与方向分别更新：
- 幅值 $\bm g$：在实验实现中使用 Adam 更新；
- 方向 $\bm R$：继续走 Muon 的动量、Nesterov 与谱正交化流程。

最后重新组合出普通权重 $\bm W$ 参与前向计算。整套参数化可以完全封装在优化器状态内部，不改动模型前向结构。

:::figure
![Muown 论文 Figure 4：2.7B 模型的困惑度曲线，以及 124M 模型上学习率与 weight decay 的联合消融](./assets/fig3.png)

图 3：(a) 2.7B 模型在 FineWeb-Edu 上 Muon 与 Muown 的困惑度随训练 token 的变化，Muown 全程更低；(b) 124M 模型训练 5B token 后学习率与 weight decay 的联合消融，Muown 的曲线整体低于同 $\lambda$ 的 Muon，最优值出现在测试过的最大学习率 $6\times10^{-3}$ 处 [@lion2026muown]。
:::

Muown 在实验中展示了两方面优势：
- 收敛质量：在 2.7B 模型配置下（同一数据与 token 预算、各自调优学习率），Muown 的 ppl 低于 Muon；
- 调参稳定区间：在 124M 模型的学习率与权重衰减消融中，Muown 展现出明显更宽的稳定区间——在不少已经导致 Muon 性能明显恶化的较大学习率下，Muown 依然能维持接近最优的结果。

## 3. AngularMuown：揭示隐式角步长衰减并显式化

Muown 的内部表示为 $(\bm g,\bm r,\bm R)$，其中 $\bm r$ 是各行方向长度 $\bm r_i$ 构成的向量。改变 $\bm g$ 会直接改变线性层的输出幅值；但如果把某一行 $\bm R_i$ 整体乘上一个正数 $a>0$，归一化后的方向 $\bm U_i$ 不变，模型前向使用的 $\bm W_i$ 也完全不变。相对于有效权重 $\bm W$，Muown 每一行因此多出了一个对前向计算不可见的自由度——内部方向长度 $\bm r_i$。它虽然不改变当前输出，却决定了同样大小的更新能把方向转过多少角度。

AngularMuown [@huebler2026angularmuown] 从 Muown 的内部状态切入，给出一个几何解释。设更新前的单位方向向量为 $\bm U$，加性位移为 $\bm\xi$。将其正交分解为径向分量与切向分量：
$$
\bm\xi=\langle\bm U,\bm\xi\rangle\bm U+\bm\xi_\perp.
$$
更新后的向量 $\bm U+\bm\xi$ 在原方向上的坐标为 $1+\langle\bm U,\bm\xi\rangle$，垂直方向的长度为 $\|\bm\xi_\perp\|_2$，旋转角 $\theta$ 可以精确写为
$$
\theta=\arctan\left(\frac{\|\bm\xi_\perp\|_2}{1+\langle\bm U,\bm\xi\rangle}\right).
$$
后续的行归一化只改变长度，完全保留这个角度。尽管初始方向梯度经过了切向投影，但随后的动量积累与谱正交化仍可能重新引入径向分量，因此分母上的 $\langle\bm U,\bm\xi\rangle$ 不能省略。当步长较小且径向分量接近零时，旋转角近似等于切向位移长度 $\|\bm\xi_\perp\|_2$。

现在把这一几何视角代回 Muown 的方向更新。把 $\bm R_i=\bm r_i\bm U_i$ 代入并提出公因子 $\bm r_i$，外层的行归一化会消去这个正因子，留下一个 $1/\bm r_i$ 的缩放：
$$
\bm U_{t,i}^{+}=\operatorname{RowNorm}\left(\bm U_{t,i}-\frac{\eta_t s_{m,n}}{\bm r_{t,i}}\bm O_{t,i}\right),
$$
其中 $\bm O_{t,i}$ 是第 $t$ 步正交化更新矩阵的第 $i$ 行，$s_{m,n}$ 是与矩阵形状有关的缩放系数。在小步且径向影响较小的条件下，实际角步长为
$$
\theta_{t,i}\approx\frac{\eta_t s_{m,n}\|\bm O_{t,i}^{\perp}\|_2}{\bm r_{t,i}}.
$$

:::figure
![AngularMuown 论文 Figure 2：同样大小的加性更新作用在不同长度的方向向量上，产生的旋转角不同](./assets/fig4.png)

图 4：同一个加性更新 $\Delta\bm R=\eta\bm O$ 作用在长度不同的方向向量上：$\bm R_{\mathrm{small}}$ 转过的 $\theta_{\mathrm{small}}$ 明显大于 $\bm R_{\mathrm{large}}$ 转过的 $\theta_{\mathrm{large}}$ [@huebler2026angularmuown]。
:::

同一个加性更新，内部方向长度越大，形成的旋转角就越小。随着训练推进，$\bm r$ 不断增长，即便外部名义学习率保持不变，方向的实际旋转也会越来越慢。论文还给出了一个 $\sqrt t$ 增长的理想化直觉：假设每步更新严格切向且能量近似恒定，由勾股定理，新范数平方等于旧范数平方加上一个固定增量，累积下来每行的内部长度满足 $\bm r_{t,i}\sim\sqrt t$，角步长随之呈现 $\theta\sim t^{-1/2}$ 的隐式衰减。真实训练中虽受动量、正交化与训练阶段影响而不严格服从该指数，但机制是明确的：Muown 的内部长度 $\bm r$ 充当了一条隐式的角步长调度。

AngularMuown 因此不再维护会不断增长的 $\bm R$，而是直接保存单位行方向 $\bm U$，并引入一个只作用于方向的显式乘子 $\kappa_t$：
$$
\bm U_{t+1}=\operatorname{RowNorm}\left(\bm U_t-\eta_t\kappa_t s_{m,n}\bm O_t\right),
$$
$$
\bm g_{t+1}=\operatorname{AdamStep}(\bm g_t,\nabla_{\bm g}L;\eta_t),\qquad
\bm W_{t+1}=\operatorname{Diag}(\bm g_{t+1})\bm U_{t+1}.
$$
为了校准角步长，AngularMuown 搭配了两项设计：
- 形状缩放系数：对 $m\times n$ 的权重矩阵，正交化矩阵具有单位非零奇异值，总能量约为 $\min(m,n)$，平摊到 $m$ 行上每行典型长度约为 $\sqrt{\min(m,n)/m}$。取其倒数作为形状缩放 $s_{m,n}=\sqrt{\max(1,m/n)}$，这使不同长宽比矩阵的典型行更新能量处于同一量级。在小步近切向条件下，典型转角可简化为 $\theta_{t,i}\approx\eta_t\kappa_t$（这属于平均能量论证，每行实际切向长度仍需实测）。
- 多项式衰减调度：$\kappa_t=[1+c(t-t_w)_+]^{-p}$，其中 $(x)_+=\max(x,0)$。在 warmup 阶段 $\kappa_t$ 保持为 1，之后平滑衰减。论文在所测设置中发现 $c=10^{-3}$、$p=1$ 表现良好。这种调度无需预先指定训练终点，可以直接用于 WSD 等带分支冷却的训练范式。

实验从两方面验证了这一机制：
- 损失表现：与角度变化相呼应，带衰减的 AngularMuown 在调优配置中取得了更低的损失。原文在 2.5B、5B、7.5B、10B token 的 checkpoint branching 对比中报告了约 1.5×–2× 的等损失 token 加速（相对 AdamW 约 2×，相对 NorMuon 与 Muown 约 1.5×；换算为真实挂钟时间时，需综合考虑每步计算成本与分布式实现）。
  :::figure
  ![AngularMuown 论文 Figure 1：124M 模型 checkpoint branching 实验中各优化器的验证损失](./assets/fig5.png)

  图 5：124M Transformer 在 FineWeb-Edu 上的 checkpoint branching 验证损失。在 2.5B、5B、7.5B、10B 四个分叉点上，AngularMuown 的损失都低于调优后的 Muown、NorMuon 与 AdamW [@huebler2026angularmuown]。
  :::
- 角度轨迹：恒定 $\kappa$ 的 AngularMuown 在稳定期平均转角基本走平；加入多项式衰减后转角逐步下降；Muown 的隐式退火同样表现为转角下降；而带权重衰减的 Muon 则维持在较高的转角平台。
  :::figure
  ![AngularMuown 论文 Figure 3：各优化器在调优学习率下的验证损失与平均转角曲线](./assets/fig6.png)

  图 6：(a) 124M 模型训练 2.5B token 的验证损失；(b) 逐步平均转角 $\bar\theta$。恒定 $\kappa_t\equiv1$ 的 AngularMuown 转角在稳定期走平在约 $0.6^\circ$，带多项式衰减（$\kappa_t\propto 1/t$）的版本转角平滑下降，Muon（$\lambda=0$）、NorMuon 与 Muown 同样下降，而带 weight decay 的 Muon（$\lambda=0.1$）始终高于这三条 [@huebler2026angularmuown]。
  :::

## 4. 有效学习率（ELR）：范数控制的效果能否用调学习率复现？

前文的探索说明，名义学习率相同，实际旋转步长仍会随参数尺度与调度剧烈变化。接下来将视角从“逐行转角”扩展到“矩阵级”，结合 ELR 对齐实验 [@liu2026elr] 与 Hyperball 的转角分析 [@xiao2026nofreelunch]，进一步追问：是否存在更本质的学习率表示，使得对齐这种有效学习率后可以直接复现损失曲线？

引入三个矩阵级度量：
$$
\gamma_t=\frac{\eta_t}{\|\bm W_t\|_F},\qquad
\rho_t=\frac{\eta_t\|\bm O_t\|_F}{\|\bm W_t\|_F},\qquad
\theta_t=\angle(\bm W_t,\bm W_{t+1}).
$$
- 有效学习率（ELR）$\gamma_t$：名义学习率与权重 Frobenius 范数之比；
- 相对更新幅度 $\rho_t$：进一步乘上优化器更新方向的范数；
- 实际转角 $\theta_t$：权重更新前后的夹角，同时取决于切向与径向分量。

在更新范数近似稳定、小步且近切向的条件下，三者之间存在直接对应。

ELR 论文 [@liu2026elr] 设计了一组高度受控的成对实验：先选定一条参考运行，记录其每一步的目标 $\gamma_t$；然后为对比运行指定截然不同的名义学习率曲线，并在每一步强制将权重范数设为 $\eta_t/\gamma_t$ 以锁死 ELR 轨迹，同时固定初始化、数据顺序与全部随机性。结果显示，尽管名义学习率与权重范数的轨迹大相径庭，只要 ELR 轨迹一致，宏观损失曲线几乎完全重合（collapse）。

:::figure
![ELR 论文 Figure 1：Llama-124M 与 Qwen3-MoE-586M 上不同学习率与范数调度在 ELR 匹配后的训练损失](./assets/fig7.png)

图 7：ELR 对齐实验。(a) Llama-124M、(b) Qwen3-MoE-586M，均在 FineWeb 上训练；每组左侧三栏是学习率、权重范数与 ELR 的调度，右侧是训练损失。三条非恒定学习率调度（线性下降、正弦、线性上升）搭配各自的范数调度后，ELR 轨迹与参考运行重合，损失曲线也随之重合，collapse 误差在 $1.8\times10^{-3}$–$4.1\times10^{-3}$ 之间 [@liu2026elr]。
:::

为了更贴近真实机制检验，作者进一步保留对比运行自身的范数演化，不再干预范数，而是只调整其学习率使 ELR 对齐目标运行：
- 复现 Weight Decay：目标为带 weight decay（$\lambda=0.1$）的 AdamW，对比组去掉 weight decay。使用原学习率时两条损失曲线明显偏离；按目标 ELR 调整学习率后，损失重新紧贴目标，平均误差仅 0.0048。
- 复现 Hyperball（MuonH）：以 MuonH 为目标，对比普通带 weight decay 的 Muon。对齐 ELR 后两者同样高度接近，在 7500 步之后（避开初期瞬态）报告的平均误差仅 0.0012。

:::figure
![ELR 论文 Figure 5：以带 weight decay 的 AdamW 和 MuonH 为目标，只调整学习率对齐 ELR 后的训练损失](./assets/fig8.png)

图 8：只调学习率的 ELR 对齐。(a) 以带 weight decay（$\lambda=0.1$）的 AdamW 为目标，去掉 weight decay 的对比运行在原学习率下（蓝）损失明显偏离，按目标 ELR 调整学习率后（红）重新贴合目标（灰虚线），collapse 误差 $4.8\times10^{-3}$；(b) 以 MuonH 为目标对齐普通 Muon，7.5k 步之后的平均误差为 $1.2\times10^{-3}$ [@liu2026elr]。
:::

这说明在这些实验中，范数控制对损失动力学的主要影响，可以通过它所诱导的 ELR 时间序列来复现。

## 5. Hyperball：角有效学习率与调度陷阱

Hyperball May Not Be a Free Lunch 一文 [@xiao2026nofreelunch] 从实际转角出发，把更新范数以及参数与更新方向的余弦夹角 $c$ 一并纳入分析，给出了矩阵级的精确转角公式：
$$
\theta=\arctan\left(\frac{\eta\|\bm O\|_F\sqrt{1-c^2}}{\alpha\|\bm W\|_F-\eta c\|\bm O\|_F}\right).
$$
其中 $c={\langle\bm W,\bm O\rangle}_F/(\|\bm W\|_F\|\bm O\|_F)$，$\alpha=1-\eta\lambda$ 是 decoupled weight decay 的收缩系数。

很多人实验 MuonH 时会发现，loss 相比普通的 MuonWD 经常表现为前期慢、后期反超，此前一种常见猜测是：固定范数移除了径向更新，导致前期偏慢。但论文的数值敏感性分析显示，在所测训练配置中，径向项对当前一步角有效学习率的直接影响较小。因此，单靠“去掉径向更新”不足以解释 MuonH 先慢后快的动态。

更直接的解释在于步长演化：Hyperball 同时固定参数范数并归一化候选更新，初期夹角趋稳后，其角有效学习率几乎直接跟随名义学习率调度；而带 weight decay 的 MuonWD 还会受到参数范数增长的调制。

为了验证这一判断，作者进行了双向对齐实验：
- 以 MuonWD 为目标，保持 MuonH 的更新流程不变，仅逐层、逐步调整其学习率以匹配目标角有效学习率；
- 反过来，以 MuonH 为目标，仅调整 MuonWD 的学习率。

两个方向上，对齐后的损失曲线都紧密贴近各自目标（所需的学习率乘子随时间与层动态变化）。这一双向证据表明：在所测配置中，Hyperball 与 MuonWD 的主要训练差异在很大程度上可由有效步长随时间的变化来复现。

:::figure
![Hyperball May Not Be a Free Lunch 论文 Figure 3：MuonH 与 MuonWD 双向对齐实验的损失曲线与所需的学习率乘子](./assets/fig9.png)

图 9：Hyperball 与 MuonWD 的双向对齐实验。(a) 以 MuonWD 为目标、只调整 MuonH 的学习率后，损失曲线与目标重合；(b) 所需的学习率乘子从约 0.8 升到 1.1，阴影是跨层的波动范围；(c)(d) 是反向实验，以 MuonH 为目标调整 MuonWD 的学习率，乘子从约 1.4 降到 1.0 [@xiao2026nofreelunch]。
:::

:::figure
![Hyperball May Not Be a Free Lunch 论文 Figure 4：不同衰减调度下 MuonH 变体与 Muon 的验证损失及对应学习率](./assets/fig10.png)

图 10：(a) MuonWD、MuonH 与两种更激进衰减的 MuonH 变体（Z、Ours）的验证损失；(b) 对应的矩阵学习率；(c)(d) 另一组调度下的 Muon、MuonH、MuonH-Quad 与 MuonH-SuperExp，其中 SuperExp 的学习率在 1000 步达到峰值后急跌到接近零 [@xiao2026nofreelunch]。
:::

既然 Hyperball 早期有效学习率偏大，作者又直接尝试用更激进的多项式衰减来加速收敛：
$$
\eta_{\mathrm{Ours}}(t)=\eta_0\left[1-\left(\frac tT\right)^{0.4}\right],
\qquad
\eta_{\mathrm{Z}}(t)=\eta_0\left[1-\left(\frac tT\right)^{1/2}\right].
$$
由于 $t/T$ 在 $(0,1)$ 之间，幂次越小 $(t/T)^p$ 越大，学习率被压得越低（$p=0.4$ 比 $p=0.5$ 衰减更激进）。又因为 Hyperball 固定了参数半径与更新范数，名义学习率曲线几乎直接等同于角有效步长调度。这组实验中，末段排序为 $\text{Ours} < \text{Z} < \text{MuonWD} < \text{普通 MuonH}$。

另一组调度实验里的 Quad 与 SuperExp（定义见[论文配套代码](https://github.com/mangocrazz/hyperball-may-not-be-a-free-lunch)）分别是同一族多项式衰减中 $p=2$ 的情形和一个三段式调度：
$$
\eta_{\mathrm{Quad}}(t)=\eta_0\left[1-\left(\frac tT\right)^2\right],
$$
$$
\eta_{\mathrm{SuperExp}}(t)=
\begin{cases}
\eta_b+(\eta_p-\eta_b)\dfrac{t}{t_w}, & 0\le t\le t_w,\\
\eta_p\left(\dfrac{\eta_s}{\eta_p}\right)^{\left(\frac{t-t_w}{t_s-t_w}\right)^2}, & t_w<t\le t_s,\\
\eta_s\left(1-\dfrac{t-t_s}{t_e-t_s}\right), & t_s<t\le t_e,\\
0, & t>t_e.
\end{cases}
$$
其中 $\eta_b$、$\eta_p$、$\eta_s$ 分别是起始、warmup 结束与切换点处的学习率，$t_w$、$t_s$、$t_e$ 分别是 warmup 结束、指数段切换为线性段与学习率归零的步数；论文设置为 $\eta_b=0.018$、$\eta_p=0.03$、$\eta_s=0.0018$，$t_w=1000$、$t_s=2000$、$t_e=3200$，Quad 取 $\eta_0=0.04$、$T=3200$。SuperExp 中间一段把指数衰减的进度再平方一次，2000 步时学习率已跌到峰值的 6%。这组实验中，SuperExp 在第 2000 步、Quad 在约 2375 步超过普通 Muon；但 SuperExp 的损失在约 2750 步被 Muon 重新超过，最终成为四条曲线中最差的一条；Quad 最终则与 Muon、MuonH 基本持平。

这里的实验指出，曲线的相对领先顺序由调度决定。固定参数与更新范数并没有自动送来最优训练日程，它只是把调度的作用更赤裸地暴露了出来——这也与前文介绍的 AngularMuown 形成了闭环：显式控制角步长提供了清晰的调节接口，但具体如何衰减，仍有待进一步探索。

## 6. 总结：三点核心判断

1. 实际步长需要把幅值和方向结合起来理解。相同的名义学习率，并不意味着相同的实际转角。
2. 范数控制带来的很大一部分损失变化，可以用有效步长调度来复现。
3. 固定范数本身并不会自动给出合适的调度。Hyperball 的调度实验表明，更激进的衰减确实能让模型在早期更快达到目标损失，但也可能因为后劲不足而在后期被基线反超。

[^bib]

[^ref]

[^giscus]
