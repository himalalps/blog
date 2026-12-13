---
title: "尺度与平移不变性"
description: "按归一化、Attention、FFN、MoE 与残差模块讨论尺度和平移不变性，区分输入变换与参数对称性，并分析它们对梯度、有效学习率和权重衰减的影响。"
date: "2026-10-18"
lang: "zh-CN"
author: "Haoyu Tang"
bibliography: "ref.bib"
---

# 尺度与平移不变性

把神经网络某一层的输入整体放大两倍，输出未必会随之改变。而给一组 logits 全部加上同一个常数，Softmax 输出的概率同样能保持不变。这就是尺度不变性和平移不变性。

## 尺度不变性、平移不变性与等变性

本文使用行向量，线性投影的权重矩阵右乘。设隐藏状态为 $\bm x\in\mathbb R^{1\times d}$，$d$ 是隐藏维度，缩放因子 $c>0$.

考虑函数 $f$，一般地，$f(c\bm x)=c^p f(\bm x)$ 称为 $p$ 次齐次性，尺度不变性可以看作零次齐次性，也就是 $f(c\bm x)=f(\bm x)$.

平移不变性则需要先指定方向。设固定行向量 $\bm v\in\mathbb R^{1\times d}$ 是平移方向，$b\in\mathbb R$ 是偏移系数。沿 $\bm v$ 的平移不变性要求 $f(\bm x+b\bm v)=f(\bm x)$. 用 $\bm 1_d\in\mathbb R^{1\times d}$ 表示全一行向量，下文重点讨论 $\bm x\mapsto\bm x+b\bm 1_d$，即一个 token 的所有通道加上同一标量。

输入尺度与权重尺度需要区分。固定其余参数，用 $\bm W$ 表示待考察的权重组，两种不变性分别要求：
$$
\begin{aligned}
\text{输入缩放：}\quad &f(c\bm x;\bm W)=f(\bm x;\bm W),\\
\text{权重缩放：}\quad &f(\bm x;c\bm W)=f(\bm x;\bm W).
\end{aligned}
$$

## 模块中的不变性

### RMSNorm 与 LayerNorm：尺度消除与均值消除

RMSNorm 用输入的均方根归一化输入的各通道。

设 $\bm\gamma\in\mathbb R^{1\times d}$ 是可学习的逐通道增益，$\epsilon>0$ 是数值稳定项，RMSNorm [@zhang2019rmsnorm] 可以写成
$$
\operatorname{N}_\epsilon(\bm x)
=\frac{\bm x}{\sqrt{\|\bm x\|_2^2/d+\epsilon}}\odot\bm\gamma,
$$
其中 $\odot$ 表示逐元素乘积，$\|\bm x\|_2=\sqrt{\sum_{i=1}^d\bm x_i^2}$ 是向量长度。$\epsilon$ 用于避免分母为零，并限制输入很小时的放大倍数。把输入替换成 $c\bm x$，有
$$
\begin{aligned}
\operatorname{N}_\epsilon(c\bm x)
&=\frac{c\bm x}{\sqrt{c^2\|\bm x\|_2^2/d+\epsilon}}\odot\bm\gamma\\
&=\frac{\bm x}{\sqrt{\|\bm x\|_2^2/d+\epsilon/c^2}}\odot\bm\gamma.
\end{aligned}
$$
如果忽略 $\epsilon$，且 $\bm x\neq\bm 0$，分子分母的 $c$ 就被完全约掉：
$$
\boxed{\operatorname{N}_0(c\bm x)=\operatorname{N}_0(\bm x)}.
$$
因此，RMSNorm 可以消除输入的公共正尺度。需要注意的是，逐通道缩放增益 $\bm\gamma$ 通常会改变输入各分量的相对比例，可以改变输入向量的方向，而这与尺度不变性不矛盾。

如果再考虑回 $\epsilon$，缩放相当于将稳定项改为 $\epsilon/c^2$。在缩放前后的均方值 $\|\bm x\|_2^2/d$、$c^2\|\bm x\|_2^2/d$ 都远大于 $\epsilon$ 时，可以近似认为输出不变。

RMSNorm 计算内不减输入的均值，通道公共平移 $\bm x\mapsto\bm x+b\bm 1_d$ 通常会改变输出；而 LayerNorm 则会先减去通道均值。设 $\mu(\bm x)$ 是均值，$\bm u(\bm x)$ 是中心化后的向量，$v(\bm x)$ 是通道方差，$\bm\beta\in\mathbb R^{1\times d}$ 是可学习偏置：
$$
\begin{aligned}
\mu(\bm x)&=\frac1d\sum_{i=1}^d\bm x_i,\\
\bm u(\bm x)&=\bm x-\mu(\bm x)\bm 1_d,\qquad
v(\bm x)=\frac1d\|\bm u(\bm x)\|_2^2,\\
\operatorname{LN}_\epsilon(\bm x)
&=\frac{\bm u(\bm x)}{\sqrt{v(\bm x)+\epsilon}}\odot\bm\gamma+\bm\beta.
\end{aligned}
$$
对 $c>0$ 和任意 $b$，中心化满足
$$
\begin{aligned}
\mu(c\bm x+b\bm 1_d)&=c\mu(\bm x)+b,\\
\bm u(c\bm x+b\bm 1_d)&=c\bm u(\bm x),\\
\operatorname{LN}_\epsilon(c\bm x+b\bm 1_d)
&=\frac{\bm u(\bm x)}{\sqrt{v(\bm x)+\epsilon/c^2}}\odot\bm\gamma+\bm\beta.
\end{aligned}
$$
固定增益与偏置时，即使考虑 $\epsilon>0$，仍有 $\operatorname{LN}_\epsilon(\bm x+b\bm 1_d)=\operatorname{LN}_\epsilon(\bm x)$，满足平移不变性。尺度不变性则要求忽略 $\epsilon$，且输入方差非零。

从统计量看，$\operatorname{RMS}(\bm x)^2=v(\bm x)+\mu(\bm x)^2$. LayerNorm 丢弃公共均值后按标准差归一化，RMSNorm 则把均值也计入归一化分母。给所有通道加上同一个常数不会改变方差，却通常会改变 RMS. 因此，LayerNorm 能消除这种公共偏移，RMSNorm 通常就不能。

后文用 $\operatorname{N}$ 表示固定增益、忽略 $\epsilon$ 的 RMSNorm，默认输入非零；涉及 LayerNorm 时保留 $\operatorname{LN}_\epsilon$ 记号。

当前模型基本采用 Pre-Norm，先归一化输入，再将 Attention 或 FFN 的输出加回原始输入。用 $F$ 表示输入、输出维度均为 $d$ 的分支，残差子层可记为
$$
T(\bm x)=\bm x+F(\operatorname{N}(\bm x)).
$$
归一化使分支输出满足 $F(\operatorname{N}(c\bm x))=F(\operatorname{N}(\bm x))$，但完整子层是
$$
T(c\bm x)=c\bm x+F(\operatorname{N}(\bm x)),
$$
残差输入放大了，分支输出却不变，因此整个子层通常不满足尺度不变性。

注意在下一层会有再次归一化，残差输入与分支输出的相对大小要进一步做处理
$$
\begin{aligned}
\operatorname{N}(T(c\bm x))
&=\operatorname{N}\!\left(c\bm x+F(\operatorname{N}(\bm x))\right)\\
&=\operatorname{N}\!\left(\bm x+\frac1cF(\operatorname{N}(\bm x))\right).
\end{aligned}
$$
因此，输入放大 $c$ 倍，相当于下一层归一化前的分支增量缩小到 $1/c$。

如果子层改用 LayerNorm，定义 $T_{\mathrm{LN}}(\bm x)=\bm x+F(\operatorname{LN}_\epsilon(\bm x))$，则
$$
\begin{aligned}
T_{\mathrm{LN}}(\bm x+b\bm 1_d)
&=\bm x+b\bm 1_d+F(\operatorname{LN}_\epsilon(\bm x))\\
&=T_{\mathrm{LN}}(\bm x)+b\bm 1_d,\\
\operatorname{LN}_\epsilon(T_{\mathrm{LN}}(\bm x+b\bm 1_d))
&=\operatorname{LN}_\epsilon(T_{\mathrm{LN}}(\bm x)),
\end{aligned}
$$
可以看到下一层 LayerNorm 会消除偏移。只要各分支都只读取逐 token 的 LayerNorm 输出，公共偏移就会在残差堆叠中保持不变。若输出头前也有 LayerNorm，最终 logits 便不受影响，满足平移不变性。

### 线性投影：从输入不变性到参数对称性

权重是否尺度不变，取决于归一化与投影的先后顺序。设投影矩阵 $\bm W\in\mathbb R^{d\times m}$，$m$ 是投影输出宽度。考虑归一化位于线性投影之后和之前的两种情况：
$$
\begin{aligned}
f_1(\bm x;\bm W)&=\operatorname{N}(\bm x\bm W),\\
f_2(\bm x;\bm W)&=\operatorname{N}(\bm x)\bm W.
\end{aligned}
$$
前者满足 $f_1(\bm x;c\bm W)=f_1(\bm x;\bm W)$，后者则满足 $f_2(\bm x;c\bm W)=cf_2(\bm x;\bm W)$。因此，前置归一化并不能保证线性层的权重尺度不变。若投影还带有固定偏置 $\bm b$，由于 $c\bm x\bm W+\bm b$ 通常不等于 $c(\bm x\bm W+\bm b)$，此时后置归一化也无法消除单独缩放权重的影响。

LayerNorm 还允许特定方向的权重平移。设 $\bm a\in\mathbb R^{d\times1}$。给所有输出列加入同一个向量，有
$$
\begin{aligned}
\bm W'&=\bm W+\bm a\bm 1_m,\\
\bm x\bm W'&=\bm x\bm W+(\bm x\bm a)\bm 1_m,\\
\operatorname{LN}_\epsilon(\bm x\bm W')
&=\operatorname{LN}_\epsilon(\bm x\bm W).
\end{aligned}
$$
后置 LayerNorm 可以消除公共偏移 $\bm x\bm a$，而 RMSNorm 通常不能。

### Attention：Q/K 缩放与 Softmax 平移不变性

Attention 中的 Softmax 不具有尺度不变性。以单个 head 为例，设序列长度为 $T$，实际进入投影的输入为 $\bm X\in\mathbb R^{T\times d}$，每行对应一个 token。忽略投影偏置，Query、Key 和 Value 矩阵为
$$
\bm Q=\bm X\bm W_Q,\qquad
\bm K=\bm X\bm W_K,\qquad
\bm V=\bm X\bm W_V,
$$
其中 $\bm W_Q,\bm W_K\in\mathbb R^{d\times d_k}$，$\bm W_V\in\mathbb R^{d\times d_v}$，$d_k,d_v$ 分别是 Q/K 与 Value 的头维度。忽略不影响以下讨论的固定 mask，有
$$
A(\bm Q,\bm K,\bm V)
=\operatorname{Softmax}\!\left(\frac{\bm Q\bm K^\top}{\sqrt{d_k}}\right)\bm V.
$$
将投影输入整体放大为 $c\bm X$，Q/K 都会放大 $c$ 倍，因而 logits 满足
$$
\frac{(c\bm Q)(c\bm K)^\top}{\sqrt{d_k}}
=c^2\frac{\bm Q\bm K^\top}{\sqrt{d_k}}.
$$
当一行分数不全相同时，$c>1$ 会使概率更集中于最大分数位置，$0<c<1$ 则使分布更平缓。

Q/K Norm 在点积之前分别归一化 Q/K，可以消除这种幅值变化对注意力概率的影响。以 RMSNorm 为例，对每个 token、每个 head 的 Q/K 向量，分别用其 $d_k$ 个分量计算归一化分母。设 $\bm q,\bm k\in\mathbb R^{1\times d_k}$ 是任意两个 token 的 Query 和 Key 向量，在向量非零、忽略 $\epsilon$ 且各自增益固定时，对任意 $c_q,c_k>0$，有
$$
\begin{aligned}
\operatorname{N}_Q(c_q\bm q)&=\operatorname{N}_Q(\bm q),\qquad
\operatorname{N}_K(c_k\bm k)=\operatorname{N}_K(\bm k),\\
\frac{\operatorname{N}_Q(c_q\bm q)\operatorname{N}_K(c_k\bm k)^\top}{\sqrt{d_k}}
&=\frac{\operatorname{N}_Q(\bm q)\operatorname{N}_K(\bm k)^\top}{\sqrt{d_k}}.
\end{aligned}
$$
这里 $\operatorname{N}_Q,\operatorname{N}_K$ 分别表示 Q/K 的 RMSNorm。

Pre-Norm 与 Q/K Norm 的作用位置不同。若投影输入已经是 $\bm X=\operatorname{N}(\bm H)$，其中 $\bm H$ 是残差状态、归一化逐行执行，此时整体缩放 $\bm H$ 已经不会改变 $\bm X$。

同时 softmax 存在缩放相互补偿的参数对称性。同时令 $\bm Q\mapsto c\bm Q$、$\bm K\mapsto\bm K/c$，此时 $(c\bm Q)(\bm K/c)^\top=\bm Q\bm K^\top$。对无偏置投影，这对应于 $\bm W_Q\mapsto c\bm W_Q$、$\bm W_K\mapsto\bm W_K/c$：两组权重的缩放相互补偿。

虽然 Softmax 对尺度敏感，但可以消除每行 logits 的公共偏移。令 $\bm z\in\mathbb R^{1\times T}$ 是一行 logits，$j$ 表示 Key 位置，$b$ 是该行的公共偏移，则
$$
\operatorname{Softmax}(\bm z+b\bm 1_T)_j
=\frac{e^{\bm z_j+b}}{\sum_{i=1}^T e^{\bm z_i+b}}
=\frac{e^{\bm z_j}}{\sum_{i=1}^T e^{\bm z_i}}
=\operatorname{Softmax}(\bm z)_j.
$$
其中 $i$ 同样遍历 Key 位置。实现中通常会在分子分母指数上同减去行最大值，正是利用这一性质避免指数溢出。

### FFN：SwiGLU 与 SiTU-GLU 的激活尺度

SwiGLU 将两路投影逐元素相乘，输入幅值的变化可能在乘积中进一步放大。设 FFN 的中间维度为 $m$，门分支和上投影分支的权重分别为 $\bm W_g,\bm W_u\in\mathbb R^{d\times m}$，输出投影权重为 $\bm W_d\in\mathbb R^{m\times d}$。SwiGLU 的中间激活与输出分别为
$$
\bm h_{\mathrm{Swi}}(\bm x)
=\operatorname{SiLU}(\bm x\bm W_g)\odot(\bm x\bm W_u),
\qquad
\bm y=\bm h_{\mathrm{Swi}}(\bm x)\bm W_d,
$$
其中 $\operatorname{SiLU}(z)=z\sigma(z)$，$\sigma(z)=1/(1+e^{-z})$ 是 sigmoid，作用于向量时逐元素计算。

当门分支的某个坐标处于较大的正值区域时，$\operatorname{SiLU}(z)\approx z$。这时两条投影一起放大，乘积就可能近似按平方增长。这个性质只在相应区域成立；由于 sigmoid 的存在，SwiGLU 并不是全域二次齐次函数。

前置 RMSNorm 不能完全避免这个问题，因为它约束的是投影前的输入，而不是 $\bm W_g,\bm W_u$ 的增益，也不保证投影后的每个坐标都很小。

Kimi K3 的 SiTU-GLU [@kimiteam2026kimik3openfrontier] 对两个乘性因子分别做 tanh softcap，即用平滑饱和函数限制幅值。令 $\bm g=\bm x\bm W_g$、$\bm u=\bm x\bm W_u$，并定义标量函数
$$
\operatorname{cap}_\beta(z)=\beta\tanh(z/\beta),\qquad \beta>0,
$$
则其中间激活为
$$
\bm h_{\mathrm{SiTU}}(\bm x)
=\left[\operatorname{cap}_{\beta_1}(\bm g)\odot\sigma(\bm g)\right]
\odot\operatorname{cap}_{\beta_2}(\bm u).
$$
K3 使用 $\beta_1=4,\beta_2=25$；sigmoid 接收的仍然是原始 $\bm g$，而不是 softcap 后的门值。具体结构可对照[技术报告对应章节](https://arxiv.org/html/2607.24653v2#S2.SS3.SSS2)与[实现](https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py)。

对中间坐标 $k=1,\ldots,m$，由 $|\tanh(z)|\leq1$ 和 $0<\sigma(z)<1$，直接得到
$$
\left|\bigl(\bm h_{\mathrm{SiTU}}(\bm x)\bigr)_k\right|
\leq\beta_1\beta_2=100.
$$
另一方面，原点附近有
$$
\operatorname{cap}_\beta(z)
=z-\frac{z^3}{3\beta^2}+O\!\left(\frac{z^5}{\beta^4}\right).
$$
所以当两个投影相对各自阈值都较小时，SiTU-GLU 接近 SwiGLU；幅值继续增大时，tanh 逐渐饱和，限制中间乘积的增长。

不过，$\bm h_{\mathrm{SiTU}}(c\bm x)$ 通常仍随 $c$ 改变：缩放会改变 sigmoid 的输出和 tanh 的饱和程度，各坐标的响应也不同。SiTU-GLU 的中间激活因而是有界的，但并不尺度不变。

中间激活的逐坐标上界还不能直接作为 FFN 输出的上界。对于固定输出矩阵，有
$$
\|\bm y\|_2
=\|\bm h_{\mathrm{SiTU}}\bm W_d\|_2
\leq\sqrt m\,\beta_1\beta_2\|\bm W_d\|_2,
$$
其中 $\|\bm W_d\|_2$ 是谱范数，即该矩阵对向量长度的最大放大倍数。因此固定权重时可以给出整个 FFN 的界，但它依赖中间宽度和输出矩阵增益，不能直接把每坐标的 100 当作 FFN 输出或残差流的统一上界。

对于输入平移，投影满足
$$
(\bm x+b\bm 1_d)\bm W_g
=\bm g+b\bm 1_d\bm W_g,
\qquad
(\bm x+b\bm 1_d)\bm W_u
=\bm u+b\bm 1_d\bm W_u.
$$
即使输入各通道加的是同一标量，投影后的偏移一般也逐通道不同。SiLU、sigmoid 和 tanh 都不消除公共偏移，平移会改变门值、符号与饱和程度。因此，SwiGLU 和 SiTU-GLU 通常都不具有输入平移不变性。若 FFN 前使用 LayerNorm，复合分支 $F(\operatorname{LN}_\epsilon(\bm x))$ 才会对通道公共平移不变；这一性质来自前置归一化，softcap 的有界性本身不提供这种对称性。

SwiGLU 还有一种补偿关系：$\bm W_u\mapsto c\bm W_u$、$\bm W_d\mapsto\bm W_d/c$，保持门分支不变，则
$$
\left[\operatorname{SiLU}(\bm x\bm W_g)\odot(c\bm x\bm W_u)\right]\frac{\bm W_d}{c}
=\bm y.
$$
但 SiTU-GLU 的上投影分支包含固定阈值下的 tanh，一般有
$$
\operatorname{cap}_{\beta_2}(c\bm x\bm W_u)
\neq c\operatorname{cap}_{\beta_2}(\bm x\bm W_u).
$$
因此，SiTU-GLU 一般不具有 SwiGLU 的这组补偿对称性。引入幅值限制可能打破已有的尺度对称性。

## Stable LatentMoE：专家聚合后的归一化

LatentMoE 将输入投影到低维潜在空间，在其中计算并加权聚合专家输出，再投影回原维度。除了专家内部的激活，还需要考察聚合结果的尺度；架构背景可参见[模型架构：1. MoE](/moe-designs/)。

Kimi K3 的 Stable LatentMoE 在专家聚合之后、输出投影之前加入 RMSNorm [@kimiteam2026kimik3openfrontier]。这与 SiTU-GLU 限制专家内部乘性激活的位置不同。设潜在维度为 $d_{\mathrm{lat}}$，两组投影为 $\bm W^\downarrow\in\mathbb R^{d\times d_{\mathrm{lat}}}$、$\bm W^\uparrow\in\mathbb R^{d_{\mathrm{lat}}\times d}$，路由分支可写成
$$
\begin{aligned}
\bm z&=\bm x\bm W^\downarrow,\\
\bm h&=\sum_{e\in\mathcal T(\bm x)}p_e(\bm x)E_e(\bm z),\\
\bm y_{\mathrm{routed}}&=\operatorname{N}(\bm h)\bm W^\uparrow.
\end{aligned}
$$
这里 $e$ 是专家索引，$\mathcal T(\bm x)$ 是选中的专家集合，$p_e(\bm x)$ 是路由权重，$E_e$ 的输出位于潜在空间。

聚合结果整体缩放 $\bm h\mapsto c\bm h$ 时，路由分支输出不变。单独放大某个专家或改变路由权重，通常会改变 $\bm h$ 的方向。

SiTU-GLU 在乘法位置限制坐标极值，聚合后的 RMSNorm 消除聚合向量的公共幅值。后置归一化无法修复此前溢出或无效运算已经产生的 Inf（无穷值）或 NaN（非数值），因此二者在数值计算中并不重复。

平移的情况也不同。固定路由，若每个被选中专家都加入同一个 $\bm a\in\mathbb R^{1\times d_{\mathrm{lat}}}$，则聚合结果变为
$$
\bm h'=\bm h+
\left(\sum_{e\in\mathcal T(\bm x)}p_e(\bm x)\right)\bm a.
$$
若选中专家的权重重新归一化到和为 1，这就是 $\bm h+\bm a$；否则偏移还取决于所选权重之和。后置 RMSNorm 通常不能消除它，即使 $\bm a$ 沿潜在空间通道的全一方向也一样。

路由对公共偏移的响应取决于评分函数。使用 Softmax 时，给所有专家的路由 logits 加上同一常数，不改变概率和 top-k（分数最高的 $k$ 个专家）选择；这里 $k$ 是选择数量。使用逐专家 sigmoid 时，同一偏移保留排序，但会改变分数。即使再将选中专家的分数归一化，权重通常也与偏移前不同。因此，需要分别检查路由选择和聚合结果是否改变。

Stable LatentMoE 提供了一个更具体的参数组例子。设专家输出为 $E_e(\bm z)=\bm h_e(\bm z)\bm D_e$，其中 $\bm h_e$ 是专家中间激活，$\bm D_e$ 是输出矩阵。共同缩放该层所有路由专家的输出矩阵 $\bm D_e\mapsto c\bm D_e$，并固定路由与其他计算，则
$$
\sum_{e\in\mathcal T(\bm x)}p_e(\bm x)\bm h_e(\bm z)(c\bm D_e)
=c\bm h.
$$
随后的 $\operatorname{N}(c\bm h)=\operatorname{N}(\bm h)$ 使路由分支输出保持不变。这是整组输出矩阵的共同缩放对称性，单独放大其中一个专家通常不成立。

## Gated Residual：多分支归一化读取与残差写回

Qwen3.8-Flash-Next 的 Gated Residual 先归一化各条残差状态，再通过门控组合成子层输入，并把子层输出按门值加回各条状态。下面按[报告公式 30—34](https://arxiv.org/html/2608.30320v1#S2.SS2)分析一次子层计算，使用行向量记号。

设残差分支数为 $n=4$，用 $a=1,\ldots,n$ 表示分支索引，每条状态为 $\bm R_a\in\mathbb R^{1\times d}$。先分别归一化，再沿通道拼接：
$$
\widehat{\bm R}_a=\operatorname{N}_a(\bm R_a),\qquad
\bm r=\operatorname{Concat}(\widehat{\bm R}_1,\ldots,\widehat{\bm R}_n)
\in\mathbb R^{1\times nd}.
$$
用 $\bm G_a(\bm r)\in(0,1)^{1\times d}$ 表示低秩网络生成的逐通道 sigmoid 读取门，则子层输入与输出是
$$
\bm x=\frac1n\sum_{a=1}^n\bm G_a(\bm r)\odot\widehat{\bm R}_a,
\qquad
\bm y=F(\bm x).
$$
再令 $\bm W_w\in\mathbb R^{nd\times n}$ 为写入门投影，生成每条分支的标量门：
$$
\bm s=2\sigma\!\left(\frac1n\bm r\bm W_w\right),
\qquad
\bm R_a'=\bm R_a+\bm s_a\bm y.
$$
这里 $\bm s\in(0,2)^{1\times n}$，每个分量 $\bm s_a$ 都是广播到 $d$ 个通道上的标量。

如果分别令 $\bm R_a\mapsto c_a\bm R_a$，其中每个 $c_a>0$，所有 $\widehat{\bm R}_a$ 和 $\bm r$ 都不变。因此，读取门、子层输入、子层输出和写入门都不变。这比单流 Pre-Norm 多了一层局部性质：一次读取允许每条残差流具有不同的公共尺度。

然而写回之后，缩放轨迹中的状态为
$$
\widetilde{\bm R}_a'=c_a\bm R_a+\bm s_a\bm y,
$$
而将原轨迹整体放大则得到
$$
c_a\bm R_a'=c_a\bm R_a+c_a\bm s_a\bm y.
$$
两者一般不同：$\widetilde{\bm R}_a'\neq c_a\bm R_a'$。读取具有分支尺度不变性，但相同增量 $\bm s_a\bm y$ 在不同范数下产生不同的方向变化，写回后便不再保持原来的缩放关系。

门控权重本身也不尺度不变：固定 $\bm r$，放大 $\bm W_w$ 仍会改变 sigmoid 输出及写入门 $\bm s$。

对分支平移 $\bm R_a\mapsto\bm R_a+b_a\bm 1_d$，其中 $b_a$ 是第 $a$ 条分支的偏移，RMSNorm 一般会改变归一化读取，读取门与写入门也可能随之变化。如果将每条分支的归一化都替换为 LayerNorm，且门控仍只读取这些归一化结果，则读取与门值都不变，写回满足 $\widetilde{\bm R}_a'=\bm R_a'+b_a\bm 1_d$。这是替换归一化后的结构性质，不能归到上述 RMSNorm 版本上。

## 权重衰减与训练监控

最后再看权重衰减。设衰减系数为 $\lambda$，对尺度不变参数单独执行
$$
\bm W\mapsto(1-\eta\lambda)\bm W,
\qquad 1-\eta\lambda>0,
$$
不会立即改变前向函数，但会缩小参数范数。按照前面的推导，对普通 SGD，在相同方向处重新计算梯度后，相对方向步长会增大；对 Adam 和 Muon，还需结合已有优化器状态判断，不能把中途衰减直接等同于整个梯度历史的缩放。因此，在这类参数上，权重衰减除了通常的正则化解释，还直接调节优化过程。

以带解耦衰减的普通 SGD 为例，令 $q=1-\eta\lambda$、$\bm g=\nabla L(\bm W)$，利用 $\langle\bm W,\bm g\rangle_F=0$，有
$$
\bm W^+=q\bm W-\eta\bm g,
\qquad
\|\bm W^+\|_F^2=q^2\|\bm W\|_F^2+\eta^2\|\bm g\|_F^2.
$$
衰减缩小范数，离散梯度更新增大范数，两者共同决定后续的有效步长。若还要求优化器一节中的缩放轨迹精确对应，解耦衰减的乘法因子也必须一致，即 $\widetilde\eta\widetilde\lambda=\eta\lambda$。

### AdamC：让权重衰减随学习率一起调度

学习率调度会改变上述范数平衡。AdamC（Adam with Corrected Weight Decay）[@defazio2025adamc] 通过同步调度衰减系数修正这一变化，可以先用普通 SGD 的公式说明其动机。

令 $\eta_t>0$ 为第 $t$ 步的学习率，$\bm W_t$ 为参数，$\bm g_t$ 为任务梯度，暂时固定 $\lambda>0$。假设范数已接近稳态，即 $\|\bm W_{t+1}\|_F^2\approx\|\bm W_t\|_F^2$，则
$$
\begin{aligned}
\left[1-(1-\eta_t\lambda)^2\right]\|\bm W_t\|_F^2
&\approx\eta_t^2\|\bm g_t\|_F^2,\\
\frac{\|\bm g_t\|_F^2}{\|\bm W_t\|_F^2}
&\approx\frac{2\lambda}{\eta_t}-\lambda^2.
\end{aligned}
$$
当 $\eta_t\lambda\ll1$ 时，梯度范数与参数范数之比的稳态目标约为 $\sqrt{2\lambda/\eta_t}$。因此，固定 weight decay 系数时，降低学习率会提高这个目标比例。直观上，范数平方中的梯度增量按 $\eta_t^2$ 缩小，衰减造成的减量却主要按 $\eta_t$ 缩小，原来的平衡无法保持。参数范数收缩后，尺度不变性又会放大相同方向处的梯度。

这是近稳态目标；调度过程中实际范数未必能及时跟随，不能据此推断梯度必然发散。

AdamC 将基础衰减系数 $\lambda$ 改为随时间变化的
$$
\lambda_t=\lambda\frac{\eta_t}{\eta_{\max}},
$$
其中 $\eta_{\max}>0$ 是学习率调度的最大值。令 $\widehat{\bm m}_t,\widehat{\bm v}_t$ 为经过偏差修正的一阶、二阶矩估计，$\epsilon_{\mathrm{opt}}>0$ 为优化器稳定项，并记 Adam 更新方向为 $\bm A_t$，则
$$
\begin{aligned}
\bm A_t&=\frac{\widehat{\bm m}_t}{\sqrt{\widehat{\bm v}_t}+\epsilon_{\mathrm{opt}}},\\
\bm W_{t+1}
&=(1-\eta_t\lambda_t)\bm W_t-\eta_t\bm A_t\\
&=\left(1-\lambda\frac{\eta_t^2}{\eta_{\max}}\right)\bm W_t-\eta_t\bm A_t.
\end{aligned}
$$
平方根与除法逐元素计算。Adam 的矩估计保持原样，改变的是解耦衰减项：AdamW 的单步收缩系数为 $\lambda\eta_t$，AdamC 则为 $\lambda\eta_t^2/\eta_{\max}$。在学习率峰值处两者一致；学习率降到峰值的十分之一时，AdamC 的单步收缩系数是同期 AdamW 的十分之一。实现时，若优化器已经用学习率乘了 `weight_decay`，只需将传入的衰减系数设为 $\lambda_t$，不要重复乘学习率。

把相同修正用于普通 SGD，得到论文中的 SGDC；在上述小步长稳态近似下，
$$
\frac{\|\bm g_t\|_F}{\|\bm W_t\|_F}
\approx\sqrt{\frac{2\lambda_t}{\eta_t}}
=\sqrt{\frac{2\lambda}{\eta_{\max}}}.
$$
这样消除的是稳态目标对当前学习率的依赖，并不保证实际参数范数或有效学习率恒定。

对 Adam，不能直接把 $\bm g_t$ 换成 $\bm A_t$ 后沿用欧氏范数推导，因为 $\langle\bm W_t,\bm A_t\rangle_F$ 未必为零。论文在忽略一阶动量、假定二阶矩预条件器在相邻步骤近似不变时，改用预条件器定义的加权范数建立相似的平衡关系，再据此提出 AdamC。因此，SGD 的公式提供直观动机，AdamC 的理论解释还依赖预条件与稳态近似。

论文在 120M 参数的 Llama 3 架构模型上进行了 200B token 的 FineWeb-Edu 预训练实验，观察到 AdamC 相比 AdamW 的权重范数更稳定、后半程梯度范数增长减弱，并取得更低的 loss。但其理论针对直接后接归一化的权重，Transformer 实验则把修正应用于除输出层外的线性层。这属于实验上的推广，不能据此认定 Pre-Norm Transformer 的所有线性权重都严格尺度不变。

### 非尺度不变参数与平移对称性

对 SiTU-GLU 的输入投影或 sigmoid 门控权重，缩放本来就会改变函数，衰减也就同时改变了非线性的工作区间。分析时应先确认参数块的对称性，再讨论范数的作用。

对于平移对称性，则应先区分有效参数与无效偏移。沿固定对称方向 $\bm B$，定义
$$
\alpha=\frac{\langle\bm W,\bm B\rangle_F}{\|\bm B\|_F^2},
\qquad
\bm W_\perp=\bm W-\alpha\bm B.
$$
损失不依赖偏移系数 $\alpha$。普通 SGD 不改变 $\alpha$，解耦衰减则将其乘以 $q$。完整的权重衰减还会缩放 $\bm W_\perp$，这部分变化一般会改变函数。

对两条相差 $b\bm B$ 的参数轨迹施加相同衰减后，它们的差变为 $qb\bm B$。偏移大小发生了变化，但方向仍为 $\bm B$，所以两个参数仍可表示相同函数。

Adam 的逐坐标预条件或 Muon 的矩阵变换不保证更新与 $\bm B$ 正交，因此更新可能改变 $\alpha$。不过，在优化器状态相同等前述条件下，两条对应轨迹仍会获得相同更新。无效分量的变化不影响这一结论。

### 训练监控

根据以上推导，训练日志可以记录以下观测量：

- **残差流**：同时记录 $\|\bm x\|_2$、$\|\bm\delta\|_2/\|\bm x\|_2$ 和 $\|\bm\delta_\perp\|_2/\|\bm x\|_2$，区分残差增量的幅值与方向变化。
- **SiTU-GLU**：分别记录 $|\bm g_k|/\beta_1$、$|\bm u_k|/\beta_2$ 的分位数，以及超过各自阈值的坐标比例，观察有多少激活开始明显受到 softcap 影响。
- **尺度不变参数**：把实际更新 $\Delta\bm W$ 分解成径向与切向分量，记录切向更新范数相对于 $\|\bm W\|_F$ 的比例；仅看原始梯度范数无法反映 Adam 或 Muon 的实际步长。
- **衰减与学习率调度**：联合记录 $\eta_t$、$\lambda_t$、单步收缩系数 $\eta_t\lambda_t$，以及逐层参数范数与梯度范数；检查训练后期的梯度增长是否伴随参数范数收缩，并比较 AdamW 与 AdamC 的变化。
- **归一化与门控**：分别记录通道均值、中心化方差、RMS、归一化分母中的均方值或方差与 $\epsilon$ 的比值，以及门值接近饱和区的比例，区分均值漂移与幅值增长。
- **Softmax 与平移对称参数**：对 logits 同时观察行均值和减去行均值后的范围；对已确认的参数平移方向，分别记录无效偏移与有效分量的范数，避免把不影响概率的公共偏移误判成分布变尖。

## 补充推导：归一化的 Jacobian 与梯度变换

归一化的 Jacobian 可以进一步说明，前向不变性如何影响反向梯度。

先去掉可学习增益，定义 $s(\bm x)=\|\bm x\|_2/\sqrt d$。用 $i,l=1,\ldots,d$ 分别表示输入、输出坐标，归一化的 Jacobian 记为 $\bm J_{\operatorname{N}}$，其中 $(\bm J_{\operatorname{N}})_{li}=\partial \operatorname{N}(\bm x)_l/\partial\bm x_i$。逐项求导得到
$$
\begin{aligned}
\frac{\partial \operatorname{N}(\bm x)_l}{\partial\bm x_i}
&=\frac{\delta_{il}}{s(\bm x)}
-\frac{\bm x_l}{s(\bm x)^2}\frac{\bm x_i}{d\,s(\bm x)}\\
&=\frac1{s(\bm x)}
\left(\delta_{il}-\frac{\bm x_l\bm x_i}{\|\bm x\|_2^2}\right),
\end{aligned}
$$
这里 $\delta_{il}$ 在 $i=l$ 时为 1，否则为 0。写成矩阵形式，就是
$$
\bm J_{\operatorname{N}}(\bm x)
=\frac1{s(\bm x)}
\left(\bm I_d-\frac{\bm x^\top\bm x}{\|\bm x\|_2^2}\right),
$$
其中 $\bm I_d$ 是 $d$ 维单位矩阵。括号内是到 $\bm x$ 的正交补空间的投影：沿着 $\bm x$ 自身方向的微小变化被消除，垂直方向的变化则乘上 $1/s(\bm x)$。

更一般地，对任意可微的零次齐次函数 $F$，对 $F(c\bm x)=F(\bm x)$ 分别关于 $\bm x$ 和 $c$ 求导，有
$$
\bm J_F(c\bm x)=\frac1c\bm J_F(\bm x),
\qquad
\bm J_F(\bm x)\bm x^\top=\bm 0.
$$
所以前向输出相同，并不意味着反向敏感度相同。输入放大两倍，Jacobian 会缩小到一半。

平移不变性对应另一组导数关系。若可微函数 $F$ 对固定方向 $\bm v$ 满足 $F(\bm x+b\bm v)=F(\bm x)$，分别关于 $\bm x$ 和 $b$ 求导，得到
$$
\bm J_F(\bm x+b\bm v)=\bm J_F(\bm x),
\qquad
\bm J_F(\bm x)\bm v^\top=\bm 0.
$$
沿对称方向平移不会产生缩放中的 $1/c$ 因子。对于 LayerNorm，$\bm v=\bm 1_d$，所以传回输入的梯度在通道上的总和为零。这一性质在保留 $\epsilon$ 时仍成立；忽略 $\epsilon$ 时，它还会消除中心化向量 $\bm u(\bm x)$ 方向的微小变化。

[^bib]

[^ref]

[^giscus]
