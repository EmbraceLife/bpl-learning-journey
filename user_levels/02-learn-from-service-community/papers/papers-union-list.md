---
title: "论文总表 · 400 个函数与它们的出生证明"
created: "2026-12-21"
tags:
  - papers
  - mastery
  - bpl
  - curriculum
---

# 论文总表：把 400 个函数挂到它们的出生证明上

三份清单的并集：**Ilya Sutskever 的 27 条**（2020 年为 John Carmack 编的，网传"99 篇"其实是这一份）、**Jeremy Howard / fast.ai Part2 逐课列的论文**、**Jared Kaplan 的 scaling law 一线**，再补 LLM / 世界模型 / 机器人 2022 之后必须知道的那些。

读法只有一条：**每篇只盯三样——它要压低的那个数是哪个、梯度是怎么流过去的、它新造了哪个函数。** 三样答完，这篇就可以合上。

---

## 一、★ 十二篇（先读这十二篇，其余按需）

| # | 论文 | 年 | 它造出了什么 |
|---|---|---|---|
| ★1 | Attention Is All You Need | 2017 | 多头注意力、位置编码、LayerNorm 残差堆叠（arXiv 1706.03762） |
| ★2 | Adam: A Method for Stochastic Optimization | 2014 | 一阶矩/二阶矩动量、偏差修正（1412.6980） |
| ★3 | Batch Normalization | 2015 | 批统计量归一化、滑动均值方差（1502.03167） |
| ★4 | Deep Residual Learning (ResNet) | 2015 | 恒等跳连、残差相加（1512.03385） |
| ★5 | Language Models are Few-Shot Learners (GPT-3) | 2020 | 上下文学习、128k token 的 KV 缓存压力（2005.14165） |
| ★6 | Scaling Laws for Neural Language Models (Kaplan) | 2020 | 幂律拟合、最优算力分配（2001.08361） |
| ★7 | Training Compute-Optimal LLMs (Chinchilla) | 2022 | 修正 Kaplan：token 数与参数同比（2203.15556） |
| ★8 | Training language models to follow instructions (InstructGPT) | 2022 | RLHF 三段式、奖励模型、PPO 微调（2203.02155） |
| ★9 | Denoising Diffusion Probabilistic Models (DDPM) | 2020 | 加噪/去噪、噪声预测目标、采样链（2006.11239） |
| ★10 | Proximal Policy Optimization (PPO) | 2017 | 裁剪比率目标、优势函数（1707.06347） |
| ★11 | A Path Towards Autonomous Machine Intelligence (LeCun) | 2022 | JEPA 纲领：在表征空间预测，不在像素空间预测 |
| ★12 | World Models (Ha & Schmidhuber) | 2018 | VAE 编码 + RNN 动力学 + 控制器，三件套（1803.10122） |

这十二篇读完，400 里的**主干 120 个函数**就有出处了。

---

## 二、分层总表

### L0 地基：梯度是怎么算出来的

| 论文 / 材料 | 年 | 对应函数 |
|---|---|---|
| Learning representations by back-propagating errors (Rumelhart, Hinton, Williams) | 1986 | 反向传播、链式法则逐层相乘 |
| Automatic Differentiation in Machine Learning: a Survey (Baydin 等) | 2015 | 前向模式 / 反向模式、对偶数（dual number）、tape |
| The Matrix Cookbook (Petersen & Pedersen) | — | 矩阵求导表：`∂(Ax)/∂x`、`∂tr(AX)/∂X` |
| Neural Ordinary Differential Equations | 2018 | RK4 步进、伴随法反传（1806.07366） |

### L1 优化器家族：从「走一步」到「聪明地走一步」

| 论文 | 年 | 对应函数 |
|---|---|---|
| Adam | 2014 | m、v、β1、β2、ε、偏差修正 |
| Decoupled Weight Decay Regularization (AdamW) | 2017 | 权重衰减与梯度解耦（1711.05101） |
| Nesterov's Accelerated Gradient and Momentum | 2016 | 动量、Nesterov 前瞻点 |
| SGDR / 1cycle (Loshchilov & Hutter; Smith) | 2016-18 | 余弦退火、热重启、单周期调度 |
| LAMB (Reducing BERT Pre-Training Time…) | 2019 | 逐层自适应、Trust Ratio（1904.00962） |
| Lion: Symbolic Discovery of Optimization Algorithms | 2023 | 只用符号的动量更新（2302.06675） |
| Adafactor | 2018 | 分解的二阶矩，省显存 |

### L2 初始化与正则：让深网络别一开局就死

| 论文 | 年 | 对应函数 |
|---|---|---|
| Understanding the difficulty of training deep feedforward NN (Xavier) | 2010 | Xavier/Glorot 初始化 |
| Delving Deep into Rectifiers (Kaiming) | 2015 | He 初始化、PReLU（1502.01852） |
| All You Need is a Good Init | 2015 | LSUV 逐层归一化方差（1511.06422） |
| Fixup Initialization | 2019 | 万层网络不要归一化（1901.09321） |
| Self-Normalizing Neural Networks (SELU) | 2017 | SELU、AlphaDropout（1706.02515） |
| Improving neural networks by preventing co-adaptation (Dropout) | 2012 | dropout、inverted dropout（1207.0580） |
| mixup: Beyond Empirical Risk Minimization | 2017 | 线性插值增广、软标签（1710.09412） |
| Rethinking the Inception Architecture | 2015 | label smoothing（1512.00567） |
| Three Mechanisms of Weight Decay Regularization | 2018 | 权重衰减的三种作用机制（1810.12281） |

### L3 卷积与视觉架构

| 论文 | 年 | 对应函数 |
|---|---|---|
| ImageNet Classification with Deep CNN (AlexNet) | 2012 | ReLU、重叠池化、GPU 训练 |
| Deep Residual Learning / Identity Mappings (ResNet v2) | 2015-16 | 残差、pre-activation（1603.05027） |
| Multi-Scale Context Aggregation by Dilated Convolutions | 2015 | 空洞卷积（1511.07122） |
| Group Normalization | 2018 | 分组归一化、InstanceNorm 的统一视角（1803.08494） |
| Bag of Tricks for Image Classification | 2018 | 训练配方：warmup、标签平滑、mixup（1812.01187） |
| A ConvNet for the 2020s (ConvNeXt) | 2022 | 把 Transformer 的设计搬回卷积 |

### L4 序列与注意力：Transformer 的族谱

| 论文 | 年 | 对应函数 |
|---|---|---|
| Understanding LSTM Networks (Olah，博客) | 2015 | 遗忘门/输入门/输出门、细胞状态 |
| The Unreasonable Effectiveness of RNNs (Karpathy，博客) | 2015 | 字符级语言模型、序列生成 |
| Recurrent Neural Network Regularization (Zaremba) | 2014 | LSTM 内 dropout、不作于循环连接（1409.2329） |
| Sequence to Sequence Learning (Sutskever) | 2014 | 编码器-解码器、teacher forcing（1409.3215） |
| Neural Machine Translation by Jointly Learning to Align (RNNsearch) | 2014 | 加性注意力、对齐权重、context vector（1409.0473） |
| Attention Is All You Need | 2017 | Q/K/V、缩放点积、多头、位置编码（1706.03762） |
| The Annotated Transformer (Rush，博客) | 2018 | 逐行实现版，最好的读法入口 |
| Transformer-XL | 2019 | 段级循环、相对位置（1901.02860） |
| RoFormer (RoPE) | 2021 | 旋转位置编码（2104.09864） |
| Train Short, Test Long (ALiBi) | 2021 | 线性偏置注意力（2108.12409） |
| GQA: Training Generalized Multi-Query Transformer | 2023 | 分组查询、KV 头共享（2305.13245） |

### L5 预训练与规模化

| 论文 | 年 | 对应函数 |
|---|---|---|
| BERT | 2018 | 掩码语言建模、[CLS] 池化（1810.04805） |
| Exploring the Limits of Transfer Learning (T5) | 2019 | 文本到文本统一框架、相对位置桶（1910.10683） |
| GPT-3 | 2020 | few-shot、上下文窗口、采样解码（2005.14165） |
| Kaplan Scaling Laws | 2020 | 幂律、N/D/C 三轴、最优分配（2001.08361） |
| Chinchilla | 2022 | 20 token/参数、算力最优（2203.15556） |
| Emergent Abilities of Large Language Models | 2022 | 涌现阈值、评测曲线（2206.07682） |
| InstructGPT | 2022 | 奖励模型、PPO-RLHF、KL 惩罚（2203.02155） |
| Constitutional AI | 2022 | 自我批判、RLAIF（2212.08073） |
| Direct Preference Optimization (DPO) | 2023 | 免奖励模型的偏好损失（2305.18290） |

### L6 效率与工程：让大模型跑得动

| 论文 | 年 | 对应函数 |
|---|---|---|
| Mixed Precision Training | 2017 | fp16 + 主权重副本、loss scaling（1710.03740） |
| GPipe | 2018 | 微批流水线并行、重算（1811.06965） |
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | 2019 | 参数/梯度/优化器状态分片（1910.02054） |
| FlashAttention | 2022 | 分块 + 在线 softmax、不落地注意力矩阵（2205.14135） |
| Efficiently Scaling Transformer Inference / PagedAttention (vLLM) | 2023 | KV cache 分页、连续批处理（2309.06180） |
| LoRA: Low-Rank Adaptation | 2021 | 低秩增量 ΔW=BA（2106.09685） |
| QLoRA | 2023 | 4bit 量化基座 + 分页优化器（2305.14314） |
| GPTQ | 2022 | 逐层二阶量化（2210.17323） |
| AWQ | 2023 | 激活感知权重量化（2306.00978） |
| LLM.int8() | 2022 | 混合精度分解、离群值通道（2208.07339） |
| Switch Transformers | 2021 | top-k 路由、负载均衡损失（2101.03961） |
| Mixtral of Experts | 2023 | 稀疏 MoE 的工程实现（2401.04088） |
| Fast Inference from Transformers via Speculative Decoding | 2022 | 草稿模型 + 并行验证（2211.17192） |
| Tensor Comprehensions | 2018 | 算子融合、循环变换（1802.04730） |

### L7 生成模型

| 论文 | 年 | 对应函数 |
|---|---|---|
| Auto-Encoding Variational Bayes (VAE) | 2013 | 重参数化、ELBO、KL 项（1312.6114） |
| Generative Adversarial Networks | 2014 | 对抗损失、判别器（1406.2661） |
| Wasserstein GAN | 2017 | 推土机距离、梯度惩罚（1701.07875） |
| Neural Discrete Representation Learning (VQ-VAE) | 2017 | 码本、直通估计（1711.00937） |
| Variational Lossy Autoencoder | 2016 | 受限解码器 + 全局潜码（1611.02731） |
| DDPM | 2020 | β 调度、噪声预测、反向采样（2006.11239） |
| DDIM | 2020 | 非马尔可夫采样、跳步（2010.02502） |
| Classifier-Free Diffusion Guidance | 2021 | 条件/无条件双分支插值（2207.12598） |
| High-Resolution Image Synthesis with Latent Diffusion | 2021 | 潜空间扩散、交叉注意力条件（2112.10752） |
| Flow Matching for Generative Modeling | 2022 | 连续流、直线路径（2210.02747） |

### L8 强化学习

| 论文 | 年 | 对应函数 |
|---|---|---|
| Human-level control through deep RL (DQN) | 2013-15 | Q 学习、经验回放、目标网络（1312.5602） |
| Trust Region Policy Optimization (TRPO) | 2015 | 信赖域约束（1502.05477） |
| High-Dimensional Continuous Control (GAE) | 2015 | 广义优势估计（1506.02438） |
| PPO | 2017 | 裁剪目标、多轮小批更新（1707.06347） |
| Soft Actor-Critic (SAC) | 2018 | 最大熵目标、双 Q（1801.01290） |
| Addressing Function Approximation Error (TD3) | 2018 | 双 critic、延迟更新、目标平滑（1802.09477） |
| Mastering the game of Go (AlphaGo) | 2016 | 策略/价值网络 + MCTS |
| Mastering Chess and Shogi (AlphaZero) | 2017 | 纯自对弈、无人类数据（1712.01815） |
| Mastering Atari with Learned Model (MuZero) | 2019 | 学到的动力学 + 规划（1911.08265） |

### L9 世界模型与 JEPA

| 论文 | 年 | 对应函数 |
|---|---|---|
| World Models | 2018 | VAE、MDN-RNN 动力学、CMA-ES 控制器（1803.10122） |
| Mastering Diverse Domains through World Models (Dreamer v3) | 2023 | RSSM、离散潜变量、symlog 损失（2301.04104） |
| A Path Towards Autonomous Machine Intelligence (LeCun) | 2022 | 分层 JEPA 架构、能量函数 |
| I-JEPA: Self-Supervised Learning from Images | 2023 | 表征空间预测、目标块掩码（2301.08243） |
| V-JEPA | 2024 | 视频版 JEPA、特征预测（2404.08471） |
| V-JEPA 2 | 2025 | 零样本机器人规划（2506.09985） |

### L10 机器人 / 具身

| 论文 | 年 | 对应函数 |
|---|---|---|
| RT-1: Robotics Transformer | 2022 | 动作离散化 token、图像序列输入（2212.06817） |
| RT-2: Vision-Language-Action Models | 2023 | VLA、把动作当文本 token（2307.15818） |
| Diffusion Policy | 2023 | 用扩散生成动作序列（2303.04137） |
| Learning Fine-Grained Bimanual Manipulation (ACT/ALOHA) | 2023 | 动作分块、条件 VAE（2304.13705） |
| OpenVLA | 2024 | 开源 7B VLA（2406.09246） |
| π0: A Vision-Language-Action Flow Model | 2024 | 流匹配动作头（2410.24164） |

### L11 信息论与复杂度（Ilya 那条线，最"不像工程"的一层）

| 论文 | 年 | 对应函数 |
|---|---|---|
| Keeping Neural Networks Simple by Minimizing Description Length (Hinton & van Camp) | 1993 | 权重当分布、变分推断、Bits-Back |
| A Tutorial Introduction to the MDL Principle (Grünwald) | 2004 | 描述长度、两段码 |
| Kolmogorov Complexity and Algorithmic Randomness | 2019 | 最短程序、不可压缩性 |
| The First Law of Complexodynamics (Aaronson，博客) | 2011 | 熵与复杂度随时间的走势 |
| Machine Super Intelligence (Hutter) | 2005-08 | 通用智能、AIXI、奥卡姆先验 |
| Neural Turing Machines | 2014 | 可微外部记忆、读写头（1410.5401） |
| Pointer Networks | 2015 | 指针式输出、指到输入（1506.03134） |
| Relational Recurrent Neural Networks | 2018 | 关系记忆、多头点积记忆（1806.01822） |
| Neural Message Passing for Quantum Chemistry | 2017 | 消息传递、图读出（1704.01212） |

---

## 三、函数 → 论文 反查表（400 里的高频项）

| 函数 | 谁造的 / 谁普及的 |
|---|---|
| `matmul` 与广播 | 一直存在；变小巧靠 fast.ai Part2 的 einstein summation（Tensor Comprehensions） |
| `relu` / `leaky_relu` / `gelu` / `silu` | AlexNet；Kaiming；GELU（Hendrycks 2016）；SiLU（Elfwing 2017） |
| `softmax` + `logsumexp` | 数值稳定版是 fast.ai Part2 反复强调的工程细节；FlashAttention 的在线版最关键 |
| `layernorm` / `rmsnorm` | LayerNorm 2016；RMSNorm（Zhang & Sennrich 2019） |
| `dropout` / `inverted dropout` | Hinton 2012；inverted 版本是 fast.ai 的做法 |
| `embedding` | word2vec（1301.3781）；GPT 把 lookup 当矩阵取行 |
| `attention` / `mha` | Bahdanau 2014（加性）→ Transformer（点积、多头） |
| `rope` / `alibi` / 正弦位置 | Transformer；RoFormer；ALiBi |
| `cross_entropy` / `mse` / `kl` | 教科书级；工程版见 fast.ai Part2 Lesson 9 |
| `adam` / `adamw` / `lion` | Adam 2014；AdamW 2017；Lion 2023 |
| `cosine_schedule` / `warmup` | SGDR 2016；BERT 的 warmup |
| `grad_clip` | Pascanu 2013（On the difficulty of training RNNs） |
| `batchnorm` | 2015，本篇最重要的一点是它把"训练不稳定"变成可测量的量 |
| `conv2d` / `maxpool` | AlexNet / LeCun 1998 |
| `rnn` / `lstm` / `gru` | Elman 1990；Hochreiter & Schmidhuber 1997；Cho 2014 |
| `kv_cache` | GPT-2/3 的推理实现；vLLM 把它做成可管理内存 |
| `top_k` / `top_p` / 温度 | GPT-2 论文的 nucleus sampling（Holtzman 2019） |
| `lora` / `qlora` | LoRA 2021；QLoRA 2023 |
| `moe_router` / `load_balance_loss` | Switch Transformer 2021 |
| `ddpm_step` / `ddim_step` / `cfg` | DDPM / DDIM / CFG |
| `ppo_loss` / `gae` / `clip_ratio` | PPO / GAE |
| `q_learning` / `target_network` / `replay` | DQN 2013 |
| `mcts` / `uct` | AlphaGo / AlphaZero / MuZero |
| `rssm` / `latent_dynamics` | Dreamer v1-v3 |
| `jepa_predictor` / `ema_target` | I-JEPA / V-JEPA（EMA teacher 源自 BYOL 2006.07733） |
| `action_tokenize` / `flow_action_head` | RT-2 / π0 |

---

## 四、三条读法提醒

1. **一篇论文只对应一到三个函数。** 找不到那个函数，说明你还没读到它的引擎。
2. **先读"上一版为什么不行"。** 大多数论文的真正贡献写在 Related Work 最后一段。
3. **读完当天就用 BPL 写那个函数。** 写不出来，就是没读懂；写出来但直觉讲不出来，就是只读了一半。

---

## 五、和仓库的关系

`basedpl-main/lib` 与 `tests` 里已经有一批现成的 BPL 实现，读完论文可以直接对照：详见 `lib-test-audit.md`。
`tests/acceptance/held_out.bpl` 里的 Transformer 块、ConvNet、ODE 拟合、逻辑回归，正好是 ★1 ★4 ★10 与 Neural ODE 的 BPL 版本。
