---
title: "lib 与 tests 审计：这两个文件夹到底该不该逐行读"
created: "2026-12-21"
tags:
  - bpl
  - basedpl
  - audit
  - mastery
---

# 结论先说

1. **`tests/` 是主线教材**：里面有 4 个完整模型的「前向 → 损失 → `∂` 求梯度 → 更新 → 循环」，函数重合约 100 个（400 的四分之一），但**训练闭环覆盖 100%**。
2. **`lib/` 是手艺馆，不是模型库**：220 个 dfn、3548 行，直接命中 400 的只有约 28 个（7%）。但它教的是「怎么用 BPL 把一件事写成函数」——这个能力不学，400 个函数你写不出来。
3. 所以顺序是：**先 `tests/acceptance/held_out.bpl`，再回 `lib/numeric.bpl` + `lib/power.bpl` 练手**。边读边写，两边互相当答案。

---

## 一、`lib/` 清点

| 文件 | 行数 | dfn 数 | 内容 | 对 400 的命中 |
|---|---|---|---|---|
| `array.bpl` | 443 | 46 | 数组算法、遍历、扫描、显示 | 低（⊂⊃⌷ 的用法示范） |
| `numeric.bpl` | 425 | 49 | 数论、分数、线性代数、FFT | **中高** |
| `graph.bpl` | 381 | 24 | 图遍历、最短路、精确覆盖、数独 | 低 |
| `tree.bpl` | 523 | 15 | AVL、红黑、伸展、二叉搜索树 | 低 |
| `string.bpl` | 273 | 26 | 查找替换、折行、对齐 | 低 |
| `power.bpl` | 94 | 11 | 迭代、轨迹、数值求逆 | **高**（训练循环的骨架） |
| `dyalog.bpl` | 1399 | 48 | 压缩、日历、Lisp、解析、宏展开 | 低 |
| `regex.bpl` | 10 | 1 | 正则替换 | 无 |

### 直接命中的 28 个左右（带行号）

| 函数 | 位置 | 在 400 里对应什么 |
|---|---|---|
| `AGM` `GM` | `power.bpl:26-27` | 迭代求解的范本；`AGM` 只有一行 |
| `nr` | `power.bpl:72` | Newton-Raphson，优化器的祖宗 |
| `invr` | `power.bpl:15` | 用弦法反解函数，numerical inversion |
| `traj` | `power.bpl:64` | 轨迹 / 收敛序列记录 |
| `while` `until` `for` | `power.bpl:8,82,89` | 训练循环的三种写法 |
| `stdev` | `numeric.bpl:306` | 标准化（LayerNorm 的第一步） |
| `NormRand` | `numeric.bpl:310` | 正态采样、初始化权重 |
| `Cholesky` | `numeric.bpl:233` | 协方差分解、GMM 白化 |
| `det` | `numeric.bpl:245` | 行列式、高斯过程 |
| `gauss_jordan` | `numeric.bpl:255` | 线性方程组 |
| `hil` | `numeric.bpl:272` | Hilbert 矩阵（病态矩阵练习） |
| `convolve` | `numeric.bpl:418` | **卷积**，一行 |
| `xtimes`（含 FFT） | `numeric.bpl:406` | FFT、频域卷积 |
| `bayes` | `numeric.bpl:229` | 贝叶斯公式（fork 写法，一行） |
| `polar` / `realroots` / `roots` | `numeric.bpl:353-374` | 坐标变换、多项式求根 |
| `phinary` | `numeric.bpl:317` | 进制表示（纯练手） |

### 为什么它仍然必读

它不教你「模型」，它教你**怎么造一个函数**：

- **dfn 写法**：`名字 ← { ... }`，左参数 `α`、右参数 `ω`，不带括号。
- **算子当参数传**：`⍶`（左算子）、`⍹`（右算子）。`while` `until` `for` 全是这么写的——这就是「把训练循环写成一个词」的底层机制。
- **`⍣` 幂运算**：`f⍣∞ x` 就是「一直迭代到不动」。`AGM` 那一行靠它，`kmeans` 的迭代收敛也靠它。
- **秩运算与轴**：`⍠d` 这种写法在 `tests` 的 index notation 里到处是，`lib` 里先练小的。

一句话：`lib` 是语法课，`tests` 是阅读课。语法不过关，阅读课会卡在读不懂一行代码在干什么。

---

## 二、`tests/` 清点

41 个 `.bpl`，分四类：

| 目录 / 文件 | 规模 | 是什么 |
|---|---|---|
| `acceptance/held_out.bpl` | 237 行 | **四个完整模型的训练闭环**（核心资产） |
| `speed/models.bpl` | 279 行 | MLP、GMM、k-means、GELU、Transformer decoder、卷积、热传导 |
| `reference/distributions.bpl` | 268 行 | `•distribution`：12 种分布的 cdf / density / quantile / sample |
| `reference/core.bpl` | 12147 行 | `∂` 的完整测试：Jacobian、Hessian-向量积、伴随转置、Rank 下的梯度、`⍣` 循环的梯度 |
| `reference/*.bpl` 其余 | ~9000 行 | 上游一致性测试（april / aplcart / dyalog / ngn / bqn） |

### `held_out.bpl` 的四个模型

每个模型都写两遍（数组写法 + index notation 写法），各自都有：前向、标量损失、`∂` 梯度、一步更新、五步循环。

| 模型 | 行 | 组成 | 覆盖 400 的哪些函数 |
|---|---|---|---|
| **Transformer block** | 8 | 4 头因果注意力、QKV 投影、输出投影、LayerNorm、MLP、残差 | `matmul` `softmax` `layernorm` `mha` `causal_mask` `residual` `gelu/relu` `embedding` |
| **ConvNet** | 55 | 3×3 卷积、leaky ReLU、2×2 max pooling、全连接到 K 类、交叉熵 | `conv2d` `leaky_relu` `maxpool` `flatten` `linear` `cross_entropy` |
| **ODE 拟合** | 81 | 阻尼摆 θ'' = −k sinθ − cθ'，RK4 步进，拟合 k 与 c | `rk4` `odeint` `mse`、参数拟合（Neural ODE 的骨架） |
| **逻辑回归** | 103 | sigmoid、交叉熵（logits 版 / 概率版）、inverted dropout | `sigmoid` `cross_entropy` `dropout_mask` `linear` |

这一份文件读完，**你就见过 400 里「主干 120 个」中的一半，而且见过它们怎么连起来**。

### `speed/models.bpl` 的清单

`mlp`（tanh 单隐层 + MSE）、`gmm`（高斯混合 + Wishart 先验，还写了 index notation 对照版）、`kmeans`、`gelu`、`dec`（Transformer decoder 块）、`conv`、`closs`、`heat`（热传导）。

### 两个隐藏礼物

- **`∂` 是语言原语**：不用自己写反向传播。`f∂ x` 就给你梯度，还是前向/反向自动选的。整个 400 里最贵的 20 个函数（backward、accumulate、jacobian、hessian）它替你写了，但你得**读懂它怎么转置**——`core.bpl` 那一万两千行就是说明书。
- **`•distribution` 已内置**：正态、泊松、伽马、二项、β、χ²、t、拉普拉斯、logistic、对数正态、Weibull、Fisher。概率那一层不用从零写。

---

## 三、覆盖率（400 的十类，估算）

| 类别 | 400 里的数量 | 现在有 | 说明 |
|---|---|---|---|
| 张量与自动微分 | 50 | ~35 | `∂` 直接给了最贵的那部分 |
| 网络层与组件 | 60 | ~25 | attention / conv / norm / mlp / gelu 都有 |
| 损失函数 | 25 | ~7 | mse、交叉熵齐全；对比/偏好损失没有 |
| 优化器与调度 | 35 | ~3 | 只有最朴素的梯度下降 |
| 经典机器学习 | 40 | ~16 | kmeans、GMM、逻辑回归、贝叶斯、线代三件套、12 个分布 |
| 大模型工程 | 60 | ~4 | KV cache / 采样 / 量化 / LoRA 都没有 |
| 生成模型 | 35 | ~2 | 只有 ODE 动力学这一点 |
| RL 与世界模型 | 50 | ~1 | 没有 MDP |
| 机器人 / 具身 | 30 | 0 | — |
| 数据与评估 | 30 | ~10 | 初始化、dropout 掩码、指标 |
| **合计** | **400** | **≈100** | **四分之一** |

**结论：数量上四分之一，结构上是「骨架全齐」。** 缺得很整齐——优化器家族、LLM 工程、生成模型、RL、机器人，正好是论文总表里 L1、L6、L7、L8、L9、L10 这几层。这不是巧合：`lib` 和 `tests` 是语言仓库，它保证语言能干这些事；具体每个领域，得靠读论文 + 自己写。

---

## 四、建议读法

1. **第一天**：`tests/acceptance/held_out.bpl` 第 103 行的逻辑回归。最短、最完整、`sigmoid + 交叉熵 + ∂` 一次看全。
2. **第二到三天**：同文件第 8 行的 Transformer block，先读数组写法，再读 index notation 写法，对照着看同一件事的两种讲法。
3. **第四天起**：`lib/power.bpl` 全篇（94 行，一晚上能读完），把 `while` `until` `for` `traj` `nr` 嚼透——这是训练循环的语法。
4. **然后**：`lib/numeric.bpl` 的 `Cholesky` `gauss_jordan` `convolve` `xtimes` 四段，配论文总表 L0 / L3。
5. **`core.bpl` 不要通读**，当字典用：想知道 `∂` 遇到某个写法会怎么转置，去搜那个写法的名字。

---

## 五、和论文总表的对应

- `held_out.bpl` 的 Transformer ↔ 论文 ★1（Attention Is All You Need）
- `held_out.bpl` 的 ConvNet ↔ AlexNet / ResNet / BatchNorm（L3）
- `held_out.bpl` 的 ODE ↔ Neural ODE（L0）
- `held_out.bpl` 的逻辑回归 ↔ 全表的 `sigmoid` `cross_entropy` 两项
- `distributions.bpl` ↔ Ilya 清单里的变分推断与 VAE 一条线（L7 L11）
- `core.bpl` ↔ Automatic Differentiation Survey（L0）
- `lib/power.bpl` 的 `AGM` ↔ 直觉档案馆第一页（Polya 那条线，没有论文，只有故事）

缺的那些（优化器、LLM 工程、生成、RL、机器人），就是这个学期真正要自己动手写的部分。

---

## 六、逐文件判定：8 个文件，四档处理

| 文件 | 行 / dfn | 它到底在干什么 | 判定 |
|---|---|---|---|
| `power.bpl` | 94 / 11 | 迭代原语：`while` `until` `for` `traj`、Newton-Raphson、反解函数、AGM | **必读全篇**（训练循环的语法） |
| `numeric.bpl` | 425 / 49 | 数论 + 线性代数 + 概率：Cholesky、det、Gauss-Jordan、卷积、FFT、stdev、NormRand、bayes | **挑 8 段精读**，其余跳过（罗马数字、邮票、玛雅数字） |
| `array.bpl` | 443 / 46 | 数组惯用法：pervasion、permutation matrix、Levenshtein、scan 家族、Rank、select-and-modify | **当语法词典翻**（`tests` 里的写法全在这儿有最小样例） |
| `dyalog.bpl` | 1399 / 48 | 压缩（8 种 packing）、日历、编码（摩斯、Base64）、谜题（数独、N 皇后、滑块）、Lisp 式宏展开、文本画框 | **只读 pack 家族** |
| `graph.bpl` | 381 / 24 | 图：BFS/DFS、最短路、MST、Tarjan 强连通、匈牙利指派、Knuth 精确覆盖 | **现在跳，做 MCTS 时回来**（`search` `path` `X`） |
| `string.bpl` | 273 / 26 | 折行、两端对齐、去空格、HTML 片段抽取 | **跳**（做 tokenizer 的展示层再回来） |
| `tree.bpl` | 523 / 15 | AVL、红黑、伸展、二叉搜索树 + 树的字符画格式化 | **跳**（与 400 零重合） |
| `regex.bpl` | 10 / 1 | 正则替换一个函数 | **跳** |

### 两处要纠正「完全无关」的判断

**`dyalog.bpl` 里有一块很相关：`pack` 家族。** `packR`（游程编码）、`packU`（去重 + 零基索引）、`packB`（把索引压成位串）、`packQ`（按频率排序 + 变长键）、`packS`（Shannon-Fano）、`packZ`（LZW）。这一串就是**熵编码与压缩**——而 **BPE 分词器本质上是一件压缩工具**：把最常见的一对字符合并成一个新符号，就是在缩短描述长度。这也正好接上 Ilya 清单里那条「压缩 = 智能」的线。所以这一块不是无关，是**tokenizer 的祖先**。

**`graph.bpl` 也不是全无关。** 做 RL 的树搜索（MCTS）时，`search`（BFS）、`path`（最短路）、`X`（Knuth 精确覆盖）就是骨架。现在不用读，但别把它归进「永远不读」。

`tree.bpl` 才是真的零重合：平衡树这一套在任何神经网络里都没有位置。

### 十二个热身样板（约两小时，比通读 8 个文件划算）

| 语法点 | 样板 | 在哪 |
|---|---|---|
| `⍣∞` 迭代到不动 | `AGM` | `power.bpl:27`（一行） |
| 条件迭代 | `while` / `until` | `power.bpl:82,89` |
| 收敛序列 | `traj` | `power.bpl:64` |
| 一阶数值法 | `nr` | `power.bpl:72` |
| `/` 与 `⊼` 的分工 | `stdev` | `numeric.bpl:306` |
| 矩阵分解 | `Cholesky` | `numeric.bpl:233` |
| 消元 | `gauss_jordan` | `numeric.bpl:255` |
| 卷积 | `convolve` | `numeric.bpl:418` |
| FFT | `xtimes` | `numeric.bpl:406` |
| 采样 | `NormRand` | `numeric.bpl:310` |
| 贝叶斯（fork 写法） | `bayes` | `numeric.bpl:229` |
| 按秩作用 | `rows` / `perv` | `array.bpl` |

十二个吃完，`held_out.bpl` 里那些 `⍠d` `⊼` `∂` 就不再是天书了。
