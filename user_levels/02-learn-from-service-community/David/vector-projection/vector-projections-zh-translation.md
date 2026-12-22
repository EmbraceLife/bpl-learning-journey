---
title: "高维空间里的向量投影 · 中英对照全译 + 全部代码（10 岁可读版）"
source: "David Gwyer, Vector Projections in High Dimensions, ExploringML, 2026-12-18"
url: "https://exploringml.com/posts/vector-projections-in-high-dimensions/"
dialog: "https://share.solveit.pub/d/98f89eccb29758a8ba923363512cb95a"
lang: "zh"
created: "2026-12-18"
updated: "2026-12-21"
---

# 高维空间里的向量投影 · 中英对照全译

> 翻译原则：一句一段；英文原句在上、中文译文在下；译文之后补背景和大白话解释；新概念第一次出现就在括号里讲清楚；不堆术语，能用生活比喻就用比喻。
>
> 代码原则：本文所有代码都从原文和它的 SolveIt dialog（见 front matter 的 `dialog`）照抄搬进来，一行不少。计算类 Python 代码每行上方配一行中文注释，讲清这行在干什么；画图类的 SVG 代码只做整体说明，不逐行解读。

![题图：蓝色紫色的波浪线穿过一块半透明的琥珀色平面，留下一条金色曲线](images/banner.jpg)

---

**Vector Projections in High Dimensions**
**高维空间里的向量投影**

> 背景：“高维”就是数字项很多的意思（这里是 768 项）。“向量”就是一串排成一列的数字。“投影”就是把一串数字压成一个位置分数。

**How can two very different clouds of points cast the same shadow?**
两团完全不同的点，怎么会投出一模一样的影子？

> 背景：“点云”就是一堆数字点摆在一起的样子。影子就是投影出来的位置分数。这句话是整篇的悬念：看着不同的两团点，只看一个方向的影子，可能分不出来。

**Use PyTorch to project 768-dimensional embeddings and see what one direction can hide.**
用 PyTorch 把 768 项的嵌入投出去，看看只看一个方向，会藏起多少东西。

> 背景：PyTorch 是写 AI 程序常用的工具库。“嵌入”就是图的数字身份证。“一个方向能藏什么”是这篇文章最想讲的事。

**Author: David Gwyer　Published: 18 December 2026**
作者：David Gwyer　发布日期：2026 年 12 月 18 日

**主题标签：Linear Algebra（线性代数）、JEPA、PyTorch**

> 背景：线性代数就是研究一串数字、向量、矩阵怎么相乘的学问。JEPA 是一种 AI 模型的名字，后面会专门讲。

---

**Suppose you feed 100 different images through a neural network.**
假如你把 100 张不同的图，一张张送进一个神经网络。

> 背景：神经网络就是 AI 学习的那种程序，一层一层叠起来处理数据。“喂进去”就是把图交给它处理。

**For each image you get an embedding, a list of 768 numbers.**
每张图都会换回一个嵌入，也就是一串 768 个数字。

> 背景：嵌入就是图在 AI 心里的替身。768 是这张表的项数，相当于给图打了 768 项评分。

**How can you tell whether those 100 points are spread out or bunched together?**
你怎么判断这 100 个点是散开的，还是挤成一团的？

> 核对（2026-12-18）：这句原文确实是 “100 points”，不是笔误。
> - 一张图对应一串 768 个数字，在想象里占**一个点**。
> - 100 张图对应 100 串数字，也就是 **100 个点**。
> - 768 是每个点内部有多少个坐标（多少项评分），不是 768 个点。
> - 后面代码 `Z = torch.randn(100, 768)` 也印证：100 行（100 个点）、768 列（每个点 768 个坐标）。
> - 所以“700 多个点”这个理解不成立；768 是每个身份证里的项数。

**Imagine casting a shadow of the whole cloud onto a line.**
想象把整团点，朝一条线投下影子。

> 背景：“整团点云”就是这 100 个点合在一起的样子，每个点代表一张图；每个点背后带着 768 个坐标（也就是这张图的 768 项评分、身份、角度）。“一条线”就是挑出来的一个方向、一个评判标准。整团点压到这条线上，每个点只留一个位置数。

**Each image now has a single number, its position along that line.**
这样每张图就只剩一个数字：它在这条线上排在哪。

> 背景：原来 768 个坐标，压完只剩一个数。这个数是正数还是负数、离原点多远，就是它的位置。
>
> 三个数字记清楚，别混：
> - **100**：多少张图、多少个点；
> - **768**：每个点身上有多少个坐标；
> - **1**：投影后每个点剩几个分数。
>
> 一句话复述：100 张图，每张带着 768 项评分；挑一个方向当标准投影，每张图在这个标准上压成一个分，于是整团点云变成一条线上的 100 个位置。

**We'll start in two dimensions, then use the same PyTorch operation in 768 to see what one shadow can tell us and what it can hide.**
我们先在二维（平面）里动手，再把同一个 PyTorch 操作搬到 768 项里，看看一个影子能告诉我们什么、又会藏掉什么。

> 背景：二维就是只有两个坐标、能画在纸上的平面。先从简单的二维看明白，再照搬到 768 项的复杂情况。

**Picture `p = [x, y]` as an arrow from the origin `(0, 0)` to the point `(x, y)`.**
把 `p = [x, y]` 想成一根箭，从原点 `(0, 0)` 指到点 `(x, y)`。

> 背景：`p` 是向量的名字；`x`、`y` 是它的两个坐标。原点就是坐标全是 0 的那个起点。

**A second arrow `u` points along the line we'll measure on.**
另一根箭 `u`，指着我们要量的那条线的方向。

> 背景：`u` 就是挑出来的那个方向，相当于我们要打的那把尺子。

**We give `u` a length of one, making it a unit vector.**
我们把 `u` 的长度做成 1，这样它就叫单位向量。

> 背景：“单位向量”就是长度被归一化成 1 的方向箭。为什么要做到 1？后面会讲：尺子不长不短，算出来的分数才正好等于影子位置。

---

## 第一节：投影到横、竖两根轴上

**Projecting onto the Horizontal and Vertical Axes**
投影到横、竖两根轴上。

**Shine a light straight down on the points `(1, 3)`, `(3, 1)` and `(5, 2)`.**
拿一束光从头顶直直照向三个点 `(1, 3)`、`(3, 1)`、`(5, 2)`。

> 背景：从头顶照，影子就落在水平方向上。

**Their shadows land on the floor at 1, 3 and 5.**
它们的影子落在地面（横轴）上，位置分别是 1、3、5。

> 解释：这三个数正好是每个点的第一个坐标 x。

**Shine it from the side and the shadows land on the wall at heights 3, 1 and 2.**
换成从侧面照，影子就落在墙上（竖轴），高度分别是 3、1、2。

> 解释：这三个数正好是每个点的第二个坐标 y。

上面那句“影子落在 1、3、5”，汉字 BPL 先把这三个数和两个影子算给你看（图交给下面的 Markdown，代码只负责把数算对）：

```bpl
注 问：三个点的坐标，怎么排成一张表？
注 Python：p = torch.tensor([[1,3],[3,1],[5,2]])
注 三行两列：一行一个点，横在前、竖在后
点 ← 3 2 ρ 1 3 3 1 5 2
点
注 头顶照下来，影子只留第一列
地 ← 1 3 5
注 侧面照过来，影子只留第二列
墙 ← 3 1 2
地
墙
```

> 读到 `地` 是 `1 3 5`、`墙` 是 `3 1 2`，就是原文那两句话翻成了代码。

![三个点分别投到横轴上的位置 1、3、5，和竖轴上的位置 3、1、2](images/axes-projection.svg)

这张对照图在原文里也是**一段代码画出来的 SVG**。原代码照抄（图形类代码，看个大概即可）：

```python
# 借 notebook 的显示工具，把下面这串 SVG 文本当成图显示出来
from IPython.display import SVG
# echo: false 表示这段代码在原文里不显示，只显示它画出来的图
SVG("""<svg xmlns="http://www.w3.org/2000/svg" width="740" height="245" viewBox="0 0 740 245" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">
 <rect width="100%" height="100%" fill="#ffffff"/>
<defs>
 <marker id="s1-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#16a34a"/></marker>
 </defs>
 <rect x="2" y="2" width="358" height="241" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
 <text x="181" y="25" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">Floor Shadow: u = [1, 0] keeps only x (x·1 + y·0)</text>
 <line x1="65" y1="45" x2="65" y2="212" stroke="#e2e8f0" stroke-width="1.5"/>
 <line x1="50" y1="200" x2="325" y2="200" stroke="#cbd5e1" stroke-width="3"/>
 <line x1="65" y1="200" x2="100" y2="200" stroke="#16a34a" stroke-width="3.5" marker-end="url(#s1-g)"/>
 <text x="84" y="220" text-anchor="middle" font-size="10.5" font-weight="600" fill="#15803d">u=[1,0]</text>
 <line x1="103" y1="86" x2="103" y2="200" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <line x1="179" y1="162" x2="179" y2="200" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <line x1="255" y1="124" x2="255" y2="200" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <circle cx="103" cy="86" r="5" fill="#2563eb"/><text x="103" y="74" text-anchor="middle" font-size="11" font-weight="600" fill="#1e3a8a">(1, 3)</text>
 <circle cx="179" cy="162" r="5" fill="#2563eb"/><text x="179" y="150" text-anchor="middle" font-size="11" font-weight="600" fill="#1e3a8a">(3, 1)</text>
 <circle cx="255" cy="124" r="5" fill="#2563eb"/><text x="255" y="112" text-anchor="middle" font-size="11" font-weight="600" fill="#1e3a8a">(5, 2)</text>
 <circle cx="103" cy="200" r="5" fill="#d97706"/><text x="103" y="232" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">1</text>
 <circle cx="179" cy="200" r="5" fill="#d97706"/><text x="179" y="232" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">3</text>
 <circle cx="255" cy="200" r="5" fill="#d97706"/><text x="255" y="232" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">5</text>

 <rect x="380" y="2" width="358" height="241" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
 <text x="559" y="25" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">Wall Shadow: u = [0, 1] keeps only y (x·0 + y·1)</text>
 <line x1="430" y1="200" x2="705" y2="200" stroke="#e2e8f0" stroke-width="1.5"/>
 <line x1="445" y1="45" x2="445" y2="212" stroke="#cbd5e1" stroke-width="3"/>
 <line x1="445" y1="200" x2="445" y2="165" stroke="#16a34a" stroke-width="3.5" marker-end="url(#s1-g)"/>
 <text x="418" y="185" text-anchor="end" font-size="10.5" font-weight="600" fill="#15803d">u=[0,1]</text>
 <line x1="483" y1="86" x2="445" y2="86" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <line x1="559" y1="162" x2="445" y2="162" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <line x1="635" y1="124" x2="445" y2="124" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
 <circle cx="483" cy="86" r="5" fill="#2563eb"/><text x="515" y="90" font-size="11" font-weight="600" fill="#1e3a8a">(1, 3)</text>
 <circle cx="559" cy="162" r="5" fill="#2563eb"/><text x="591" y="166" font-size="11" font-weight="600" fill="#1e3a8a">(3, 1)</text>
 <circle cx="635" cy="124" r="5" fill="#2563eb"/><text x="667" y="128" font-size="11" font-weight="600" fill="#1e3a8a">(5, 2)</text>
 <circle cx="445" cy="86" r="5" fill="#d97706"/><text x="430" y="90" text-anchor="end" font-size="11.5" font-weight="700" fill="#b45309">3</text>
 <circle cx="445" cy="124" r="5" fill="#d97706"/><text x="430" y="128" text-anchor="end" font-size="11.5" font-weight="700" fill="#b45309">2</text>
 <circle cx="445" cy="162" r="5" fill="#d97706"/><text x="430" y="166" text-anchor="end" font-size="11.5" font-weight="700" fill="#b45309">1</text>
 </svg>""")
```

**In PyTorch, the dot product of two 1D tensors, `p @ u`, multiplies matching coordinates and adds the results.**
在 PyTorch 里，两个一维张量做点积，写法是 `p @ u`：对应位置相乘，再把乘积全加起来。

> 背景：“张量”就是数字排出来的表，一维张量就是一串数字。“点积”是线性代数里的基本乘法。

**Set `u = [1, 0]` for the floor and you get `x * 1 + y * 0 = x`.**
尺子朝地面时取 `u = [1, 0]`，点积就是 `x×1 + y×0 = x`。

> 解释：`[1, 0]` 这个方向专门取 x 坐标；y 那一项被乘 0，消失了。

**Set `u = [0, 1]` for the wall and you get `x * 0 + y * 1 = y`.**
尺子朝墙面时取 `u = [0, 1]`，点积就是 `x×0 + y×1 = y`。

> 解释：`[0, 1]` 这个方向专门取 y 坐标；x 那一项被乘 0，消失了。

上面那张三行两列的表，用点积也能挑出同一列。汉字 BPL 写出来，还把两条路的结果跟那两列逐个比一遍：

```bpl
注 问：点积凭什么就挑得出某一列？
注 Python：z = p @ torch.tensor([1., 0.])
注 尺子朝地面，方向取 [1 0]
点 加内乘 [1 0]
注 尺子朝墙面，方向取 [0 1]
点 加内乘 [0 1]
注 两条路的结果，和那两列一一相等吗
(点 加内乘 [1 0]) = 地
(点 加内乘 [0 1]) = 墙
```

> 读到 `真 真 真` 两行，就是三行全对上：点积挑出来的正是那一列，一个数都没错。

---

## 第二节：夹角怎么影响影子

**How the Angle Affects the Shadow**
夹角怎么影响影子。

**Draw a line through the origin in the direction of `u`.**
沿着 `u` 的方向，画一条穿过原点的直线。

**Drop a perpendicular from the tip of `p` to that line.**
从 `p` 这根箭的尖头，向那条线作一条垂线。

> 背景：“垂线”就是和那条线成直角的线。

**Where it lands is the orthogonal projection of `p` onto the line.**
垂足落在哪，就是 `p` 投影到这条线上的影子点。

> 背景：“正交投影”是学名，大白话就是“垂下去的影子”。

**In the four panels below we keep `u` horizontal and rotate `p`.**
下面四张小图里，`u` 一直横着不动，我们转动 `p`。

![长度 4 的箭在 0°、60°、90°、120° 四个角度下，影子分别是 4、2、0、-2](images/angle-shadow.svg)

这张四格图的原文代码（同样是一段 SVG，不必逐行读）：

```python
# 把 SVG 文本直接显示成图
from IPython.display import SVG
SVG("""<svg xmlns="http://www.w3.org/2000/svg" width="780" height="556" viewBox="0 0 780 556" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">
<rect width="100%" height="100%" fill="#ffffff"/>
<defs>
<marker id="m-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5z" fill="#2563eb"/></marker>
<marker id="m-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 1.5 L10 5 L0 8.5z" fill="#16a34a"/></marker>
</defs>
<rect x="442" y="6" width="330" height="30" rx="7" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>
<line x1="454" y1="21" x2="478" y2="21" stroke="#16a34a" stroke-width="3.4" marker-end="url(#m-g)"/>
<text x="485" y="25" font-size="11.5" font-weight="600" fill="#15803d">u (len = 1)</text>
<line x1="556" y1="21" x2="580" y2="21" stroke="#2563eb" stroke-width="3.2" marker-end="url(#m-b)"/>
<text x="587" y="25" font-size="11.5" font-weight="600" fill="#1e3a8a">p (len = 4)</text>
<line x1="658" y1="21" x2="684" y2="21" stroke="#f59e0b" stroke-width="7" stroke-linecap="round" opacity="0.65"/>
<text x="691" y="25" font-size="11.5" font-weight="600" fill="#b45309">shadow</text>
<rect x="8" y="44" width="374" height="244" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
<text x="195" y="68" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">α = 0° (same direction)</text>
<line x1="40" y1="218" x2="345" y2="218" stroke="#cbd5e1" stroke-width="2.5"/>
<g stroke="#94a3b8" stroke-width="1.3">
<line x1="64" y1="213" x2="64" y2="223"/><line x1="98" y1="213" x2="98" y2="223"/><line x1="132" y1="213" x2="132" y2="223"/><line x1="166" y1="213" x2="166" y2="223"/><line x1="200" y1="213" x2="200" y2="223"/><line x1="234" y1="213" x2="234" y2="223"/><line x1="268" y1="213" x2="268" y2="223"/>
</g>
<g font-size="10.5" fill="#64748b" text-anchor="middle">
<text x="64" y="236">-1</text><text x="98" y="236">0</text><text x="132" y="236">1</text><text x="166" y="236">2</text><text x="200" y="236">3</text><text x="234" y="236">4</text><text x="268" y="236">5</text>
</g>
<line x1="98" y1="218" x2="234" y2="218" stroke="#f59e0b" stroke-width="10" opacity="0.45"/>
<line x1="98" y1="218" x2="231" y2="218" stroke="#2563eb" stroke-width="3" marker-end="url(#m-b)"/>
<line x1="98" y1="218" x2="130" y2="218" stroke="#16a34a" stroke-width="3.6" marker-end="url(#m-g)"/>
<text x="195" y="264" text-anchor="middle" font-size="13" font-weight="700" fill="#b45309">4 × cos(0°) = +4 (full shadow)</text>
<rect x="398" y="44" width="374" height="244" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
<text x="585" y="68" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">α = 60° (cos 60° = 0.5)</text>
<line x1="430" y1="218" x2="735" y2="218" stroke="#cbd5e1" stroke-width="2.5"/>
<g stroke="#94a3b8" stroke-width="1.3">
<line x1="464" y1="213" x2="464" y2="223"/><line x1="498" y1="213" x2="498" y2="223"/><line x1="532" y1="213" x2="532" y2="223"/><line x1="566" y1="213" x2="566" y2="223"/><line x1="600" y1="213" x2="600" y2="223"/><line x1="634" y1="213" x2="634" y2="223"/>
</g>
<g font-size="10.5" fill="#64748b" text-anchor="middle">
<text x="464" y="236">-1</text><text x="498" y="236">0</text><text x="532" y="236">1</text><text x="566" y="236">2</text><text x="600" y="236">3</text><text x="634" y="236">4</text>
</g>
<line x1="566" y1="100" x2="566" y2="218" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>
<path d="M 555 218 L 555 207 L 566 207" fill="none" stroke="#64748b" stroke-width="1.5"/>
<line x1="498" y1="218" x2="566" y2="218" stroke="#f59e0b" stroke-width="9" opacity="0.5"/>
<line x1="498" y1="218" x2="530" y2="218" stroke="#16a34a" stroke-width="3.6" marker-end="url(#m-g)"/>
<line x1="498" y1="218" x2="564" y2="103" stroke="#2563eb" stroke-width="3.2" marker-end="url(#m-b)"/>
<text x="585" y="264" text-anchor="middle" font-size="13" font-weight="700" fill="#b45309">4 × cos(60°) = +2 (half shadow)</text>
<rect x="8" y="304" width="374" height="244" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
<text x="195" y="328" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">α = 90° (perpendicular)</text>
<line x1="40" y1="482" x2="345" y2="482" stroke="#cbd5e1" stroke-width="2.5"/>
<g stroke="#94a3b8" stroke-width="1.3">
<line x1="112" y1="477" x2="112" y2="487"/><line x1="146" y1="477" x2="146" y2="487"/><line x1="180" y1="477" x2="180" y2="487"/><line x1="214" y1="477" x2="214" y2="487"/><line x1="248" y1="477" x2="248" y2="487"/><line x1="282" y1="477" x2="282" y2="487"/>
</g>
<g font-size="10.5" fill="#64748b" text-anchor="middle">
<text x="112" y="500">-2</text><text x="146" y="500">-1</text><text x="180" y="500">0</text><text x="214" y="500">1</text><text x="248" y="500">2</text><text x="282" y="500">3</text>
</g>
<path d="M 191 482 L 191 471 L 180 471" fill="none" stroke="#64748b" stroke-width="1.5"/>
<line x1="180" y1="482" x2="212" y2="482" stroke="#16a34a" stroke-width="3.6" marker-end="url(#m-g)"/>
<line x1="180" y1="482" x2="180" y2="349" stroke="#2563eb" stroke-width="3.2" marker-end="url(#m-b)"/>
<circle cx="180" cy="482" r="5.5" fill="#d97706"/>
<text x="195" y="524" text-anchor="middle" font-size="13" font-weight="700" fill="#b45309">4 × cos(90°) = 0 (zero shadow)</text>
<rect x="398" y="304" width="374" height="244" rx="10" fill="#ffffff" stroke="#e5e7eb" stroke-width="1.5"/>
<text x="585" y="328" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">α = 120° (leans backward)</text>
<line x1="430" y1="482" x2="735" y2="482" stroke="#cbd5e1" stroke-width="2.5"/>
<g stroke="#94a3b8" stroke-width="1.3">
<line x1="484" y1="477" x2="484" y2="487"/><line x1="518" y1="477" x2="518" y2="487"/><line x1="552" y1="477" x2="552" y2="487"/><line x1="586" y1="477" x2="586" y2="487"/><line x1="620" y1="477" x2="620" y2="487"/><line x1="654" y1="477" x2="654" y2="487"/>
</g>
<g font-size="10.5" fill="#64748b" text-anchor="middle">
<text x="484" y="500">-3</text><text x="518" y="500">-2</text><text x="552" y="500">-1</text><text x="586" y="500">0</text><text x="620" y="500">1</text><text x="654" y="500">2</text>
</g>
<line x1="518" y1="364" x2="518" y2="482" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>
<path d="M 529 482 L 529 471 L 518 471" fill="none" stroke="#64748b" stroke-width="1.5"/>
<line x1="586" y1="482" x2="518" y2="482" stroke="#f59e0b" stroke-width="9" opacity="0.5"/>
<line x1="586" y1="482" x2="618" y2="482" stroke="#16a34a" stroke-width="3.6" marker-end="url(#m-g)"/>
<line x1="586" y1="482" x2="520" y2="367" stroke="#2563eb" stroke-width="3.2" marker-end="url(#m-b)"/>
<text x="585" y="524" text-anchor="middle" font-size="13" font-weight="700" fill="#b45309">4 × cos(120°) = -2 (backward shadow)</text>
</svg>""")
```

**Look at the 60° panel. The hypotenuse of the right triangle has length `‖p‖₂ = 4`.**
看 60° 那格：直角三角形的斜边长是 `‖p‖₂ = 4`。

> 背景：斜边就是直角三角形最长的那条边。`‖p‖₂` 表示这根箭的长度，读法是“p 的二范数”，大白话就是“p 有多长”。

**The shadow forms the adjacent side.**
影子就是贴着尺子那条直角边（邻边）。

> 背景：直角三角形里，挨着夹角的那条边叫邻边。

**You may remember CAH from SOH-CAH-TOA.**
你可能还记得 SOH-CAH-TOA 里的 CAH。

> 背景：这是中学三角的口诀，记正弦、余弦、正切怎么算。CAH 说的是：余弦 = 邻边 ÷ 斜边。

**The cosine is the adjacent side divided by the hypotenuse, so the shadow measures `4cos(60°) = 2` units.**
余弦是邻边除以斜边，所以影子长 = 4×cos(60°) = 2 个单位。

> 解释：cos(60°) 等于 0.5，4×0.5 = 2。

这个 0.5 不用查表，汉字 BPL 自己就能算。`2 圆 x` 是余弦，`1 圆 x` 是正弦：

```bpl
注 问：0.5 这个余弦，是算出来的还是查表来的？
注 Python：torch.cos(torch.deg2rad(60))
注 60° 换成弧度：一整圈是 周，除以 3
六十度 ← 周÷3
注 2 圆 就是余弦，60° 的余弦是 0.5
2 圆 六十度
注 CAH：邻边 2 除以斜边 4，也是 0.5
2÷4
注 两条路算出来的余弦，一样吗
(2÷4) = 2 圆 六十度
```

> 读到 `0.5`、`0.5`、`真`，就是“量边算”和“算余弦”给出同一个数——CAH 不是口诀，是能算的。

**Taking the direction of `u` as positive, the signed position `s` depends on the angle 𝛼 between `p` and `u`.**
把 `u` 指的方向定为正方向，影子的带符号位置 `s`，由 `p` 和 `u` 之间的夹角 𝛼 决定。

> 背景：“带符号位置”就是要分正负号：同向记正，反向记负。

$$s = \|\mathbf p\|_2 \cos(\alpha)$$

> 大白话：影子位置 = 箭长 × 夹角的余弦。

这条公式，四个角度一次就能全算出来：

```bpl
注 问：四个角度一起算，影子各有多长？
注 Python：s = 4 * torch.cos(torch.deg2rad(alpha))
注 四个角度写成弧度：0、60°、90°、120°
角 ← 0 (周÷3) (周÷2) (2×周÷3)
注 箭长 4 乘各自的余弦，得四个影子
影 ← 4×(2 圆 角)
影
注 90° 那格的 2.4e-16 就是 0，浮点抖动
注 加半再下取整，把抖动抹平成整数
下 0.5+影
注 除回箭长，看影子占箭长的几分之几
影÷4
```

> 读到 `4 2 0 ¯2`（`¯2` 就是 -2），就是原文那四格写的四个影子。

**Compare 60° and 120°. Both shadows are two units long.**
拿 60° 和 120° 比：两个影子长度都是 2。

**At 120° the shadow falls on the other side of the origin, so `s = -2`.**
但 120° 时影子落到了原点另一边，所以 `s = -2`。

> 解释：长度一样，方向相反，所以一个是 +2，一个是 -2。

这个“一样长、差在符号”，汉字 BPL 一句话摊开给你看：

```bpl
注 问：60° 和 120° 影子一样长，凭什么一正一负？
注 Python：s = 4 * torch.cos(...)，取 60° 和 120°
注 只留长度：两个都是 2，谁也不比谁长
| 影
注 带上符号：一个 +2，一个 -2
影
```

再看那根垂线。垂足落在哪、那根短线是不是真的直角，也都能算：

```bpl
注 问：垂足落在哪，怎么证明那根短线是直角？
注 Python：q = s[:, None] * u；residual = p - q
注 箭的坐标：横是影子，竖是 4 乘正弦
纵 ← 4×(1 圆 角)
注 四个箭尖拼成一张四行两列的表
箭 ← ⍉[影◇纵]
注 影子点：位置乘方向 [1 0]，落在横轴上
足 ← 影 ×⊗ [1 0]
注 箭减影子点，剩下的就是那根垂线
垂 ← 箭 - 足
垂
注 垂线和尺子点积为 0，所以正好垂直
垂 加内乘 [1 0]
注 勾股校验：邻边平方加对边平方等于 16
(影×影) + (纵×纵)
```

> 垂线只剩竖直分量（横的一律是 0），点积是 `0 0 0 0`，勾股和是 `16 16 16 16`（正好 4²）——直角和斜边长一次验完。

把 60° 那格单独放大，就是上面这些数画出来的样子：箭是斜边 4，影子是邻边 2，垂线是对边 3.46，直角处那个小方块就是点积为 0 的那个角。

![60° 那格放大：直角三角形三条边分别是影子 2、垂线 3.46、箭 4，右边列出 cos 60° 与勾股两道校验](images/foot-right-triangle.svg)

这一章要算的都算完了：影子位置 4、2、0、-2，垂足落在横轴上，直角成立，斜边正好 4。上面那张四格图和橙色影子，就是这些数画出来的样子（图属于 Markdown，代码只管把数算对）。

---

## 第三节：点积为什么管用

**Why the Dot Product Works**
点积为什么管用。

### 先搞懂这一节到底在解决什么问题

**How can we find `s` without measuring the angle? In any number of dimensions, the dot product of two non-zero vectors satisfies**
能不能不量角，就把影子位置 `s` 算出来？答案是能：不管有多少维，两个非零向量的点积总满足下面这条式子。

上一节我们得到影子位置公式：

$$s = \|\mathbf p\|_2 \cos(\alpha)$$

要算它，得先知道夹角 α。可夹角是个角度，量起来麻烦；而且到了 768 维，根本画不出三角形，没法拿角度去量。

那能不能**不碰角度**，只用两个向量身上的数字，直接把影子算出来？这一节就是要回答：**能，办法就是点积；点积和三角路子说的是同一件事，只是换了一套写法。**

### 第一条路：三角路子（先认识它）

一根箭 `p`，斜着伸出去。想求它在尺子线上的影子，办法是：

1. 量出箭长 `‖p‖₂`；
2. 量出箭和尺子的夹角 α；
3. 影子 = 箭长 × cos(α)。

这就是上一节的直角三角形：斜边是箭，邻边是影子，余弦把斜边折成邻边。

### 第二条路：点积路子（数字直接对乘再加）

点积的做法完全不看角度，只做两件事：

1. 两个向量**对应位置一一相乘**；
2. 把乘出来的结果**全加起来**。

写成 `p @ u`，展开就是：

$$p_x \cdot u_x + p_y \cdot u_y$$

### 两条路凭什么答案一样？把桥搭起来

数学上有一条恒等式（对任意两个向量都成立）：

$$\mathbf p \cdot \mathbf u = \|\mathbf p\|_2\,\|\mathbf u\|_2\cos(\alpha)$$

用大白话念：

> 点积，等于 p 长 × u 长 × 夹角余弦。

左边是“对乘再加”的点积路子，右边是“三角折边”的三角路子。**这条恒等式就是两条路之间的那座桥**：两边本来就是同一个数，只是一边写成点积，一边写成余弦。

这条桥是怎么来的？可以这样想：

- 三角路子里，`‖p‖₂ cos(α)` 是把 p 折到 u 方向上；
- 点积路子里，`u_x、u_y` 本身就带着 u 的方向和长度；
- 把 p 的两个坐标，分别顺着 u 的两个方向投影、再加起来，得到的就是 p 在 u 方向上折出来的长度。

一个是“先折 p 再量”，一个是“顺着 u 的方向拆 p”，结果当然是同一个影子。

### 关键一步：把 u 拉到长度 1

公式右边还有个 `‖u‖₂`（尺子的长度）。我们把 u 归一化成单位向量，让 `‖u‖₂ = 1`，代进去：

$$\mathbf p \cdot \mathbf u = \|\mathbf p\|_2 \times 1 \times \cos(\alpha) = \|\mathbf p\|_2\cos(\alpha)$$

右边正好就是上一节的影子公式 `s`。于是：

$$s = \mathbf p \cdot \mathbf u$$

**到这一步就打通了**：不用算角度，不用画三角形，把两个向量对乘再加，得到的就是影子位置。

**Since `u` has length one, this gives exactly the formula for `s`. Doubling `u` would double the dot product even though the shadow stayed put.**
因为 `u` 的长度是 1，右边就正好是 `s` 的公式。要是把 `u` 拉长成 2，点积会翻一倍，可影子在空间里一步都没动——这正是下面要说“为什么必须先归一化”的由来。

### 一个容易踩的坑：尺子长了，分数会被放大

如果 u 没归一化，长度是 2，那公式右边就多乘一个 2。可影子在空间里根本没动，点积却翻了一倍。反过来，尺子长度小于 1，点积还会被缩小。所以做投影前，先把尺子缩到长度 1，分数才正好等于真实影子位置。

### 归一化到底改了什么：只动长度，不动方向

这里容易有个困惑：原来 u 长 2，归一化后变 1，这是不是把它改了、变形了？要是变了，量出来的影子还准吗？

先把“u 的身份”拆成两样东西：

- **方向**：尺子指着哪个方向（这是尺子的“灵魂”）；
- **长度**：尺子有多长（这只是尺子的“尺码”）。

归一化只动长度，不碰方向。方向还是原来那个方向，所以它指的还是原来那条线；变的只是尺子上的刻度间隔。

### 归一化是怎么算的

两步，特别简单：

1. 先算出 u 现在有多长，记成 `‖u‖`；
2. 把 u 的每个坐标都除以这个长度：

$$u_{\text{归一}} = \frac{u}{\|u\|}$$

算完后，新长度正好是 1。

举个例子：`u = [3, 4]`，长度是 5。除以 5：

$$u_{\text{归一}} = [3/5,\ 4/5] = [0.6,\ 0.8]$$

原来的 [3, 4] 和新的 [0.6, 0.8]，指的是**同一个方向**（一条斜线上），只是后者短了 5 倍。

### 怎么保证“归一之后还是原来的它”

判断标准就一条：**方向有没有变。**

- 原来的 u 朝哪个角，归一后的 u 还朝那个角；
- 坐标只是整体等比例缩小，没有哪一项被单独拉长或压扁；
- 所以形状、朝向都没变，只是一张“缩小图”。

这就像把一张照片等比例缩小到 1 寸：照片里的人还是原来那个人，只是尺寸变小了。归一化就是这个“等比例缩放”。

### 为什么要归一，不归一不行吗

不归一也能算，但会有两个麻烦：

1. **影子位置会被尺子长度放大**。尺子长 2，点积翻一倍；尺子长 0.5，点积缩一半。可影子在空间里根本没动，分数却被尺子长短带跑了，量不准。
2. **不同方向没法比**。一把长尺子、一把短尺子，量出来的分数不在同一把标准上，没法放在一起比散开程度。

归一化把所有尺子都统一成长度 1，量出来的影子位置才是真实的、可比较的。

### 一个要分清的点

归一化改的是**尺子 u**，不是被量的点 p。p 原封不动；我们只是换了一把标准长度的尺子去量它。量完如果要还原，把影子分数乘回原来的长度就行，信息没丢。

### 一句话回答“归一之后还是原来的 u 吗”

> 归一前的 u 和归一后的 u，**方向是同一个，长度不同**；它指的还是原来那条线，所以它还是原来那把尺子。归一化没有过度变形，只是把尺码调成标准件。

### 拿例子走一遍：两条路都得 4.8

`p = [3, 4]`，箭长 5；`u = [0.8, 0.6]`，长度正好 1。

**三角路子**：先用 `atan2` 算出两根箭各自和水平方向的夹角，相减得 16.26°；再 `箭长 × cos(16.26°)`。

**点积路子**：直接 `3×0.8 + 4×0.6`。

**Let's try both calculations with `p = [3, 4]` and `u = [0.8, 0.6]`. Here `atan2` gives the angle each arrow makes with the positive horizontal axis. Subtracting those angles gives us the 16.26° between the arrows.**
拿 `p = [3, 4]` 和 `u = [0.8, 0.6]`，把两条路各走一遍。`atan2` 给出每根箭和水平正方向的夹角；两个夹角相减，就是两根箭之间的 16.26°。

```python
# 借 PyTorch 的工具箱：造数组、量长度、算三角函数都在里面
import torch

# 被量的那根箭：x=3、y=4，长度正好是 5（勾股数 3-4-5）
p = torch.tensor([3.0, 4.0])
# 尺子方向：x=0.8、y=0.6，长度正好是 1，是个标准的单位向量
u = torch.tensor([0.8, 0.6])

# atan2(y, x) 给出箭和水平正方向的夹角：p 约 53.13°，u 约 36.87°
angle_p = torch.atan2(p[1], p[0])
# 同上，尺子 u 自己的夹角
angle_u = torch.atan2(u[1], u[0])
# 两个夹角相减，就是 p 和 u 之间的夹角 16.26°
angle_alpha = angle_p - angle_u

# 三角路子：箭长 p.norm()=5 乘上夹角的余弦，得 4.8
via_trig = p.norm() * torch.cos(angle_alpha)
# 点积路子：对应的两个数先相乘，再把乘积加起来，也得 4.8
via_dot = p @ u

# 把夹角从弧度换回度，好读
print(f"Angle α between p and u : {torch.rad2deg(angle_alpha):.2f}°")
# 打印三角路子的答案，保留四位小数
print(f"SOH-CAH-TOA ||p||*cos(α): {via_trig:.4f}")
# 打印点积路子的答案，保留四位小数
print(f"Dot product p @ u : {via_dot:.4f}")
```

```
Angle α between p and u : 16.26°
SOH-CAH-TOA ||p||*cos(α): 4.8000
Dot product p @ u : 4.8000
```

> 解释：两条路子都得到 4.8。点积不是另一套数学，它就是把三角那套打包成了一次相乘相加。

**Both calculations give 4.8. That tells us how far to travel along the tilted line.**
两条路都得到 4.8。这个数说的是：沿那条斜尺子要走多远。

**Where does that put us on the grid?**
那走到格子上具体是哪个点呢？

**Each unit along `u` takes us 0.8 units to the right and 0.6 units up.**
沿 `u` 每走 1 格，向右 0.8、向上 0.6。

**Multiply both by 4.8 and we arrive at `q = [3.84, 2.88]`.**
两个数都乘 4.8，就得到影子点 `q = [3.84, 2.88]`。

> 算一下：0.8×4.8 = 3.84，0.6×4.8 = 2.88。

![p = (3, 4) 向那条斜线作垂线，垂足落在 q = (3.84, 2.88)，离原点 4.8 格](images/tilted-q.svg)

上面这张图在原文里不是手画的图片，而是**一段代码现场画出来的 SVG**。原代码照抄在这里（图形类代码，读个大概就行，不必逐行啃）：

```python
# 让 notebook 直接把 SVG 文本当图显示，而不是打印一堆代码
from IPython.display import SVG

# 把整张图包成一个函数，调用一次就画一张
def tilted_projection():
    # 每 1 格 = 64 像素；SVG 的 y 轴朝下，所以往上要走负数
    grid = []
    # 画 1 到 5 格的网格线和小刻度数字
    for n in range(1, 6):
        x, y = 46 + 64*n, 355 - 64*n
        grid.append(f'<path d="M{x} 35V355 M46 {y}H366" stroke="#e3eaf2"/>')
        grid.append(f'<text x="{x}" y="375" text-anchor="middle">{n}</text>')
        grid.append(f'<text x="33" y="{y+4}" text-anchor="end">{n}</text>')
    # 主画布：坐标轴、灰色斜尺子、橙色影子段、蓝色箭 p、绿色箭 u、直角小方块、α 弧、q 点，右侧文字栏
    return SVG(f'''<svg xmlns="http://www.w3.org/2000/svg" width="700" height="400" viewBox="0 0 700 400" role="img" aria-labelledby="proj-title proj-desc" font-family="system-ui, sans-serif" fill="#192f47">
  <title id="proj-title">Projecting (3, 4) onto the line through (0.8, 0.6)</title>
  <desc id="proj-desc">The blue arrow forms an angle of 16.26 degrees with the green unit vector. The orange segment ends at the foot of the perpendicular, 4.8 units from the origin.</desc>
  <rect width="700" height="400" fill="#ffffff"/>
  <g fill="#54677e" font-size="12">{''.join(grid)}<text x="43" y="375">0</text></g>
  <path d="M46 24V355H380" fill="none" stroke="#9aadc2" stroke-width="1.5"/>
  <g font-size="15" font-style="italic"><text x="385" y="360">x</text><text x="42" y="19">y</text></g>
  <path d="M22 373L382 103" stroke="#94a3b8" stroke-width="2.2"/>
  <path d="M46 355L291.76 170.68" stroke="#f4ac39" stroke-width="8" stroke-linecap="round"/>
  <path d="M238 99L291.76 170.68" stroke="#536780" stroke-dasharray="5 4" stroke-width="2"/>
  <path d="M282.16 177.88l-7.2 -9.6 9.6 -7.2" fill="none" stroke="#536780" stroke-width="1.8"/>
  <path d="M46 355L232 107" stroke="#2563eb" stroke-width="3.5"/>
  <path d="M238 99l-4.6 16.55 -10.4 -7.8z" fill="#2563eb"/>
  <path d="M46 355L90 322" stroke="#15803d" stroke-width="4"/>
  <path d="M97.2 316.6l-8.9 14.8 -7.8 -10.4z" fill="#15803d"/>
  <path d="M115.6 262.2A116 116 0 0 1 138.8 285.4" stroke="#57687d" stroke-width="1.6" fill="none"/>
  <circle cx="46" cy="355" r="3.8" fill="#192f47"/>
  <circle cx="291.76" cy="170.68" r="5.8" fill="#b75d00" stroke="white" stroke-width="1.5"/>
  <g font-size="16" font-weight="600">
    <text x="232" y="85" text-anchor="end" fill="#1d4ed8">p = (3, 4)</text>
    <text x="302" y="190" fill="#a14a00">q</text>
    <text x="102" y="335" fill="#137237">u</text>
    <text x="145" y="261" text-anchor="middle">α</text>
    <text x="195" y="268" fill="#a14a00" transform="rotate(-36.87 195 268)">s = 4.8</text>
  </g>
  <path d="M402 30V370" stroke="#dce5ee"/>
  <g font-size="15">
    <text x="426" y="53" font-weight="650" fill="#1d4ed8">Original vector</text>
    <text x="426" y="78">p = (3, 4)</text>
    <text x="426" y="115" font-weight="650" fill="#137237">Unit direction</text>
    <text x="426" y="140">u = (0.8, 0.6)</text>
    <text x="426" y="165">Angle α = 16.26°</text>
    <text x="426" y="205" font-weight="650" fill="#a14a00">Position along the line</text>
    <text x="426" y="232">s = 3 × 0.8 + 4 × 0.6</text>
    <text x="440" y="256">= 4.8</text>
    <text x="426" y="299" font-weight="650" fill="#a14a00">Projected vector</text>
    <text x="426" y="325">q = 4.8 × (0.8, 0.6)</text>
    <text x="440" y="350">= (3.84, 2.88)</text>
  </g>
</svg>''')

# 真正画出这张图
tilted_projection()
```

**In PyTorch, `s = p @ u` gives a single number.**
在 PyTorch 里，`s = p @ u` 只给一个数。

**Multiplying each coordinate of `u` by that number, `q = s * u`, gives the projected vector.**
再拿这个数去乘 `u` 的每一项，`q = s * u`，就得到投影后的那根向量。

> 解释：`s` 是影子排第几（一个数）；`q` 是影子点本身在原来坐标里的位置（一串数）。两步分开，别混。

### 什么时候用 s，什么时候用 q

**s 是一个“位置分数”，q 是一个“影子点”。** 选哪个，看你想知道什么：

- **要比这堆点在这个方向上散不散 → 用 s。**
  你只需要每个点在这条线上排第几、分数是高是低，把一排 s 摆开就能看散开程度。文章第四节那 100 个位置、直方图，用的都是 s。
- **要在原空间里把影子点画出来、或者继续拿它去乘别的东西 → 用 q。**
  s 只是一个数，说不出影子点在 xy 坐标里落在哪；把 s 乘回方向 u，得到 q，才是原空间里那个真实的影子点，能画图、能接着做计算。

**一句话记**：s 负责“打分排队”，q 负责“把影子放回原来的空间”。先算 s，需要落点时再乘出 q；绝大多数“看散不散”的场合，到 s 就够了。

---

## 第四节：把 100 个嵌入投到一条线上

**Projecting 100 Embeddings onto One Line**
把 100 个嵌入投到一条线上。

**Let's return to our 100 images.**
回到开头那 100 张图。

**We'll use `torch.randn` to simulate the embeddings so you can run the example without loading an image encoder.**
我们用 `torch.randn` 随机生成一串数字，假装这就是嵌入；这样不用真的加载图像模型，也能把例子跑起来。

> 背景：`torch.randn` 是生成随机数的函数。“图像编码器”就是把图变成嵌入的那部分模型；这里跳过它，直接用随机数字代替。

**Each row of `Z` holds one embedding, giving us a matrix of shape `(100, 768)`.**
`Z` 每一行放一个嵌入，整张表就是 `(100, 768)`：100 行、768 列。

> 背景：矩阵就是一张数字表。行对应图，列对应嵌入里的一项。

**How many numbers do we need to specify the direction of a one-dimensional line?**
要定出一条“一维直线”的方向，需要多少个数字？

**We need 768.**
需要 768 个。

> 解释：二维里一条线只要 2 个数；到 768 维，方向就得用 768 个数说清楚。

**Each coordinate tells us how far to move along one axis for every unit we travel along the line.**
每一项说清楚：沿线走 1 格，在对应的那个坐标轴上挪多少。

**We'll pick a random vector and divide it by its length to get the unit vector `u_768d`.**
先随机抓一根向量，再除以它自己的长度，得到单位向量 `u_768d`。

> 背景：这一步就是上一节说的“把尺子归一化成 1”。

### 代码拆成三步看：`raw_u`、`raw_u.norm()`、相除

这一行代码 `u_768d = raw_u / raw_u.norm()`，其实是三件事，逐个说：

**1. `raw_u`：随机抓来的原始方向（没量过长短）**

`raw_u = torch.randn(768)` 随机生成一串 768 个数字。它代表一个随便挑的方向。名字里的 `raw` 是“原始、生的”意思——这根尺子还没经过处理，长短是随机的，可能长、可能短。它只负责“指一个方向”，长度暂时不作数。

**2. `raw_u.norm()`：量一量这根原始尺子现在有多长**

`.norm()` 算的是这根向量的长度（二范数）。把 768 项各自平方、加起来、再开根号，就是它的总长。这个数就是上一节说的 `‖u‖`。它只是一把“尺子当前的尺码”，不带方向。

**3. 相除：每个坐标除以长度，把尺子缩到标准件**

`raw_u / raw_u.norm()`，就是把 `raw_u` 的每一项都除以它自己的长度。结果 `u_768d` 的长度正好变成 1，方向和原来的 `raw_u` 完全一样。

- 分子 `raw_u` 带着“方向 + 原始长短”；
- 分母 `norm()` 只带“原始长短”；
- 一除，长短被约掉，只剩一个长度为 1 的方向。

### 为什么要做这一步

不除这一下，尺子长短随机：长尺子会把点积放大，短尺子会把点积缩小，影子位置就被尺子尺码带跑了。除以长度后，所有方向都统一成长度 1，量出来的影子分数才真实、才可以互相比。

### 三个角色一句话记

> `raw_u` 是随便挑的生尺子；`norm()` 是量出它多长；相除是把它缩成标准长度 1，方向不变。

**（代码与输出，原文完整版）**

```python
# 把随机种子定成 0：同一个种子每次跑出来的随机数完全一样，结果才可复现
torch.manual_seed(0)
# 造 100 行、768 列的标准正态随机数，假装是 100 张图的嵌入
Z = torch.randn(100, 768)
# 再抓一根 768 维的随机向量，这就是还没处理过的“生尺子”
raw_u = torch.randn(768)
# 除以自己的长度，把它缩成长度正好 1 的单位向量（方向一点没变）
u_768d = raw_u / raw_u.norm()
# 100 行每一行都和同一个方向做点积，得到 100 个带符号位置
s = Z @ u_768d
# 一次把形状、尺子长度、以及前 5 个位置分数都打出来
Z.shape, u_768d.shape, u_768d.norm(), s.shape, s[:5]
```
```
(torch.Size([100, 768]),
 torch.Size([768]),
 tensor(1.),
 torch.Size([100]),
 tensor([-0.1934, -1.1069, 0.4103, 1.7044, -0.3727]))
```

**The matrix-vector product `Z @ u_768d` takes the dot product of each row with the same direction.**
矩阵乘向量 `Z @ u_768d`，就是每一行都和同一个方向做点积。

**We get 100 signed positions.**
一次得到 100 个带符号位置。

**The second image lands about 1.11 units behind the origin and the fourth about 1.70 units ahead.**
第二张图落在原点后面约 1.11 格，第四张落在前面约 1.70 格。

**Each amber tick below marks one position. The blue bars count how many positions fall in each interval.**
图里每个橙色小刻度是一个位置；蓝色柱子数每个区间里落了几张图。

> 背景：这就是影子分布直方图：横着是位置，竖着是有多少张图落在那个区间。

![100 个投影嵌入的直方图：橙色刻度标出线上每个位置，范围大约 -2.45 到 2.39](images/histogram.png)

这张直方图的原文画图代码（matplotlib，完整版）：

```python
# 请出 matplotlib 的画图工具
import matplotlib.pyplot as plt

# 临时改一批画图参数，出了这个缩进块就恢复原样
with plt.rc_context({"font.size": 14, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}):
    # 开一张 11×5.5 英寸的画布，ax 就是画图的那块板
    fig, ax = plt.subplots(figsize=(11, 5.5))
    # 画浅灰色横向网格线，压在最底层（zorder=0）
    ax.grid(axis="y", color="#e2e8f0", lw=1, zorder=0)
    # 在 x=0 处画一条灰色竖虚线，标出原点
    ax.axvline(0, color="#94a3b8", ls="--", lw=1.4, zorder=1)
    # 直方图本体：16 个区间、蓝色半透明、白边，标签写"每个区间的图数"
    ax.hist(s.numpy(), bins=16, alpha=0.75, color="#2563eb", edgecolor="white", zorder=2, label="Image count per bin")
    # 在 y=-1.2 处画一条浅灰横线，当作挂橙色刻度的底轨
    ax.axhline(-1.2, color="#cbd5e1", lw=1.8, zorder=1)
    # 100 个位置都画一根橙色竖短线（marker="|"），全部挂在 y=-1.2 那条线上
    ax.scatter(s.numpy(), torch.full_like(s, -1.2).numpy(), marker="|", s=180, lw=1.8, color="#d97706", zorder=3, label="All 100 values of s on the 1D line")
    # 写标题、两个轴名，并把 y 轴范围压到 -2.6 以上，好让橙色刻度露出来
    ax.set(title="Distribution of 100 projected embeddings (s = Z @ u_768d) along one 1D line", xlabel="Signed position s along u_768d", ylabel="Number of images in bin", ylim=(-2.6, None))
    # 右上角放图例；tight_layout 把边距收紧防止文字被裁；show 出图
    ax.legend(loc="upper right", fontsize=12); plt.tight_layout(); plt.show()
```

**Could we get exactly the same histogram if all 100 embeddings lay on the line itself?**
假如把这 100 个嵌入直接摆在那条线上，画出来的直方图会不会一模一样？

> 解释：这是在铺垫下一节的悬念：只看这条线的影子，可能看不出点原本散不散。

---

## 第五节：一个投影会漏掉什么

**What One Projection Can Miss**
一个投影会漏掉什么。

### 先把这一节在干什么说清楚

上一节结尾留了个问题：把 100 个嵌入直接摆在那条线上，直方图会不会和原来一模一样？这一节就做两组“造出来的点”，跟原始那批点放在一起比。

先纠正一个容易混的理解：**两批点不是各挑各的方向，而是都用同一个方向 `u` 去投。** 我们要比的是“点本身被改成什么样了”，不是换尺子。

### “放在原点”是什么意思

**原点就是所有坐标全是 0 的那个起点。** “把 100 个嵌入放在原点”，就是让这 100 个点的数字身份证全变成全零：每个点 768 项都是 0。

代码里 `at_origin = torch.zeros_like(Z)` 就是造一张和 `Z` 一样大的全零表，100 行每行都是一串 0。

### 为什么要造这么一批全零的点

这是一个**对照靶子**。它代表“最坏的坍缩”：100 张图共用同一个嵌入，不管朝哪个方向投，影子都落在零位。后面拿它跟另外两批比，就能看清挤扁到了什么程度。

### 三批点分别是什么

1. **原始一批**：100 个原本四面八方散开的嵌入（上一节的 `Z`）。
2. **压到线上一批**：把每个原始嵌入都投影到 `u` 这条线上，垂直方向的散开全去掉。
3. **原点一批**：100 个点全是全零，完全挤在起点。

### `s[:, None]` 和 `on_line` 在干什么

这里的 `s` 确实是上一节算出来的那 100 个位置分数。

- `s` 本来是一排 100 个数；
- `s[:, None]` 把这 100 个数排成一列，让每个分数能单独跟 `u_768d` 相乘；
- `on_line = s[:, None] * u_768d`：每个分数乘上方向 `u`，得到这一行在原空间里的影子点。

### 你的猜测对不对

> “我们已经有 s 了，再乘 u，得到的是每行投影向量相对原点的位置。”

对的。`on_line` 每一行就是那个影子点在原空间里的坐标：离原点多远、朝哪个方向，都由 `s` 乘 `u` 还原出来。这正是第三节讲的：先算 s（位置分数），需要落点时再乘出 q（影子点）。

**Let's try it. We'll make two more batches.**
我们来试一下，再做两批点。

**In the first we project every embedding onto the line.**
第一批：把每个嵌入都投影到那条线上。

**In the second we put all 100 embeddings at the origin.**
第二批：把 100 个嵌入全放在原点。

**`s[:, None]` arranges the 100 positions in a column.**
`s[:, None]` 把这 100 个位置排成一列。

**PyTorch multiplies each position by `u_768d` to give us one projected vector per row.**
然后每个位置乘上 `u_768d`，每行得到一个投影后的向量。

**（代码）**
```python
# 把 100 个位置排成一列（变成 100×1），再乘方向 u，每行得到一个投影向量
on_line = s[:, None] * u_768d
# 造一张和 Z 一样大的全零表：100 个点全都放在原点
at_origin = torch.zeros_like(Z)
```

### 第二个方向 v 是怎么算出来的（原文代码补全）

原文文字只说“挑一个垂直于 u 的方向 v”，但没把计算过程摆出来。它的 dialog 里其实有这段代码，做法是三步：先随便抓一个随机向量，把它沿 u 方向的分量减掉，剩下的自然就和 u 垂直，最后再归一化成单位向量。

```python
# echo: false：这段代码在原文里不显示，只显示它画出来的图
# 请出 notebook 的 SVG 显示工具
from IPython.display import SVG

# 把三批点、方向 u 传进来，画成三格对照图
def compare_projections(batches, u):
    # 1. 先随便抓一根和 u 同样长的随机向量，种子固定成 1
    v = torch.randn(len(u), generator=torch.Generator().manual_seed(1))
    # 2. 减掉它沿 u 的那部分分量，剩下的自然和 u 垂直
    v = v - (v @ u) * u
    # 3. 除以自身长度，把 v 缩成长度 1 的单位向量
    v = v / v.norm()
    # 每一批点分别投到 u 和 v 上，得到横坐标、纵坐标两组分数
    views = [(batch @ u, batch @ v) for batch in batches]
    # 算一个缩放比例，让最大的点数正好塞进 94 像素半宽的方框里
    scale = 94 / max(3.0, max(float(a.abs().max()) for view in views for a in view))
    # 开始拼 SVG 文本，先放抬头、标题、白底和两条分隔竖线
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="702" height="402" viewBox="0 0 702 402" role="img" aria-labelledby="collapse-title collapse-desc" font-family="system-ui, sans-serif" fill="#192f47">
 <title id="collapse-title">The same 100 embeddings viewed along two perpendicular directions</title>
 <desc id="collapse-desc">After projection onto u, the spread along u stays the same while the spread along v vanishes. At the origin all points coincide.</desc>
 <rect width="702" height="402" fill="#ffffff"/>
 <path d="M234 14V388 M468 14V388" stroke="#d8e1ed"/>''']
    # 小工具：往 parts 里追加一行居中或左/右对齐的文字
    def text(x, y, value, size=13, colour='#192f47', weight=500, anchor='middle'):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{colour}" font-weight="{weight}">{value}</text>')
    # 三格的标题和副标题
    names = ['Original batch', 'Partial collapse', 'Complete collapse']
    labels = ['Spread in both directions', 'All points on one line', 'All points at the origin']
    # 一格一格画：每格先平移画布，再画标题、方框、十字轴
    for col, (x, y) in enumerate(views):
        parts.append(f'<g transform="translate({234*col} 0)">')
        text(117, 28, names[col], 16, weight=650)
        text(117, 49, labels[col], 12.5, '#4b627c')
        parts.append('<rect x="20" y="66" width="194" height="194" rx="6" fill="white" stroke="#dfe7f1"/>')
        parts.append('<path d="M21 163H213 M117 67V259" stroke="#a4b4c7" stroke-width="1.2"/>')
        text(202, 155, 'u', 14, '#a14a00', 650)
        text(129, 83, 'v', 14, '#08796d', 650)
        # 100 个点逐个变成小圆点：横坐标来自 u 的投影，纵坐标来自 v 的投影
        for a, b in zip(x.tolist(), y.tolist()):
            parts.append(f'<circle cx="{117+scale*a:.2f}" cy="{163-scale*b:.2f}" r="3.2" fill="#2563eb" fill-opacity="0.66"/>')
        # 第三格所有点都叠在一起了，加一行字说明
        if col == 2:
            text(117, 139, '100 points', 13, '#1d4ed8', 600)
        # 下面两条刻度轨：一条挂沿 u 的 100 个分数，一条挂沿 v 的 100 个分数
        for values, name, base, colour in [(x, 'u', 306, '#b45309'), (y, 'v', 365, '#08796d')]:
            text(20, base-19, 'Along ' + name, 13, colour, 650, 'start')
            text(213, base-19, f'SD {values.std():.2f}', 13, '#40546c', 500, 'end')
            parts.append(f'<path d="M20 {base}H214" stroke="#b5c2d0" stroke-width="1.4"/>')
            # 每个分数画一根小竖线
            for value in values.tolist():
                parts.append(f'<path d="M{117+value*scale:.2f} {base-7}v14" stroke="{colour}" stroke-width="1.9" opacity="0.68"/>')
            text(117, base+22, '0', 11.5, '#53677e')
        parts.append('</g>')
    # 收尾：把拼好的字符串交给 SVG 显示
    return SVG(''.join(parts) + '</svg>')

# 真正画图：三批点 = 原始、压到线上、全在原点
compare_projections([Z, on_line, at_origin], u_768d)
```

**三步分别在干什么**：

1. **随机抓 v**：和 u 一样，先随便给一个方向，长短随机。
2. **减掉沿 u 的分量**：`v @ u` 是 v 在 u 方向上有多少分量；把这份分量从 v 里减掉，v 剩下的部分就不再顺着 u 走，于是和 u 垂直。这一步叫“去掉 u 方向的投影”。
3. **归一化**：和 u 一样，把 v 缩到长度 1，方便算投影分数。

然后每一批点都做两次投影：`batch @ u` 得横坐标，`batch @ v` 得纵坐标。图上每个蓝点的位置，就是这两个分数拼出来的。

### 三批点在两个方向上的实际结果

代码跑出来的标准差（SD）是：

| 批次 | 沿 u 的 SD | 沿 v 的 SD |
|---|---|---|
| 原始一批 | 1.040 | 1.080 |
| 压到线上一批 | 1.040 | 0.000 |
| 原点一批 | 0.000 | 0.000 |

前两批沿 u 完全一样（1.040），但沿 v 从 1.080 掉到 0；原点一批两个方向全是 0。

**Choose a second unit direction `v` perpendicular to `u_768d`, which we'll call `u` in the plot.**
再挑第二个单位方向 `v`，和 `u_768d` 互相垂直；图里把它叫 `u`。

> 背景：“垂直”就是两个方向的点积为 0，互相不搭边。

**Each blue dot represents one embedding.**
每个蓝点代表一个嵌入。

**Its horizontal coordinate is the projection onto `u` and its vertical coordinate is the projection onto `v`.**
横坐标是投到 `u` 方向的位置，纵坐标是投到 `v` 方向的位置。

**The ticks show each projection separately. SD is the standard deviation, a measure of spread.**
刻度分别标出两个方向的投影。SD 是标准差，用来衡量散开程度。

> 背景：标准差越大，说明点拉得越开；越小，说明挤得越紧。

![三格对照：原始批次和压到一条线上的批次，沿 u 的投影完全相同；沿 v 方向，线上的点全压到 0；全部叠在原点时，两个方向都为 0](images/collapse.svg)

### 三批点在 u、v 两个方向上分别是什么情况

先纠正一个说法：**不是“只在 u 上投、v 上不投”，而是三批点都朝 u 和 v 两个方向各投一次。** 差别在于每批点在这两个方向上有没有散开。

| 批次 | 沿 u 投影 | 沿 v 投影 |
|---|---|---|
| 原始一批 | 有散开（SD 1.040） | 有散开（SD 1.080） |
| 压到线上一批 | 有散开（SD 1.040） | 全叠在 0（SD 0.000） |
| 原点一批 | 全叠在 0（SD 0.000） | 全叠在 0（SD 0.000） |

**逐批理解**：

- **原始一批**：点四面八方散开，朝 u 投有一排位置，朝 v 投也有一排位置，两个方向都有差别。
- **压到线上一批**：点被压到 u 这条线上，沿 u 还留着左右差别；可在 v 方向上它们本来就没有分量，一投全落在 0，一个位置都分不出来。
- **原点一批**：所有点都是全零，朝哪个方向投都是 0，两个方向都叠在一起。

**一句话记**：u 和 v 是两把互相垂直的尺子，三批点都拿这两把尺子各量一遍；原始一批两把尺子上都量出高低，压扁一批只剩一把尺子有高低，原点一把尺子都量不出高低。

### 造这三批点，到底想说明什么道理

这三批点不是三个新问题，是**三个对照靶子**，从“最正常”到“最坏”排着，用来看清一件事：**只看一个方向的影子，会把另一方向的差别全藏掉。**

1. **原始一批（最正常）**：点在两个方向都散开。它是“健康的嵌入”该有的样子——图和图之间有差别，两个方向都量得出来。
2. **压到线上一批（部分坍缩）**：只在 u 方向还留着差别，v 方向被压平。它说明：信息被挤扁了一层，但还没全塌；可如果只盯着 u 这一把尺子，你看不出 v 已经空了。
3. **原点一批（完全坍缩）**：两个方向全叠在 0。它是最坏的靶子——所有图共用同一个嵌入，问什么都一个答案，嵌入对图片什么信息都没说。

**这么算的目的是什么**：

- **证明“一条影子不够用”**：前两批沿 u 的影子一模一样，光看 u 分不出谁是谁；必须换 v 投一次，差别才露出来。
- **给后面的 AI 检测打底**：训练模型时，我们不知道该挑哪个方向，所以要多投几个方向、看散开程度，防止它悄悄挤扁。原始批、压扁批、原点批，正好对应“健康 / 部分塌 / 全塌”三档，方便后面判断模型落在哪一档。

**一句话说透这一节的道理**：

> 看一批嵌入有没有塌，不能只照一个方向；影子散不散要拿多把尺子量，而压扁有程度之分——剩一个方向有差别是部分坍缩，全挤成一个点是完全坍缩。

**Compare the amber ticks in the first two panels. Every tick stays put, so the histogram is identical.**
比前两格的橙色刻度：每个刻度都没动，所以直方图完全相同。

**Along `v` the standard deviation falls from 1.08 to zero. All the green ticks coincide.**
可沿 `v` 方向，标准差从 1.08 掉到 0；所有绿色刻度叠在一起。

**All variation perpendicular to the line has disappeared. This is partial collapse.**
垂直于这条线的所有散开，全没了。这叫部分坍缩。

> 背景：“坍缩”就是挤成一团、信息塌掉。部分坍缩：只在被投影的那条线上还留着差别，垂直方向的散开被压平了。

**On the right, every image has the same embedding.**
右边那组，每张图的嵌入都一样。

**With complete collapse, all 100 projections coincide whichever direction we choose.**
完全坍缩时，不管挑哪个方向投影，100 个点都叠在一起。

**Here they coincide at zero because we chose the origin.**
这里它们叠在零位，因为我们选了原点。

---

## 第六节：JEPA 里为什么要随机挑方向

**Why Sample Random Directions in JEPA?**
JEPA 里为什么要随机挑方向？

### 先把这一节要回答的问题说清楚

前面几节我们自己做实验，知道朝哪个方向投能看出挤扁。可模型真正训练时，没人提前告诉你该挑哪条方向。这一节要讲：**模型怎么在不知道方向的情况下，靠多投几个方向、看散开程度，防止自己挤成一团。**

### 第一步：JEPA 在干什么，为什么会塌

**A joint-embedding predictive architecture (JEPA) learns to predict one representation from another.**
JEPA（联合嵌入预测架构）学的事是：从一份表示去预测另一份表示。

> 背景：“表示”就是模型给输入编出来的那串数字。“预测”就是看到一份，猜出另一份大概是什么。

**If the encoder gives every input the same embedding, the predictor can always return that constant and get the right answer.**
如果编码器把所有输入都编成同一个嵌入，预测器每次直接返回这个常数就能答对。

> 背景：编码器是模型里把输入变成嵌入的部分。“常数”就是不变的同一个数。

**The embeddings would tell us nothing about the images.**
可这样一来，嵌入对图片什么信息都没说出。

> 解释：所有图身份证都一样，比来比去也分不出谁是谁。这就是上一节说的“完全坍缩”。

### 第二步：为什么不能只投一个方向

**We knew which direction would expose the partial collapse in our example.**
我们自己做实验时，知道朝哪个方向投能露出部分挤扁。

**During training we don't have that information in advance.**
可真实训练时，事先没人告诉你哪条方向能看出问题。

> 大白话：挤扁藏在哪个方向，我们事先不知道；只挑一条方向投，很可能正好挑到“看不出问题”的那条，漏掉藏起来的挤扁。所以要多挑几条方向反复投。

### 第三步：怎么检查“散得够不够”——两个规矩

**LeJEPA uses SIGReg (sketched isotropic Gaussian regularisation) to discourage collapse.**
LeJEPA 用 SIGReg（概要各向同性高斯正则化）来防止坍缩。

> 背景：“正则化”就是训练时加的一条规矩，专门防止模型学坏；“各向同性高斯”就是四周散得均匀、中间高两边低的钟形分布。

**During training it samples random directions and checks how closely the projected values follow a standard normal distribution, a bell curve centred at zero with a standard deviation of one.**
训练时它随机挑一些方向投影，检查投影出来的值有多贴近标准正态分布——一条以零为中心、标准差为 1 的钟形曲线。

> 大白话：SIGReg 的检查标准是“投影分数长得像不像钟形曲线”。像，说明散得均匀、健康；不像，可能挤扁了。

**SVReg (sliced variance regularisation) checks whether the projected values have enough spread.**
SVReg（切片方差正则化）检查投影值散开得够不够。

**It penalises a standard deviation below one along a sampled direction.**
某条采样方向上标准差低于 1，它就给模型扣分。

> 大白话：SVReg 的检查标准更直接：看标准差够不够 1。散不开（标准差太小）就扣分，逼着模型把点拉开。

**Both methods repeat the projection across many directions.**
两种办法都会在很多个方向上反复投影。

> 解释：单看一条方向不够，多挑几条，才不容易漏掉藏起来的挤扁。

### 一个要纠正的理解：不是“给方向加分减分”

你猜“投得好加分、投得不好减分，再挑最好的方向”，这里要分清：

- 被扣分的不是“方向”，是**模型当前的嵌入状态**。
- 规矩不帮模型挑一个最好的方向，而是：**每次随机挑几个方向，量散开程度；散得不够，就罚模型一下，逼它把点拉开。**
- 方向只是随机抽查的尺子；真正要保住的，是嵌入在各个方向上都别挤扁。

### 这一节的道理一句话记

> 训练时不知道挤扁藏在哪，所以随机多投几个方向；用钟形分布（SIGReg）或标准差（SVReg）检查散得够不够，散不开就罚模型。多方向抽查，才能防住悄悄挤成一团。

---

## 第七节：从一个点，到一批点

**From One Point to a Batch**
从一个点，到一批点。

### 这一节在收尾，把前面两条线索合到一起

前面几节先讲单个点怎么投影（第三节），再讲 100 个点怎么一起投影（第四节、第五节）。这一节把它们收拢成两句话：**单个点怎么算，一批点就怎么批量算；但就算一批点的影子分数全拿到手，一个方向仍然分不出原来的云团。**

### 先回到单个点：两步，一个分数、一个影子点

**For a unit vector `u`, `s = p @ u` tells you how far along the line the shadow falls.**
对单位向量 `u`，`s = p @ u` 给出影子在线上排多远。

> 回顾：`s` 是一个位置分数，只说影子在尺子上排第几。

**Multiplying by the direction, `q = s * u`, gives its coordinates in the original space.**
再乘上方向，`q = s * u`，得到影子点在原空间里的坐标。

> 回顾：`q` 是影子点本身在原空间里的位置，能画图、能接着算。先有 s，需要落点时再乘出 q。

### 再看一批点：同一套动作，一次算 100 个

**For our batch, `Z @ u_768d` gives 100 positions at once.**
对整批点，`Z @ u_768d` 一次给出 100 个位置。

> 大白话：单个点是 `p @ u` 算一个分数；一批点是 `Z @ u`，每行都和同一个方向做点积，一次吐出 100 个分数。思路一模一样，只是从一个变成一群。

### 这一节真正想提醒的：一个方向还是不够

**Even if you knew all 100 numbers exactly, you couldn't tell the original cloud from the points on a line.**
就算这 100 个位置你背得一字不差，也分不出原来的云团和一条线上的点。

> 大白话：哪怕你把 100 个影子分数全背下来，也看不出原来的点是四面八方散开的，还是早就被压到一条线上。这就是第五节那张三格对照图的结论。

**A second direction made the difference visible.**
换上第二个方向，差别才露出来。

> 大白话：要看出藏起来的散开，得再挑一个（最好垂直的）方向投一次。这也正是第六节 JEPA 要多方向抽查的原因。

### 收尾：随机投影还有别的用处

**For another use of random projections, see my visual introduction to the sliced-Wasserstein distance.**
随机投影的另一种用法，可看我那篇《切片 Wasserstein 距离直观介绍》。

**Let's compare notes. How do you check whether your embeddings have collapsed? I'd like to hear what you've tried.**
来聊聊吧：你是怎么检查嵌入有没有挤成一团的？想听听你试过哪些办法。

![作者 David Gwyer 头像](images/david-gwyer.png)
