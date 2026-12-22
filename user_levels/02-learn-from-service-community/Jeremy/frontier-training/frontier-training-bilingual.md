---
title: 前沿 AI 训练到底怎么跑・Jeremy Howard 访谈双语整理
source: Joe Walker × Jeremy Howard，2026 年 12 月，约一小时
url: https://youtu.be/NEU1LLmMOqw
lang: en-zh
created: 2026-12-20
---

# 前沿 AI 训练到底怎么跑

**A conversation with Jeremy Howard on how frontier AI is trained, where the compute is going, and why recursion is not magic**

**杰里米·霍华德聊三件事：前沿 AI 是怎么训出来的、算力往哪儿流、“自己改自己” 为什么不是魔法**

> **这是一篇什么稿子。**
>
> 一场一个多小时的聊天，整理成了一篇能坐下来读的文章。原稿是机器听写的，错字多、断句乱，英文我按上下文顺过一遍，意思不动。中文是一段一段对着译的，全用大白话。哪里需要点背景，就加一条「背景」小注。广告、镜头前的闲话、客套，全删了；只要聊到 AI、训练、大模型、算力，一句没落。
>
> **怎么读。**
>
> 想抓重点，只看每节标题下面那句加粗的话。想细读，就一节一节往下走。一共 24 节，顺序有讲究：先说训练怎么跑，再说这两年哪儿变了，最后说 “自己改自己” 和 “澳洲该怎么办”。

---

## 0. 先认人，再认词

**Who is who, and what the words mean**

**Joe Walker** 负责问。他在 E61 上班，这是澳洲一家研究公共政策的智库，不站党派。他心里就一个问题：澳洲要不要砸大钱建算力？建完了，能换回什么？

**Jeremy Howard** 负责答。澳洲人，数据科学家。当过 Kaggle 的总裁兼首席科学家；2018 年和别人一起提出 ULMFiT，那是 “先预训练、再微调” 这套做法的源头之一；后来和妻子 Rachel Thomas 一起办了 fast.ai，一门教普通人做深度学习的课，很多大实验室拿它给新员工补课。

**Joe Walker** asks the questions. He works at E61, a non-partisan Australian think tank focused on public policy. His question is concrete: should Australia spend a lot of money on compute, and what would it get for it?

**Jeremy Howard** answers. An Australian data scientist: former president and chief scientist at Kaggle; co-author, in 2018, of ULMFiT — one of the papers that established "pretrain, then fine-tune"; and co-founder, with his wife Rachel Thomas, of fast.ai, the deep learning course that a lot of big labs use to bring new hires up to speed.

> 背景：稿子里会冒出一堆你不熟的名字，Mythos、Opus、Neon、Astra、Carbon 之类。它们都是 2026 年这场对话里的模型名，不用记。你只要分清两拨：一拨是又大又慢的 “老师”，一拨是被老师教出来、又快又便宜的 “学生”。

### 术语小抄

| 词 | 大白话 |
| :--- | :--- |
| 预训练 pre-training | 让模型把网上能见到的句子一句句接着往下猜，先把语言的底子练出来 |
| 困惑度 perplexity | 猜下一个词猜得准不准的分数，越低越准 |
| 监督微调 SFT | 拿人精挑细选的好句子再教一遍，像把模型送去上学 |
| RLHF | 摆两个答案让人挑哪个好，模型学着跟人挑得一样 |
| RLVR | 有标准答案的题（数学、代码），对错机器自己就能判 |
| 蒸馏 distillation | 大模型把 “每个词有多大可能” 整套教给小模型，不只甩一个答案 |
| 权重 weights | 模型脑子里那一大堆数字 |
| 梯度 gradient | 告诉每个数字该往上调一点，还是往下调一点 |
| checkpoint | 把权重存盘，出事了能倒回来 |
| 算力 flops | 算过多少次，量 “干了多少活” 用 |
| 插值 / 外推 | 在见过的点之间猜 / 跑到从没见过的地界去猜 |

---

## 1. 要是被大实验室请去，最想弄明白什么

**What he would want to fix first, given a lab and no gag order**

**问：** 假设有家大实验室把你请去，你最想弄明白的一个问题是什么？

**Q:** If a major lab hired you, what's a burning question about frontier training you'd love to answer?

> I'm not sure there's anything you can *only* answer from inside a lab. But there are things that would be much easier to answer there — starting with how to make these models cooperate with people better, and augment people better. All the ways they're currently broken, I'd want to try to fix.

我不觉得有什么问题非得进了实验室才能答。但有些事，在里头做确实容易得多。头一件就是：怎么让这些模型跟人配合得更好，怎么让它把我的本事放大。它们现在哪儿有毛病，我就想修哪儿。

> Take the two techniques they're trained with right now: RLHF and RLVR — reinforcement learning from human feedback, and reinforcement learning with verified rewards. Neither of them can teach a model to work *with* a person well. That's one reason there's this over-focus on automating everything, which is pretty counterproductive.

就拿现在训模型的两个主力办法说：RLHF 和 RLVR。一个靠人打分，一个靠机器判对错。这两个办法，都教不会模型怎么跟人搭伙干活。所以现在才有那股 “什么都想全自动” 的劲儿 —— 走过头了，反而帮倒忙。

> Neon is perhaps the first model in some years that's clearly been trained to help humans. And it's pretty much everybody's favourite model right now. I'd be curious to know what they actually did. I've asked people at the other big labs about it, and they all say the same thing: yeah, we'd all like to know what Google did there, because it's a bit of a mystery.

Neon 大概是这几年头一个能一眼看出 “专门照着帮人去训” 的模型。现在几乎人人爱用它。我特别想知道谷歌到底做了什么。我问过别的大实验室的人，回答一模一样：我们也想知道，这事有点邪门。

> Do you have a hypothesis? — I do. My hypothesis is the colab data set. We have a very similar data set internally. That kind of data is people interacting with a computer, and over many steps arriving at an answer they didn't quite know at the start. There's really no other place you can get that kind of insight. That's my guess. Neither Anthropic nor OpenAI have a data set like that, so it could be a struggle for them.

**问：** 你有猜测吗？

**Q:** Do you have a hypothesis?

> 有。我猜是那套 “人跟电脑一起干活” 的数据。我们自己手上也有一套差不多的。那种数据长什么样？一个人坐在电脑前，一步一步试，试到最后，摸出一个他一开始根本不知道的答案。这种 “过程” 里的东西，别处真拿不着。我就这么猜。Anthropic 和 OpenAI 手上都没这种数据，所以他们可能得费点劲。

> 背景：为什么 “过程” 这么值钱？因为网上能抓到的，几乎全是**结果**：写好的文章，提交好的代码。可一个人是怎么摸到答案的？那几十步弯路，网上基本没有。谁手上有这个过程，谁就多一份别人抄不走的东西。

---

## 2. 三步，从 2018 年到今天一步没变

**Three steps, unchanged since 2018**

**问：** 我们这些局外人，还能不能看清前沿训练到底是怎么跑的？

**Q:** As outsiders, can we still build an accurate picture of how frontier training works?

> I know exactly how it works, because it's exactly the same as it was for the first large language models: the same three-step process. Nothing has changed. It's been enhanced.

我清楚得很。它跟最早那批大语言模型一模一样：就三步。一步没变，只是每一步都做扎实了。

> The three steps come from our 2018 paper, ULMFiT. We called them *universal* language models rather than *large* language models, because the first step is to build a large language model, and the next two steps are what make it useful. Nobody stops at step one. Everybody does all three.

这三步写在 2018 年那篇 ULMFiT 里。我们当时管它叫 “通用语言模型”，不叫 “大语言模型”。为啥？第一步只是造出那个大模型，真正让它能干活的，是后面两步。没人做完第一步就收工，三步人人都得走完。

![三步训练法：预训练负责“攒底子”，微调和强化学习负责“把底子里的东西掏出来”](images/fig1-three-steps.svg)

### 2.1 第一步：造一个会接话的模型

> A language model does one of two very similar things: predict the next word of a sentence, or predict some randomly deleted words from a sentence. The question is which sentences you use. Our insight was: as many as possible, of as many different types as possible. We used Wikipedia.

大语言模型干的活就两样，而且长得很像：猜一句话的下一个词，或者猜一句话里被挖掉的几个词。真正要挑的是：你拿哪些句子喂它。我们当年的想法很简单：越多越好，越杂越好。我们喂的是维基百科。

> Build a model that can predict the next word of every sentence in Wikipedia, and you get a number called perplexity — a measure of how well you predict the next word. As we'll come back to, that's actually the only thing that matters. The next two steps are very important, but all of the capability is in the model at that point; the next two steps only surface it.

你把维基百科里每一句话的下一个词都猜对，就练出一个模型，还得到一个分数，叫 “困惑度”。说白了就是一句话：你猜下一个词，猜得准不准。这个数后面还得反复提：**真正要紧的就它一个**。后两步当然重要，可本事在第一步就已经全装进模型里了。后两步只是把里头的东西掏出来给你看。

> Imagine you wanted to know the 5,200th prime number. If you can predict the next word of the sentence "the 5,200th prime number is ___", you've solved your problem. A sufficiently good language model can do anything. It's just not a convenient user interface, because you have to work out what text to put in front so that each next word you get is the next word you want.

举个例子。你想知道第 5200 个质数是几。要是有个模型能接上 “第 5200 个质数是 \_\_\_” 这句话的下一个词，你就拿到答案了。一个够好的语言模型什么都能干。只是它不好使：你得自己琢磨，前面得垫什么话，它才会一个词一个词地吐出你要的东西。

> 背景：这句话是整场对话的骨架。模型说到底就是一台接话机器。你以为它在答题，其实它在接话；你以为它在写代码，其实它还在接话。所以 “它有多强”，先粗略地看一个数就够：接话接得准不准。

### 2.2 第二步：把它送去上学

> After you've got the language model, you go through two steps of fine tuning. The first is: predict the next word not of general-purpose text, but of things you particularly care about. That's generally called supervised fine tuning — scientific textbooks, math books, carefully curated material.

大模型有了，接下来做两步微调。第一步：不再猜那些大路货的句子，改猜你特别在乎的句子。这一步一般人叫 “监督微调”。喂进去的，可能是科学课本、数学书、人精挑细选过的材料。

> It's like sending the language model to school: you know how to fill in just about every sentence you can see on the internet; now let me show you how people who are really good at something finish theirs.

这就像把模型送去上学。网上能看到的句子，你几乎都会接了；现在让你看看，真正的高手是怎么把一句话说完的。

### 2.3 第三步：请一个打分员

> Step three is to train a classifier. A classifier doesn't predict the next word; it looks at two documents and says something about them, or at one document and says something about it.

第三步是训练一个 “分类器”。分类器不猜下一个词。它拿两份东西一比，说一句 “哪个好”；或者只看一份，说一句评价。

> Today the two main classifiers are RLHF — show a human two answers, ask which is better, and see whether the model can pick the same one — and RLVR — here's a math question, there's a correct answer, see whether the model gets it. Binary outcomes.

今天主力有两个。一个是 RLHF：把两个答案摆到人面前，问哪个更好，再看模型挑的是不是同一个。另一个是 RLVR：出一道数学题，题有标准答案，看它答对没有。两个都是非黑即白，一句话就完事。

> That's the stage where you teach the model to answer questions, which it already knew how to do from the language-model stage. But at that point it can do specific things: answer specific questions, complete specific tasks.

就是这一步，教会模型 “回答问题”。其实它在第一步就隐隐会了。到这一步，它才真能办具体的事：答具体的问题，干具体的活。

### 2.4 为什么不直接从第三步开始

> You might wonder why you don't jump straight to step three, since that's the thing you actually want: doing things. The reason is that having a whole document and answering a single binary question about it carries very little signal. It doesn't tell the model much about how to update its weights. Whereas predicting every word of a huge corpus carries a huge amount of signal.

你可能会问：既然第三步才是真干活，干嘛不直接跳到第三步？因为 “给你一整篇文章，你答一个对错题”，这里头信息太少了。它没法告诉模型 “你脑子里那堆数字该怎么调”。反过来，“把一大堆文字里每个词都猜一遍”，信息量大得吓人，够它调了。

> Luckily, the language model already has all the signal we need. All we have to do is find the projection of that which is good at answering questions well. That's basically what the last stage is for.

好在第一步那个模型里，信号已经攒全了。我们要做的，就是从这一大团里找出一束 “特别会好好答题” 的方向。最后一步，干的就是这个。

> 背景：什么叫 “信号少”？想想教小孩认字。你是让他读一万句话，每句都在教他一点；还是只问他一百道 “这句通不通”，每道只回你 “通” 或者 “不通”？肯定是前一种学得快。第三步，就是用很少的判断题，把那堆早就学会的东西一点点勾出来。

### 2.5 第一步和第二步正在并成一步

> Something that's changed a bit from our original version is that steps one and two are gradually getting merged. You change the mix of documents as you go: more and more math and science, less and less random Reddit posts. So where pre-training ends and post-training begins is fuzzier than it was.

跟我们当初那一版比，有一处变了：第一步和第二步正在慢慢并成一步。你一边训，一边调配比：数学、科学的份量越来越重，乱七八糟的论坛帖子越来越少。所以 “预训练在哪儿结束、后训练从哪儿开头”，界线比当年糊了。

> 背景：有人把中间这一段单独叫 “mid-training”，中期训练。Jeremy 后面第 13 节说得很直白：这词多半就是有人觉得 “三个阶段嘛，得有三个名字”，随手编的。

---

## 3. 一次训练跑多久，以及实验室把 “为什么” 弄丢的那一年

**How long a run takes, and the year the labs forgot why**

**问：** GPT-4 那次训练大概跑了三个月。今天的训练跑多久？

**Q:** GPT-4's run took about three months. How long do today's runs take?

> It varies a lot. Generally it's more like a few weeks. But there's a big change happening at the moment, which is that very few people in the big labs really understood the *whys* of language models properly.

差得远。一般更像几个星期。不过眼下有个大变化：大实验室里，真正懂 “为什么要这么干” 的人，已经没几个了。

> The guy who took ULMFiT and turned it into GPT at OpenAI — Alec Radford — isn't there any more. Very few of the original people who understood this stuff are still at the big labs. So they got over-excited about post-training, because training is shiny; it looks like the exciting part. You can get good evals out of good post-training.

当年在 OpenAI 把 ULMFiT 那套东西做成 GPT 的人叫 Alec Radford，他人已经走了。最早懂这套道理的那批人，现在留在大实验室的没剩几个。结果大家对 “后训练” 兴奋过了头 —— 因为那一段看着亮闪闪的，像是最带劲的部分。而且后训练搞得好，评测分确实漂亮。

> The models learn to find these little wells in weight space that are very good at a few things, but they generalize really badly. And you saw that for a year: models that were great on evals but you couldn't talk to them, you couldn't convince them to work the way you wanted. That's the feel of something that's been over post-trained.

模型会学会在 “权重空间” 里找一口口小水井。掉进去，几件事做得特别漂亮；换个场合，整个不会了。这毛病闹了差不多一年：分数漂亮，可你跟它说不上话，也没法让它照你的意思干。这就是 “后训练做过头” 的手感。

![后训练的甜头与陷阱：模型掉进一个小水井，几件事做得漂亮，一换场合就露馅](images/fig2-overfit-well.svg)

**If you only chase the eval, you drill a well instead of learning the landscape.**

**只盯着分数看，你就是在打一口井，而不是在认清整片地。**

> Some very recent work has shown an almost perfect correlation between perplexity and benchmark scores. So people are starting to move back to pre-training, and those runs may get a little longer.

最近有研究发现：困惑度跟那些公开评测的分数，几乎是完全挂钩的。所以大家开始往回走，重新在预训练上使劲，跑的时间可能又要长一点。

> For a long time, Anthropic, OpenAI, even DeepMind were barely bothering to pre-train further: "we've got the pre-trained model, we'll spend all our time on post-training." But all they were doing was surfacing what was already there. And to get those extra eval points, they were increasingly overfitting to the eval and underfitting to models people actually like to use.

有很长一段时间，Anthropic、OpenAI，连 DeepMind 都懒得再往前推预训练了。他们的想法是：“预训练模型已经有了，时间全砸后训练上。” 可他们干的，只是把早就躺在那儿的东西掏出来。为了多挣几分评测分，他们越来越偏：对着评测使劲过头，对着人真正爱用的东西反而不够。

> That's where Neon turned things around.

把这股劲儿扳回来的，是 Neon。

---

## 4. 跑得久一点，能不能补上机器少

**Can a longer run make up for a smaller cluster?**

**问：** 训练跑久一点，能顶得上多买几台机器吗？

**Q:** To what extent can the length of a run substitute for the size of the cluster?

> Nobody quite knows, because on the whole there's been so much data. We used to talk about an epoch — one pass through the whole data set — and people would do 10 or 100. Nowadays people tend not to do even one.

没人真知道。因为一直以来，数据都多到用不完。我们以前爱说 “跑一轮”，就是把整个数据集从头到尾过一遍；那时候的人会跑十轮、一百轮。现在呢？一轮都跑不满。

> We're using all the low-hanging fruit we can find in the data. So people are starting to ask: maybe we should do more than one epoch. I'm pretty sure the answer is that you can go quite a long way — more than people expect. The same is true for the supervised fine-tuning stage.

能摘的果子基本摘光了。所以大家开始问：是不是该把同一批数据多嚼几遍？我挺确定答案是可以，而且能走很远，比大家想的远。第二步监督微调也一样。

> 背景：“epoch” 就是 “把这堆数据从头到尾看一遍”。以前数据多得用不完，看一遍就够，没人想再看第二遍。现在好数据快见底了，只好把同一本书多读几遍。第二遍当然还有收获，只是没第一遍那么大。

---

## 5. “缩放定律” 被读得太窄了

**The scaling laws were read too narrowly**

**问：** 缩放定律是这么说的：数据、参数、算力一起往上加，误差就往下掉，掉得还挺规矩。我们真的只在放大 “参数和数据” 这两样吗？还是说，算力只是跟着一起涨的结果？

**Q:** The scaling laws say loss falls as a power law as you add data, parameters and compute. Is it really only parameters and data we're scaling?

> No — you should scale other things too. You've got the depth of the model, the choice of optimizer, and of course you can change the architecture. The so-called scaling laws are a bit of a naive way of thinking about the problem, in my opinion. They take a couple of axes.

不是。别的东西也该一起放大：模型多深、用哪个优化器，当然还有换架构。所谓缩放定律，在我看来是把问题想简单了 —— 它只抓了两三根轴。

> There was a kind of lack of scarcity for a while: "we'll use all the compute we can find, all the data we can find." So people didn't care very much. But people are starting to care again, because we're reaching the point where we can't raise more debt, because people have run out of money to give us. You hit a point where the real world hits you eventually.

有一阵子是真不缺东西。能找到多少算力就用多少，能找到多少数据就用多少，谁都不太在乎效率。现在又开始在乎了。为啥？因为债借不动了，肯给钱的人也被掏空了。**早晚有一天，你会一头撞上现实这堵墙。**

> I think that's a much more interesting world: when you run under constraints. The stretch between those two stages is just a bit of a lull, where everybody tries to get as much money as they can as quickly as they can and turn it into GPUs as fast as they can. Some people are into that. I find it kind of boring.

我觉得**在框框里干活**的世界有意思多了。中间那一段就是空转：所有人拼命抢钱，抢到钱赶紧换成显卡。有人爱玩这个，我觉得挺没劲。

> 背景：这条挺反直觉。人一般都以为 “钱多、卡多” 是好事。Jeremy 的意思是：钱多的时候没人记账，多笨的办法都敢用；钱一紧，才有人认真琢磨怎么把同一件事做得更省。而真正的进步，常常就出在这个 “省” 字上。

---

## 6. 数据到底是从哪儿来的

**Where the data actually comes from**

**问：** 2017 年你训 ULMFiT 用的是 WikiText，那不是从维基百科直接下的吧？

**Q:** You trained ULMFiT on WikiText in 2017. That's not straight from Wikipedia, is it?

> Not from Wikipedia directly. It's Wikipedia text, but it was Stephen Merity, an Aussie, who put it together. He was, I think, the first engineer at Common Crawl.

不是从维基百科直接扒下来的。字是维基百科的字，可把它整理成数据集的是 Stephen Merity，也是澳洲人。他好像还是 Common Crawl 的一号工程师。

> Common Crawl is a dataset, and it's just this wonderful contribution to the world. A guy called Gil Elbaz organised it. He gets very little credit. He does it for free, as far as I know, and he's done it from way before LLMs existed. He was just like: let's start archiving the internet and making it available to anybody who wants it. So you can download a snapshot of the internet as it was in August 2019, if you like.

Common Crawl 是个数据集，简直是对全世界的礼物。牵头的人叫 Gil Elbaz，几乎没人记得他。据我所知，他免费干这事，而且在大语言模型出现很久以前就干上了。他的念头特别朴素：把互联网存下来，谁要就给谁。所以你现在想看看 2019 年 8 月的互联网长什么样，都能下载下来。

> 背景：“预训练是在整张互联网上做的”，这话落到实处是什么意思？就是二十年前有人开始替全人类给互联网拍照，一张一张存起来。后来所有人训模型，都从这批照片起步。

**问：** 前两年大家都担心 “数据墙”。Ilya 说数据就像 AI 的汽油，地里就那么多，挖完就没了。这担心后来怎么没成真？

**Q:** People worried about a "data wall" — Ilya called data the fossil fuel of AI, finite and running out. Why didn't that pan out?

> That was silly. There's a lot of data in the world, and you can create a lot more. You don't need more than the entire internet for a human to become competent in the world. So the idea that there was a data shortage — my question is, why would anybody have thought that? It doesn't make sense.

那想法挺傻的。世界上的数据多得是，而且你还能再造。一个人要在这世上变得能干，用的东西从来不到 “整个互联网” 那么多。所以 “数据要不够用了” 这话，我倒想反问：谁会这么想？说不通。

> There's a lot of video in the world. People are creating more information every day. And of course you can use AI to help you create synthetic, or partially synthetic, data.

世界上的视频多得是，人每天还在造新东西。再说，你当然可以让 AI 帮你造 “合成数据”，或者半真半假的数据。

---

## 7. 合成数据会不会把模型喂傻

**Will synthetic data make a model collapse?**

**问：** 用合成数据训，怎么才能不把模型训傻？

**Q:** How do you use synthetic data without causing model collapse?

> Very easily. There was a paper a couple of years ago that a lot of people misread as "any time you train on synthetic data, you get model collapse." What the paper actually showed is that if you train *only* on synthetic data, you get model collapse. So you just need to do a bit of mixing.

简单得很。前几年有篇论文，好多人读成了 “一用合成数据训练，模型就傻掉”。论文实际说的是：**只**用合成数据训，才会傻掉。所以掺着喂就行。

> Model collapse is something people in different fields dealt with for years, and we have good techniques to handle it. This is a field that a lot of new people have come into in the last few years, got excited about, and misunderstood nuanced points. But we're not running out of data, and synthetic data does not lead to model collapse in the real world.

“模型坍缩” 这毛病，别的行当的人已经对付了好多年，办法是现成的。这几年涌进来一堆新人，一激动，把话里细处的分寸读丢了。数据没用完，合成数据在真实世界里也不会把模型训傻。

> 背景：为什么会坍缩？想想复印件的复印件。你拿复印件再复印一次，拿新的复印件再复印一次，几轮下来字就糊成一团。每轮掺一点原件进去，糊得就慢，甚至不糊。

---

## 8. 显卡非得堆在一个机房里吗

**Do the GPUs have to sit in one building?**

**问：** 现代一次预训练，往前算一遍、往回调一遍，权重会被更新几百万次吧？

**Q:** In a modern run, are the weights updated on the order of millions of times?

> You could answer that lots of different ways. If you did a trillion tokens, it would be many millions of times. I'm not going to try to pick the right order of magnitude on the back of an envelope in my head.

这问题能有好几种答法。训一兆个词，肯定是几百万次往上。具体几位数，我不在脑子里估了。

**问：** 那为什么预训练非得让显卡集中到一块儿？

**Q:** Then why do the GPUs need to be centralized?

> They don't. They absolutely don't. This is a huge misunderstanding. There's an Aussie guy, Alex Long, who's got a company doing distributed training. And it was shown many, many years ago that you can train excellent models asynchronously.

不用。完全不用。这是个天大的误会。有个澳洲人叫 Alex Long，他开的公司就在做分布式训练。而且很多很多年以前就有人证明了：**异步**照样能训出很好的模型。

> There are lots of weird historic reasons why people ended up thinking you can't do it that way. Partly — and I always wonder about this — Nvidia made really, really good interconnects for their cards, and between boxes. That removed the constraint: you could have everything synchronized, all your cards and all your boxes, in a topology where they talk to each other really fast. So people stopped caring about asynchronous updates.

大家为什么会觉得 “不能这么干”？原因一堆，都挺古怪。有一条我一直犯疑：英伟达把显卡之间、机箱之间的线做得太好了。好到 “同步” 不再是难事 —— 所有卡、所有机箱往一个能飞快说话的网里一插就行。于是没人再管 “异步更新” 这条道了。

> But I find it much more interesting, because it means everybody around the world could be contributing to language models all the time.

可我觉得异步有意思得多。它意味着：全世界的人，随时都能给同一个模型出一份力。

**问：** 从生意上讲，不该更想走分布式吗？建一个巨型集中机房，审批、许可、工期，哪一样都长得吓人。为什么实验室还是去堆那一大坨算力？

**Q:** Shouldn't commercial incentives push toward distributed training, given how long permits and lead times take?

> At this point, it's all they know. And it doesn't actually take that long to build a really big data center if you use gas turbines, ignore the environment, and do it at whatever cost. Also, that investment has been appreciating: people have realized it takes a long time to wind up capacity to build more GPUs, so buying them and getting them out there quickly is a wise investment decision. My guess is it's only now, and in the coming year or two, that people might start wondering about distributed compute.

到现在，他们只会这一招。而且说真的，建超大数据中心一点也不慢：烧燃气轮机的电、不管环境、不计成本，很快就立起来了。再说，那笔钱一直在升值：大家发现 “造显卡的产能” 得好几年才拉得起来，所以赶紧买、赶紧摆上去，本身就是笔好买卖。我猜，得等到现在，再加上未来一两年，才会有人开始琢磨分布式算力。

> Also, the labs are super secretive, and privacy-preserving distributed compute is extremely hard and slow: weight updates on random people's machines where they can't see the activations and the gradients. So it would make a lot of sense for an open-source model, and not a huge amount of sense for a model that has to be kept secret.

还有，大实验室保密保得死紧。而 “既要分布式，又要护住隐私”，难得很，也慢得很：权重更新得丢到陌生人的机器上跑，还不许人家看见中间那些数和梯度。所以这条路对**开源模型**特别合适，对 “必须捂紧” 的模型就差点意思。

### 8.1 异步到底怎么跑

**问：** 能讲讲具体怎么转起来吗？

**Q:** Can you walk through how it actually works?

> You've got the forward pass, where you're predicting the next word. All the previous tokens have been turned into embeddings. You do a matrix multiplication, an activation function, attention, and then do that a few times — that's a transformer. You end up with activations that literally say: how likely is this word "the", how likely is "a", how likely is "Kardashian".

先是往前算一遍，猜下一个词。前面那些词，一个个都变成了 “嵌入”，也就是一串数字。接着乘矩阵、过激活函数、过注意力，来回几轮 —— 这就是 transformer。最后你手上有一组数，它们说的是大白话：下一个词是 the 的可能有多大，是 a 有多大，是 Kardashian 有多大。

> The actual answer is zero for all of them except the one that it actually was. So everyone that had a bigger-than-zero probability is a negative gradient, and the one that should have been one and is less than one — that's its gradient. So that happens on my computer, for predicting the next word of that sentence. Then I send my gradient updates off to wherever, and meanwhile you're doing a totally different document.

真正的答案里，除了那个真出现的词，别的全是零。所以那些 “本来该是零、模型却给了点可能” 的词，各自领一个负梯度往下走；那个 “本该是一、却不到一” 的词，领它自己的梯度。这一整套都在我这台电脑上算完，算的就是那一句话的下一个词。算完我把梯度发出去；同一时间，你在看一份完全不同的文档。

> We could do a few batches locally — a bunch of gradient updates, until I've done 100 batches. We add all those updates together, and you've done yours. You send me yours, I send you mine. Strictly speaking, by the time I get yours, they're 100 batches old. But that's okay: you're probably looking at documents of a totally different type from the ones I've seen. You haven't seen any Kardashian documents, so this is all new information to you. And you've been looking at documents about post-training, which I haven't seen, and they're all useful to me.

我们各自在本地攒一批：攒够一百批的更新，加起来。你那边也攒一份。你把你的寄给我，我把我的寄给你。严格说，我收到你那份时，它已经是一百批之前的了。但没事：你看的文档跟我看的，很可能完全不是一路。Kardashian 那一堆你没见过，对你全是新消息；你看的后训练文档我没见过，对我也全有用。

> This is asynchronous updates: we just send each other updates which are, strictly speaking, a little out of date. But they're still useful. And we can decide how often to exchange, based on how much it matters that they're slightly out of date.

这就是异步更新：我们互寄的那一份，严格说都稍微过期了，可照样有用。多久换一次？看 “过一点期” 到底多要紧，自己定。

> We can have a hierarchical distributed system: all of us around Sydney Harbour, low latency, fast network, exchange weights every 10 batches. Then every thousand, the Australasian network shares with all the other continents. There are lots of ways of doing that.

可以一层一层来。悉尼港周围这一圈，离得近、网快，每十批换一次权重；每攒到一千批，这一片再跟别的洲换一次。办法多得很。

> And we do a lot of that even with centralized training. There's always some amount of distributed compute happening, and there are always some slightly out-of-date weight updates. It just doesn't matter on the whole: your updates are still useful to me and mine are useful to you. It takes a few weeks to train. If you send me updates that would have been useful five minutes ago, they're probably still useful now.

哪怕是集中式训练，这套也天天在用：总有一部分计算是散着做的，总有一些更新是旧一点的。整体上不要紧：你的更新对我有用，我的对你有用。训练要跑几个星期，你五分钟前算出来的，现在多半还用得上。

![异步分布式训练：每台机器本地攒一批，再按层交换权重；过期一点没关系，因为大家看的材料不一样](images/fig3-async-ring.svg)

> One of the really interesting things about transformers is residual connections: each layer doesn't come out with a whole new set of activations. It comes out with a small amount that you add to the existing ones. So as you go up, you're just adding a little bit more, a little bit more.

transformer 里有个很有意思的设计，叫 “残差连接”。每一层不是把前面的全推翻重来，而是只算**一点点**，加到原来的数上。所以越往上走，就是加一点、再加一点。

> What that means is that different layers tend to hold information about different types of stuff, and different parts of the layers hold different information. It's only the first few layers and the last few layers that generally do much more abstract things. So the vast majority of it is just updating knowledge. Maybe not in the first 2% of batches — if you started from a totally random network, five minutes would totally change it. But not after a couple of days of training.

意思是这样：不同的层爱装不同种类的东西，同一层里不同位置装的也不一样。真正在干 “抽象的大事” 的，一般就是最前几层和最后几层。所以绝大部分更新，干的都是 “补知识”。头 2% 的那几批也许不算 —— 你要是真从一个完全随机的网络起步，五分钟就能把它整个换个样。可训过两天之后就不这样了。

**问：** 这些机房之间必须拉光纤吗？用普通互联网行不行？

**Q:** Do the clusters need fiber, or can this run over the internet?

> It helps. For a bigger model, the weights are quite a few gigabytes; it's going to take quite a while. But you can compress the updates a lot. There's a lot of research showing how: you take your weight updates, compress them down a whole heap, and share a complete set of new weights very occasionally. Until then, we're just slightly off.

有帮助。大模型的权重要好几个 G，传一次挺费时间。但更新能压得很狠，这方面的研究很多：把更新压小，隔很久才同步一次完整权重，中间就让它 “偏一点”，不碍事。

> In fact, some research from quite a few years ago showed that, on the whole, the only thing you care about is knowing whether you should shift each weight up or down. So it's like one bit. Or you could just pick the ones that moved the most and send me a list: "hey, these are the ones that moved a lot."

其实好几年前就有研究说：大体上你只要知道每个权重该往上还是往下 —— 一个比特就够了。或者干脆把动得最狠的那几个挑出来，列个单子寄过去：“喏，这几个动得多。”

> So you don't necessarily need fiber. The faster the network you have, the more convenient it is, the more you can do it. It's not fundamentally constrained.

所以光纤不是非有不可。网越快越方便，能换得越勤。这事本身没被卡死。

> This is exciting. It's really cool.

这事挺带劲。真的酷。

---

## 9. 训练跑到半路出事怎么办

**What happens when something breaks mid-run**

**问：** 训练跑得越大，坏卡的机会就越高。这怎么绕过去？训练被打断，是不是很要命？

**Q:** As runs get bigger, so does the chance of hardware failure. Is an interruption catastrophic?

> No, not at all. A GPU failing isn't an interruption; that happens many times. Even a power cut is fine, because you're just getting gradients. If it stops, you start it again. Nothing gets lost. You press the power button and it continues.

一点都不要命。坏一张卡根本不算 “被打断”，那是天天有的事。就算机房停电也没事，因为你只是在算梯度。停了再开就是了，什么都不丢。按一下电源键，它接着跑。

> The real danger is spikes: some gradient suddenly gets really high, and people mindlessly follow it, and it ends up in a stupid part of weight space. At that point it's catastrophic, because if you're in a stupid part of weight space you can't get back, and all the other weights start getting pulled in bad directions, trying to make up for it.

真正的危险是 “尖峰”：某一条梯度突然窜得老高，人没细看就顺着走了，结果一头栽进权重空间里一个很蠢的角落。这时候才叫灾难。掉进去就爬不出来，别的权重还会被它拽着往坏的方向跑 —— 因为它们得回头 “补” 这个坑。

> All you have to do, worst case, is notice that it happened, rewind to a few batches before, and not send those batches through. Then you look at the batch: what happened in that batch? Oh, that's the subreddit where people repeat the same word 100,000 times. Okay, that's going to screw us over, isn't it.

最坏也就这样：发现它出事了，倒回几批之前，把那几批挑出去，不喂了。然后回头看看那批数据里到底是啥。哦，原来是个论坛版块，里头的人把同一个词刷了十万遍。行吧，这种东西当然把我们带沟里去。

**问：** checkpoint 也是这事里的一环吧？

**Q:** And checkpoints?

> That's just saving the weights. You want to save them very regularly: every few batches, chuck them onto an SSD. Then if you need to continue after a power failure or a spike, you load it back off the SSD.

就是存盘。存得越勤越好：每几批就往固态硬盘上丢一份。停电了、出尖峰了，从硬盘读回来接着跑。

> 背景：三件事凑一块儿，就是 “大模型训练为什么能连跑几个星期不崩” 的全部秘密：坏了就重开，歪了就倒带，平时勤存盘。听着一点都不高级，可真管用。

---

## 10. 到底有多少人真会跑预训练

**Who can actually run a pre-training job**

**问：** 全世界能管好一次预训练的研究员，大概有多少？几百人？几千人？

**Q:** How many researchers worldwide could manage a pre-training run? Hundreds, thousands?

> It's not at all a complicated exercise. But the scale of it does mean you need people who can keep the data center running and do that kind of thing properly.

这事本身一点也不复杂。但摊子摆在那儿，你确实得有人能把机房撑住，把那些活干利索。

> Anyone who's completed the fast.ai courses has all the information they need to do a better job of training models than most frontier researchers could. It's not weird magic information. It's literally: keep predicting the missing words in a sentence, take the gradients, update them.

上完 fast.ai 那门课的人，该知道的都知道了，训出来的模型能比大多数前沿研究员还好。这里头没什么玄乎的。说穿了：一直猜句子里缺的词，算梯度，调一调。

> There's also the challenge a bit earlier, which is really important: curating the data. Although there are recipes readily available for that. For example, we made a model a couple of years ago called ModernBERT, designed to make it much easier to do all kinds of classification tasks, including figuring out whether a piece of data is useful for training. And a couple of weeks ago, Stanford announced they've used ModernBERT and a couple of other things to create a dramatically better curated version of Common Crawl.

再往上游还有件大事：挑数据。挑数据也有现成方子。比如我们几年前做了个模型，叫 ModernBERT，专门让各种 “分类” 的活变好干 —— 判断 “这条数据对训练有没有用”，就是其中一样。几周前斯坦福说，他们拿 ModernBERT 加上别的几样东西，整理出一版干净得多的 Common Crawl。

**问：** 那这些拿几千万美元的研究员，真正稀罕的本事不是 “把训练跑起来”，而是更上游的：做实验、改算法？

**Q:** So the scarce skill isn't running the job; it's the upstream work — experiments, algorithmic improvements?

> I don't know that it's even that. I think the people paying that money, on the whole, don't know how to recognize who's good at this. So their only way to know is that somebody's done it before at a big lab, and there aren't very many people who've done that.

我倒不觉得是那个。我觉得掏这笔钱的人，压根不太会看谁真的行。所以他们只能认一个凭据：“这人以前在大实验室干过。” 可干过的人没几个。

> I know a lot of people who could train fantastically good large language models and have never had any kind of offer — because they've never trained a really large one, because they never had an offer. And also, there's so much money. Why not?

我认识一大堆人，完全能训出极好的大模型，可从来没接到过一个邀请。为啥？因为他们没训过特别大的。为啥没训过？因为没人请。再说，钱那么多，为什么不花？

> Think about what happened at Meta. Meta was famously disinterested in AI and machine learning for a very long time, back when they were Facebook. Jeff Hammerbacher tried to create a real data science and machine learning centre there and did a fantastic job, before moving into biology. But it stayed very separated from the rest of the organisation; it was never something Mark Zuckerberg knew anything about or cared about.

想想 Meta 那边。有很久很久，Meta 对 AI 和机器学习是出了名的不上心 —— 那时候它还叫 Facebook。Jeff Hammerbacher 想在那儿建一个真正的数据科学和机器学习中心，干得特别漂亮，后来转去搞生物了。可那块一直跟公司其他地方离得远远的，扎克伯格压根不知道，也不关心。

> Then Soumith and Adam created PyTorch there. And it was basically just them. Hardly anyone else in the organisation even knew it was happening. We tried as hard as we could at the time to tell the world: you've got to check out this thing called PyTorch, it's amazing, it's changing the world.

后来 Soumith 和 Adam 在那儿做出了 PyTorch。基本就他俩。公司里几乎没人知道这事正在发生。我们那会儿使劲冲全世界喊：你们得看看这个叫 PyTorch 的东西，太牛了，它要改世界。

> And through all this, it was only quite recently that Mark Zuckerberg was like, oh, I care about AI now. And even then it was: I'll just buy Scale AI, get Alex Wang — who I know, he's a great guy, but he hasn't trained any frontier models. So it's this desperate "how do I fix Meta so we're good at this?" Or: I'll just hire the people I know can do it, because they've already done it. And I've got lots of money, so why not?

这么一路走下来，直到最近，扎克伯格才说：“哦，我现在管 AI 了。” 他怎么做？直接把 Scale AI 买下来，把 Alex Wang 请进来。我认识 Alex，人是真好，可他没训过任何前沿模型。所以那个心思是：“我得怎么才能把 Meta 变成这方面的高手？” 或者干脆：“我把我知道能干的人挖来就完了，反正他们干过。我有的是钱，为什么不？”

> If you want to make your soccer team great, get Messi, get Ronaldo — rather than some 17-year-old that no one's ever heard of.

你想让球队变强，就去买梅西、买 C 罗，而不是随便找个谁都没听说过的十七岁小孩。

> 背景：这段讲的是 “招人只看履历” 有多荒唐。不是没人会，是**会的人没机会证明自己**。这跟后面第 16 节接得上：真正值钱的是把一门手艺 “固化” 下来。这件事，不需要你以前在 OpenAI 干过。

---

## 11. 研究员不用坐在机房里

**The researcher doesn't have to be in the building**

**问：** 那研究员人不在机房，也能管训练？假设澳洲接了一次训练的活，研究员全在旧金山，具体怎么弄？派私人飞机把权重拷在硬盘上送过来？

**Q:** So the researchers don't need to be at the data center. How does that work in practice — do you fly the weights over on an SSD?

> No, just the internet.

不用，走网线就行。

> We did this the opposite way around. I used to run a company called Fastmail, a popular email provider I founded in Australia. I set up our data center in America, because that's where all our customers were going to be. So all of our day-to-day work happened in Australia, but as I was typing, the terminal I was looking at was a terminal showing what's happening on an American computer.

我们当年是倒过来干的。我以前办过一家公司，叫 Fastmail，挺受欢迎的邮箱服务，在澳洲创的。可机房我建在美国，因为客户都在那边。所以我们天天在澳洲干活，可我敲键盘的时候，眼前那个终端上显示的，是美国那台电脑的情况。

> It's just SSH, remote access. And the weights: initially they're in GPU memory, then they get checkpointed to SSD. At some point you might want to do some local inference on them, so you just transfer them over the internet. They're not huge.

就是 SSH，远程登进去。权重呢，先在显存里，再存到固态硬盘上。哪天你想在自己机器上跑一跑，从网上传过去就行。它没那么大。

---

## 12. 澳洲托管一次训练，能不能长出一圈生态

**Would hosting a run grow an AI ecosystem?**

**问：** 澳洲的政策讨论里有个说法：把训练引到这儿来，机房周围就能长出一圈 AI 研究员。听着有点天真。除非我们硬性规定研究员必须来，不然靠什么长？

**Q:** One fuzzy claim in the Australian debate is that hosting training will create an ecosystem of AI researchers around the data centers. Is that naive?

> It's a good question. I'd be surprised if there weren't substantial knock-on effects that were positive for Australian industry.

这问题问得好。要是说一点实在的连带好处都没有，我反倒会吃惊。

> What happened when we ran our Fastmail data center in New York? We were paying people in New York to physically look after the service. And I'm quite sure they learned something from that: how to look after our service. We had a distinctive way of wanting things done, because for email it's very mission critical — it can't go down for a moment.

当年我们在纽约跑 Fastmail 机房，发生了什么？我们花钱请纽约的人在现场看着。我挺确定他们学到了东西：怎么照看我们这套服务。我们的要求挺特别，因为邮箱这东西一停就是大事，一秒钟都不能断。

> If you're running a data center for somebody and you want to do it really well, it's best to deeply understand what they're doing, how they're doing it, and why. If I were running an Australian data center for Anthropic, I'd want to be extremely hands-on about understanding exactly what they wanted and making it work for them: how you set up the network, where you can add value.

你替别人管机房，想管好，最好能摸透他们在干什么、怎么干、为什么要这么干。要是换成我，替 Anthropic 在澳洲管机房，我会特别想把手伸进去，弄明白他们到底要什么，然后给他们办成。网络怎么布、哪里能多出点价值，都是活。

> You could certainly do it in a way that was entirely reactive: I'm just this dumb host, I don't know anything, tell me the spec, you ship the machines here, I plug them in, I walk away and make sure they've got power. But you could absolutely do it in a way where people on the ground are deeply involved in making that training go even better.

当然也可以纯当甩手掌柜：我就是个傻房东，啥也不懂，你把要求给我，机器运来我插上电，我走人，保证不断电。但也完全可以反过来：让本地的人一头扎进去，把这次训练搞得更好。

> Australia didn't put a man on the moon, but Australia famously provided remote sensing and two-way communication with the moon, through Parkes and elsewhere. I don't think anybody would say we got nothing from that process, or that it was pointless. NASA brought people over here to help supervise it as well. You'd be getting that mixing going on. You'd have young Aussie researchers working with some of the best folks in the world overseas. I'd be surprised if it wasn't reasonably positive.

澳洲没把人送上月球。可登月的遥感和双向通话，是澳洲出的名 —— 靠 Parkes 那几台望远镜。我不觉得有谁会说我澳洲从那件事里什么也没捞着，或者说那事白干了。NASA 还把人派到这边来一起盯着。人就这么混到一块儿去。你会有年轻的澳洲研究员，跟海外最顶尖的人一起干活。要说这事不算挺正面，我会吃惊。

> 背景：Parkes 是澳洲的一台大射电望远镜。1969 年阿波罗 11 号登月的电视画面，有一部分就是它收下来、再转出去的。Jeremy 举这个例子想说：你不当主角也行。只要掺和进去，就能长出一整代人，长出一整套手艺。

---

## 13. RLVR 会不会把 RLHF 挤下去

**Has RLVR eclipsed RLHF?**

**问：** 我的直觉是：RLVR 已经压过 RLHF 了。因为让机器判对错，规模能一直往上加；反过来，你请不起那么多人，一条条去标几千万条。这直觉对吗？

**Q:** My intuition is that RLVR has eclipsed RLHF, simply because it scales — you can't pay enough humans to label tens of millions of examples.

> It's not bad. But I don't know if "eclipse" is too strong a word. One thing Anthropic really got right was realizing that coding was what mattered most — particularly at that time, but probably for a long time to come. And to some extent you can do that with RLVR: is the code right?

这直觉不错。但 “压过” 这词可能重了。Anthropic 有件事看得特别准：他们认定了 “写代码” 是眼下最要紧的事 —— 当时是，往后很长一段大概也是。而这事，用 RLVR 多少能干：代码对不对，机器一跑就知道。

> But they have definitely taken it too far. If you only use RLVR, you get a model that can't work well with humans, and all it knows how to do is jump straight to an answer. Astra is famously bad at this: it just wants to jump to an answer, and it very regularly answers the wrong question.

可他们肯定走过头了。只用 RLVR，你会训出一个不会跟人配合的模型。它就会一招：直接甩答案。Astra 这方面烂得出名：一门心思想快点给答案，经常把问题答歪。

> You could say, well, that's your fault, squishy human, for stating the problem wrong. But the entire point of these models is to help me do my job, based on how well I understand it.

你当然可以说：那是你这个软乎乎的人自己没把话说清楚，怪谁。可这些模型活着的全部理由，就是照着我懂到哪一步，帮我把活干成。

> My co-founder at Answer.AI, Eric Ries, has made iterative methods a big thing — the lean startup is all about iterative methods. Iteration is how we humans build our understanding of an area, gradually improve, and figure out what we actually want and what our customers actually want. RLVR is hopeless at any of that.

我在 Answer.AI 的合伙人 Eric Ries，一直把 “迭代” 挂在嘴边。他那本《精益创业》，讲的就是一轮一轮地试。人就是靠自己一遍遍试，才慢慢摸清一个行当，才搞明白自己要什么、客户要什么。这些事，RLVR 一件也干不了。

> It's great for fully automated mathematical proofs, for example. Although look at the Riemann hypothesis: that absolutely wasn't a fully automated proof. That was one guy, for a year, on and off, extremely good at math, working with a model.

拿它干 “全自动的数学证明” 这种活，特别合适。不过你看黎曼猜想那件事：那绝不是机器自己证的。那是一个人，强得离谱，断断续续干了一年，带着一个模型一起啃下来的。

> And it's not at all clear to me that RL is even the right way of thinking about this at all. It's an extremely low signal, incredibly inefficient approach. So there's lots and lots of room to improve this whole area. I think we're in the very, very, very early days.

再说，我压根不觉得 “强化学习” 是看这件事的对路子。它的信号稀得可怜，效率低得吓人。这一整摊子，能改的地方多得是。我们还在特别特别特别早的时候。

> 背景：RLVR 的毛病，可以想成一个只会做选择题的学生。给他一道有标准答案的题，他唰一下做完；可你说 “我这活儿有点乱，你先问问我到底想要什么”，他傻住了 —— 因为训练的时候，从来没人教过他 “先问一句”。

### 13.1 顺便说说 mid-training

**问：** “中期训练”（mid-training）是什么时候冒出来的？

**Q:** When did "mid-training" become a thing?

> If the supervised fine-tuning part is mid-training, then it's always been a thing, since ULMFiT.

要是 “监督微调” 那一步就算中期训练，那它从 ULMFiT 那会儿就有了。

> Perhaps the difference is this idea of annealing the amount of different corpora you use, rather than our rather rough approach, which was switching from one to the other at a point. But I think it's just a word somebody came up with to say: yeah, there are three phases, so we'll give them three different names.

也许差别在这儿：现在是慢慢 “退火”，一点点调各种料的比例；我们当年糙，是在某个点上直接换个料。可我觉得这词就是谁随口一叫：反正有三个阶段，那就起三个名字呗。

**问：** 那从机房怎么用的角度上看，中期训练更像后训练，不像预训练？

**Q:** At the level of the cluster, does mid-training look more like post-training than pre-training?

> I don't think it's a particularly well-defined term. But under any probably reasonable definition, at that point the large language model has been created — literally, the language model that is large. And you're now at the point of trying to pull out the useful capabilities. So you don't need as much data or as much compute — except at the reinforcement-learning stage, because that's so incredibly inefficient. But it's not doing nearly as much at that point.

这词我觉得定义得不清不楚。但按哪种还算讲得通的划法，走到那一步，那个 “大的语言模型” 已经造出来了 —— 字面意义上的 “大”。你眼下的活，是把有用的本事掏出来。所以数据不用那么多，算力也不用那么多 —— 强化学习那一段除外，那玩意儿实在太费。可整体看，那一段干的活少得多。

---

## 14. 蒸馏：把 “整套可能性” 交给小学生

**Distillation: handing over the whole distribution, not just the answer**

> I don't have any special insight into DeepMind, but I assume Neon is a distillation of Carbon. Anyone who's used Carbon knows it's really slow. Presumably because it's got crap loads of parameters.

DeepMind 里头我没门路。但我猜 Neon 是从 Carbon 蒸馏出来的。用过 Carbon 的人都知道，它慢得要命。大概是参数多得离谱。

> Pre-training is a much better signal than post-training — much better than reinforcement learning, the final stage. But it's still a bit sparse: it's still only "did you predict the word correctly or not".

预训练的信号，比后训练强得多，比第三阶段那个强化学习强得多。可它还是有点稀：说到底就一句 “这个词你猜对没猜对”。

> There's a much, much richer signal available. If you've got a really good language model — better than the one you're training — you can ask not just "what's the next word", but "what's the full probability distribution over all the words in English at this point". "The" is extremely likely, "a" is quite unlikely, "Kardashian" is extremely unlikely.

其实还有一种肥得多的信号。你手上要是有个好模型，比正在训的这个还强，你就能问它一件更细的事：不只问 “下一个词是啥”，而是问 “就这个位置，英文里每个词各有多大可能出现”。“the” 极可能，“a” 不太可能，“Kardashian” 几乎不可能。

> That's one of the reasons you can distill a bigger model: if you can get the logits, the activations. You get many orders of magnitude more information per step, so you can train much more quickly. Also, you don't need to train on the internet: you can pick your documents.

这就是为什么能拿大模型 “蒸馏” 出小模型：前提是你能拿到它的 logits，也就是还没压成百分比的那些原始数。每一步拿到的信息，多了好几个数量级，所以训得快得多。而且你不必在整张互联网上训：文档自己挑。

![蒸馏：老师交出来的不是一个答案，而是“每个词各有多大可能”的一整排数字；学生照这排数字学，比只看对错学得快](images/fig4-distill.svg)

> It was one of these things that was driving me crazy for years: everybody had stopped caring about distillation. Geoffrey Hinton was one of the people who really pioneered the idea. I was just trying to yell at anybody who would listen: distillation still matters, it's great. And there were all these papers asking "why doesn't distillation work on language models?" Of course it does.

这件事把我逼疯了好多年：所有人都不管蒸馏了。这想法最早的推手之一，是 Geoffrey Hinton。我到处跟人喊：蒸馏还有用，特别好使。那会儿还有一堆论文在问 “为什么蒸馏在大语言模型上不管用？” —— 怎么会不管用，它明明管用。

> So part of the training — the long part — is training Argon and Carbon. Then much faster is distilling it into something smaller that should be at least as good. In fact, sometimes a distilled model can be better.

所以训练里有一段最长的：把 Argon、Carbon 这种大家伙训出来。后面一段快得多：把它蒸馏进一个小东西里。那个小的至少一样好，有时候还更好。

**问：** 这得算账：Anthropic 拿 Mythos 蒸馏出 Opus 那一族，这笔算 “推理算力” 还是 “训练算力”？

**Q:** The compute Anthropic used to distill the Opus family from Mythos — is that inference compute or training compute?

> It's training. And you've got both, right? You need to run Mythos to get the target activations, but you also need to do gradient descent on Opus or Sonnet. So you've got inference compute providing the supervised signal, and then that's still being used to create gradients for the smaller model.

算训练。而且两头都得花：你得跑 Mythos，才拿得到 “标准答案”；同时你得在 Opus 或 Sonnet 上做梯度下降。所以是推理算力在出答案，这份答案又拿去给小模型算梯度。

> It's very distracting that I've seen some Anthropic researchers recently saying "it's actually really cheap to train models" — when they're actually talking about how cheap it is to *distill* a model. Accounting-wise, you need to consider that the whole family of models is costing a certain amount of time and money.

特别容易把人带偏的是这个：我最近看到有 Anthropic 的研究员说 “训模型其实很便宜”。他们说的其实是**蒸馏**便宜。算账的时候，你得把一家子算进去：这一家子模型，一共花了多少时间、多少钱。

> I don't know how they actually count it, but it should.

他们实际怎么记账我不知道。但应该这么记。

> 背景：收个尾，打个比方。老师教学生，有两种教法。一种只报答案：这题选 B。另一种把思路摊开：A 有三成可能，B 六成，C 一成，为啥 B 最像。第二种，学生学得快得多 —— 蒸馏干的就是这个。

---

## 15. 预训练算力从 63% 掉到 7%，这是个错误

**Pretraining fell from 63% to 7% of lab compute — that was a mistake**

**问：** 这两年最大的变化之一，是把重心从预训练挪到后训练。SemiAnalysis 有张图：2024 年初到 2026 年底，预训练在实验室算力里占的份儿，从 63% 掉到 7%；后训练从 5% 涨到 55%。你觉得强化学习这么占上风，会一直下去吗？

**Q:** SemiAnalysis showed pre-training collapsing from 63% to 7% of lab compute while post-training rose from 5% to 55%. Do you expect RL's dominance to persist?

> No. I think a lot of people are realizing that was a mistake.

不会。我觉得挺多人已经开始明白：那是个错误。

> I think it's hopelessly inefficient. And I hope at some point people will make an effort to stop doing it the dumb way and find much better ways of extracting the capabilities that are already sitting there in those large language models.

我觉得它低效到没救。我希望早晚有人下决心：别再这么笨干了，找个更好的法子，把早就躺在大模型里的本事掏出来。

> The place I would expect the real money counts — a really big example — no model is good at software engineering.

我觉得真正该砸钱的地方，有个特别大的例子：**没有一个模型真的擅长软件工程。**

**问：** 这跟 “会写代码” 不是一回事？

**Q:** As distinct from coding?

> Distinct from syntax, yeah. It's like a talking horse: it's impressive that it can talk, but it might not be very good at it. It's impressive that language models can do any software engineering, and to somebody who doesn't know much about software engineering at all, it's amazing. But none of them are good at it.

不是一回事。跟 “语法” 那层面不是一回事。就像一匹会说话的马：它能开口，已经很惊人，但它未必说得好。语言模型能做点软件工程，也很惊人；对一个完全不懂软件工程的人来说，简直神了。可没有一个真擅长。

> Why are they not good at it? There's very little data available about how to *do* software engineering, because nearly all the stuff on the internet is end results. The point where I've done it is when I commit. You see a commit on GitHub because the software engineering has already happened.

为什么不行？因为网上几乎没有 “软件工程是怎么做的” 这种数据，几乎全是**结果**。我活干完了，才会提交一次代码。你在 GitHub 上看见那次提交，说明软件工程在它之前早干完了。

> I do have some first-hand knowledge that the big labs are deeply investing now in software engineering. That means it costs a lot of money to actually build or find or buy or somehow cobble together data sets of how to engineer software. So that money is not on the compute, and it's not on the quantity of data. It's on the *type* of data.

我有点第一手的消息：大实验室现在正往软件工程上砸钱。这说明什么？他们要花大钱去造、去找、去买、去拼，才凑得出 “软件到底怎么做” 的数据集。所以那笔钱不在算力上，也不在数据的**多少**上，而在数据的**种类**上。

> If computers are going to be good at engineering software, we need data that teaches them how to engineer software. How do you debug? How do you think through creating a good type system? How do you iteratively go in small steps and then factor out the bigger pieces?

电脑要在软件工程上变强，就得有数据教它这些：出了问题你怎么一步步查？你怎么想清楚该设计一套什么样的类型系统？你怎么一小步一小步往前走，再把大块抽出来？

> So it's not "where do you spend money on compute", it's "where do you spend money". My hope is that a lot more money goes into putting together the data sets and the processes to figure out these big gaps we have at the moment.

所以问题不是 “算力的钱往哪儿花”，是 “钱往哪儿花”。我希望更多钱投到 “把数据集和流程攒起来” 上，去补眼下这几个大窟窿。

> 背景：“会说话的马” 这个比方，值得多念两遍。它不是在骂模型，是在提醒你：**能做出来**和**做得好**，是两码事。会写个 for 循环，跟会设计一套三年后还能改的系统，中间隔的不是语法，是判断。

---

## 16. 澳洲该想的不是 “算力战略”，是 “AI 战略”

**Not a compute strategy — an AI strategy**

> I want to question your premise a little: "Australia's compute strategy". Instead, think about Australia's AI strategy.

我想稍稍挑一下你这个前提：“澳洲的算力战略”。换个问法：澳洲的 AI 战略是什么？

> To be clear, I think it'd be great for Australia to be heavily involved in compute. We should have data centers here. We've got energy sources of all kinds, we've got space. We should clearly do that.

先说清楚：澳洲一头扎进算力，我觉得是好事。我们该有数据中心。各种能源我们都有，地也有。这显然该干。

> We also have fantastic undergraduate-level teaching. I'm not just saying this; it's true. We have really smart kids. Currently the best ones all leave. First we try to channel all the smart ones into law and medicine, which is a stupid waste of time. And then those who manage to stay out of that generally go to San Francisco, which is sad.

我们本科教得也特别好。不是客套，是真好。我们有特别聪明的孩子。可现在最好的那批，全走了。先是我们拼命把聪明的孩子往法律、医学里赶 —— 白耽误工夫。好不容易没被赶进去的，一般又跑旧金山去了。挺可惜。

> My guess is that a lot of the interesting part of model training will be this: imagine someone who is ridiculously good at software engineering, and who can capture that into a process that's reusable. That's never been terribly useful before, because you'd have to teach thousands of people the process, make sure they stick to it, and relearn totally new ways of doing things. Now you can teach the machines.

我猜，将来训练里最有意思的一大块在这儿：设想有个人，软件工程强得离谱，而且他能把这身本领 “固化” 成一套能反复用的流程。这种事搁以前没什么用 —— 因为你还得把这套流程教给几千号人，盯着他们照做，还得让所有人重头学新做法。现在好了，你可以教机器。

> And then every model using that harness, that system, that post-trained model is now really, really good at software engineering. I'd guess that's worth a lot more than a slightly better frontier model.

然后凡是套上这套 “脚手架”、这套系统的模型，都很会软件工程了。我猜这比 “再强那么一点” 的前沿模型，值钱得多。

> So the economy that's coming is one where massive amounts of domain expertise get crystallized into either fine-tuning or harnesses or whatever. And that's going to let us create dramatically bigger, bolder, better, more interesting, more complicated software and systems — which then unlocks another huge level.

所以往后的经济会是这样：大量的 “行家手艺” 被结晶下来 —— 结晶成微调，结晶成脚手架，结晶成别的什么。这会让我们造出大得多、胆子大得多、好得多、有意思得多、也复杂得多的软件和系统。然后又打开一个新的大台阶。

> I would love it if we were thinking: how do we in Australia help create the next generation of hot domain experts, who deeply understand not just AI, but biology, or genomics, or software engineering, or writing literature?

我特别希望我们琢磨的是：澳洲怎么帮着养出下一代 “热手行家”？这种人，不光懂 AI，还懂生物、懂基因、懂软件工程、会写小说。

> That's what Answer.AI does. That's what we do: we try to focus on that interface between the squishy human and the models.

Answer.AI 干的就是这个。我们盯的是那道接缝：软乎乎的人，和模型，中间那一段。

> 背景：一句话记住这一节。**牛的不是模型本身，是 “把一个人的手艺装进模型” 这门手艺。** 装进去那一下，才是新产业。

---

## 17. 中等国家该抱团

**Middle powers should hang out**

> Countries like Australia, Japan, Singapore — we should be hanging out, getting friendly, sharing people, sharing ideas, doing joint work.

澳洲、日本、新加坡这种国家，应该多走动、处好关系、人借来借去、想法换着来、一起干活。

> You could have one group really focused on creating this set of training materials, and that set, and somebody else focused on creating the data center. There are a lot of different pieces, and over time they're going to get more and more specialized. And there's no reason someone has to be good at all of them.

可以一拨人专做这套训练材料、那套材料，另一拨人专建机房。零件多得很，而且会越来越专。没道理要求哪一家样样都行。

> 背景：跟第 12 节那个 “登月遥测” 一个道理。你不用当主角。只要在一条够长的链子上占住一环，人和手艺就会往你这儿聚。

---

## 18. “1e26 次浮点运算” 这个数怎么读

**How to read that 1e26 flops number**

**问：** 这周 Jared Kaplan（Anthropic 的首席科学家、联合创始人）发了篇文章，说今年放出来的大多数 Claude 模型，训练用的算力不到 1e26 次浮点运算。后来 Sam McCandlish 在推特上补了一句：这个数把预训练和后训练都算进去了。要是属实，这数字够吓人。你怎么看？

**Q:** Jared Kaplan's essay said most Claude models released this year were trained with less than 1e26 flops; McCandlish clarified it includes pre- and post-training. That seems huge if true.

> I'd ignore it personally. Most of their models are distilled. Even if it includes post-training, it can still be true. They probably train one or two big models and everything else is a distillation.

换我，直接当没看见。他们大多数模型是蒸馏出来的。就算把后训练算进去，这话也可能没错：他们大概只训一两个大模型，剩下的全是蒸的。

> I assume Mythos was trained on more than 1e26 flops. And when they say "most", they're referring to... everything that comes out of that.

我猜 Mythos 烧的算力远不止 1e26。他们说 “大多数”，指的是从那个大模型里流出来的所有东西。

**问：** 那不就等于 “站在巨人的肩膀上”？

**Q:** So there's a standing-on-the-shoulders-of-giants effect?

> Kind of, yeah — in terms of the sourdough starter. When fast.ai started, everybody pretty much talked about training from random weights. And that's been our focus since, what, 2016: to say to people, you should never basically start a model from random weights. That makes no sense. Someone has a model somewhere with better than random weights that you can start with.

差不多 —— 不过拿 “酸面种” 来比更传神。fast.ai 刚办起来那会儿，大家几乎都在讲 “从随机权重开训”。我们从 2016 年起就一直念叨：永远别从随机权重起步，那说不通。世界上总有那么个地方，放着个比随机好得多的模型，你可以从它起步。

> Rachel and I were aware that some of the university labs at the time — Hinton, Karpathy, Ilya, Schmidhuber — had almost like a sourdough starter. They had their weights, and every model you'd start with a pretty nice set of weights.

我和 Rachel 当时就知道：有几家大学实验室 —— Hinton、Karpathy、Ilya、Schmidhuber 这些人 —— 手里几乎都养着一罐 “酸面种”。他们有自己的权重，每起一个新模型，就从一罐不错的权重开始。

> But the starters aren't just lying around on the ground. They're locked up in the labs.

可那些酸面种不是撒在地上谁都能捡的。它们锁在实验室里。

> Luckily for us, the world has them, because China, thank god, releases open-source base models. So none of us have to start with nothing but commercial yeast.

运气好的是，这世上也有。中国，谢天谢地，把开源底座模型放出来了。所以我们不必从 “手里只有一包超市酵母” 起步。

> I don't think you can take any comment of that type and get any information out of it whatsoever. It's like: in that environment, with the kind of models they're doing, with the kind of sourdough starters they're starting from — that number tells you almost nothing.

那种说法，我读不出任何信息。因为那是 “在他们那个环境、用他们那种模型、从他们那罐酸面种起” 的数字 —— 它几乎什么都告诉不了你。

**问：** Epoch AI 有份分析说，2024 年 OpenAI 全部研发算力里，最后那次训练只占一成左右。今天的前沿实验室还这样吗？

**Q:** Epoch AI found final training runs were only about 10% of OpenAI's total R\&D compute in 2024. Still representative?

> No. But I don't know the economics, and I doubt we should only care about compute spend. Creating a good model involves a lot of pieces. And I don't think you can easily separate post-training compute from pre-training compute, from distillation compute. It's all a bit of a stew nowadays.

不是。他们的账我不懂。而且我怀疑 “只算算力开销” 这路子本身就不对。造一个好模型，牵扯的东西一大堆。再说，后训练的算力、预训练的算力、蒸馏的算力，现在根本切不干净。都炖在一锅里。

**问：** 那这几年本事的进步，主要靠算法改进，不是靠堆算力？

**Q:** Has most of the capability progress come from algorithmic improvements rather than scaling compute?

> No, it's a real mixture. The amount of compute has increased a lot because the amount of investment has increased a lot. When Rachel and I started, we always spent our own money; nobody ever gave us money to train a model. All of our work we gave away for free, and we used our own money to do it. It's very different today: many, many hundreds of billions of dollars.

不是，两样真混在一起。算力总量涨了一大截，因为投进来的钱涨了一大截。我和 Rachel 刚起步那会儿，花的全是自己的钱；从来没人给过我们一分钱训模型。我们做出来的东西全免费送，钱自己掏。今天完全两样了，是几千亿美元这个数。

> Those dollars go further because the chips are faster. And there are lots of algorithmic improvements as well, although much less than there should have been, because the vast majority of the focus has been on scaling — people thought that's what matters. So there's loads more we can do on algorithmic efficiency. And there have been lots of improvements in data curation, in the data mixes. All of these things are part of the melting pot. They all matter a lot.

这些钱更经得起花，因为芯片更快了。算法上也有一大堆改进，可比 “该有的” 少得多 —— 因为大伙儿的眼睛全盯着 “往上放大”，觉得那才是正事。所以算法效率这块，活还多着呢。挑数据、配比数据，也进步了不少。这些全在一锅里，样样都要紧。

> 背景：这段有两句话，可以直接背下来。一句是 “**现在全炖在一锅里**” —— 别指望把账切得干干净净。另一句是 “**大家以为那才是关键**” —— 一个行当把全部注意力押在一根轴上，别的轴上就满地都是没人捡的果子。

---

## 19. 别把那句话读成 “前沿模型很便宜”

**Don't read that number as "frontier models are cheap"**

**问：** 我把刚才那段收一收，你看有没有要改的。那个数粗粗一看，很像在说 “今天训一个前沿模型，用不了多少算力”。粗估一下：1e26 次浮点运算，几万块 Blackwell 芯片，一个几十亿美元的数据中心，好像就能跑完。于是一个中等国家就会想：那我们自己训前沿模型不就得了。可这个数有三处，不能这么读。

**Q:** Let me try to summarise. A naive reading is: you can train a frontier model today on not that much compute — 1e26 flops could be a few tens of thousands of Blackwell chips, in a data centre costing a few billion dollars. So a middle power might think: we should just train our own frontier models.

> First: "most of our models this year" leaves an opening. Mythos is the real frontier model, and the Opus family was distilled from it — it was probably trained on much more than that.

第一，他们说 “今年大多数模型不到 1e26”。这个 “大多数”，就给自己留了口子：Mythos 才是真前沿那个，Opus 那一族是从它身上蒸出来的，它烧的算力很可能远不止这个数。

> Second, the accounting: a final training run is only a portion of total R&D compute.

第二，是记账：最后那次训练，只是全部研发算力里的一小块。

> Third: what about the compute spent generating synthetic data, or the inference compute used during RL?

第三，还有些账没算：造合成数据烧的算力，强化学习里跑推理烧的算力，算不算？

> So the conclusion is: be very cautious about how you read that figure.

所以结论是：这个数，得小心着读。

> Yes — but remember we're not in a vacuum. There's Qwen, there's Kimi, there's GLM, there's Nemotron, there's Thinky. We wouldn't start from nothing.

对。不过别忘了，我们不是从空气里起步。有 Qwen，有 Kimi，有 GLM，有 Nemotron，有 Thinky。我们不用从零开始。

> And we're still at the very, very, very early days. I think it's reasonable to guess that quite a large percentage of the world's economy will be training and tending to these kinds of models, and that there will be vastly more pieces, each one of which is a highly specialized industry. And if Australia's not involved in that — what are we going to be doing in that world?

再说，我们还处在特别特别特别早的时候。可以合理猜：世界经济里很大一块，将来都在训模型、养模型；零件会比现在多得多，每个零件都是一门极专业的行当。澳洲要是不掺和进去 —— 那在那个世界里，我们打算干什么？

> 背景：这一节是全场最像会计的一段。可它说的其实是件很简单的事：**别人报个 “便宜” 的数，你先问一句 “这数里漏算了什么”。** 数常常没错，是范围被悄悄缩小了。

---

## 20. 2030 年会不会撞墙

**Will it hit a wall by 2030?**

**问：** 假设到 2030 年，预训练又往上翻了好几个数量级，可换回来的越来越少，“比谁大” 这场仗打不下去了。这结果你会意外吗？

**Q:** If by 2030 we've scaled pre-training a few more orders of magnitude but hit diminishing returns, would you be surprised?

> I'd expect that to happen, but in a slightly different way. We know that as you do more compute, the downstream improvements increase logarithmically — you get worse and worse improvements. We've seen that for a long time.

我猜会这样，只是路数有点不一样。我们都清楚：算力加得越多，换来的提升是按对数走的 —— 加得越多，每加一份越不划算。这事我们看了好多年了。

> The resources get harder and harder to find. It's really hard to scale up what ASML does, or what TSMC does, or even just the amount of energy you need: the amount of solar panels, the amount of batteries.

资源越来越难找。ASML 干的那摊子想放大，台积电干的那摊子想放大，难得要命；光算 “要多少电” 就够呛 —— 要多少太阳能板，要多少电池。

> So I fully expect us to move from a world of almost no scarcity, where there's just so much money out there for the OpenAIs and the Anthropics that they just go nuts, to being one like a normal economy: we have scarcity, people need to think about cost of goods sold, and we think about how to optimize things better to improve our ability to handle it within those constraints. That's the world we're kind of entering.

所以我完全相信，我们会从 “几乎什么都不缺” 的世界，走进一个 “正常经济” 的世界。前一种什么样？外面的钱多到 OpenAI、Anthropic 这些公司可以不管不顾地烧。后一种是：东西不够分，人得算成本，得在框框里想办法把事情办得更好。我们正往后面这个世界里走。

![对数收益：算力每翻一倍，得到的提升越来越小；曲线不会突然断，但会越走越平](images/fig6-log-returns.svg)

> Having said that: most obviously, turning ideas into computer code that works is a kind of solved problem. And there's now suddenly a whole lot of low-hanging fruit — software that didn't previously exist and now can, very quickly and easily.

话是这么说，可最明显的一条在这儿：“把想法变成能跑的代码”，这事某种程度已经办成了。于是突然多出一大片伸手就能摘的果子：以前根本做不出来的软件，现在又快又省事就能做出来。

> We already have no idea how to use all the power we have at our disposal right now. That's why my company exists: to figure that out.

我们手上现在这点本事，都还不知道怎么用尽。我公司活着，就是为了搞明白这个。

> So even as we hit these resource constraints — and we do live in a resource-constrained world, full stop: there's only so much we can dig out of the ground, only so many people who can make things, only so much energy we can bring online — even as we do that, we'll still be shocked at how quickly the economy is changing just from what we already have.

所以就算撞上资源的墙 —— 而我们确实活在一个资源有限的世界里，没得商量：地里能挖的就那么多，会做东西的就那么些人，能并上网的电就那么多 —— 就算这样，我们照样会被震到：光靠手上已经有的东西，经济就能变这么快。

> 背景：这条曲线什么意思？用日子话说：往汤里加第一勺盐，味道一下子变了；加第十勺，几乎尝不出来。算力也这样。所以 “再翻十倍” 不等于 “再强十倍”。这事所有人都得慢慢习惯。

---

## 21. “自己改自己”：人类已经干了几万年

**Recursive self-improvement: humanity has been at it for millennia**

**问：** 上个月我在旧金山，METR 那份报告出来了，说过去一年里，AI 把 Anthropic 的 AI 研发提了大约两倍速。我眼看着那阵慌劲儿散开来。这个 “两倍”，你怎么读？

**Q:** METR reported that AI accelerated AI R\&D at Anthropic by about 2× over the last year. How do you read that?

> I thought it was kind of business as usual. Human civilisation has had recursive self-improvement for tens of thousands of years, or at least thousands.

我觉得挺平常。人类文明搞 “自己改进自己” 这套，已经搞了几万年，少说几千年。

> We found another unlock: we can speak to computers in our own language, they can talk back in our own language, they can understand what we've already written in our language and use it to extrapolate — or, more often, interpolate — things we hadn't quite noticed yet. I think it's great.

我们又找到一把新钥匙：我们能用自己的话跟电脑说话，它也用我们的话回；它能读懂我们写下的东西，再拿它去外推 —— 更多时候是内插 —— 推出一堆我们自己还没注意到的事。我觉得这是好事。

> It's easy to both underestimate and overestimate what that means. It takes a long time for industry, civilisation and economies to adapt to technologies.

这件事有多重，既容易被看小，也容易被看大。一个产业、一个文明、一门经济要消化一项新技术，都得花很长时间。

> It's very distracting when something becomes low-hanging fruit and then you're like, "oh, we're going at this speed now". No — that was the low-hanging fruit. I do it to myself all the time. New models come out, and there's a whole bunch of stuff I hadn't been able to do before and now I can, and I get this feeling: I can do everything now. And then two weeks later: oh no, okay, I hit the limits again. It's just another unlock of low-hanging fruit.

有个事特别容易让人上头：一样东西突然变得 “伸手就能摘”，你就觉得 “哦，我们的速度就是这样了”。不 —— 那只是低处的果子熟了。我自己就老这样。新模型一出，一堆以前干不了的事现在能干，我心里就冒出个念头：“我现在什么都能干。” 两周之后：唉，又撞墙了。那不过是又一片低处的果子被摘开了。

> So for people who haven't been in the AI industry for 30 years, it's very easy to feel that something completely different has suddenly happened. It kind of has — but it's been what I expected to happen for 30 years, and it has been gradually happening, and now it's happening faster, because the self-improvement continues. But they're always sigmoid curves: there's always a limit on energy, on human attention, on what we can dig out of the ground, on how quickly we can bring machines online.

所以对一个没在 AI 这行待过三十年的人来说，很容易觉得 “突然天翻地覆了”。某种程度确实翻了 —— 可这事我盼了三十年，它一直在慢慢发生，现在快了点，因为自我改进还在滚。但它永远是 S 形：总有顶 —— 能源有顶，人的注意力有顶，地里能挖出多少有顶，机器多快能上线也有顶。

> 背景：S 形曲线，就是 “先慢、中间蹿得快、最后又慢下来” 那个形状。细菌在培养皿里长、新手机卖出去的数量、一门手艺传开，都是这个形状。Jeremy 想说：AI 也这样，不会是一条一路往上冲的直线。

---

## 22. 模型能替 AI 研究员干活吗

**Can a model do an AI researcher's job?**

**问：** AI 研究员这活，有多少是 “能验对错” 的？因为要出那种狠的自我改进，得先把这个岗位自动化掉。

**Q:** How verifiable is the role of an AI researcher? For a strong version of recursive improvement, you'd want to automate it.

> Verifiable isn't the point. It helps, because it means you can do it more efficiently. But there are plenty of verifiable things we can't do.

“能不能验对错” 不是关键。它能帮上忙，因为能让你干得更快。可这世上有的是 “能验、可我们就是做不出来” 的事。

> The problem is that transformer models are nearly entirely interpolation machines, not extrapolation machines.

问题在这儿：transformer 这类模型，几乎全是 “插值机器”，不是 “外推机器”。

> There was a great paper a couple of years ago called "Faith and Fate", on the limits of compositionality. It showed how a transformer, and variants of it, are not able to reach far outside their training distribution. That's why an improvement to a model makes a whole lot of previously out-of-reach things suddenly become low-hanging fruit.

前几年有篇很好的论文，叫《Faith and Fate》，讲 “组合” 这件事的极限。它讲清楚了一点：transformer 和它的各种变体，走不出训练数据太远。这也说明了为什么模型一升级，一大片以前够不着的东西，突然就成了低处的果子。

![插值与外推：模型是在已知的点之间把曲线连起来；曲线之外那一片空白，它没有依据](images/fig5-interpolation.svg)

> But in my work on actual cutting-edge research, no model has ever been able to provide any assistance whatsoever in pushing beyond the state of the art.

可我在真正最前沿的地方干活时，没有一个模型，在 “推到现有水平外面” 这件事上，帮过我一丁点。

> And I can always tell exactly when I reach the state of the art, because the model suddenly becomes insanely stupid. It just spits out gobbledegook.

而且我每次都知道自己什么时候走到了前沿，准得很 —— 因为模型会突然蠢得离谱，开始吐胡话。

> It's such a weird thing to have this experience: "oh, we could do this, and we could do this, oh, great idea, I'll try that" — and then suddenly it's "we could do this incredibly stupid thing, or this other stupid thing". Oh. I guess I reached the boundary. Then I start to look at all the papers of where we've been, and realise: yeah, this is the bit where humans haven't got before.

这体验怪得很：先是 “哦这个能做，那个也能做，好主意，我试试”；接着突然变成 “我们可以干这件蠢事，或者那件蠢事”。哦，我大概撞到边上了。然后我回头翻论文，看人走到哪儿了，才明白：对，这一段前人没到过。

> So there's a huge amount of low-hanging fruit, which is basically pulling together lots and lots of ideas humans have already had in reasonably clear ways. But that's not what we think of as the interesting part of an AI researcher's job. Maybe most AI researchers do do that, but the ones that matter are the ones that think in different directions and create genuinely new things.

所以低处的果子特别多。说穿了，就是把人类已经想出的一大堆东西，用还算清楚的方式拼起来。可这不是 “AI 研究员这活最有意思的地方”。也许大多数研究员真就在干这个；但真正要紧的那几个，是往别的方向想、造出真新东西的人。

> And there's been no empirical evidence whatsoever that any model could help there. And from the theory, going back to ULMFiT: there's no theoretical reason to believe it can extrapolate outside the training data. We know it can't. Mathematical models are good at going *between* points.

而且到今天，没有任何真凭实据说明哪个模型能在这事上帮上忙。从道理上讲，回到 ULMFiT 那套：没有任何理由相信它能推到训练数据外面去。我们知道它不能。数学模型的强项，是在点**之间**走。

> So there's still a huge unknown: nobody knows how many exciting new things happen by just fairly simply pulling together things we already know and finding the places in those gaps. It's probably heaps. But we don't currently have any technology I'm aware of that can go beyond them.

所以这里头有个天大的未知：把已知的东西用还算简单的法子拼起来，再去找缝里那些空位，能拼出多少让人激动的新东西？没人知道。大概很多。可据我所知，眼下没有任何技术能走到它们外面去。

> 背景：插值和外推，拿地图说最清楚。你手上有一张地图，画了十个村子。你能推算出第七个和第八个村子之间大概有条路 —— 这叫插值，模型很在行。可地图外面那片空着的地方有没有河？模型一点依据都没有，它只会照着 “图里” 的样子硬猜 —— 这叫外推，它不行。

---

## 23. “能验对错” 不是关键，“押个概率” 更是问错了题

**Verifiability isn't the key, and probabilities are a category error**

**问：** 那模型要在 “不好验对错” 的事上变强 —— 品味、判断、决定追哪个实验 —— 最硬的理由是什么？

**Q:** What are the strongest reasons to think models will get much better at the hard-to-verify stuff — taste, judgment, deciding which experiments to pursue?

> Let's get away from "hard to verify". I don't think that's the key piece. The question is whether it's something you can interpolate or not. Something can be hard to verify, but you can still verify it. Something can be easy to verify, but require a huge intuitive leap. That is not at all clear from any past human research in history.

咱们先把 “难验” 这词放一边。我不觉得那是关键。关键是：这件事能不能靠插值办成。有的事难验，可终究能验。有的事一验就明，可它要你蹦一大步。这一点，翻遍人类过去的研究史，也找不到 “必然能成” 的证据。

> Going back to next-word prediction: models really, really want to stick to well-trodden ground. That's much more likely. And there are capabilities you can extract that go beyond that, but these are matrix multiplications. You can't multiply two matrices and end up with a point over here.

回到 “猜下一个词”：模型特别特别想踩在走熟的道上。那才是它最肯干的事。你确实能从里头掏出一些跑出这条道的本事，可别忘了，这些全是矩阵乘法。你没法靠乘两个矩阵，就蹦到 “那边那个点” 上去。

> I would never say it's impossible that AI could ever be capable of great intuitive leaps. But there's no theoretical reason to believe the current technologies will get there, and no empirical evidence that they've made any progress there.

我永远不会说 “AI 有一天做不到了不起的直觉跳跃”。可没有任何道理让人相信**现在这套技术**能到那儿，也没有任何事实说明它往那儿挪过一步。

> People look at things like the Riemann hypothesis and say, "are you saying they're not amazing?" Of course they're amazing. But that was a really good human mathematician pushing the machine. It was still very much interpolating between what they were doing and what other people had been doing.

有人看着黎曼猜想这种成果就说：“你是说它们不厉害？” 当然厉害。可那是一个极强的人在推着机器走。它干的活，很大程度上还是在 “这个人手上的” 和 “别人做过的” 之间插值。

> It's very hard to get an intuitive feeling for this unless you're working at the cutting edge of research. But if you are, then it's just so obvious that they're very, very, very stupid — which is exactly what theory says they ought to be.

你要没在最前沿干过，很难有这份手感。可你要在，就会觉得明显得不能再明显：它们其实笨得不行 —— 而理论上，它们就该这么笨。

> You've got these points and you fit a curve through them. It's just machine learning. It won't work for a point over here. It can't.

你手里有一堆点，拿条曲线串起来。这就是机器学习。碰到 “那边那个点”，它就不灵。它做不到。

**问：** 所以我理解，你是在怀疑那种 “狠的自我改进”（一路失控、智能爆炸）会在接下来几年发生？

**Q:** So you're sceptical that a strong version of recursive self-improvement — a runaway intelligence explosion — happens in the next couple of years?

> I wouldn't say that. I wouldn't make any prediction. The fact that a lot more people care about this now, and there's a lot more investment of money and of people's brains, means we should be much better at building much better AI. I wouldn't claim to know where that's going. But the current technologies shouldn't take us there — unless it turns out that merely interpolating between things we already know is enough, which it might be.

我不会那么说。我不做预测。现在关心这事的人多了很多，砸进来的钱和脑子也多了很多，那我们当然该更会造更好的 AI。它走到哪一步，我不敢说。但**现在这套技术**不该把我们带到那儿 —— 除非 “光在已知的东西之间插值” 就够用了。而那是有可能的。

**问：** 所以给 “X 年里会不会出现自我改进” 押个概率，本身就是问错了题？因为底层技术会怎么变，我们根本没法预测。

**Q:** So putting a probability on RSI in X years is a category error, because we can't predict the underlying technology?

> I think that's right. I'm very sceptical of anybody who claims to have insight into that.

我觉得对。谁要是说自己看透了，我非常怀疑。

> The question of "now we can talk to computers in English — or whatever your native language is — and they can read our things and compute on that" is a very obvious huge step. But it's also incredibly distracting, because it can look like they're doing a lot more than they are.

“现在我们能用英语 —— 或者你的母语 —— 跟电脑说话，它能读我们写的东西，还能在上面算”，这是一个特别明显的巨大台阶。可它也特别容易让人上头，因为它看着像 “它们干的比实际多得多”。

> To see the massive progress: they can now read everything we've ever written. That's amazing. And for me it's very humbling to work with these computers, particularly in the last few months, where they've got so good at coding. It's like: my god, Neon, your working memory is so much better than mine, I can't keep up with you here.

要说进展有多大：它们现在能读我们写下的一切。这很惊人。跟这些电脑一起干活，对我来说是件挺让人服气的事，尤其是这几个月，它们写代码写得太好。感觉像这样：天啊 Neon，你这记性比我强太多了，这块我真追不上你。

> You tell me: what are all the things that are going to change, the impacts, the downstream effects, the surprising edge cases? And it's like, "okay Jeremy, here they all are." And I'm like, yep, that's exactly right. It would have taken me a year to get to that point. It's pretty mind-blowing.

你跟它说：把所有会变的东西列出来 —— 影响、连带效应、那些想不到的边角。它就 “好，Jeremy，都在这儿”。我一看：对，一点没错。这要换我自己来，得摸一年才摸到那儿。真挺震人的。

---

## 24. 给澳洲的话：别抱着手看

**For Australia: don't sit on your hands**

**问：** 最后一个问题。要是那种自我改进真在接下来几年发生，多半发生在美国。澳洲该干点啥？

**Q:** If RSI happens in the next few years, it'll probably happen in America. What should Australia do?

> I'd say RSI is happening now. I know you're talking about some kind of extraordinary intelligence explosion, but to me it's more of a scale thing.

我会说：自我改进现在就在发生。我知道你说的是那种 “非同一般的智能爆炸”，可在我看来，这更像个规模问题。

> And given it's happening — and I think it's happening faster than almost anybody in Australia realises — we should take the question seriously, like immediately.

既然这事正在发生，而且我认定它快得超出澳洲几乎所有人的想象，那我们就该立刻把它当正经事办。

> In my opinion, the power in the world is likely to change dramatically. We could be post-statehood. We could be corporate sovereignty. I don't know. The amount of power involved in having this amount of money poured into these companies, and the number of places where they can influence things — and the nature of industry is just going to totally change.

在我看来，世界上的权力很可能会翻个个儿。我们可能走到 “国家之后”，也可能是公司当家。我不知道。这么多钱灌进这些公司，它们攥着多大的劲，能伸到多少地方 —— 而且产业的底子会整个换掉。

> So if Australia sits on our hands and pretends nothing's happening, we could be totally obsolete. We could be like a country that did nothing but subsistence agriculture, in 1800.

所以澳洲要是抱着手看，假装什么都没发生，我们可能被彻底甩下去。就像 1800 年那个除了种地糊口啥也不干的国家。

**问：** 那 “把训练算力当支点” 这件事呢？就算现在批下来，机房真正跑起来也要三年半到四年。

**Q:** What about using training compute as leverage, when clusters take three and a half to four years to come online?

> It's like the space race. Or, sadly, like a world war: something that inspires a whole lot of scientific and engineering R&D across vast parts of the economy, toward a goal. It just lifts all these different areas up.

这就像太空竞赛。或者，说出来难受，像一场世界大战：有个目标摆在那儿，经济里一大片地方的科研和工程，都被拽着朝它使劲。它把这些地方一起抬起来。

> So I wouldn't just pick training compute. But even if we did just pick training compute: "we're investing in really understanding how to create fantastic interconnects, and great solar arrays, and fantastic battery systems" — and we were building the supplier relationships. There are so many pieces.

所以我不会只挑 “训练算力”。可就算只挑它：我们出钱把一流的互联、一流的太阳能阵列、一流的电池系统真搞懂，顺手把供应链的关系搭起来。零件多得是。

> Lots and lots of Australians would be getting really good at those pieces. Investors would get good at investing in those pieces. Academics would be making sure their PhDs work on really interesting areas. And hopefully it would help transform our country into one that's not focused just on pulling stuff out of the ground, but on being part of this new economy.

会有很多很多澳洲人，在这些零件上变成好手。投资人会变得特别会往这些零件上投钱。学者会盯着自己的博士生，去做真正有意思的题。这有望把这个国家变个样：不再只是 “从地里往外挖”，而是成为这个新经济的一分子。

> So I wouldn't say, "if you can't get any results in three or four years, it's not very interesting." I'd say: every step along the way, we'd be building capabilities and connections, and interesting things would be happening.

所以我不会说 “三四年出不了成果，这事就没劲”。我会说：这一路每一步，我们都在长本事、搭关系，有意思的事一路都会有。

> There's option value in a training compute push. To be good at that requires being good at lots and lots of other things, and it requires lots and lots of people upskilling and connecting, forming relationships internally and externally, building up better undergraduate and postgraduate programs. It's like "let's put a man on the moon": a lot of stuff has to happen, and a lot of benefits come about.

推一把训练算力，这件事本身就有 “期权价值”。要干好它，你在很多别的方面也得行；得有一大批人往上练本事、互相连上线，里头外头都搭上；得把本科、研究生的项目办得更像样。这就像 “送人上月球”：一堆事非得发生，而一堆好处也就在这过程里长出来了。

> 背景：“期权价值” 是说：你现在掏的钱，买的不是一个准结果，是 “将来还能选” 的权利。就像买张门票 —— 演出也许一般，可你有权进场；不买，你连进门的资格都没有。

---

## 尾声：三句话带走

**Three lines to take away**

**一、三步没变，变的只是大家看重哪一步。** 猜下一个词、送去上学、请个打分员。这几年绕的弯路，是把第三步当成了全部。

> Three steps, unchanged — only the emphasis moved. Predict the next word, send it to school, hire a grader. The detour of the last few years was treating step three as the whole thing.

**二、“非得堆在一个机房里” 是误会；“一出前沿就变傻” 是真的。** 前者是干活的习惯，不是物理定律；后者是这类模型的本性 —— 它只会把见过的点连成曲线，连不出线外。

> "It has to be one building" is a misunderstanding; "it goes stupid past the frontier" is real. The first is engineering habit, not physics. The second is what this kind of model *is*: it draws a curve between points it has seen, and it cannot draw past them.

**三、真正缺的不是显卡，是把一个人的手艺钉下来的那一下。** 谁先学会 “把手艺装进模型”，谁就在下一段经济里站住了脚。

> What's scarce isn't the GPUs; it's the act of crystallising one person's craft. Whoever learns to pour a craft into a model first has a place in the next economy.

---

## 附录

### A. 人名对照

| 稿子里 | 是谁 |
| :--- | :--- |
| Jeremy Howard | 本场嘉宾。fast.ai 联合创始人，ULMFiT 作者之一，前 Kaggle 总裁兼首席科学家 |
| Joe Walker | 本场主持。E61（澳洲公共政策智库） |
| Rachel Thomas | fast.ai 联合创始人，Jeremy 的妻子 |
| Alec Radford | 在 OpenAI 把 ULMFiT 那套做法做成 GPT 的人 |
| Geoffrey Hinton | 深度学习先驱，蒸馏这个想法最早的推手之一 |
| Stephen Merity | WikiText 数据集的作者，Common Crawl 早期工程师 |
| Gil Elbaz | Common Crawl 的组织者 |
| Jeff Hammerbacher | 早期在 Facebook 建数据科学团队的人 |
| Soumith Chintala / Adam Paszke | PyTorch 的作者 |
| Alex Wang | Scale AI 创始人 |
| Eric Ries | 《精益创业》作者，Answer.AI 合伙人 |
| Jared Kaplan / Sam McCandlish | Anthropic 首席科学家 / 联合创始人 |
| Alex Long | 做分布式训练的公司创始人（据 Jeremy 说也是澳洲人） |

### B. 里面出现的模型名

| 名字 | 在这场对话里是什么角色 |
| :--- | :--- |
| Carbon、Argon | 又大又慢的 “老师” 级模型 |
| Neon | 从一个更大的模型蒸馏出来、明显照着 “帮人” 训练的模型；眼下最受欢迎 |
| Mythos | Anthropic 真正的那个前沿大模型 |
| Opus、Sonnet | 从 Mythos 蒸馏出来的 “学生” 一族 |
| Astra | 很会抢答、可常常答歪的模型 |
| ModernBERT | fast.ai 做的分类模型，用来判断 “这条数据值不值得训” |
| Qwen、Kimi、GLM、Nemotron、Thinky | 开源的底座模型，谁都能拿来起步 |

### C. 这篇稿子怎么来的

* 原始素材：一段约一小时的访谈录像。机器听写，错字多、断句乱。
* 处理方式：按概念重排成 24 节；英文按上下文重写通顺，保留原意，不添观点；中文一段一段对着译，全用大白话；需要背景的地方加「背景」注；广告、镜头前插曲、寒暄全删。
* 图：`images/` 下六张 SVG，都是照着文里的说法画的示意图，不是精确数据图。