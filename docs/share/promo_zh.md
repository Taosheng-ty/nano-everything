# nano-everything 中文宣传文案

仓库：https://github.com/Taosheng-ty/nano-everything · 视频：docs/share/promo.mp4 · 二维码：docs/share/qr_repo.png

---

## 一、长文版（知乎 / 公众号 / 小红书长图文）

**标题备选**

1. 学完 CS336，然后呢？我把 18 个现代 AI 系统全部从零造了一遍，每个只要几百行代码、一张卡几小时
2. 一个 400 行的 Transformer，长成了推理引擎、扩散语言模型、图像/视频生成、语音、VLA、MoE、投机解码……
3. 不是教程合集，是 18 份带评分的作业：每一个都有 handout、骨架代码、测试和你能玩的模型
4. 从 CS336 到 DFlash：我做了一套"后 CS336"课程，开源了

**正文**

CS336 让你亲手写出一个 Transformer，这是我见过最好的 LLM 入门。但写完之后，大家都会问同一个问题：

**然后呢？**

今天的 AI 已经不只是"一个语言模型"：vLLM 那样的推理引擎、LLaDA 那样的扩散语言模型、DiT 图像和视频生成、Whisper 式语音识别、神经音频编解码、JEPA 世界模型、π0 这样的 VLA、DeepSeek 的 MoE 和 MLA、Qwen3-Next 的混合注意力、GPTQ/AWQ/NVFP4 量化、Medusa/EAGLE/DFlash 投机解码……论文一篇篇读，每一篇都像一座孤岛。

所以我做了 **nano-everything**：把这 18 个系统，全部从 CS336 那个 400 行的 Transformer 出发，一个模块一个模块地"长"出来。

**它长什么样？**

每个模块都是 CS336 风格的一份完整作业：

- 一份 **handout**（Markdown + PDF）：背景推导、编号公式、参考文献、带分值的 Problem 题、还有一段写给研究者的"Notice"，告诉你这里真正值得看的是什么
- 一份 **骨架代码**：docstring 就是规格说明，TODO 标出你要填的地方
- 一份 **参考实现**，和一套 **测试**：每一节对应一个 `pytest -k` 过滤器，直接给你的代码打分；能用精确 oracle 的地方一律用精确 oracle（无缓存解码循环、确定性模拟器、闭式解）
- 一个 **训练好的 checkpoint**，和一条 **play 命令**：下载即玩

全部 18 个模块加起来 **501 个测试**，CPU 上一分钟跑完。

**代码量和算力真的很小**

- 起点是一个 22.7M 参数、4 层、512 宽的解码器，就是 CS336 作业一的那个模型，400 行
- 每个模块的核心实现大约 **300 到 600 行**，一个下午到一个周末
- 每个模型都在 **一张 GPU 上从零训练**，H200 上多数 1 到 4 小时，最短的 24 分钟（JEPA）、54 分钟（决策模型）；消费级 24 GB 显卡慢 2 到 4 倍
- 读、写、跑测试、玩模型都只需要 CPU；数据首次使用时自动下载

**18 个模块（都能玩）**

1. **LLM 推理引擎**：paged KV cache、前缀缓存、连续批处理、分块预填充、投机解码、Triton 解码核和 FlashAttention 风格预填充核、CUDA graph、FP8 KV、张量并行。和朴素解码逐 token 一致，**快 5.4 倍**
2. **视觉语言模型**：2D RoPE 的 ViT、patch merger、M-RoPE、DeepStack、两阶段训练和灾难性遗忘的修复。COCO 上 BLEU-1 0.62，给它一张你自己的照片就能写 caption
3. **扩散语言模型**：LLaDA/MDLM 式的掩码离散扩散，前向过程、ELBO、双向去噪器、置信度重掩码采样、**中间填空**
4. **文本 + 图像 → 图像**：flow matching、adaLN-Zero 的 DiT、in-context 图像条件、classifier-free guidance。上色、修补、文生图
5. **文本 + 图像 → 视频**：时空 patch、3D RoPE、视频 DiT、首帧和前缀条件
6. **语音**：mel 前端、从零写的 CTC 前向算法、SpecAugment、beam search，**WER 5.7%**；外加一个 Tacotron-lite TTS，让它说一句话再识别回来
7. **JEPA 世界模型**：I-JEPA 潜空间预测、EMA 目标编码器、坍缩诊断、动作条件的潜空间动力学、CEM 规划。看着它在脑子里想象出一条穿墙的路再走过去
8. **决策模型**：行为克隆、Decision Transformer、flow-matching 策略、在 JEPA 模型里规划，一张表对比四种策略
9. **混合专家**：top-k 路由、grouped dispatch、Switch 辅助损失、z-loss、DeepSeek 的无辅助损失偏置均衡、dense→MoE upcycling、专家并行 all-to-all
10. **全模态模型**：Whisper 式音频编码器、音频和图像 token 放进同一条序列、TMRoPE。一个 checkpoint 又听又看
11. **语音进语音出**：SoundStream/EnCodec 式神经编解码器、残差 VQ、Mimi 的语义码本蒸馏、MusicGen 延迟模式、音频 LM
12. **CLIP / SigLIP**：双编码器、可学习温度、对称 InfoNCE 和 sigmoid 损失、batch size 实验、COCO 检索、零样本分类
13. **注意力变体**：GQA（含 MHA→GQA 转换）、MLA（解耦 RoPE + 吸收推理路径）、滑动窗口、Gated DeltaNet（含 chunked WY 形式）、Qwen3-Next 的 3:1 混合，推理缓存逐字节算账
14. **自回归图像生成**：VQ tokenizer + Janus 式统一模型，图像码当 LM token，2D 旋转位置，KV 缓存的光栅解码
15. **VLA**：OpenVLA 式动作 token、动作分块、OpenVLA-OFT 并行解码、π0 式 flow-matching 动作专家、π0.5 的两阶段配方。从像素到动作，两个 head 都 1.00 / 0.99 成功率
16. **量化**：FP8 W8A8、GPTQ、AWQ、SmoothQuant、位精确的 MXFP4 和 NVFP4、int8/fp8 KV cache、QAT、QLoRA
17. **真实视频**：3D 因果 VAE + 潜空间 DiT，UCF-101 上给一帧和一句话，生成 4 秒动作
18. **投机解码**：Leviathan/Chen 拒绝采样 + cache 回滚、独立 draft 模型、Medusa、EAGLE、**DFlash** 的块扩散 drafter。DFlash 每步验证提交 3.05 个 token，无损，CPU 上快 1.8 倍

**怎么开始**

```bash
git clone https://github.com/Taosheng-ty/nano-everything.git && cd nano-everything
uv sync
bash scripts/download_checkpoints.sh      # 约 4 GB 权重
python -m pytest modules -q               # 501 个测试，CPU 一分钟

python -m nano_everything.engine.play chat --prompt "Once upon a time"
python -m nano_everything.vlm.train play --image your_photo.jpg
python -m nano_everything.dlm.play --text "Tom found a ___ in the garden."
```

想自己实现：打开 `modules/NN_<track>/README.md`，填 skeleton，`<TRACK>_IMPL=skeleton pytest -k <section>` 给你打分。

建议顺序：1 → 3 → 9（纯文本），再 2 → 4 → 5（多模态），然后 6、7 → 8，剩下的按兴趣。

MIT 协议。README 里每一段 GIF 都是发布的 checkpoint 真实跑出来的，不是从大样本里挑的。

**如果你刚学完 CS336，或者正在读这些论文却总觉得隔着一层，这个仓库就是为你做的。欢迎 star、提 issue、拿去当课用。**

---

## 二、短帖版（微博 / 即刻 / 朋友圈）

学完 CS336，然后呢？

我把 18 个现代 AI 系统从同一个 400 行的 Transformer 出发全部从零造了一遍：推理引擎、扩散语言模型、图像/视频生成、语音识别与合成、JEPA 世界模型、MoE、CLIP、VLA、量化、投机解码（含 DFlash）……

每个模块 = 一份 CS336 风格的 handout + 骨架代码 + 测试 + 训练好的模型。核心只有几百行，一张卡几小时从零训练，501 个测试 CPU 一分钟跑完。所有 demo 都是真实 checkpoint 的输出。

开源，MIT：github.com/Taosheng-ty/nano-everything

#LLM #CS336 #从零实现 #开源

---

## 三、X / Twitter 中文 thread

**1/**
学完 CS336，然后呢？

我做了 nano-everything：18 个现代 AI 系统，全部从 CS336 那个 400 行的 Transformer 出发，一个模块一个模块地"长"出来。每个都有 handout、骨架、测试和能玩的模型。

🧵

**2/**
这 18 个是什么：
推理引擎（paged KV、Triton、CUDA graph）、扩散语言模型、DiT 图像生成、视频生成、语音 ASR/TTS、JEPA 世界模型、决策模型、MoE、全模态、神经音频编解码、CLIP/SigLIP、注意力变体（MLA、GDN、混合）、AR 图像生成、VLA（π0）、量化（GPTQ/AWQ/NVFP4）、真实视频、投机解码（DFlash）

**3/**
每个模块是一份 CS336 风格的作业：
- handout（Markdown + PDF），带编号公式和分值
- 骨架代码，docstring 就是规格
- 参考实现 + 测试，每节一个 -k 过滤器直接打分
- 训练好的 checkpoint，下载即玩

一共 501 个测试，CPU 一分钟。

**4/**
真的很小：
- 核心 300 到 600 行一个模块
- 一张 GPU 从零训练，多数 1 到 4 小时
- 读、写、测、玩都只要 CPU

**5/**
几个数字：
推理引擎同样输出快 5.4×；ASR WER 5.7%；VLM BLEU-1 0.62；DFlash 每步提交 3.05 个 token、无损；VLA 从像素到动作成功率 1.00 / 0.99；JEPA 规划器 76%（随机 2%）

**6/**
README 里每一个 GIF 都是发布的 checkpoint 真实跑出来的。你 clone 下来跑同一条命令，得到同一个结果。

**7/**
如果你刚学完 CS336，或者在读这些论文却总觉得隔着一层——这就是为你做的。

MIT 开源，欢迎 star / issue / 拿去当课用：
github.com/Taosheng-ty/nano-everything

---

## 四、一句话版本

- 学完 CS336 的下一步：18 个现代 AI 系统，同一个 Transformer 长出来，每个几百行、一张卡几小时、测试打分、模型能玩。
- 不是"看懂了"，是"写出来、训出来、玩起来"：nano-everything。
- 从 CS336 到 DFlash，18 份带评分的作业，全部开源。

---

## 五、小红书版（短句、分段、带 emoji）

**标题备选（20 字内）**

- 学完 CS336 之后，我把 18 个 AI 系统全造了一遍
- 几百行代码｜一张卡几小时｜18 个 AI 模型从零训
- 别再只读论文了，这 18 个系统你能自己写出来
- CS336 的下一步，我做好了（开源）

**正文 A：讲故事**

学完 CS336 那天我特别兴奋 🎉
亲手写出一个 Transformer，太爽了

然后我愣住了
……然后呢？

vLLM 的推理引擎
LLaDA 的扩散语言模型
DiT 的图像生成、视频生成
Whisper 的语音识别
π0 的机器人 VLA
DeepSeek 的 MoE 和 MLA
Medusa / EAGLE / DFlash 的投机解码

论文一篇篇读
每一篇都像一座孤岛 🏝️

所以我花了几个月
把这 18 个系统
全部从 CS336 那个 400 行的 Transformer 出发
一个一个"长"出来 🌱

每个模块都是一份作业：
📄 handout（公式、推导、带分值的题）
🧩 骨架代码，TODO 等你填
✅ 测试，直接给你的代码打分
🎮 训练好的模型，下载就能玩

核心只有 300–600 行
一张 GPU 几小时从零训练
501 个测试，CPU 一分钟跑完

README 里每个 GIF
都是真实 checkpoint 跑出来的
不挑样本

开源 MIT，链接放评论区 👇
刚学完 CS336 的你，这就是下一步

#CS336 #LLM #从零实现 #深度学习 #开源项目 #AI学习 #Transformer #扩散模型 #程序员 #研究生日常

**正文 B：清单体**

学完 CS336，然后呢？🤔
我做了一套"后 CS336"课程，18 个模块，全开源

你会亲手写出 👇

1️⃣ LLM 推理引擎：paged KV cache、Triton kernel，快 5.4 倍
2️⃣ 视觉语言模型：给它你的照片，它写 caption
3️⃣ 扩散语言模型：不是从左到右，是整段一起"浮现"出来
4️⃣ 图像生成：flow matching + DiT，上色、修补、文生图
5️⃣ 视频生成：3D RoPE 的视频 DiT
6️⃣ 语音：从零写 CTC，WER 5.7%，还能让它说话
7️⃣ JEPA 世界模型：看它在脑子里想好路再走
8️⃣ 决策模型：Decision Transformer、flow policy 一张表对比
9️⃣ MoE：DeepSeek 的无辅助损失均衡
🔟 全模态：一个模型又听又看
1️⃣1️⃣ 神经音频编解码 + 音频 LM
1️⃣2️⃣ CLIP / SigLIP
1️⃣3️⃣ 注意力变体：MLA、Gated DeltaNet、Qwen3-Next 混合
1️⃣4️⃣ 自回归图像生成（Janus 式）
1️⃣5️⃣ VLA：π0 的 flow 动作专家，从像素到动作
1️⃣6️⃣ 量化：GPTQ、AWQ、NVFP4、MXFP4
1️⃣7️⃣ 真实视频：3D VAE + DiT，UCF-101
1️⃣8️⃣ 投机解码：Medusa、EAGLE、DFlash，每步 3 个 token，无损

每个模块 = handout + 骨架 + 测试 + 能玩的模型
几百行代码，一张卡几小时
501 个测试，CPU 一分钟

链接在评论区 👇 收藏慢慢啃 📌

#CS336 #LLM #从零实现 #深度学习 #开源项目 #AI #Transformer #机器学习 #算法工程师 #自学编程

**正文 C：极短，配视频用**

学完 CS336，然后呢？

18 个 AI 系统
同一个 400 行 Transformer 长出来

几百行代码写核心
一张卡几小时从零训
501 个测试打分
每个模型都能玩

推理引擎｜扩散 LM｜图像/视频生成
语音｜世界模型｜MoE｜VLA｜量化｜投机解码

全部开源 🔗 评论区

#CS336 #LLM #从零实现 #开源项目 #AI学习

**配图建议**

- 封面：`docs/share/qr_repo_card.png` 或 hero 图 `docs/share/hero_3x6.png`（竖版，适合小红书 3:4）
- 第 2 张起：各模块 showcase GIF 的截图（bear 修补、扩散 LM 去噪、DFlash 绿色接受 token、VLA 走格子）
- 最后一张：二维码卡
- 视频笔记直接用 `docs/share/promo.mp4`

**评论区置顶**

> 仓库：github.com/Taosheng-ty/nano-everything
> 推荐顺序 1 → 3 → 9（纯文本）→ 2 → 4 → 5（多模态）→ 6 → 7 → 8，剩下按兴趣
> 读、写、跑测试、玩模型只要 CPU；自己训练需要一张 GPU

**正文 D：亲和版（"诸位大佬"口吻）**

诸位大佬好 🙏
学完 CS336 之后不知道接着学啥
我自己瞎折腾了几个月，攒了个开源小项目
来求轻拍 + 求建议

做了什么 👇
18 个现在最火的 AI 系统
全部从 CS336 那个 400 行的 Transformer 出发
一个一个从零写、从零训

推理引擎｜扩散语言模型｜图像/视频生成
语音｜JEPA 世界模型｜MoE｜CLIP
VLA｜量化｜投机解码（DFlash）……

每个模块都照 CS336 作业的样子做了
📄 handout 讲清楚公式和为什么
🧩 骨架代码留着 TODO
✅ 501 个测试直接打分
🎮 训练好的模型，下载就能玩

每个 module 核心几百行，一张卡几小时
花钱的 token 我来烧，大佬们白嫖就好 😂
踩过的坑都写进 handout 了

如果大佬们学完 CS336 也在找下一步
或者读论文总觉得隔着一层
欢迎来玩玩，有问题随时提 issue
觉得有用的话给个 star 就是最大的鼓励了 🌟

链接在评论区 👇

#CS336 #LLM #从零实现 #开源项目 #AI学习 #深度学习
