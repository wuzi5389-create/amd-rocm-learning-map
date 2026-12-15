# AMD ROCm 学习地图 · amd-rocm-learning-map

> 这是我边学 AMD AI Academy、边把东西真正做出来的一个小仓库。以前 README 只有两行，自己回头看都不知道学到哪了，所以这次把学习路线、Token Factory 实测、代码和踩过的坑都补齐。没测过的就不写成测过，尤其不把云端接口的延迟冒充本地 AMD GPU 的成绩。

## 我在做什么

- **学习线**：按 AMD AI Academy 认证的 5 门课推进——ROCm Orientation、GPU Architecture、HIP Programming、ROCm Libraries、Performance Tuning。
- **产出线**：每学一段就落一个能打开、能复跑的东西——本仓库的 README、Notebook、示例代码，以及魔搭创空间的同步页面。
- **实测线**：用 AMD Token Factory 跑 Qwen 看图，把耗时如实记下来；样本还少，就老实标注样本量，不凑漂亮数字。另外把 Token Factory 与 Radeon Cloud 两个云端入口的用途分清：前者调模型接口，后者是云端算力环境，别混为一谈。

## ROCm 学习地图（5 门课）

| 顺序 | 课程 | 我要搞懂什么 | 对应产出 |
| --- | --- | --- | --- |
| 1 | ROCm Orientation | ROCm 是什么、软件栈分哪几层、学习资源和文档怎么找 | 本页的学习地图与入口清单 |
| 2 | GPU Architecture | AMD GPU 的计算单元与内存层次，程序为什么快、为什么慢的硬件原因 | `docs/学习笔记.md` 的架构笔记 |
| 3 | HIP Programming | HIP 编程模型、核函数与内存管理，把代码真正写到 GPU 上 | 示例代码的编程骨架与笔记 |
| 4 | ROCm Libraries | 常用 ROCm 库各管什么、什么时候该用库而不是自己造轮子 | `rocm_learning_map.ipynb` 课程清单 |
| 5 | Performance Tuning | 性能怎么量、瓶颈怎么定位、优化前后怎么对比才不自欺 | Token Factory 实测表（见下）+ 计时代码 |

学习顺序就是课程顺序：先看全景，再懂硬件，然后写代码、用库，最后谈调优。直接跳到调优那一课，很容易连“慢在哪”都说不清。

## Token Factory 实测数据

下面是我实际跑过并记下来的记录。**只有一条，就只写一条**；没记录的字段写“未记录”，不事后脑补。

| 项目 | 记录 |
| --- | --- |
| 平台 | AMD Token Factory（云端接口） |
| 任务 | Qwen 看图（图像理解） |
| 端到端耗时 | **2.8 秒** |
| 样本量 | 1 次（单次记录，不代表平均水平） |
| 输入 / 输出 token 数 | 未记录，下次复测补上 |
| 后端 GPU 型号 | 平台未向我展示，不猜、不写 |
| 计时口径 | 从发出请求到拿到完整回复，包含网络往返 |

### 结果表

| # | 场景 | 模型 | 耗时 | 结论 |
| --- | --- | --- | --- | --- |
| 1 | 图片理解问答 | Qwen（Token Factory 上调用） | 2.8 s | 单次体验流畅；需多次复测才能谈稳定性 |
| 2 | 纯文本问答 | 待复测 | 待复测 | 下一轮补：同题跑 5 次取中位数 |
| 3 | 长文本生成 | 待复测 | 待复测 | 下一轮补：记录输出 token 数再算吞吐 |

一点说明：2.8 秒是**云端接口的端到端体验**，里面含网络和排队，不能拿来和本地显卡跑分比。谁要是把这种数字写成“某型号 GPU 实测”，那就是编了，我不干这个。

## 代码示例

完整可跑版本在 [`examples/token_factory_demo.py`](examples/token_factory_demo.py)，核心就三件事：从环境变量读 key、用 OpenAI 兼容接口发请求、把耗时打出来。

```python
import os, time
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["TOKEN_FACTORY_API_KEY"],   # key 只放环境变量，绝不进仓库
    base_url=os.environ["TOKEN_FACTORY_BASE_URL"], # 以 Token Factory 控制台给的地址为准
)

start = time.perf_counter()
resp = client.chat.completions.create(
    model=os.environ.get("TOKEN_FACTORY_MODEL", "qwen"),
    messages=[{"role": "user", "content": "用一句话介绍 ROCm。"}],
)
print(resp.choices[0].message.content)
print(f"耗时 {time.perf_counter() - start:.2f} 秒")
```

看图版（多模态消息怎么拼、图片走 URL 还是 base64）在示例文件里有完整写法，跑之前把三个环境变量设好即可。

## 踩坑流水账

1. **README 只有两行。** 仓库建好时随手写了个标题，隔了段时间自己都看不出进度。教训：产出要写出来，光有代码文件不算交付。
2. **课程名记串了。** 一开始凭印象写课程表，后来和创空间描述一对，发现对不上，赶紧改回认证的真实 5 门课。教训：写进仓库的东西先核对出处。
3. **差点把云端延迟写成本地性能。** Token Factory 返回快，不等于我手边有张 AMD 卡在跑。写结果表时把“平台 / 口径 / 样本量”三列固定下来，就是为了防自己吹。
4. **API key 差点硬编码。** 调试时图省事想直接把 key 写进脚本，提交前才想起来。改成环境变量，并养成提交前搜一遍 `sk-` 的习惯。
5. **图片传不进去。** 本地图片路径对云端接口没意义，要么给公网可访问的 URL，要么转 base64；base64 太大时请求还会变慢，计时前先把图片压一压。
6. **计时口径不统一。** 只看生成时间会显得很快，把网络往返算进去才是用户真实感受。以后所有耗时都按端到端报，并注明。
7. **版本对齐要先查再装。** ROCm、框架、驱动有兼容矩阵，顺序反了就是装完才发现对不上。先查矩阵，再动手。

## 仓库结构

```text
.
├── README.md                      # 本页：地图 + 实测 + 流水账
├── index.html                     # 学习地图静态展示页（同步到魔搭创空间）
├── rocm_learning_map.ipynb        # Notebook 版课程清单
├── examples/token_factory_demo.py # Token Factory 调用与计时示例
└── docs/学习笔记.md                # 分课笔记与复盘
```

## 同步展示

- GitHub：https://github.com/wuzi5389-create/amd-rocm-learning-map
- 魔搭创空间：https://modelscope.cn/studios/hangge2026/amd-rocm-learning-map

## 下一步

- [ ] Token Factory 复测：看图 / 文本 / 长生成各跑 5 次，补 token 数与中位数耗时
- [ ] HIP Programming 的最小核函数示例写成可复跑代码
- [ ] Performance Tuning 复盘后，把薄弱点补进 `docs/学习笔记.md`
