# 模型产品问答自动化评测框架

基于 **RAG（检索增强生成）+ LLM-as-Judge** 的自动化评测方案，无需人工预设标准答案，以官方知识库为参考依据，自动评测模型对产品问答的回答质量。

---

## 目录

- [项目背景与核心思路](#项目背景与核心思路)
- [整体流程](#整体流程)
- [技术栈说明](#技术栈说明)
- [项目结构](#项目结构)
- [配置文件详解](#配置文件详解)
- [知识库数据格式要求](#知识库数据格式要求)
- [使用步骤](#使用步骤)
- [输入输出格式](#输入输出格式)
- [Prompt 调试指南](#prompt-调试指南)
- [常见问题](#常见问题)

---

## 项目背景与核心思路

### 要解决的问题

测试模型对产品信息问答的回答质量，语料分两类：

| 类型 | 典型问题 | 评测难点 |
|------|---------|---------|
| 3C 规格参数 | Mate70 售价多少？芯片型号是什么？ | 答案有唯一正确值，但表达方式多样 |
| 玩机技巧 | 如何开启超级隐私模式？怎么设置分屏？ | 答案无固定文本，需判断步骤是否完整正确 |

### 为什么不用预设标准答案

- 产品迭代快，手动维护问答对成本高
- 玩机技巧类问题答案多样，难以枚举所有正确表达

### 核心思路

```
不预设答案  →  以官方知识库为实时参考  →  LLM 自动判题
```

将官方产品参数 JSON 和玩机手册 JSON 入库为向量索引，评测时用 RAG 检索相关内容作为参考，再由 LLM-as-Judge 对比模型回答与官方内容，从4个维度打分。

---

## 整体流程

### 阶段一：知识库构建（仅需运行一次）

```
官方数据来源
├── 3C 规格参数 JSON（从华为商城拉取）
│     └── 按「产品 × 参数组」切片
│           例：尚界H5 + 动力系统  →  一个 chunk
└── 玩机手册 JSON（官方手册文档库）
      └── 按「分段正文」切片
            例：超级隐私模式介绍  →  一个 chunk
                  ↓
            向量化（BGE-M3 Embedding）
                  ↓
            写入本地向量库（ChromaDB）
```

### 阶段二：自动化评测（每次批跑后执行）

```
批跑结果 CSV
（question / model_answer / category）
        │
        ▼
① RAG 检索
   用 question 在向量库中检索 Top-3 最相关 chunk
   作为后续 Judge 的参考依据
        │
        ▼
② 4 个维度并行调用 Judge API（Qwen3.5-27B）
   ┌─────────────┬─────────────┬─────────────┬─────────────┐
   │  相关性      │  正确性      │  信息量      │  一致性      │
   │  （严格）    │  （严格）    │  （宽松）    │  （宽松）    │
   │  无需 RAG   │  需要 RAG   │  需要 RAG   │  无需 RAG   │
   └─────────────┴─────────────┴─────────────┴─────────────┘
        │
        ▼
③ 汇总结果，实时写入输出 CSV
   全部通过 → overall_pass = True
   任一不通过 → overall_pass = False，记录失败维度
```

### 评测维度说明

共 4 个维度，**任意一个不通过即整体不通过（一票否决）**。

| 维度 | 严格程度 | 是否需要 RAG | 判断逻辑 | 不通过条件 |
|------|---------|------------|---------|-----------|
| 相关性 | 严格 | 否 | 回答是否针对问题本身 | 答非所问、核心答案被淹没 |
| 正确性 | 严格 | 是 | 回答有无事实错误 | 数值/型号/描述与官方资料矛盾 |
| 信息量 | 宽松 | 是 | 核心信息是否完整 | 缺失导致用户无法完成目标的关键信息 |
| 一致性 | 宽松 | 否 | 回答内部有无矛盾 | 同一回答内出现直接逻辑冲突 |

> **宽松维度的含义：** 只在有明显问题时判失败，不因表达不精确或缺少补充说明而扣分。

---

## 技术栈说明

| 技术 | 组件 | 作用 |
|------|------|------|
| **BGE-M3** | `rag/embedder.py` | 将文本转为向量，支持中英文混合，专为检索优化，比 OpenAI Embedding 更适合中文产品文档 |
| **ChromaDB** | `rag/indexer.py` / `rag/retriever.py` | 本地向量数据库，零运维，持久化存储，支持语义相似度检索 |
| **RAG** | `rag/retriever.py` | 检索增强：用问题在知识库中找最相关的官方内容，解决 Judge 无参考依据的问题 |
| **LLM-as-Judge** | `evaluators/dimensions.py` | 用大模型替代人工打分，通过精心设计的 Prompt 控制判断标准的严格程度 |
| **vLLM** | `evaluators/judge_client.py` | 高性能 LLM 推理框架，部署 Qwen3.5-27B，提供 OpenAI 兼容接口 |
| **并发执行** | `runner.py` | 4 个评测维度并行调用 Judge API，单条数据评测时间缩短为串行的 1/4 |
| **增量写入** | `runner.py` | 每条评测完立即刷盘，中途崩溃不丢已完成数据 |

---

## 项目结构

```
autoTest/
├── README.md                    # 本文档
├── config.yaml                  # 所有配置集中在此，无需改动代码
├── requirements.txt             # Python 依赖
│
├── build_index.py               # 【步骤1】构建知识库
├── runner.py                    # 【步骤2】执行自动化评测
│
├── data/                        # 知识库原始数据（放你的 JSON 文件）
│   ├── 3C规格参数.json
│   └── 玩机手册.json
│
├── prompts/                     # 评测 Prompt（可直接编辑调整判断标准）
│   ├── relevance.txt            # 相关性评测 Prompt
│   ├── correctness.txt          # 正确性评测 Prompt
│   ├── completeness.txt         # 信息量评测 Prompt
│   └── consistency.txt          # 一致性评测 Prompt
│
├── rag/                         # RAG 模块
│   ├── embedder.py              # BGE-M3 向量化封装
│   ├── indexer.py               # JSON 数据切片入库
│   └── retriever.py             # 向量相似度检索
│
├── evaluators/                  # 评测模块
│   ├── judge_client.py          # vLLM HTTP 客户端（含重试、降级）
│   └── dimensions.py            # 4 个维度评测逻辑
│
├── utils/
│   └── logger.py                # 统一日志配置
│
└── chroma_db/                   # 向量库持久化目录（自动生成，勿手动删除）
```

---

## 配置文件详解

所有参数集中在 `config.yaml`，按需修改，无需动代码。

```yaml
# ── 数据文件路径 ──────────────────────────────────────────────
data:
  spec_json:             # 3C 规格参数 JSON，支持单个路径或列表
    - "./data/手机规格参数.json"
    - "./data/汽车规格参数.json"
  manual_json:           # 玩机手册 JSON，支持单个路径或列表
    - "./data/手机玩机手册.json"

# ── 向量库配置 ────────────────────────────────────────────────
vector_db:
  persist_directory: "./chroma_db"   # 向量库存储目录，改路径后旧库不会自动迁移
  collection_3c: "3c_specs"          # 3C 参数集合名，一般不改
  collection_manual: "manual"        # 手册集合名，一般不改

# ── Embedding 模型 ────────────────────────────────────────────
embedding:
  model_name: "BAAI/bge-m3"   # 首次运行自动下载；内网环境改为本地路径
  batch_size: 32              # 入库时的批次大小，显存不足时调小

# ── 索引配置 ──────────────────────────────────────────────────
indexer:
  upsert_batch_size: 64       # 每次写入向量库的 chunk 数，内存不足时调小

# ── 检索配置 ──────────────────────────────────────────────────
retrieval:
  top_k: 3                    # 检索返回的最大 chunk 数，越大参考信息越丰富但 prompt 越长
  similarity_threshold: 0.4   # 低于此相似度视为未命中（no_hit=True），范围 0~1，调高则更严格

# ── Judge 模型 API（必须修改） ────────────────────────────────
judge_api:
  base_url: "http://YOUR_SERVER_IP:8000/v1"  # vLLM 服务地址
  model_name: "Qwen3.5-27B"                  # 与 vLLM 启动时 --model 参数一致
  api_key: "EMPTY"                            # vLLM 默认不校验，填 EMPTY
  timeout: 60                                 # 单次请求超时秒数，27B 模型建议 ≥ 60
  max_retries: 3                              # 失败自动重试次数

# ── 评测并发配置 ──────────────────────────────────────────────
evaluation:
  max_workers: 4              # 单条数据内4个维度的并发线程数，不建议超过 8

# ── Prompt 文件配置 ───────────────────────────────────────────
prompts:
  directory: "./prompts"       # Prompt 文件目录
  relevance: "relevance.txt"
  correctness: "correctness.txt"
  completeness: "completeness.txt"
  consistency: "consistency.txt"
```

### 必须修改的字段

| 字段 | 说明 |
|------|------|
| `judge_api.base_url` | vLLM 服务的实际 IP 和端口 |
| `judge_api.model_name` | vLLM 启动时指定的模型名 |
| `data.spec_json` | 你的 3C 规格参数 JSON 文件路径 |
| `data.manual_json` | 你的玩机手册 JSON 文件路径 |

---

## 知识库数据格式要求

### 3C 规格参数 JSON

顶层结构：

```json
{
  "category_key": "phone",
  "category_name": "手机",
  "series": {
    "系列Key": {
      "series_name": "系列显示名",
      "products": {
        "产品Key": {
          "product_name": "产品显示名",
          "product_id": "唯一ID",
          "specifications": [
            {
              "group_name": "参数分组（如：基本参数、动力系统）",
              "attr_name":  "参数名（如：建议零售价）",
              "attr_value": "参数值（如：¥ 6,499）"
            }
          ]
        }
      }
    }
  }
}
```

切片规则：同一产品下相同 `group_name` 的所有参数合并为一个 chunk，每个 chunk 附带产品名、系列、分组等 metadata。

---

### 玩机手册 JSON

支持单条记录（`{}`）或记录数组（`[{}, {}]`）两种格式。

关键字段说明：

| 字段路径 | 说明 | 评测用途 |
|---------|------|---------|
| `tt` | 功能标题 | chunk 标题 |
| `simProblems[]` | 相似问题列表 | 可作为测试集 question |
| `ctt.分段正文[].body` | 功能说明正文 | 主要入库内容（自动去除图标占位符）|
| `ctt.step_tag[].step` | 结构化操作路径 | 信息量评测的关键步骤参考 |
| `ctt.data_tag[].型号` | 适用产品型号 | metadata，用于结果溯源 |
| `ctt.关键字` | 关键词列表 | metadata，辅助检索 |

切片规则：以 `ctt.分段正文` 中每个段落为一个 chunk。

---

## 使用步骤

### 第一步：安装依赖

```bash
cd D:/01_code_workspace/autoTest
pip install -r requirements.txt
```

首次运行时 BGE-M3 模型（约 2GB）会自动从 HuggingFace 下载。  
**内网环境**无法访问 HuggingFace 时，提前手动下载：

```bash
pip install huggingface_hub
huggingface-cli download BAAI/bge-m3 --local-dir ./models/bge-m3
```

然后将 `config.yaml` 中改为本地路径：
```yaml
embedding:
  model_name: "./models/bge-m3"
```

---

### 第二步：修改配置文件

编辑 `config.yaml`，至少完成以下修改：

```yaml
judge_api:
  base_url: "http://10.x.x.x:8000/v1"   # 改为 vLLM 实际地址
  model_name: "Qwen3.5-27B"              # 改为实际模型名

data:
  spec_json:
    - "./data/你的3C参数文件.json"
  manual_json:
    - "./data/你的手册文件.json"
```

---

### 第三步：将数据文件放入 data 目录

```
data/
├── 3C规格参数.json    ← 从商城拉取的规格参数
└── 玩机手册.json      ← 官方手册文档
```

支持多个文件，在 `config.yaml` 的 `data` 下追加路径即可：

```yaml
data:
  spec_json:
    - "./data/手机参数.json"
    - "./data/平板参数.json"
    - "./data/汽车参数.json"
```

---

### 第四步：构建知识库（仅需执行一次）

```bash
python build_index.py
```

脚本会自动读取 `config.yaml` 中配置的文件路径，无需手动指定。  
也可以临时指定其他路径：

```bash
# 单个文件
python build_index.py --spec data/手机参数.json

# 多个文件（空格分隔）
python build_index.py --spec data/手机参数.json data/平板参数.json \
                      --manual data/手机手册.json data/平板手册.json
```

执行日志示例：

```
10:23:01 [INFO] rag.embedder - 加载 Embedding 模型: BAAI/bge-m3
10:23:15 [INFO] rag.embedder - Embedding 模型加载完成
10:23:15 [INFO] rag.indexer  - 开始索引 3C 规格参数: ./data/手机参数.json
10:23:18 [INFO] rag.indexer  - 已写入 64/320 个 chunk
10:23:20 [INFO] rag.indexer  - 已写入 128/320 个 chunk
...
10:23:28 [INFO] rag.indexer  - 3C规格入库完成，共 320 个 chunk
```

> **数据更新时**：重新运行 `build_index.py` 即可，使用 `upsert` 操作，不会产生重复数据。

---

### 第五步：准备批跑结果 CSV

CSV 必须包含以下三个字段：

| 字段名 | 类型 | 说明 |
|--------|------|------|
| `question` | string | 用户的原始问题 |
| `model_answer` | string | 被测模型的回答内容 |
| `category` | string | 问题分类，取值见下表 |

`category` 取值：

| 值 | 含义 | 检索哪个知识库 |
|----|------|-------------|
| `3c_spec` | 产品规格参数类 | 3C 规格参数库 |
| `manual` | 玩机技巧使用类 | 玩机手册库 |

示例：

```csv
question,model_answer,category
Mate70售价多少？,Mate70起售价为6499元，提供多种配色可选。,3c_spec
如何开启超级隐私模式？,进入设置，找到隐私和安全选项，然后开启超级隐私模式。,manual
麒麟9010和骁龙8Gen3哪个强？,两款芯片各有优势，麒麟9010在AI计算上更强。,3c_spec
```

---

### 第六步：执行评测

```bash
python runner.py --input 批跑结果.csv --output 评测结果.csv
```

执行日志示例：

```
10:30:01 [INFO] runner - 共 500 条数据待评测，结果实时写入: 评测结果.csv
10:30:02 [INFO] runner - [1/500] 评测中: Mate70售价多少？
10:30:05 [INFO] runner - [2/500] 评测中: 如何开启超级隐私模式？
...
10:45:21 [INFO] runner - 评测完成，共 500 条，结果已保存至: 评测结果.csv
```

> 结果实时写入，中途中断后已完成的数据不会丢失。

---

## 输入输出格式

### 输出 CSV 字段说明

输出 CSV 包含输入的所有原始字段，并追加以下评测结果字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `overall_pass` | bool | 是否完全通过（4 个维度全部通过才为 True） |
| `failed_dimensions` | string | 不通过的维度名，逗号分隔；全部通过时为空 |
| `no_hit` | bool | RAG 检索未有效命中（相似度低于阈值），True 时正确性/信息量无法判断 |
| `retrieved_chunks` | string | 检索到的参考内容摘要（各 chunk 前 200 字符） |
| `relevance_pass` | bool | 相关性是否通过 |
| `relevance_reason` | string | 相关性 Judge 给出的判断理由 |
| `correctness_pass` | bool | 正确性是否通过 |
| `correctness_reason` | string | 正确性 Judge 给出的判断理由 |
| `correctness_undetermined` | bool | True 表示知识库未覆盖，正确性无法判断（此时 pass=False 不可信） |
| `completeness_pass` | bool | 信息量是否通过 |
| `completeness_reason` | string | 信息量 Judge 给出的判断理由 |
| `consistency_pass` | bool | 一致性是否通过 |
| `consistency_reason` | string | 一致性 Judge 给出的判断理由 |
| `error_msg` | string | 评测过程中发生异常时的错误信息（正常情况下为空） |

### 输出示例

```csv
question,model_answer,category,overall_pass,failed_dimensions,no_hit,relevance_pass,correctness_pass,completeness_pass,consistency_pass,correctness_undetermined
Mate70售价多少,Mate70售价6499元起,3c_spec,True,,False,True,True,True,True,False
如何开启分屏,长按图标可以选择分屏模式,manual,False,completeness,False,True,True,False,True,False
骁龙9999多少钱,售价4999元,3c_spec,False,correctness,True,True,False,False,True,True
```

### 结果分析建议

- `no_hit=True` 的条目：知识库未覆盖，`correctness` 和 `completeness` 结果不可靠，建议单独统计
- `correctness_undetermined=True`：同上，正确性因资料缺失无法判断
- `failed_dimensions` 分布：可反映模型哪类能力需要改进（幻觉 → correctness，回答不全 → completeness）

---

## Prompt 调试指南

所有评测 Prompt 存放在 `prompts/` 目录，可直接编辑文本文件，无需改动任何 Python 代码。

### Prompt 变量说明

| 文件 | 可用变量 |
|------|---------|
| `relevance.txt` | `{query}` `{answer}` |
| `correctness.txt` | `{query}` `{answer}` `{ref_text}` |
| `completeness.txt` | `{query}` `{answer}` `{ref_text}` `{steps_hint}` |
| `consistency.txt` | `{answer}` |

- `{ref_text}`：RAG 检索到的 Top-K chunk 文本，用 `---` 分隔
- `{steps_hint}`：从手册 metadata 中提取的结构化操作步骤，仅 manual 类有值

### 调整判断标准

如需让某个维度更严格或更宽松，直接修改对应 `.txt` 文件中的"判断标准"部分即可。

例如让信息量维度更严格，修改 `completeness.txt`：
```diff
- - 补充说明、注意事项等非核心内容缺失，不判为不通过
+ - 缺少任何官方参考资料中提到的信息，均判为不通过
```

修改后无需重启，下次运行 `runner.py` 时自动生效（Prompt 在启动时加载）。

---

## 常见问题

**Q: vLLM 服务是否正常？**
```bash
curl http://YOUR_SERVER_IP:8000/v1/models
# 正常返回: {"data": [{"id": "Qwen3.5-27B", ...}]}
```

**Q: BGE-M3 内网无法下载？**
```bash
# 有网络的机器上下载后拷贝到内网
huggingface-cli download BAAI/bge-m3 --local-dir ./models/bge-m3
# 修改 config.yaml
embedding:
  model_name: "./models/bge-m3"
```

**Q: no_hit 比例高怎么办？**

说明知识库覆盖不足，需补充对应产品的 JSON 数据后重新运行 `build_index.py`。  
可先统计 `no_hit=True` 的问题涉及哪些产品，优先补充覆盖率低的型号。

**Q: Judge 调用报超时？**

调大 `config.yaml` 中的 `timeout`，Qwen3.5-27B 建议设置 `60~120` 秒：
```yaml
judge_api:
  timeout: 120
```

**Q: 知识库数据更新后如何刷新？**

直接重新运行 `build_index.py`，upsert 操作会自动覆盖旧数据，不会产生重复：
```bash
python build_index.py
```

**Q: 评测中途崩溃，之前的结果还在吗？**

结果采用增量写入，每条评测完立即刷盘，中途崩溃不丢失已完成数据。  
重新运行时建议使用新的 output 文件名，避免追加混乱。
