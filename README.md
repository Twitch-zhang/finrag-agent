# 金融文档智能问答（FinRAG）

面向投研、投行、风控场景的金融文档 RAG 问答系统：上传年报、招股书、研报、公告、经营简报、估值表、截图等文档，系统自动完成解析（含表格、图片、扫描页）、结构化抽取与索引，之后可用自然语言提问，回答逐句标注出处，点击引用可定位到原文页面并高亮。

- 端口：`8105`，页面：<http://127.0.0.1:8105/finrag>
- 模型：阿里云百炼 DashScope 全家桶（qwen 对话、qwen-vl 视觉、text-embedding-v4 向量、gte-rerank 重排）
- 向量库：Milvus Lite（本地文件，免部署；可切换 Milvus 服务或 FAISS）
- 未配置 API Key 时以**离线模式**运行（哈希向量 + 词法重排 + 摘录式回答），用于联调和演示，效果远不如真实模型

## 快速开始

```bash
cd finrag-agent
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # 填入问答模型与扫描件识别模型的地址和 Key
./scripts/service.sh start    # start | stop | restart | status
open http://127.0.0.1:8105/finrag
```

可选依赖：LibreOffice（`soffice`，用于 .doc/.ppt 转换和 Word 页面预览）、tesseract（OCR 备选）、MinerU（复杂版面 PDF，`FINRAG_MINERU=true` 开启）。

生成演示文档（数据均为虚构）：`python scripts/make_sample_docs.py`，产物在 `samples/`。

## 处理流程

```
上传 → 去重(sha256) → 后台队列解析 → 元数据识别 → 图片描述 → 指标抽取 → 切分 → 向量化入库
提问 → 查询理解(改写/子查询/公司/年份/指标) → 向量+BM25 多路召回 → RRF 融合 → 重排 → 父块扩展
     → 指标事实表精确取数 → 带编号资料流式生成（计算走工具）→ 数字与引用校验 → 会话保存
```

### 解析

| 格式 | 处理方式 |
|---|---|
| PDF（文字层） | PyMuPDF 提取文本块与坐标；字号/编号识别标题层级；`find_tables` 识别表格（合并单元格、多行表头、跨页续表自动合并）；去页眉页脚、目录；识别“单位：万元”等表格单位与图表标题 |
| PDF（扫描页） | 自动判定扫描页；配置了多模态模型时由模型转写为带坐标的标题 / 段落 / 表格（多页并发），否则或失败时用本地 OCR（PaddleOCR → RapidOCR → Tesseract 自动选择）并按行列坐标还原表格 |
| 图片 / 图表 | 位图与矢量图表裁剪入库；有多模态模型时生成描述（读出图中数值），同时保留 OCR 文字 |
| Word | python-docx 按原生结构解析标题样式、表格（含合并单元格）、图片；另转 PDF 用于页面预览 |
| Excel | 逐工作表解析，合并标题行识别为表名 |
| PPT | 转 PDF 后按版面解析；无 LibreOffice 时直接读 pptx |
| 图片文件 | 按扫描页转写（多模态模型或 OCR）+ 视觉描述，表格截图还原为表格 |
| TXT / Markdown / CSV / HTML | 按标题与表格结构解析 |

每个解析块保存页码与坐标（跨页表格保存多段位置），这是引用高亮的基础。

### 金融结构化

- **元数据**：文档类型（年报、半年报、季报、招股书、债券募集说明书、研报、经营简报、数据表格、公告、法规）、公司全称/简称/代码、报告年度与期间、金额单位
- **数值归一**：千分位、括号负数、全角字符、“-/不适用”空值；元/万元/亿元统一换算为元
- **期间识别**：2025年、2025年末、1-9月、第三季度、上半年、“本期/上年同期”、同比增减
- **科目同义词**：`app/finance/metrics.yaml`（如“归属于上市公司股东的净利润”→“归母净利润”），可自行扩充
- **指标事实表**：从“科目 × 期间”表、期间在首列的表、分部/分产品表、公司对比表中抽取，问数值时直接精确取数，避免模型从长表格里看错行

### 切分与检索

- 正文：章节父块（生成时提供完整上下文）+ 子块（检索单元）
- 表格：整表 Markdown（大表按行分段并重复表头）+ 行级切片（“科目：2025年 X；2024年 Y”）+ 可选表格摘要
- 图片：视觉描述 + OCR 文字
- 检索：多查询 × 向量（Milvus）+ BM25（jieba + 金融词典），RRF 融合，gte-rerank 重排，同一父块限流，命中子块扩展父块窗口

### 生成与校验

- 只依据编号资料回答，每个事实后标注 `[n]`；资料不足时回答“根据现有资料无法确定”
- 增长率、差额、占比、复合增长率等必须调用 `calculate` 工具（安全表达式求值，支持 `growth`、`cagr`、`ratio` 等函数）
- 答案中的每个数字都会与引用资料和计算结果比对（允许四舍五入和单位换算），找不到来源的数字在页面上标为“待核对”；无效引用编号也会标出

## 页面

- **多知识库总览**：知识库以卡片展示（文档数、切片数、指标数、占用大小、解析中/失败状态、更新时间），支持搜索、新建、编辑、删除（连同库内文档、索引与对话）。旧版数据升级后自动归入“默认知识库”
- **知识库详情**：分“文档 / 召回测试 / 指标检索 / 设置”四个标签。文档表格支持搜索、按状态与类型筛选、排序、多选批量操作（重新解析、启用/停用、移动到其他知识库、删除），整页可拖拽上传；每个文档可重命名、停用（不参与检索，无需删除）、移动、下载原文。召回测试用与问答相同的流程展示召回切片、相关度与命中通道（不生成回答）；指标检索按指标/公司/年份跨文档查询抽取的财务指标，并可跳转到来源页面
- **文档与问答的联动**：同一文件在一个知识库内只保存一份，不同知识库可以各存一份；问答页顶部切换知识库，检索、指标取数和历史对话都只在所选知识库内进行，并只包含“已启用”的文档
- **智能问答**：流式回答；引用编号可点击，右侧面板显示原文页面并高亮引用位置（跨页表格可切换页），同时展示表格 HTML、图片和切片原文；显示计算过程、数字校验结果、查询理解；可在当前知识库内再限定为指定文档；历史会话按知识库区分
- **知识库**：拖拽上传（多文件）、解析进度、失败原因；文档详情含页面预览（按块类型着色的定位框，点击查看解析内容）、解析结果（按标题/正文/表格/图片筛选）、切片；重新解析、删除、下载原文

## 配置

部署相关项放 `.env`（见 `.env.example`），算法参数放 `config.yaml`（切片大小、召回数量、重排阈值、上下文长度等）。

| 变量 | 说明 |
|---|---|
| `FINRAG_LLM_BASE_URL` / `FINRAG_LLM_API_KEY` | 问答模型（OpenAI 兼容，如 DeepSeek）；Key 为空即离线模式。兼容旧的 `DASHSCOPE_BASE_URL` / `DASHSCOPE_API_KEY` |
| `FINRAG_CHAT_MODEL` / `FINRAG_FAST_MODEL` | 生成模型 / 查询改写等轻量任务模型 |
| `FINRAG_SCAN_BASE_URL` / `FINRAG_SCAN_API_KEY` / `FINRAG_SCAN_MODEL` | 多模态模型：扫描页转写为带坐标的标题 / 段落 / 表格（失败回退本地 OCR），以及图片描述；地址或 Key 为空时沿用问答模型的 |
| `FINRAG_VISION` | 多模态识别开关 |
| `FINRAG_EMBED_PROVIDER` | 向量提供方：`api`（远程接口，默认）、`qwen`（本地 Qwen3-Embedding-0.6B）、`bge`（本地 BGE-M3） |
| `FINRAG_EMBED_BASE_URL` / `FINRAG_EMBED_API_KEY`、`FINRAG_EMBED_MODEL`、`FINRAG_EMBED_DIM` | API 向量服务（OpenAI 兼容 `/embeddings`），Key 为空时用本地哈希向量；更换后在页面顶栏点“重建”即可用已有切片重建向量，无需重新解析 |
| `FINRAG_EMBED_LOCAL_DIR` / `FINRAG_EMBED_DEVICE` | 本地模型根目录（默认 `.models`）/ 推理设备（`auto` / `cpu` / `cuda` / `mps`） |
| `FINRAG_RERANK_API_KEY`、`FINRAG_RERANK_MODEL` | 重排服务（Key 为空时沿用向量 Key，都为空用词法重排） |
| `FINRAG_VECTOR_BACKEND` | `milvus`（默认 Milvus Lite，设 `MILVUS_URI` 连接服务）或 `faiss` |
| `MILVUS_INDEX_TYPE` / `MILVUS_INDEX_PARAMS` / `MILVUS_SEARCH_PARAMS` | 向量索引类型（`AUTOINDEX` / `HNSW` / `IVF_FLAT` / `IVF_SQ8` / `DISKANN`，仅 Milvus Standalone 生效）及构建、检索参数（JSON）；怎么选见 [`docs/大知识库部署与内存配置建议.md`](docs/大知识库部署与内存配置建议.md) |
| `FINRAG_OCR_ENGINE` | `auto` / `paddle` / `rapidocr` / `tesseract` |
| `FINRAG_MINERU` | 复杂版面 PDF 改用 MinerU 解析（失败自动回退内置解析） |
| `FINRAG_ACCESS_TOKEN` | 访问口令，接口通过 `X-FinRAG-Token` 头或 `?token=` 传递 |
| `FINRAG_DATA_DIR` | 数据目录（SQLite、Milvus 文件、原件与解析产物），默认 `.data/` |

### 本地向量与 API 切换

本地模式只需首次安装依赖并下载模型，推理过程不访问外部模型接口：

```bash
pip install -r requirements-local-embed.txt  # PyTorch 请按 CPU / CUDA 平台选择合适版本
python scripts/download_embeddings.py both   # 也可单独下载 qwen 或 bge
```

模型保存在 `.models/Qwen3-Embedding-0.6B` 和 `.models/bge-m3`。修改 `.env` 中的 `FINRAG_EMBED_PROVIDER` 为 `qwen`、`bge` 或 `api`，重启服务后在页面顶栏点“重建”。两个本地模型均为 1024 维，API 配置在本地模式下不会使用，也不会被清除；各模型使用独立向量集合，切回时无需覆盖旧集合。

`FINRAG_EMBED_DEVICE=auto` 依次选择 CUDA、MPS、CPU。本地模型首次向量化时才加载，Qwen 查询会使用金融检索指令、文档不加指令，BGE 查询和文档均不加指令。强制离线 `FINRAG_OFFLINE=true` 仍优先于以上配置，使用哈希向量。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET/POST | `/api/kbs` | 知识库列表（含文档数、解析中/失败数、总大小）/ 新建（`{"name", "description"}`，重名返回 409） |
| GET/PATCH/DELETE | `/api/kbs/{id}` | 知识库详情 / 修改名称与描述 / 删除（连同库内文档、索引与会话） |
| POST | `/api/documents` | 上传（multipart，字段 `files` 可多个，`kb_id` 指定知识库，缺省为默认知识库） |
| GET | `/api/documents?kb_id=`、`/api/documents/{id}` | 文档列表 / 详情（状态、进度、元数据、统计） |
| GET | `/api/documents/{id}/blocks?page=` | 解析块（含坐标） |
| GET | `/api/documents/{id}/pages/{n}.png` | 页面预览图 |
| GET | `/api/documents/{id}/facts`、`/chunks`、`/file` | 指标事实 / 切片 / 原文 |
| PATCH | `/api/documents/{id}` | 重命名（`filename`）/ 移动（`kb_id`）/ 启用停用（`enabled`）；停用后不参与检索 |
| POST | `/api/documents/batch` | 批量操作：`{"ids", "action": "delete|reparse|enable|disable|move", "kb_id"}` |
| POST | `/api/documents/{id}/reparse`；DELETE `/api/documents/{id}` | 重新解析 / 删除 |
| POST | `/api/kbs/{id}/retrieve` | 召回测试：与问答相同的查询理解与检索，返回切片、相关度与命中通道，不生成回答 |
| GET | `/api/facts?metric=&company=&year=&kb_id=` | 跨文档查询指标 |
| POST | `/api/chat` | 流式问答（SSE：session / status / plan / sources / delta / tool / verify / done）；请求体 `question`、`kb_id`、`doc_ids`、`session_id` |
| POST | `/api/ask` | 非流式问答，便于系统集成 |
| GET/DELETE | `/api/sessions?kb_id=`、`/api/sessions/{id}` | 会话 |
| POST | `/api/admin/reindex` | 用当前向量模型重建索引 |
| POST | `/api/admin/vector-index/rebuild` | 改 `MILVUS_INDEX_TYPE` 并重启后，按新配置只重建向量索引（不重新向量化，期间问答检索不可用） |

```bash
curl -s -X POST http://127.0.0.1:8105/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "2025年营业收入同比增长多少？", "kb_id": "kb_default", "doc_ids": []}'
```

问答时传 `kb_id` 则只检索该知识库（`doc_ids` 可在库内再缩小范围）；续聊已有会话可不传，沿用会话所属知识库；两者都不传时检索全部知识库。

## 测试与评测

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q          # 单元测试 + 离线端到端 + 模拟 DashScope 的模型链路测试
.venv/bin/python scripts/eval.py       # 进程内导入 samples/ 并跑 samples/qa.yaml（25 题）
.venv/bin/python scripts/eval.py --url http://127.0.0.1:8105 --ingest --show   # 评测运行中的服务
```

评测输出检索命中率（文档 + 页码）、Hit@3、MRR、答案正确率、数字校验通过率与耗时，详细结果写入 `eval_report.json`。接入真实业务前，建议把 `qa.yaml` 换成自己的文档和问题（每类文档 20～50 题），用它对比 `config.yaml` 参数和模型选择。

## 部署

```bash
docker build -t finrag .
docker run -d -p 8105:8105 -v /data/finrag:/data --env-file .env finrag
```

镜像内置 LibreOffice、中文字体和 tesseract。生产环境建议：设置 `FINRAG_ACCESS_TOKEN`；数据量大时用 `MILVUS_URI` 连接独立 Milvus（`docker-compose.yml` 已编排）；`FINRAG_WORKERS` 控制并行解析数。几十 GB 级知识库的服务器内存、向量维度和索引类型怎么定，见 [`docs/大知识库部署与内存配置建议.md`](docs/大知识库部署与内存配置建议.md)。

## 目录

```
app/
  api.py  main.py  settings.py  db.py  llm.py  context.py  pipeline.py  tasks.py
  ingest/   解析：pdf_parser、office_parser、tables、ocr、images、mineru_parser、convert、dispatch
  finance/  金融结构化：metadata、normalize、facts、metrics.yaml、fin_terms.txt
  index/    chunker、bm25、vectorstore
  rag/      query、retriever、service、calculator、verifier
  static/   前端（原生 HTML/CSS/JS，无构建步骤）
scripts/    service.sh、eval.py、make_sample_docs.py
samples/    演示文档与评测集 qa.yaml
tests/
```

## 已知限制

- 离线模式只用于联调：没有语义理解，答案是检索摘录，不做归纳
- 内置 PDF 解析对复杂版面（多栏混排、无框线表格、表格内嵌图）有限，这类文档建议开启 MinerU
- Word / Excel / 纯文本按原生结构解析，没有页面坐标，引用只能展示原文内容，无法在页面上高亮
- 指标事实表依赖规则识别表格版式，非常规表格不会抽取，但仍可通过表格切片检索回答
