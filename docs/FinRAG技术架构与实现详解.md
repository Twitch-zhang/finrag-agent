# FinRAG-Agent 全链路技术实现细节手册（深度学习与面试专用）

> 本文档按 **数据来源 → 数据解析 → 数据清洗与标准化 → 文档切分 → Query 改写 → 检索召回 → 重排 → 答案生成 → Agent 编排 → 模型拒答 → 幻觉治理 → 答案评估与评测体系 → 负样本挖掘与微调 → 大规模生产扩展** 14 个核心模块，逐层拆解 `finrag-agent` 的源码级实现细节、算法公式、边界护栏与真实评测数据。

---

## 目录
1. [数据来源与知识库管理](#1-数据来源与知识库管理)
2. [数据解析（多格式 + PDF 精细版面 + 跨页续表）](#2-数据解析多格式--pdf-精细版面--跨页续表)
3. [数据清洗与金融标准化（含结构化事实表 `facts`）](#3-数据清洗与金融标准化含结构化事实表-facts)
4. [文档切分（自适应父子块 + 表格四态 + 规则热重切）](#4-文档切分自适应父子块--表格四态--规则热重切)
5. [Query 改写与多轮槽位追踪](#5-query-改写与多轮槽位追踪)
6. [检索召回（多路混合 + 加权 RRF + 事实双通道 + 扩展）](#6-检索召回多路混合--加权-rrf--事实双通道--扩展)
7. [重排（Cross-Encoder 精排 + 协议自适应 + 词法降级）](#7-重排cross-encoder-精排--协议自适应--词法降级)
8. [答案生成（约束 Prompt + 上下文组装 + 流式协议 + 溯源）](#8-答案生成约束-prompt--上下文组装--流式协议--溯源)
9. [Agent 编排（Tool Calling 循环 + 沙箱计算器 + 长文档工具）](#9-agent-编排tool-calling-循环--沙箱计算器--长文档工具)
10. [模型拒答（防无证据强答 + 降误拒答 + 判定校准）](#10-模型拒答防无证据强答--降误拒答--判定校准)
11. [幻觉治理（确定性核验器 + `[n]` 引用绑定 + Self-Correction 闭环）](#11-幻觉治理确定性核验器--n-引用绑定--self-correction-闭环)
12. [答案评估与 6 层全链路评测体系](#12-答案评估与-6-层全链路评测体系)
13. [负样本挖掘与模型微调（现状与工程演进设计）](#13-负样本挖掘与模型微调现状与工程演进设计)
14. [工程底座与几十 GB 知识库扩展设计](#14-工程底座与几十-gb-知识库扩展设计)

---

## 1. 数据来源与知识库管理

### 1.1 支持的数据来源与真实语料构成
- **支持上传格式**（`app/ingest/dispatch.py`、`app/ingest/convert.py`）：
  - 原生支持：PDF（文本型 / 扫描件 / 图文混排）、Word（`.docx` / `.doc`）、Excel（`.xlsx` / `.xlsm` / `.xls`）、PowerPoint（`.pptx` / `.ppt`）、图片（`.png` / `.jpg` 等）、HTML、纯文本/Markdown。
  - 单文件上传上限：`FINRAG_MAX_UPLOAD_MB = 200` MB，单文档解析页数上限 `max_pages = 2000`。
- **真实业务评测语料（7 份公开金融披露文档，共 1,680 页）**：
  - **招股说明书（2 份）**：上交所长鑫科技招股书、上交所宇树科技招股书（超长复杂版式、大量跨页财务报表与股权穿透表）；
  - **定期报告（4 份）**：华友钴业年报、华电新能源半年报、东风股份半年报、新潮能源一季报（含合并报表与母公司报表并存、多期同比与附注）；
  - **监管问询函回复（1 份）**：厦门优迅芯片问询函回复（典型 QA 问答体结构，最怕普通切分把“问题”与“答复”拆散）。
- **入库产物体量**：7 份文档解析出 **12,644 个版面块**（自动拼接跨页续表 **334 张**），切分为 **13,259 个检索切片**，结构化抽取 **19,900 条财务事实**。

### 1.2 多知识库隔离、去重与并发入库调度
- **知识库内 `sha256` 去重**（`app/db.py`）：`documents` 表建立 `(kb_id, sha256)` 联合索引，允许同一份公告上传到不同知识库做独立权限隔离，但在同一知识库内自动幂等去重；支持保留文件夹上传相对路径 `rel_path` 区分同名文件。
- **公平轮转后台解析队列**（`app/tasks.py` -> `TaskQueue`）：
  - **双层并发封顶**：全局并发 `FINRAG_WORKERS = 3`，单知识库并发 `FINRAG_KB_WORKERS = 1`；
  - **防饥饿 Round-Robin**：`self.pending = OrderedDict[kb_id -> deque[doc_id]]`，每消费某库一个文档就把该库移至队尾，避免 A 库批量上传 500 份文件堵死 B 库的实时上传；
  - **同文档互斥与重跑合并**：若 `doc_id` 正在 `running` 时再次触发解析，写入 `self.rerun` 集合，待当前任务结束再自动入队；绝不允许两个线程同时写同一文档的块和向量；
  - **取消与重启续跑**：通过 `threading.Event` 在解析/摘要/向量化各检查点抛出 `Cancelled` 立即中止；服务重启时 `_resume()` 扫描 `status IN ('queued','parsing','indexing')` 且未处于删除中知识库的文档重新入队。

---

## 2. 数据解析（多格式 + PDF 精细版面 + 跨页续表）

入口为 `app/ingest/dispatch.py::parse_file()`，所有格式最终统一输出标准中间数据结构 `ParseResult(blocks: list[Block], pages, scanned_pages, source_pdf, parser, warnings)`。每个 `Block` 携带 `(id, seq, type, text, page, bbox, level, html, data, asset, section_path)`。

### 2.1 PDF 解析主流程（`app/ingest/pdf_parser.py`）
1. **解析器路由**：若开启 `FINRAG_MINERU=true` 优先调用 `MinerU`，异常时自动降级到内置 `parse_pdf`。
2. **PyMuPDF 线程安全隔离（`app/ingest/mupdf.py`）**：
   - `fitz` 底层 C 库非线程安全，所有页面级提取操作全部在全局锁 `with MUPDF:` 内完成；
   - 耗时的 **VLM 扫描页转写**、**本地 OCR**、**图片多模态理解** 全部移出锁外，通过 `ThreadPoolExecutor` 并发执行（`scan_vlm_concurrency=4`, `caption_concurrency=4`）。
3. **文本层提取与断行拼接**：
   - 调用 `page.get_text('dict', sort=True)` 提取文本行、字号、字体加粗信息与精确 `bbox`；
   - `join_lines()` 针对中英文混排智能拼接换行：中文字、数字、标点相连不插空格，英文单词断行才补空格，避免出现“营 业 收 入”这类破坏分词的断字。
4. **扫描页自动判定与双路降级（`vlm_scan.py` + `ocr.py`）**：
   - 当某页文本层有效字符数 `< scanned_text_chars (30)` 时判为扫描页；
   - **优先路径**：渲染为 `150 DPI` PNG，调用多模态视觉模型（如 `qwen3.8-27b` / `qwen-vl-max`）结构化转写正文与表格（`require_complete=True` 防止被 `max_tokens` 截断产出残表）；
   - **兜底路径**：未配置视觉模型或转写失败时，渲染为 `200 DPI` 调用本地 OCR（RapidOCR/PaddleOCR）。且 OCR 引擎采用**严格懒加载**（仅当文档真实含扫描页/图片时才初始化，避免在纯文本 PDF 下触发 macOS OpenMP 冲突与显存占用）。
5. **位图与矢量图表提取**：
   - 过滤过小的装饰图标（`min_image_side=60px`、`min_image_area_ratio=0.012`），保留有信息价值的图表并保存至 `files/<doc_id>/assets/`，后续交由 `describe_images()` 生成文字描述以便检索。
6. **标题层级与章节路径追踪（`app/ingest/headings.py`）**：
   - 识别“第一节 / 一、 / （一） / 1. / 1.1”等中文公文与财报标题层级，结合字号与目录行过滤（`TOC_LINE`），由 `SectionTracker` 实时维护每个 `Block` 的完整 `section_path`（例如：`第四节 管理层讨论与分析 > 一、经营情况讨论与分析`）。

### 2.2 表格结构重建与跨页续表合并（`app/ingest/tables.py`）
这是金融 PDF 解析最关键的难点之一，具体实现包含 4 步：
1. **表头行数自适应判定（`detect_header_rows`）**：
   - 扫描前 3 行，计算除首列外单元格的数值占比 `_numeric_ratio(row)`；一旦某行数值占比 `>= 0.34` 或次行非空列数不足 `max(2, ncol * 0.5)` 即停止；
   - **两列键值表特判**：若列数 `ncol == 2` 且首行第二列不含表头特征词（如年份/金额/比例/单位），判为 0 行表头（如公司概况、发行人基本情况表），避免把第一条数据误吃成表头。
2. **合并单元格展开（`build_table`）**：
   - 表头第 0 行横向空值向左继承（处理跨列合并表头如 `2025年度` 覆盖 `金额` 和 `占比` 两列）；
   - 表头第 `i>0` 行纵向空值向上继承，最终用 `/` 拼出扁平化多级列名（如 `2025年度/金额`、`2025年度/占比`）；
   - 表体第 0 列纵向空值向上继承（处理财务报表左侧跨行合并的大类科目）；
   - 自动从表题或表头推断整表默认金额单位（注意：仅当表头唯一单位属于 `CURRENCY_UNITS` 时才作为整表单位，避免某一列的 `(%)` 污染整张表的金额单位）。
3. **跨页续表合并算法（`merge_raw_tables`）**：
   - 触发条件：跨页相邻表格列数兼容、或中间仅隔页眉页脚/“续表 / 续上表 / (续)”标记；
   - **去重表头**：若下一页表前 `n_header` 行与上一页表头完全一致，自动裁掉重复表头；
   - **截断行拼接**：若下一页第一行首列为空且其余列非空（说明某一行文字被分页硬生生劈成两半），自动逐列拼回上一页最后一行；
   - 合并后同时记录跨页所有 `spans: [{page, bbox}, ...]`，供前端引用时精准定位多页高亮。
4. **多格式渲染**：同时产出 `table_markdown`（送 LLM 推理）、`table_html`（带 `colspan` 与 `.num` 右对齐样式，供前端直接渲染表格预览）和 `table_plain`（带表题与单位的纯文本）。

### 2.3 Office 文档解析与 Word 页码映射（`app/ingest/dispatch.py`）
- **Word（`.docx`）**：不先转 PDF 再解析（避免丢原生表格结构），而是直接用 `python-docx` 原生解析段落与表格；同时后台调 LibreOffice 转一份预览 PDF 仅用于前端展示，并用 `assign_pages()` **单调向后游标**把每个原生块前 24/12/6 字映射到 PDF 页码（单调游标避免目录、页眉中的同名文字把页码拉偏）。
- **Excel（`.xlsx/.xls`）**：逐 Sheet 解析为结构化表格块，天然保留行列与数值。

---

## 3. 数据清洗与金融标准化（含结构化事实表 `facts`）

### 3.1 文本与版面噪音清洗
1. **页眉页脚剔除**（`pdf_parser.py`）：页面顶部和底部各 `8.5%` 且至少 `80pt`（适配横向宽页高度仅 595pt 的情况）内的页码（`PAGE_NO`）及重复页眉自动剥离。
2. **年报模板勾选项清洗**：
   - `√适用 □不适用`：说明下文有效，直接删除该标记减少 token 噪音；
   - `□适用 √不适用`：归一化为 `不适用`；
   - `chunker.py::boilerplate()`：识别并丢弃仅包含“不适用”“其他说明：无”及栏目名、不含任何数字的模板空段，以及短于 80 字的“资料来源：...”纯注释行。
3. **单元格断行清洗**（`tables.py::clean_cell`）：统一全角空格、去掉中文词内软换行，保留英文词间空格。

### 3.2 金融数值、单位、期间与科目标准化（`app/finance/normalize.py`）
1. **数值解析（`parse_number`）**：
   - 全角转半角（`_FULLWIDTH` 映射表）；
   - 空值过滤：`'-', '—', '–', '--', '/', 'N/A', '不适用', '无'` 返回 `None`；
   - **会计负数识别**：同时识别负号（`- / − / –`）与会计括号负数（如 `(1,234.56)` -> `-1234.56`）；
   - 识别尾随百分号 `%` 与金额单位后缀（`亿元/万元/千元/百万元/元`）。
2. **统一基准单位换算（`to_standard`）**：
   - 金额全部按 `UNIT_FACTORS` 换算为**元**存入 `value_std`（`千元: 1e3`、`万元: 1e4`、`百万元: 1e6`、`千万元: 1e7`、`亿元: 1e8`）；
   - 展示时 `format_amount()` 自动按量级格式化（`>=1e8` 显示亿元，`>=1e4` 显示万元），并保留原始表内字符串 `raw`。
3. **相对/绝对期间标准化（`parse_period`）**：
   - 识别绝对表头：`2025年`（`annual`）、`2025年上半年 / 1-6月`（`H1`）、`2025年第一季度 / Q1`（`Q1`）、`2025年1-9月`（`9M`）、`2025年12月31日 / 2025年末`（`end`）、`增减变动 / 同比`（`change`）；
   - 识别相对表头（`_relative_period`）：结合文档自身 `report_year` 与 `report_period`（年度/半年度/第一季度/第三季度），将“本报告期”“上年同期”“期末余额”“上年末”精确换算为绝对年份和期间；
   - **附注合并表头区分**：遇到 `期末余额/本期发生额` 合并列时，损益/现金流类科目（`_FLOW_ROW`：收入/成本/费用/利润/现金流等）自动取发生额期间，资产/负债/权益科目自动取期末余额期间。
4. **标准会计科目映射（`app/finance/metrics.yaml`）**：
   - `clean_metric_name()` 剥离序号前缀（`一、 / (1) / 其中： / 加： / 减：`）、星号脚注（`* / ※ / △`）及尾部括号单位；
   - 通过 `metrics.yaml` 同义词表将“营业总收入 / 主营业务收入”映射为标准科目 `营业收入`，“归属于母公司所有者的净利润 / 归属于上市公司股东的净利润”映射为 `归母净利润`。

### 3.3 元数据识别与结构化财务事实抽取（`metadata.py` + `facts.py`）
1. **文档元数据识别（`detect_metadata`）**：提取 `doc_type, company, short_name, stock_code, report_year, report_period, unit`，并记录 `type_source`（`keyword / model / manual`）与分类依据 `type_reason`。若短简报缺少公司全称，`_infer_known_company()` 自动用同知识库已有公司的简称/股票代码补齐，并将新公司名动态注入 `jieba` 词典。
2. **四类财报版式事实抽取（`app/finance/facts.py::extract_facts`）**：
   - **版式 1（期间在表头）**：主要会计数据表、三大财务报表；支持表体中途出现“2025年末”等子表头动态切换期间；
   - **版式 2（主体对比表）**：首列为公司名称（可比公司估值/营收对比表），每行按对应公司生成独立主体事实；
   - **版式 3（期间在首列，指标在表头）**：如历年分红情况表（`_transposed_facts`）；
   - **版式 4（分部/产品/地区表）**：首列为业务分部、列为指标，期间默认取文档报告期（`_segment_facts`）。
3. **关键金融防串数设计**：
   - **报表口径识别 `_detect_scope()`**：根据表题和章节路径打标 `consolidated`（合并报表）或 `parent`（母公司报表），渲染事实表时对母公司条目显式标注 `（母公司）`，并在 System Prompt 中约定默认优先合并口径、并存时明确对比口径；
   - **币种识别 `_detect_currency()`**：检测 `USD / HKD / EUR / JPY`，默认为 `CNY`，避免把美元报表数值直接当人民币汇总；
   - **多级表头二级派生列隔离（`_SUB_QUALIFIER`）**：识别 `2025年度/占比`、`2025年度/单价`、`2025年度/毛利率` 等二级列，把指标名拆成 `营业收入占比` 而非覆盖 `营业收入`，且百分比/单价列绝不继承整表的“万元”金额单位；
   - **合营/联营/子公司隔离（`_investee`）**：附注中子/联营企业的财务信息表不归属到母公司名下，防止附注子公司营收污染本公司营收。

---

## 4. 文档切分（自适应父子块 + 表格四态 + 规则热重切）

核心代码在 `app/index/chunker.py` 与 `app/index/chunk_rules.py`，默认配置在 `app/settings.py::DEFAULT_CONFIG['chunk']`。

### 4.1 5 种切分策略与自动路由
支持按文档类型独立配置切片规则（并可在 Web 端实时调参试切）：
- `section`（章节父子块，适用于年报/招股书/研报）
- `article`（条文级切分，适用于公司章程/风控制度/法律合同）
- `qa`（问答对保护切分，适用于交易所问询函回复/调研纪要）
- `whole`（整篇单块，适用于极短公告/通知）
- `auto`（根据文档内容特征自动判定）

### 4.2 关键防切碎算法细节
1. **章节级条文递进判定（`is_article_group`）**：
   - 只有当同一章节内“第 X 条”数量 `>= 2`、相邻条文序号呈 `1~3` 递进（将中文数字“第十五条”转为整数比较），且条文段落占比 `>= 25%` 或连续递进 `>= 3` 处时，才按条切分；
   - **解决痛点**：彻底避免普通招股书正文中零星引用《公司法》第 X 条时被误切碎。
2. **QA 问答体保护（`QUESTION` / `ANSWER` 正则）**：
   - 识别 `问： / 问1： / 【问题】 / 问题一、 / Q1：` 与 `答： / 【答】 / A1：`，始终以完整问答对为单位建父块；
   - 若单个答复过长需要拆成多个子块，`_question_head()` 自动在每个续段开头前置原问题摘要（最多 60 字），防止后续答复块丢失问题上下文。实测 7 份真实文档 **问答拆开率 = 0.0%**。
3. **父子块构建与 `embed_text` 语义增强**：
   - **父块（`sections` 表）**：按章节聚合成约 `parent_size = 2400` 字的大块，同时在 `blocks_json` 中记录每个原始 `Block` 在父块字符串内的精确 `[start, end]` 字符区间与页码坐标；
   - **子块（`chunks` 表）**：按中文句号/叹号/问号/分号（`_SENT`）切分并滑动聚合到 `child_size = 420` 字、`child_overlap = 80` 字；超长单句超过 `1.5 * child_size` 时才硬切；
   - **`embed_text` 上下文前缀增强**：送入 Embedding 模型的文本并非裸正文，而是拼接了 `doc_label(公司简称 + 年份 + 文档类型 + 《文件名》) + section_path + content`，让向量空间天然携带主体、年份与章节语义；
   - **`locs_json` 坐标溯源**：合并当前子块覆盖的所有原始 `Block` 的 `(page, bbox)` 去重列表，支持前端 PDF 精确高亮。
4. **表格四态表达**：
   - **整表块（`table`）**：字符数 `<= table_chunk_chars (1800)` 时完整保存；
   - **分段表块**：超过 1800 字的大表按行切分，**每段自动重复完整表头与单位**；
   - **行级子块（`table_row`）**：当 `table_row_chunks=True` 且行数 `<= 300` 时，逐行生成 `表题 + 表头: 单元格值` 的细粒度行块，极大提高单指标精确命中率；
   - **LLM 表格摘要块（`table_summary`）**：入库时用线程池（`table_summary_concurrency=4`）调 `fast_model` 为前 60 张核心表格（>=3 行）生成 2~3 句自然语言概述，弥合“自然语言提问 vs 纯数字表格”的语义鸿沟。
5. **基于 `blocks` 表的规则热重切（`pipeline.py::rechunk_document`）**：
   - 调整切分参数或更换策略后，直接从 SQLite `blocks` 表加载已解析好的版面块和表格摘要，**只重做切片、向量化与索引替换，完全无需重新解析 PDF / OCR / VLM**。

---

## 5. Query 改写与多轮槽位追踪

核心实现在 `app/rag/query.py`，采用 **“确定性规则状态机 + 轻量 LLM 结构化改写 + 确定性防漂移护栏”** 三层架构。

### 5.1 持久化多轮槽位状态机（`_last_confirmed_plan`）
- **状态存储**：每轮问答结束后，将最终确认的 `QueryPlan`（`companies, years, metrics, intent, needs_calc`）持久化到 `messages.meta_json`。
- **防污染跳过**：读取历史时自动跳过 `abstained == True`（返回 `NO_RESULT`）的失败轮次，避免上一轮没查到的无效上下文污染下一轮。
- **独立问题 vs 追问判定（`rule_plan`）**：
  - 若当前短问题同时自带**公司名 + 指标**（如“东风股份总资产情况”），判定为 `independent = True`（独立新问题），不继承上一轮公司与指标，防止串台；
  - 若命中指代/追问词（`_FOLLOW_UP`：那/那么/上一年/同期/呢/吗）、含否定排除词（`_NEGATE_SPAN`）、或短于 16 字且缺失公司名时，触发追问继承：`companies / metrics / years` 缺失维度自动从 `prev` 继承，相对年份（“上一年”“前一年”）以 `anchor_year = max(prev['years'])` 为锚点精确推算。

### 5.2 否定排除替换（`_NEGATE_SPAN`）
- 正则：`(?:不看|不用看|别看|不查|不要看|排除|去掉|除了)[^，。；,;！？?!]{1,24}`
- 例如第 5 轮追问：“不看宇树科技了，只看华友钴业 2025 年的”：
  - 规则层 `_match_companies(..., strip_negated=True)` 先剔除否定短语区间再匹配实体，直接提取出 `[华友钴业]` 而不会误匹配到被排除的 `宇树科技`；
  - LLM 融合阶段对 `companies / years / metrics` 执行**覆写（replace）而非盲目 `append`**，彻底解决多轮否定切换残留旧公司的问题。

### 5.3 结构化 LLM 改写与确定性防漂移护栏（`_is_safe_query`）
- 调用 `fast_model` 输出严格 JSON `QueryPlan`：`rewritten`（自包含完整改写句）、`sub_queries`（最多 3 个子问题，用于多公司对比或多维度拆解）、`companies`、`years`、`metrics`、`intent`（`numeric|compare|explain|summary|other`）。
- **防漂移护栏 `_is_safe_query()`（极重要）**：
  - 逐条检查 LLM 输出的 `rewritten` 与每个 `sub_queries`：
    1. **禁止捏造数字**：抽出的所有数字必须属于原问题数字 `allowed_nums` 或合法年份集合 `allowed_years`（目标年份及其同比上一年），拦截改写器凭空编造金额/比例；
    2. **禁止跨公司漂移**：若改写句中出现了不在 `plan.companies` 内的知识库其他公司名，立即拦截丢弃并记录 `guard_dropped += 1`；若 `rewritten` 被拦截则回退到确定性的 `rule_rewritten`。
- **原句保底**：`plan.queries()` 最多产出 4 条检索句；非追问场景下若原始问题未在列表中，保底追加原句防止改写偏离用户原词。

### 5.4 CRAG 初检 0 命中自动改写（`broaden_for_retry`）
- 当首轮检索同时满足 `not hits and not facts` 时（常见于口语化提问，如“去年挣了多少钱”未命中“归母净利润”），调用 `broaden_for_retry()` 用 `CRAG_PROMPT` 将原问改写为 2 条贴近正式财报/招股书表述的查询；
- 生成的 2 条查询**同样经过 `_is_safe_query()` 防漂移校验**，校验通过才发起 1 轮重检（最多 1 轮，防止死循环与延迟失控）。

---

## 6. 检索召回（多路混合 + 加权 RRF + 事实双通道 + 扩展）

核心实现在 `app/rag/retriever.py`、`app/index/vectorstore.py`、`app/index/bm25.py`。

### 6.1 检索范围快速路径（大库防超长 `IN` 列表）
- `_kb_scope(plan, kb_id)`：当按知识库检索且未手动指定少量文档时，**不把库里上万个 `doc_id` 展开成超长过滤列表**，而是直接下推 `{'kb_id': kb_id, 'enabled_only': True}` 走 Milvus Partition Key 与标量索引过滤；
- 若查询明确识别了具体公司名，则先按公司对应的 `doc_ids` 做精准范围召回；若精准范围无命中，再自动沿 `filter_chain` 回退到全库 `base_filter` 召回（防止元数据公司识别遗漏导致 0 命中）。

### 6.2 三路并行召回细节
1. **Dense 向量召回（`vector_top_k = 24`）**：
   - 使用配置的 Embedding（`text-embedding-v4` 1024 维 API，或本地 `Qwen3-Embedding` / `BGE` 模型）做查询向量化；
   - **高可用自动降级**：在 `rrf / rerank` 模式下，若远端 Embedding API 异常（如网络故障或账户欠费），捕获异常并自动切到 `recall_mode = 'bm25'`，确保问答服务不中断；
   - Milvus 执行 `COSINE` 相似度检索，带 `kb_id` 分区键和 `enabled == true` 过滤。
2. **磁盘持久化 BM25 召回（`bm25_top_k = 24`）**：
   - 底层为 SQLite `bm25_fts`（FTS5 `unicode61`）+ `bm25_meta` 联合查询；
   - 查询分词 = `tokenize(q) + _metric_terms(plan)`：除了对查询做 `jieba` + 金融词典分词，还会自动追加 `plan.metrics` 在 `metrics.yaml` 中的标准名与前 3 个别名词项，显著提升“利润”召回“归属于上市公司股东的净利润”的词法命中率；
   - `_fts_query()` 将词项安全包裹双引号并用 `OR` 连接（上限 40 词），避免特殊符号触发 FTS5 语法错。
3. **结构化财务事实直查通道（`lookup_facts`）**：
   - 当 `plan.metrics` 非空时，并行执行 SQL 直接查询 `facts` 表（按 `metric IN (...)`、`status='done' AND enabled=1`、以及 `kb_id / doc_ids / company / year` 过滤，上限 `facts_limit = 40`）；
   - 该通道独立于文本切片向量检索，直接把标准化数值表作为 `[N]` 号证据源提供给 LLM，在 7 份真实文档上事实表命中率达到 **87.0%**。

### 6.3 加权 RRF 融合算法（Weighted RRF）
传统 RRF 给所有改写查询相同权重，导致拆出 3 个子查询后主查询权重被稀释。我们在 `_recall()` 中改进为**主查询锚定加权 RRF**：
- 主改写查询（`idx == 0`）权重 $w_0 = 1.0$；
- 其余 $n_{\text{sub}}$ 条子查询/原句共享归一化权重 $w_i = \frac{0.6}{n_{\text{sub}}}$；
- 对每条查询的 Dense 列表与 BM25 列表，累加融合分（默认 $k = 60$）：
  $$\text{RRF}(c) = \sum_{q_i} \sum_{r \in \{\text{vec}, \text{bm25}\}} \frac{w_i}{60 + \text{rank}_{q_i, r}(c)}$$
- 同时记录 `via[cid]`（标记命中渠道 `vector` / `bm25`）供前端与评测追踪。

### 6.4 多公司对比配额平衡 + 子块到父块动态窗口展开
1. **多公司候选配额平衡（`len(groups) >= 2`）**：
   - 对比类问题（如“对比长鑫科技和宇树科技 2025 年营收”）如果全局混排，页数多、切片多的公司很容易刷满 Top-32 候选或 Top-8 终选；
   - 我们在召回阶段对每家公司独立召回 `per = max(4, rerank_candidates // len(groups))` 条，并用 `itertools.zip_longest` 轮流交错拼装候选集；在重排终选 `_select()` 中同样为每家公司预留 `quota = max(1, final_top_k // len(groups))` 个保底名额并交替排列，防止上下文预算被一家公司吃光。
2. **同一父块限流**：`_select()` 限制同一 `parent_id` 最多入选 `max_children_per_parent = 2` 个子块，避免相邻重复切片浪费 8 个位置。
3. **子块 → 父块上下文动态展开（`_expand`）**：
   - 总上下文预算 `context_chars = 14000` 字，默认父块窗口 `parent_window_chars = 2400` 字；
   - 表格父块直接给整表（截断上限 6000 字）且同一父块只展开一次（`whole_used` 去重）；
   - 短章节父块（`<= 1.3 * window`）整章给出；
   - 长章节父块通过 `_locate_in_parent()` 定位命中的子块在父块中的字符位置 `pos`，以 `pos` 为中心向前后对称截取 `window` 字完整语境，并用 `_context_locs()` 将展开区间涉及的额外原始块页码坐标同步记录到 `context_locs`。

---

## 7. 重排（Cross-Encoder 精排 + 协议自适应 + 词法降级）

核心实现在 `app/llm.py::DashScopeReranker`、`LexicalReranker` 及 `app/rag/retriever.py::retrieve()`。

1. **候选集构造与截断**：
   - 从加权 RRF 融合结果取 Top `rerank_candidates = 32` 条候选，强一致回查 SQLite 确认 `status='done' AND enabled=1`；
   - 将每条候选格式化为 `f'{section_path}\n{content}'[:1800]`（注入章节路径大幅提升精排对口径与章节主题的判别力），与 `plan.rewritten` 组成 `(query, doc)` 对送入 Cross-Encoder。
2. **多网关协议自动探测与缓存（`FINRAG_RERANK_STYLE=auto`）**：
   - 兼容两种主流 Rerank API 协议：
     - **DashScope 原生嵌套格式**：`{"input": {"query": ..., "documents": [...]}, "parameters": {"top_n": n}}`；
     - **OpenAI / Cohere / Jina / vLLM 平铺格式**：`{"query": ..., "documents": [...], "top_n": n}`；
   - `auto` 模式下首次遇 `400/422` 自动切换另一种格式并缓存到 `self._style`，后续请求零额外重试开销。
3. **阈值过滤与排序**：
   - 按 `(-rerank_score, -rrf_score)` 排序；
   - 使用商用 Cross-Encoder 时，过滤掉 `rerank < rerank_threshold (0.08)` 的低相关噪声块，从源头减少把无关文档送进 LLM 诱发幻觉或强答的概率。
4. **本地词法重排兜底（`LexicalReranker`）**：
   - 离线模式或远端 Rerank 异常时自动降级，结合查询词覆盖率（权重 0.6）、字符 Bigram 重合度（权重 0.4）与长文对数长度惩罚：
     $$\text{score} = (0.6 \cdot \text{term\_cover} + 0.4 \cdot \text{bigram\_cover}) \times \frac{1}{1 + \ln(1 + \max(0, L - 1500)/1500)}$$
5. **实测精排收益**：在 7 份真实文档 25 题检索消融上，Rerank 将 `NDCG@8` 从 `bm25 (0.6430)` / `rrf (0.7635)` / `vector (0.7890)` 进一步提升至 **`0.8051`**（相对 RRF 净增 `+0.0416`）。

---

## 8. 答案生成（约束 Prompt + 上下文组装 + 流式协议 + 溯源）

核心实现在 `app/rag/service.py` 与 `app/llm.py`。

### 8.1 金融级 System Prompt 8 条硬约束
1. **严格引用标注**：每个事实/数字后必须标注 `[编号]`，且只能使用给出的资料编号；
2. **期间、单位与原值并列**：数值必须注明期间和单位，换算单位时同时给原值（如 `385,674.23 万元（约 38.57 亿元）`）；
3. **计算强制走工具**：增长率、差额、合计、占比、CAGR 必须调 `calculate` 工具，禁止心算并注明“经计算”；
4. **长文档按需翻目录**：宏观总结/风险排查/跨章节核查覆盖不全时调用 `get_doc_toc` + `read_section`；
5. **无证据明确拒答**：资料未覆盖时必须回答“根据现有资料无法确定”并说明缺失项，严禁编造或常识补全；
6. **口径冲突与优先级**：合并报表与母公司报表并存时指出口径差异并分别标注出处，默认优先合并报表口径；
7. **结构化表达**：先给结论再列依据，多期或多主体对比优先 Markdown 表格；
8. **合规边界**：不提供投资建议。

### 8.2 参考资料 `[1..N]` 标准化组装
- 每个文本/表格/图片证据源统一加注元数据头：
  `[n] 来源：《文件名》｜第X-Y页｜章节路径｜正文/表格/图片`
- 命中结构化 `facts` 时追加为最后一个资料 `[N]`：
  `[N] 来源：指标事实表（从文档表格中结构化抽取，金额已统一换算为元）`，渲染为含 `公司 | 指标 | 原始科目(含母公司标注) | 期间 | 数值(含外币标注) | 出处 | 所在表格` 的 Markdown 表格。
- 历史对话注入最近 `history_turns = 3` 轮（单条截断 1200 字），生成参数固定低温 `temperature = 0.1`、`max_tokens = 2048` 压低随机性。

### 8.3 流式通信协议与推理模型适配
- **多厂商禁用思考参数自动兼容（`app/llm.py::_chat_body`）**：针对 DeepSeek/Qwen/OpenAI 网关差异，关闭思考模式时同时兼容 `enable_thinking`、`thinking`、`chat_template_kwargs`，若某网关报 400 不认识其中某个键则自动剔除重试；同时流式内置 `_ThinkFilter` 状态机清洗 `<think>...</think>` 残留标签。
- **SSE 事件流协议（`ChatService.stream`）**：
  - `session`：会话 ID
  - `status`：阶段进度（分析问题 → 检索资料 → [换词重检资料] → 生成回答 → [自动复核修正]）
  - `plan`：结构化查询计划（前端可透视槽位）
  - `sources`：完整引用源数组（含 `chunk_id, filename, page_start/end, locs, context_locs, html, asset`，点击 `[n]` 前端直接定位 PDF 对应页并绘制 BBox 高亮框）
  - `tool`：计算器或长文档阅读工具的调用入参与精确返回值
  - `delta`：增量生成正文
  - `replace`：后置 Self-Correction 生效时整体无缝替换正文
  - `verify`：确定性数字与引用校验报告
  - `done`：持久化 `message_id`

---

## 9. Agent 编排（Tool Calling 循环 + 沙箱计算器 + 长文档工具）

`finrag-agent` 采用 **受控有界 ReAct / Function Calling 编排**（非无上限自由 Agent，保证金融问答低延迟与高确定性），核心位于 `service.py::_generate()`、`calculator.py`、`doc_tools.py`。

### 9.1 多轮工具调用循环
- 最多允许 `max_tool_rounds = 3` 轮工具调用；在第 `max_tool_rounds` 轮时主动传 `tools = None` 强制模型收口产出最终回答，绝不陷入死循环。
- 暴露给模型的 3 个核心工具：`calculate`、`get_doc_toc`、`read_section`。

### 9.2 AST 白名单安全计算器（`app/rag/calculator.py`）
- **为什么不用 `eval`**：防范 LLM 注入任意 Python 代码。
- **实现原理**：
  1. `_prepare(expr)`：全角转半角，`× -> *`，`÷ -> /`，`^ -> **`，去掉千分位逗号（`(?<=\d),(?=\d{3}(?:\D|$))`），将 `15.2%` 转为 `(15.2/100)`；
  2. 长度上限 `500` 字符，调用 `ast.parse(prepared, mode='eval')` 解析语法树；
  3. `_eval(node)` 递归遍历 AST，**仅白名单放行** `ast.Constant(int/float)`、6 种二元运算（`+ - * / ** %`，且限制 `abs(指数) <= 100` 防内存爆炸）、一元正负号、以及 11 个白名单数学/金融函数（`growth`, `cagr`, `ratio`, `sum`, `avg`, `round`, `abs`, `min`, `max`, `sqrt`, `log`）；
  4. 除零、`NaN`、`Inf` 抛出受控 `CalcError` 回传给模型纠错。
- **`needs_calc` 强约束提醒**：当 Query 规划判定 `plan.needs_calc == True` 时，在 `_messages()` 末尾追加显式强约束指令，压制 `deepseek-flash` 等快模型跳过工具直接心算。
- 所有计算器结果 `value` 自动记入 `calc` 列表，并流入后续 `verify_answer()` 的可信数值池。

### 9.3 Agentic 长文档主动浏览工具（`app/rag/doc_tools.py`）
- **解决痛点**：面对“华电新能源净利润下滑的主要原因有哪些？”或“全面排查招股书关联交易与风险因素”这类跨页宏观问题，Top-8 固定切片往往覆盖不全。
- **两步式主动探索**：
  1. `get_doc_toc(doc_id, keyword)`：查询当前范围内文档的 `sections` 目录列表（`section_id, kind, section_path, page_start/end, chars`，单次上限 60 条）；
  2. `read_section(section_id, max_chars=4000)`：按 `section_id` 通读完整章节正文或整张大表（最高 6000 字）；返回正文同时注入 `extra_texts`，让后续核验器认出模型从完整章节中新读到的数字，不误报幻觉。
- **严格多租户/文档权限隔离**：两个工具的所有 SQL 均强制拼接 `status='done' AND enabled=1`、`kb_id=?` 与 `doc_ids` 白名单校验，杜绝越权读取未启用或跨库文档。

---

## 10. 模型拒答（防无证据强答 + 降误拒答 + 判定校准）

拒答治理是一对矛盾优化：**既要把“无证据强答率”压到 0%，又要尽量降低“有证据却误拒”**。

### 10.1 防漏拒防线（保住 0.0% 无证据强答率）
1. **0 命中硬熔断（`service.py`）**：当检索切片 `hits` 与结构化事实 `facts` 均为空（且 CRAG 补检后仍为空）时，`sources` 为空，**直接返回固定文案 `NO_RESULT`，根本不调用 LLM**，从物理上彻底断绝模型靠预训练知识瞎编。
2. **Cross-Encoder 低分过滤**：`rerank < 0.08` 的弱相关片段直接剔除；对知识库外公司（如“宁德时代”）或虚构业务（如“宇树火星探测机器人”），弱相关切片被过滤后直接触发 0 命中熔断或证据边界拒答。
3. **System Prompt 证据边界硬指令**：明文规定未覆盖信息必须回答“根据现有资料无法确定”并指出缺失维度（例如 2028 年未来财报数据）。

### 10.2 降误拒防线（解决“库里有但找不到/看不全”）
1. **双通道互补**：非结构化混合检索（Dense + BM25 + RRF + Rerank）+ 结构化 `facts` 事实表直查；
2. **CRAG 1 轮换词补检**：首轮 0 命中时，调用 `broaden_for_retry()` 把口语问法转为正式财报术语再捞 1 轮；
3. **多轮槽位状态机**：连续追问不丢公司、年份、指标主语，避免追问变成无主语短句查不到文档；
4. **Agentic 长文档目录补读**：遇到局部切片截断的总结/归因题，模型可主动查目录读全文，不再因切片不全被迫拒答。

### 10.3 拒答判定校准（`pipeline_eval.py::_is_abstained`）
- 早期用全文正则匹配“未提及/没有相关”会出现误判：模型完整准确地回答了净利润下滑的 4 大原因，仅在文末附注一句“资料未提及具体分省份明细”，结果被错判成“误拒答”。
- **修复方案**：`_is_abstained(answer)` 仅在命中 `NO_RESULT` 或回答**开篇主结论（前 160 字）**匹配 `_ABSTAIN_RE` 时判定为拒答，准确反映真实拒答行为。

---

## 11. 幻觉治理（确定性核验器 + `[n]` 引用绑定 + Self-Correction 闭环）

纯靠 Prompt 约束无法根治金融数值幻觉，本项目构建了 **“事前保真 → 事中工具/护栏 → 事后确定性核验 + 1 轮自动修正”** 四道防线。

### 11.1 事前与事中防线回顾
- **事前**：跨页续表合并、多级表头“金额/占比”隔离、`scope/currency` 显式建模、多公司检索配额平衡；
- **事中**：查询改写 `_is_safe_query()` 防捏造数字与跨公司漂移、AST 计算器 + `needs_calc` 强约束防心算误差。

### 11.2 事后确定性数字与 `[n]` 引用绑定核验器（`app/rag/verifier.py`）
`verify_answer(answer, source_texts, calc_values, extra_texts)` 逐行/逐句解析模型输出并执行 5 项精细规则：
1. **智能噪音跳过（`_skip`）**：自动忽略 `[n]` 引用标号本身、4 位年份（1900~2100）、序号/量词后缀（年/月/日/季/节/项/家/名/次/条/页/号）以及 `<10` 的无单位纯整数。
2. **四舍五入容差与跨量级换算（`_matches_pool`）**：
   - 按答案数字的小数位数动态计算舍入容差 $\text{tol} = 0.5 \times 10^{-d} + 10^{-9}$（如 `38.57 亿元` 容差为 `0.005 亿元`）；
   - 带金额单位的数值统一换算为元，既匹配原文带单位金额，也匹配原文纯数字乘以 `(1, 1e3, 1e4, 1e6, 1e8)` 各级表头单位（解决表内写 `385,674.23`、表头写 `单位：万元`、答案写 `38.57 亿元` 的跨单位核验）。
3. **中文下降语义符号映射（`_DECLINE_PREFIX`）**：
   - 若答案数字前 16 字内出现“下降/减少/下滑/降幅/亏损/净流出/同比下降”等词（如 `同比下降 38.47%`），除正值 `38.47` 外自动生成负值候选 `-38.47` 去匹配原文财报里的 `-38.47%`，消除合法表达的误报。
4. **Markdown 表格表头单位继承（`_segments` + `_TABLE_UNIT_RE`）**：
   - 解析答案中的 Markdown 表格时，若表头声明了金额单位（如 `| 项目 | 金额（元） | 折合亿元 |`），后续数据行的裸数字单元格（如 `41.55`）自动按表头声明的单位换算并与原文 `4,154,825,193.75 元` 核验。
5. **`[n]` 级精确来源绑定与跨来源引用错位检测**：
   - 提取当前句/行内的所有有效引用编号 `cited = [n1, n2, ...]`；
   - **仅在该句引用的 `[n]` 对应来源块中核验该句的数字**（而非混在整个 Prompt 全局上下文里蒙混过关）；
   - 若数字在标注的 `[n]` 里找不到，再扫描其余未引用来源 `[m]`：一旦在其他来源找到，立刻精准记录为 **跨来源引用错位** `citation_mismatches: [{'raw': ..., 'cited': [4], 'found_in': [1]}]`。
   - 同时由 `check_citations()` 检查是否存在越界引用（`invalid_citations`）。

### 11.3 有界 1 轮 Self-Correction 自动修正闭环（`service.py::_self_correct`）
- **触发条件**：`unverified`、`citation_mismatches` 或 `invalid_citations` 任一非空且模型在线。
- **修正过程**：
  1. 将原回答与结构化错因清单（明确指出哪个数字错标了 `[4]` 实际在 `[1]`、哪些未核验数字疑似心算需重调 `calculate`）反馈给 LLM；
  2. 允许模型在修正轮中调用 `calculate` 工具重新精确计算（最多 1 轮工具 + 1 次最终输出）；
- **严格防退化门控（关键工程纪律）**：
  - 对修正稿重新执行 `verify_answer()` + `check_citations()`；
  - 定义总错误分 $\text{score} = |\text{unverified}| + |\text{citation\_mismatches}| + |\text{invalid\_citations}|$；
  - **仅当 $\text{after\_score} < \text{before\_score}$ 时才采纳修正稿**，发出 SSE `replace` 事件无缝刷新前端显示并置 `self_corrected = True`（前端角标展示“已自动校验修正”）；若未变好则保留原稿，绝不越改越差。

---

## 12. 答案评估与 6 层全链路评测体系

源码位于 `app/eval/metrics.py`、`app/eval/pipeline_eval.py`、`scripts/eval_full.py`。

### 12.1 评测数据格式（`samples/real_eval_suite.yaml`）
三段式 YAML 结构，分别驱动 6 个阶段的自动评测：
1. `ingest_facts`（11 条）：标注 `(doc, metric, year, period_kind, value_std, unit, [scope])`，验证入库抽取准确度（相对误差 `<= 0.5%` 判命中）；
2. `query_cases`（8 条）：含连续 5 轮真实追问与否定切换，标注 `expected: {companies, years, metrics, intent}`；
3. `qa_cases`（29 条）：含 `conversation_id`（串联多轮会话）、`doc`（标准目标文档）、`all / any`（关键事实真值）、`expect_calc`（是否必须触发计算器）、`should_abstain`（是否必须拒答）。

### 12.2 6 层评测指标与精确计算公式
1. **Stage 1（入库与切片体检）**：跨页续表合并数、切片超长率/过短率/问答拆开率（复用 `chunk_rules_api.flag_all`）、事实召回率、单位准确率、口径准确率。
2. **Stage 2（Query 理解与多轮槽位）**：公司/年份/指标/意图单槽准确率、**整句全槽位联合准确率 JGA**（全部预期槽位同时匹配才记 1）、多轮追问准确率、防漂移护栏拦截数、改写 P50/P95 延迟。
3. **Stage 3（检索与精排 4 模式消融）**：同集运行 `bm25 / vector / rrf / rerank`：
   - $\text{Hit@K} = \mathbb{I}(\exists i \le K, g_i > 0)$
   - $\text{MRR@K} = \frac{1}{\text{rank}_{\text{first}}}$
   - 分级相关性 $\text{NDCG@K} = \frac{\sum_{i=1}^{K} \frac{2^{g_i} - 1}{\log_2(i+1)}}{\text{IDCG@K}}$（其中文档+事实全中给更高相关等级 $g_i$）
   - 事实表命中率、各模式延迟 P50/P95 及 `rerank vs rrf`、`rrf vs vector` 净增益。
4. **Stage 4（生成、工具、引用与幻觉）**：
   - 答案正确率、关键事实覆盖率（`fact_coverage`）、基于金融分词的 `token_f1`；
   - 计算器工具准确率（`expect_calc=true` 题中实际调用 `calculate` 且无报错的比例）；
   - **数字核验清洁率**（`unverified == []` 的题占比）、引用精确率、无效引用率、**跨来源引用错位率**、Self-Correction 修正次数；
   - **LLM-as-a-Judge（1~5 分盲审）**：由 `JUDGE_PROMPT` 仅依据参考资料对回答打分：`faithfulness`（忠实度）、`relevance`（相关性）、`completeness`（完整性）。
5. **Stage 5（拒答校准与多轮端到端）**：基于混淆矩阵 `(TP, FP, FN, TN)` 计算拒答 `accuracy / precision / recall / f1`、**误拒率** $\frac{FP}{FP+TN}$、**无证据强答率** $\frac{FN}{FN+TP}$、单轮与整段多轮会话成功率。
6. **Stage 6（分阶段延迟）**：改写、检索、生成、端到端全链路 P50 / P95 延迟统计。

### 12.3 7 份真实金融文档实测基线汇总（`eval_real_report.md`）

| 阶段 | 核心指标 | 实测基线 | 说明 |
|---|---|---:|---|
| **入库与切片** | 跨页续表合并 / 问答拆开率 / 事实召回 / 单位准确 | 334 张 / `0.0%` / `100.0%` / `100.0%` | 7 文档 1,680 页 → 13,259 切片 / 19,900 事实 |
| **Query 理解** | 单槽准确 / **JGA** / 多轮追问准确 | `100.0%` / **`100.0%`** / `100.0%` | P50 `604 ms` |
| **检索消融** | `bm25` → `rrf` → `vector` → **`rerank`** `NDCG@8` | `0.6430` → `0.7635` → `0.7890` → **`0.8051`** | 四模式 Hit@1 均 `100%` / MRR@8 `1.0000`；事实表命中 `87.0%` |
| **端到端生成** | 答案正确率 / 事实覆盖率 / Judge (忠实/相关/完整) | `100.0%` / `100.0%` / `4.55 / 4.93 / 4.72` | 29/29 题核心结论准确；端到端 P50 `2.87s` / P95 `4.04s` |
| **拒答校准** | 拒答 Recall / **无证据强答率** / 误拒率 / 准确率 | **`100.0%`** / **`0.0%`** / `4.0%` / `96.5%` | 4 道越界拒答题全部拒答，无胡编 |
| **幻觉基线 → 驱动优化** | 跨来源引用错位率 / 数字核验清洁率 / 计算器准确 | `3.5%` / `65.5%` / `50.0%` | 失败样本清单直接驱动本轮落地：下降符号对齐 + 表头单位继承 + `needs_calc` 约束 + CRAG + 1 轮 Self-Correction（回归单测 **30/30 通过**） |

---

## 13. 负样本挖掘与模型微调（现状与工程演进设计）

> **面试坦诚原则**：当前 `finrag-agent` 代码**尚未包含**离线难负样本挖掘与模型训练脚本，原因在于当前语料规模 + 商用模型配合工程优化已做到 `Hit@1=100% / NDCG@8=0.8051`，现阶段盲目微调 ROI 低。但针对几十 GB 私有化部署场景，我们已有清晰的落地演进方案：

### 13.1 为什么金融召回特别需要难负样本（Hard Negatives）？
通用双塔 Embedding 用 In-Batch 随机负样本训练，能区分“营收 vs 体育新闻”，但面对金融高相似度硬负样本极易混淆：
1. **同公司错年份**：2024 年归母净利润 vs 2025 年归母净利润；
2. **同公司错口径**：母公司报表 / 扣非归母净利润 vs 合并报表归母净利润；
3. **同指标错公司**：宇树科技 2025 营收 vs 长鑫科技 2025 营收；
4. **同表格错列**：同比变动率/占比列 vs 金额列。

### 13.2 四步落地闭环设计
1. **三路难负样本挖掘**：
   - **检索差集挖掘**：用现有检索器跑 Top-50，剔除正样本后取 `Rank 5~50` 高分干扰块；
   - **金融结构化定向合成**：利用 SQLite 已有 `facts` / `chunks` 元数据 `(company, year, metric, scope)`，定向构造上述 4 类精准毒丸硬负样本；
   - **线上 Bad Case 数据飞轮**：直接抽取 `verify_answer()` 日志里引发 `citation_mismatches` 的错引块和用户纠错追问作为高价值硬负样本。
2. **假负样本去噪（False Negative Denoising，关键避坑）**：
   - 财报摘要页与财务附注页可能都含正确答案，若误将后者标成负样本会破坏表征；
   - 采取 **Margin 过滤**（`score(neg) < score(pos) - 0.15`）+ **Cross-Encoder / LLM 复核**，剔除相关性分 `> 0.8` 的疑似正样本。
3. **模型微调与知识蒸馏**：
   - **双塔对比学习（InfoNCE + LoRA + MRL）**：在开源底座（`BGE-M3` / `Qwen3-Embedding`）上，每条 Query 搭配 `1 正 + 7~15 去噪硬负样本 + In-Batch Negatives` 训练：
     $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(q, d^+) / \tau)}{\exp(\text{sim}(q, d^+) / \tau) + \sum_{j} \exp(\text{sim}(q, d_j^-) / \tau)}$$
     叠加 Matryoshka Loss（MRL）支持按需无损降维（1024 → 512 维）省内存；
   - **Reranker → Embedding 软标签蒸馏（ROI 最高）**：用强 Cross-Encoder 对 `(q, Top-50)` 输出连续相关性分布，用 **KL Divergence / MarginMSE Loss** 蒸馏给 Embedding 双塔，天然缓解假负样本问题，并把精排级口径判别力前移到毫秒级粗排；
   - **Reranker 精排微调**：用 Listwise Loss 压低错年份/错口径片段的 Top-3 排序。
4. **上线门禁与零停机切换**：
   - 新模型必须过 `scripts/eval_full.py` 离线回归 + 未见公司 Hold-out 留出集，确认 `Recall@20 / NDCG@8` 净提升且无过拟合退化；
   - 利用 `MilvusStore` 按 `chunks_{signature}` 命名隔离集合的机制双写建索引、灰度切流。

---

## 14. 工程底座与几十 GB 知识库扩展设计

1. **数十 GB 文档（约 300 万~800 万切片）架构适配**：
   - **向量库**：无缝切换至 `Milvus Standalone / Distributed`（`MILVUS_URI=http://...`），启用 `kb_id` 64 分区 Partition Key + `doc_id` 标量倒排索引 + `enabled` 布尔过滤 + 无客户端大锁并发；
   - **内存与索引权衡**（已在 `vectorstore.py::INDEX_DEFAULTS` 完整支持）：
     - 内存充足：`HNSW (M=16, efConstruction=200, ef=128)`；
     - 内存紧张：`IVF_SQ8 (nlist=4096, nprobe=64)`（压缩约 4 倍内存）或 `DISKANN (search_list=100)`（SSD 图索引）；
     - 变更索引类型支持 `POST /api/admin/vector-index/rebuild` 原地重建，免重跑 Embedding。
   - **全文检索**：当前 SQLite FTS5 已磁盘持久化零常驻内存；单机写入达瓶颈时可平滑迁移 Elasticsearch 或 Milvus 2.5 原生 BM25 Sparse Vector（单引擎统一 Dense + Sparse）。
2. **最终一致性与故障自愈**：
   - **移库/启停异步同步（`index_dirty`）**：文档移库或启停先秒级更新 SQLite，若向量库同步中断则置 `index_dirty=1`，后台线程及服务重启后自动补写对齐；
   - **大知识库异步删除（`deleting=1`）**：先置软删除标记立即对前端不可见，后台分批清理磁盘/向量/FTS5，防止大删库阻塞主线程；
   - **全链路多级降级**：MinerU 失败 → 内置 PDF 解析；VLM 扫描页失败 → 本地 OCR；远端 Embedding 失败 → 自动降级 BM25；远端 Rerank 失败 → 本地 `LexicalReranker`；LLM 调用失败 → `_offline_answer` 摘录式回答 + 离线自动算同比。
