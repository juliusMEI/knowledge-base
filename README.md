# Knowledge Base — 本地多知识库 RAG 检索系统

一份文档怎么进来、一次检索怎么出去、一个答案怎么生成——本项目把这条链路完整跑通，单机可用，无需任何云服务依赖即可运行核心功能。

## 特性

- **多知识库管理**：多个知识库相互隔离，统一入口检索与对话
- **混合检索**：BM25 关键词检索（jieba 分词）+ 向量语义检索（FAISS），支持降级——没有嵌入模型时纯 BM25 可用，没有 FAISS 时退化为 numpy 精确检索
- **真实溯源**：答案标注出处（文档、页码、片段），引用接地
- **文档摄入**：PDF 解析支持 [MinerU](https://mineru.net) 云端（高质量）与 pypdf 本地兜底，Markdown 直接导入
- **LLM 配置中心**：OpenAI 兼容协议，热加载、失败降级、熔断、配额控制；**不配置 LLM 也能用**——对话降级为"资料摘录 + 明确标注"
- **三层记忆**：工作记忆 / 过程记忆 / 稳定记忆
- **权限与审计**：token 登录鉴权（admin / 游客只读），写操作路由守卫
- **API Key 加密存储**（`cryptography`），缺失时明文存储并在界面告警
- **可插拔存储后端**：默认 SQLite，可切换 PostgreSQL（`src/core/backends/`）

## 技术栈

| 层 | 选型 |
|---|---|
| Web | Flask（60 个 HTTP 接口） |
| 检索 | jieba BM25 + FAISS / numpy 兜底 |
| 嵌入 | sentence-transformers（如 bge-m3），缺失时自动跳过 |
| 存储 | SQLite（默认）/ PostgreSQL（可选） |
| 解析 | MinerU 云端 / pypdf |
| LLM | requests + OpenAI 兼容协议（不依赖 openai SDK） |

## 快速开始

```bash
# 1. 安装依赖（建议 Python 3.10+）
python -m pip install -r requirements.txt

# 2. （可选）配置 MinerU token / LLM：复制模板并填写
cp .env.example .env

# 3. 启动
python app.py              # 或 run.bat / run.sh
# 默认 http://127.0.0.1:5000
```

启动后在 Web 界面新建知识库 → 上传文档（PDF / Markdown）→ 即可检索与对话。

### 运行测试

```bash
python -m pytest
```

### 环境自检

```bash
python scripts/doctor.py --full
```

## 项目结构

```
├── app.py               # 入口（应用工厂在 src/web/app.py）
├── config.py            # 全局配置，全部可被 KB_ 前缀环境变量覆盖
├── src/
│   ├── core/            # 数据库、鉴权、错误、日志、存储后端（sqlite/postgres）
│   ├── index/           # BM25 / 向量索引
│   ├── ingest/          # 文档摄入与解析
│   ├── llm/             # LLM 配置中心（热加载 / 降级 / 熔断）
│   ├── memory/          # 三层记忆
│   ├── service/         # 业务逻辑
│   ├── web/             # 路由与应用工厂
│   └── eval/            # 检索质量评测
├── scripts/             # 摄入、检索、评测、迁移、自检等 CLI 工具
├── templates/ static/   # Web 前端
├── tests/               # 单元测试
└── data/                # 运行期生成（不入库）
```

## 文档

| 文档 | 内容 |
|---|---|
| [学习须知](学习须知.md) | **从这里开始**。导读：主线、最小必要知识、动手路线（约 40 分钟读完） |
| [逻辑文档](逻辑文档.md) | 参考手册：现行架构设计、每个模块的职责与边界、为什么这么设计 |
| [操作文档](操作文档.md) | L2 功能详解：检索 + 生成 + 三层记忆 + 权限 |
| [任务分析文档](任务分析文档.md) | 需求分析与设计权衡（企业级扩展视角） |

## 环境变量

所有配置均可通过 `KB_` 前缀环境变量覆盖，常用项见 [.env.example](.env.example)。核心逻辑：路径统一、import 无副作用、缺依赖自动降级（不装 torch 也能检索，不配 LLM 也能对话）。

## 安全说明

- `.env`、`data/`（含数据库与 `.secret_key` 签名密钥）均已列入 `.gitignore`，请勿提交
- 密码使用 scrypt 哈希；API Key 使用对称加密存储

## License

[MIT](LICENSE)
