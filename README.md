# 产品定位助手 — Python / Streamlit 版（任务三）

本目录为团队「产品定位助手（电商新品上线前卖点质检与决策交接台）」的 **Python + Streamlit** 实现版本，已支持**免 Key 预置演示模式**（可直接查看 Step 1/2/3 实测结果与 Tab 4 卖点质检交接台）和**实时外部大模型 API 批处理模式**（DeepSeek / Google Gemini / OpenAI 兼容接口）。

## 1. 目录结构

```text
python_app/
├── app.py                   # Streamlit 交互网页主入口
├── requirements.txt         # Python 依赖包列表
├── .streamlit/config.toml   # Streamlit Cloud 主题与上传配置
├── .env.example             # 外部大模型 API 本地配置模板
├── data/                    # 轻量级内置 Step 1/2/3 测试与对账数据集（约 4.4 MB）
├── src/
│   ├── specs.py             # 型号上限规则、枚举字典、内部规格库与竞品参数表
│   ├── llm_client.py        # 批处理 LLM 客户端（DeepSeek / Gemini / OpenAI 兼容 + 断点缓存）
│   ├── pipeline.py          # Python 确定性规则推导、去重统计与卖点评审表生成
│   └── evaluator.py         # 标准答案对账算分、混淆矩阵与错题排查模块
├── tests/test_rules.py      # 核心确定性规则与流水线单元测试
└── outputs/                 # Step 1/2/3 实测演示输出文件
```

## 2. 本地运行

```bash
cd python_app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

如需本地启用在线实时跑批，复制 `.env.example` 为 `.env` 填入 API Key，或直接在网页左侧边栏输入（切勿提交 `.env` 到仓库）。

## 3. 部署公网链接（Streamlit Community Cloud，完全免费）

1. 在 GitHub 新建一个仓库（例如 `product-positioning-assistant`），把打包好的纯净代码目录（不含 `.env`、`.venv/`、过程缓存 `checkpoint_*.jsonl`）全部上传到仓库根目录。
2. 打开 [https://share.streamlit.io](https://share.streamlit.io) 并用 GitHub 账号登录。
3. 点击 **Create app**（或 **Deploy an app**）：
   - **Repository**：选刚才的 GitHub 仓库
   - **Branch**：`main`
   - **Main file path**：`app.py`
4. 点击 **Deploy**，等待 1～2 分钟安装依赖，即可获得 `https://你的应用名.streamlit.app` 公网链接！
   - 老师/评委打开链接后，无需任何 API Key 即可直接在左侧切换 **Step 1 / Step 2 / Step 3** 浏览全套评测与 **Tab 4 卖点质检交接台**；
   - 若现场演示实时调用大模型，只需在网页左侧切到 **「🚀 实时 LLM API 在线批处理」** 并临时填入 API Key（密码框隐藏、不留存源码）即可运行。

## 4. 核心设计原则（为什么不能直接问原生 AI）

1. **AI 只做分批语义打标，Python 负责确定性规则**：不向模型暴露 `product_title` 避免标题误导；`is_16_inch_explicit` 与对照 `target_model` 上限的 `a/b/c` 判定完全由 Python 代码执行，消除张冠李戴。
2. **动态分批 + Pydantic 严格 Schema 校验**：避免上下文爆满与统计幻觉，按唯一 `review_id` 去重计数，格式违规数为 `0`。
3. **竞品缺失严标「未知」**：竞品未在公开资料写明的功能一律标记 `未知 (Unknown)`，杜绝 AI 脑补。
4. **人工审核留痕交接**：支持产品确认规格、市场勾选采纳/暂缓/否决并填写理由后导出交接表。
