"""Streamlit Web Application for Product Positioning Assistant (Task 3)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.evaluator import evaluate_step1, evaluate_step2_or_step3
from src.llm_client import classify_reviews_with_llm, test_api_connection
from src.pipeline import (
    apply_step1_rules,
    apply_step2_or_step3_rules,
    build_positioning_review_table,
    compute_step1_summary,
    compute_step2_or_step3_summary,
    load_csv_utf8,
    load_tags_json,
)
from src.specs import (
    INTERNAL_PRODUCT_SPECS,
    STEP1_ABC_LABELS,
    STEP1_SIZE_NEEDS,
    STEP2_FIT_LABELS,
    STEP2_SIZE_NEEDS,
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
OUTPUTS_DIR = APP_DIR / "outputs"
DEFAULT_HYDROGEN_TAGS = OUTPUTS_DIR / "hydrogen_step1_raw_tags.json"

STAGE_FILE_MAP = {
    "step1": ("step1_laptop_size_200", "step1_reviews_200.csv", "step1_ground_truth_200.csv"),
    "step2": ("step2_expanded_laptop_pool", "step2_reviews_2000.csv", "step2_ground_truth_2000.csv"),
    "step3": ("step3_combined_2000", "step3_reviews_2000.csv", "step3_ground_truth_2000.csv"),
}

st.set_page_config(
    page_title="产品定位助手 · 卖点质检与决策交接台",
    page_icon="🎒",
    layout="wide",
)


def _resolve_dataset_file(step_folder: str, sub_folder: str, filename: str) -> Path:
    """Resolve dataset file from workspace ../datasets first, falling back to bundled ./data."""
    workspace_path = PROJECT_ROOT / "datasets" / step_folder / sub_folder / filename
    if workspace_path.exists():
        return workspace_path
    return APP_DIR / "data" / step_folder / sub_folder / filename


def _get_config_value(key: str, default: str = "") -> str:
    """Read config from environment (.env) first, then Streamlit Cloud secrets."""
    env_val = os.getenv(key, "")
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key, default)
        return str(secret_val) if secret_val is not None else default
    except Exception:
        return default


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _status_badge(val: str) -> str:
    if val == "规格支持":
        return "background-color: #dcfce7; color: #166534; font-weight: 600;"
    if val == "与规格冲突":
        return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
    if val == "证据不足":
        return "background-color: #fef9c3; color: #854d0e; font-weight: 600;"
    return ""


def _load_precomputed_stage(stage: str, prefer_hydrogen: bool = False) -> tuple[Optional[pd.DataFrame], str]:
    """Load precomputed prediction CSV for the given stage if available."""
    if stage == "step1" and prefer_hydrogen and (OUTPUTS_DIR / "step1_predictions_200.csv").exists():
        return (
            load_csv_utf8(OUTPUTS_DIR / "step1_predictions_200.csv"),
            "Hydrogen 子代理离线语义打标 + Python 规则引擎（Step 1）",
        )
    live_path = OUTPUTS_DIR / f"{stage}_predictions_live.csv"
    if live_path.exists():
        return (
            load_csv_utf8(live_path),
            f"DeepSeek API 实测预置结果 + Python 规则引擎（{stage.upper()}）",
        )
    if stage == "step1" and (OUTPUTS_DIR / "step1_predictions_200.csv").exists():
        return (
            load_csv_utf8(OUTPUTS_DIR / "step1_predictions_200.csv"),
            "Hydrogen 子代理离线语义打标 + Python 规则引擎（Step 1）",
        )
    return None, ""


def _render_sidebar() -> Dict[str, Any]:
    load_dotenv(APP_DIR / ".env", override=True)

    env_provider = _get_config_value("LLM_PROVIDER", "openai_compatible")
    env_key = _get_config_value("LLM_API_KEY", "")
    env_model = _get_config_value("LLM_MODEL", "")
    env_base_url = _get_config_value("LLM_BASE_URL", "")

    st.sidebar.header("⚙️ 运行配置")
    mode = st.sidebar.radio(
        "推理运行模式",
        options=[
            "📦 预置实测结果演示（免 Key 查看 Step 1/2/3）",
            "🚀 实时 LLM API 在线批处理",
        ],
        index=1 if env_key.strip() else 0,
        help="免 Key 演示模式可直接浏览已跑完的 Step 1/2/3 实测产物与卖点交接台；在线模式支持填入 API Key 对新文件实时运行。",
    )

    stage = st.sidebar.selectbox(
        "评测任务阶段",
        options=["step1", "step2", "step3"],
        index=0,
        format_func=lambda x: {
            "step1": "Step 1（200 条 · 电脑尺寸 a/b/c 三分类）",
            "step2": "Step 2（2,000 条 · 真实市场 4 列）",
            "step3": "Step 3（2,000 条 · 尺寸 + 7 大特征 11 列）",
        }[x],
    )

    demo_variant = "deepseek"
    if mode.startswith("📦") and stage == "step1":
        demo_variant = st.sidebar.radio(
            "Step 1 演示数据来源",
            options=["deepseek", "hydrogen"],
            index=0,
            format_func=lambda x: (
                "DeepSeek 实测版本（99.0% 准确率）"
                if x == "deepseek"
                else "Hydrogen 离线基准版本（97.5% 准确率）"
            ),
        )

    if env_provider == "gemini":
        default_preset_idx = 1
    elif "deepseek" in (env_base_url + env_model).lower() or env_provider == "openai_compatible":
        default_preset_idx = 0
    else:
        default_preset_idx = 2

    provider = "openai_compatible"
    api_key = env_key
    model_name = "deepseek-chat"
    base_url = "https://api.deepseek.com"
    batch_size = 20
    batch_chars = 14000

    if mode.startswith("🚀"):
        st.sidebar.subheader("🔑 外部大模型 API 设置")
        preset = st.sidebar.selectbox(
            "API 服务商",
            options=["deepseek", "gemini", "openai_other"],
            index=default_preset_idx,
            format_func=lambda x: {
                "deepseek": "DeepSeek 官方 API（国内直连推荐）",
                "gemini": "Google Gemini API",
                "openai_other": "OpenAI / 其他兼容接口",
            }[x],
        )

        preset_defaults = {
            "deepseek": ("openai_compatible", "deepseek-chat", "https://api.deepseek.com"),
            "gemini": ("gemini", "gemini-2.5-flash", ""),
            "openai_other": ("openai_compatible", "gpt-4o-mini", ""),
        }
        provider, p_model, p_base = preset_defaults[preset]

        api_key = st.sidebar.text_input(
            "API Key（仅在当前会话使用，不会写入源码）",
            value=env_key,
            type="password",
            key="sidebar_api_key",
        )
        init_model = (
            env_model
            if (
                env_model
                and (
                    (preset == "deepseek" and "deepseek" in env_model.lower())
                    or (preset == "gemini" and "gemini" in env_model.lower())
                    or preset == "openai_other"
                )
            )
            else p_model
        )
        model_name = st.sidebar.text_input(
            "模型名称",
            value=init_model,
            key=f"model_input_{preset}",
        )
        if provider == "openai_compatible":
            init_base = env_base_url if (preset == "openai_other" and env_base_url) else p_base
            base_url = st.sidebar.text_input(
                "Base URL（OpenAI 留空）",
                value=init_base,
                key=f"base_url_input_{preset}",
            )
        else:
            base_url = ""

        if st.sidebar.button("🔌 测试 API 连通性"):
            try:
                reply = test_api_connection(
                    provider=provider,
                    api_key=api_key,
                    model=model_name,
                    base_url=base_url,
                )
                st.sidebar.success(f"连接成功！返回：{reply[:80]}")
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"连接失败：{exc}")

        batch_size = st.sidebar.slider("每批最大条数", min_value=5, max_value=40, value=20, step=5)
        batch_chars = st.sidebar.slider(
            "每批最大字符数", min_value=4000, max_value=24000, value=14000, step=2000
        )

    st.sidebar.divider()
    st.sidebar.subheader("📂 输入数据选择")
    uploaded_file = st.sidebar.file_uploader(
        "上传待分析评论 CSV（留空则使用内置数据集）", type=["csv"]
    )

    return {
        "mode": mode,
        "stage": stage,
        "demo_variant": demo_variant,
        "provider": provider,
        "api_key": api_key,
        "model_name": model_name,
        "base_url": base_url,
        "batch_size": batch_size,
        "batch_chars": batch_chars,
        "uploaded_file": uploaded_file,
    }


def _load_input_df(cfg: Dict[str, Any]) -> Optional[pd.DataFrame]:
    if cfg["uploaded_file"] is not None:
        return pd.read_csv(cfg["uploaded_file"], dtype=str, keep_default_na=False)
    step_folder, input_filename, _ = STAGE_FILE_MAP[cfg["stage"]]
    path = _resolve_dataset_file(step_folder, "inputs_for_devs", input_filename)
    if not path.exists():
        st.error(f"找不到默认输入文件：{path}")
        return None
    return load_csv_utf8(path)


def _render_evidence_table(pred_df: pd.DataFrame, pred_stage: str) -> None:
    st.subheader("🔍 买家原话证据链溯源")
    tags_map = st.session_state.get("tags_by_id", {})
    view_df = pred_df.copy()
    view_df["evidence_quote"] = view_df["review_id"].map(
        lambda r: tags_map.get(r, {}).get("evidence_quote", "")
    )

    if pred_stage == "step1":
        f1, f2, f3, f4 = st.columns(4)
        abc_filter = f1.multiselect(
            "筛选 a/b/c", options=list(STEP1_ABC_LABELS), default=list(STEP1_ABC_LABELS)
        )
        size_filter = f2.multiselect(
            "筛选尺寸需求", options=list(STEP1_SIZE_NEEDS), default=list(STEP1_SIZE_NEEDS)
        )
        model_opts = sorted(view_df["target_model"].unique().tolist())
        model_filter = f3.multiselect("筛选目标型号", options=model_opts, default=model_opts)
        kw_filter = f4.text_input("关键词搜索（review_id / 正文）", value="")
        view_df = view_df[
            view_df["step1_abc_label"].isin(abc_filter)
            & view_df["buyer_laptop_size_need"].isin(size_filter)
            & view_df["target_model"].isin(model_filter)
        ]
        display_cols = [
            "review_id",
            "target_model",
            "step1_abc_label",
            "buyer_laptop_size_need",
            "is_16_inch_explicit",
            "evidence_quote",
            "review_title",
            "review_text",
        ]
    else:
        f1, f2, f3 = st.columns(3)
        fit_filter = f1.multiselect(
            "筛选 fit_for_standard_15in",
            options=list(STEP2_FIT_LABELS),
            default=list(STEP2_FIT_LABELS),
        )
        size_filter = f2.multiselect(
            "筛选尺寸需求", options=list(STEP2_SIZE_NEEDS), default=list(STEP2_SIZE_NEEDS)
        )
        kw_filter = f3.text_input("关键词搜索（review_id / 正文）", value="")
        view_df = view_df[
            view_df["fit_for_standard_15in"].isin(fit_filter)
            & view_df["buyer_laptop_size_need"].isin(size_filter)
        ]
        display_cols = [
            "review_id",
            "mentions_laptop_size",
            "buyer_laptop_size_need",
            "is_16_inch_explicit",
            "fit_for_standard_15in",
            "evidence_quote",
            "review_title",
            "review_text",
        ]

    if kw_filter.strip():
        kw = kw_filter.strip()
        mask = (
            view_df["review_id"].str.contains(kw, case=False, na=False)
            | view_df["review_title"].str.contains(kw, case=False, na=False)
            | view_df["review_text"].str.contains(kw, case=False, na=False)
        )
        view_df = view_df[mask]

    st.write(f"命中记录：**{len(view_df)}** 条")
    st.dataframe(view_df[display_cols], width="stretch", height=420)


def main() -> None:
    st.title("🎒 产品定位助手 — 卖点质检与决策交接台（Python / Streamlit）")
    st.caption(
        "定位：AI 负责分批语义打标，Python 代码负责确定性规则计算、去重统计、新品规格冲突拦截与人工审批留痕。"
    )

    cfg = _render_sidebar()
    input_df = _load_input_df(cfg)
    if input_df is None:
        return

    if "tags_by_id" not in st.session_state:
        st.session_state["tags_by_id"] = (
            load_tags_json(DEFAULT_HYDROGEN_TAGS) if DEFAULT_HYDROGEN_TAGS.exists() else {}
        )

    if cfg["mode"].startswith("📦"):
        demo_df, demo_src = _load_precomputed_stage(
            cfg["stage"], prefer_hydrogen=(cfg["demo_variant"] == "hydrogen")
        )
        if demo_df is not None:
            st.session_state["pred_df"] = demo_df
            st.session_state["pred_stage"] = cfg["stage"]
            st.session_state["pred_source"] = demo_src
    elif "pred_df" not in st.session_state:
        init_df, init_src = _load_precomputed_stage(cfg["stage"], prefer_hydrogen=False)
        st.session_state["pred_df"] = init_df
        st.session_state["pred_stage"] = cfg["stage"] if init_df is not None else None
        st.session_state["pred_source"] = init_src

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📥 1. 数据分析与导出",
            "📊 2. 需求统计与原话溯源",
            "🎯 3. 标准答案对比评测",
            "🛡️ 4. 卖点质检与人工交接台",
        ]
    )

    with tab1:
        st.subheader("输入数据集概览")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("总评论行数", f"{len(input_df):,}")
        c2.metric("唯一 review_id", f"{input_df['review_id'].nunique():,}")
        c3.metric(
            "涉及商品数 (parent_asin)",
            f"{input_df['parent_asin'].nunique():,}" if "parent_asin" in input_df.columns else "-",
        )
        c4.metric(
            "目标型号种类",
            f"{input_df['target_model'].nunique():,}" if "target_model" in input_df.columns else "-",
        )

        with st.expander("预览原始输入数据前 10 行（末尾待填空列默认为空）", expanded=False):
            st.dataframe(input_df.head(10), width="stretch")

        st.divider()
        st.subheader("执行分批语义分析 + Python 确定性规则校验")

        if cfg["mode"].startswith("📦"):
            st.info(
                "当前为 **📦 预置实测结果演示模式（免 API Key）**：可直接切换左侧 **Step 1 / Step 2 / Step 3** 浏览实测产物、市场统计、标准答案对账及 Tab 4 卖点质检交接台。"
                "如需输入 API Key 或上传新 CSV 实时运行大模型批处理，请在左侧切到 **「🚀 实时 LLM API 在线批处理」**。"
            )
            if cfg["stage"] == "step1" and cfg["demo_variant"] == "hydrogen":
                if st.button("🔄 用 Python 规则引擎重新计算 Hydrogen Step 1 输出", type="primary"):
                    if not DEFAULT_HYDROGEN_TAGS.exists():
                        st.error(f"未找到 Hydrogen 语义标注文件：{DEFAULT_HYDROGEN_TAGS}")
                    else:
                        tags = load_tags_json(DEFAULT_HYDROGEN_TAGS)
                        pred_df = apply_step1_rules(input_df, tags)
                        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                        pred_df.to_csv(
                            OUTPUTS_DIR / "step1_predictions_200.csv",
                            index=False,
                            encoding="utf-8-sig",
                        )
                        st.session_state["pred_df"] = pred_df
                        st.session_state["pred_stage"] = "step1"
                        st.session_state["tags_by_id"] = tags
                        st.session_state["pred_source"] = "Hydrogen 子代理离线语义打标 + Python 规则引擎（Step 1）"
                        st.success(f"已完成全部 {len(pred_df)} 条计算！")
        else:
            st.info(
                f"当前为 **🚀 实时 LLM API 在线批处理模式**（阶段：`{cfg['stage'].upper()}` · 模型：`{cfg['model_name']}`）："
                "仅将 `review_id`、`review_title`、`review_text` 分批发送给大模型"
                "（严禁发送 `product_title` 与标准答案），随后由 Python 代码确定性推导型号匹配结论与汇总计数。"
            )
            checkpoint_path = (
                OUTPUTS_DIR
                / f"checkpoint_{cfg['stage']}_{cfg['model_name'].replace('/', '_')}.jsonl"
            )
            btn_col1, btn_col2 = st.columns([2, 1])
            run_live = btn_col1.button("🚀 开始在线调用 API 分批分析", type="primary")
            if checkpoint_path.exists():
                if btn_col2.button(f"🗑️ 清除 {cfg['stage'].upper()} 断点缓存"):
                    checkpoint_path.unlink()
                    st.info("已清除当前阶段断点缓存。")

            if run_live:
                if not cfg["api_key"].strip():
                    st.error("请先在左侧边栏输入 API Key（或填入 `.env` / Streamlit Secrets）。")
                else:
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    def on_progress(done: int, total: int, msg: str) -> None:
                        pct = int(done / total * 100) if total else 0
                        progress_bar.progress(min(pct, 100))
                        status_text.write(msg)

                    try:
                        tags = classify_reviews_with_llm(
                            rows=input_df.to_dict("records"),
                            stage=cfg["stage"],
                            provider=cfg["provider"],
                            api_key=cfg["api_key"],
                            model=cfg["model_name"],
                            base_url=cfg["base_url"],
                            max_rows=cfg["batch_size"],
                            max_chars=cfg["batch_chars"],
                            checkpoint_path=checkpoint_path,
                            progress_cb=on_progress,
                        )
                        if cfg["stage"] == "step1":
                            pred_df = apply_step1_rules(input_df, tags)
                        else:
                            pred_df = apply_step2_or_step3_rules(
                                input_df,
                                tags,
                                include_step3_features=(cfg["stage"] == "step3"),
                            )
                        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                        out_path = OUTPUTS_DIR / f"{cfg['stage']}_predictions_live.csv"
                        pred_df.to_csv(out_path, index=False, encoding="utf-8-sig")
                        st.session_state["pred_df"] = pred_df
                        st.session_state["pred_stage"] = cfg["stage"]
                        st.session_state["tags_by_id"] = tags
                        st.session_state["pred_source"] = f"实时 API ({cfg['model_name']}) + Python 规则引擎"
                        st.success(f"在线分析完成！共处理 {len(pred_df)} 条，结果已保存到 `{out_path}`。")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"在线批处理中断：{exc}")

        pred_df = st.session_state.get("pred_df")
        pred_stage = st.session_state.get("pred_stage")
        if pred_df is not None:
            if pred_stage != cfg["stage"]:
                st.warning(
                    f"提示：下方展示的是 **{str(pred_stage).upper()}** 结果；你左侧当前选中的是 **{cfg['stage'].upper()}**，点击上方运行按钮即可更新为 {cfg['stage'].upper()} 结果。"
                )
            st.markdown(f"**当前结果来源：** `{st.session_state.get('pred_source', '')}`")
            st.dataframe(pred_df.head(20), width="stretch")
            st.download_button(
                label="⬇️ 下载完整预测输出 CSV（含回填列）",
                data=_df_to_csv_bytes(pred_df),
                file_name=f"{pred_stage or 'step1'}_predictions.csv",
                mime="text/csv",
            )

    with tab2:
        pred_df = st.session_state.get("pred_df")
        pred_stage = st.session_state.get("pred_stage")
        if pred_df is None:
            st.warning("请先在「1. 数据分析与导出」加载或运行分析。")
        elif pred_stage == "step1":
            summary = compute_step1_summary(pred_df)
            st.subheader("Step 1 确定性统计结果（严格按唯一 review_id 去重计数）")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("总评论数", summary["total_distinct_reviews"])
            m2.metric("a（满足需求）", f"{summary['abc_counts']['a']} 条", f"{summary['abc_pcts']['a']}%")
            m3.metric("b（超出上限）", f"{summary['abc_counts']['b']} 条", f"{summary['abc_pcts']['b']}%")
            m4.metric("c（无电脑需求）", f"{summary['abc_counts']['c']} 条", f"{summary['abc_pcts']['c']}%")
            m5.metric("明确 16 寸需求", f"{summary['explicit_16_count']} 条", f"{summary['explicit_16_pct']}%")

            col_left, col_right = st.columns(2)
            with col_left:
                abc_chart_df = pd.DataFrame(
                    {
                        "分类": list(STEP1_ABC_LABELS),
                        "评论数": [summary["abc_counts"][k] for k in STEP1_ABC_LABELS],
                    }
                )
                fig_abc = px.bar(
                    abc_chart_df,
                    x="分类",
                    y="评论数",
                    color="分类",
                    text="评论数",
                    title="Step 1 a / b / c 三分类分布",
                )
                st.plotly_chart(fig_abc, width="stretch")

            with col_right:
                size_chart_df = pd.DataFrame(
                    {
                        "尺寸需求": list(STEP1_SIZE_NEEDS),
                        "评论数": [summary["size_counts"][k] for k in STEP1_SIZE_NEEDS],
                    }
                )
                fig_size = px.bar(
                    size_chart_df,
                    x="尺寸需求",
                    y="评论数",
                    color="尺寸需求",
                    text="评论数",
                    title="买家真实电脑尺寸需求分布（不依赖目标型号）",
                )
                st.plotly_chart(fig_size, width="stretch")

            st.subheader("分目标型号交叉统计（Model A 15寸上限 vs Model B 16寸上限）")
            st.dataframe(summary["model_breakdown"], width="stretch")
            _render_evidence_table(pred_df, "step1")
        else:
            summary = compute_step2_or_step3_summary(
                pred_df, include_step3_features=(pred_stage == "step3")
            )
            total_n = summary["total_distinct_reviews"]
            st.subheader(f"{str(pred_stage).upper()} 确定性市场需求统计（唯一 review_id 去重）")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("总评论数", f"{total_n:,}")
            m2.metric(
                "明确提及电脑尺寸",
                f"{summary['mentions_laptop_size_true']} 条",
                f"{round(summary['mentions_laptop_size_true'] / total_n * 100, 2) if total_n else 0}%",
            )
            m3.metric(
                "明确 16 寸需求",
                f"{summary['explicit_16_count']} 条",
                f"{round(summary['explicit_16_count'] / total_n * 100, 2) if total_n else 0}%",
            )
            m4.metric(
                "b（明确 >15 寸需求）",
                f"{summary['fit_counts']['b']} 条",
                f"{round(summary['fit_counts']['b'] / total_n * 100, 2) if total_n else 0}%",
            )
            m5.metric(
                "unknown_size（未写尺寸）",
                f"{summary['fit_counts']['unknown_size']} 条",
                f"{round(summary['fit_counts']['unknown_size'] / total_n * 100, 2) if total_n else 0}%",
            )

            col_l, col_r = st.columns(2)
            with col_l:
                fit_df = pd.DataFrame(
                    {
                        "分类": list(STEP2_FIT_LABELS),
                        "评论数": [summary["fit_counts"][k] for k in STEP2_FIT_LABELS],
                    }
                )
                st.plotly_chart(
                    px.bar(
                        fit_df,
                        x="分类",
                        y="评论数",
                        color="分类",
                        text="评论数",
                        title="基准款 Model A (max 15.0\") 适配分布",
                    ),
                    width="stretch",
                )
            with col_r:
                s2_size_df = pd.DataFrame(
                    {
                        "尺寸需求": list(STEP2_SIZE_NEEDS),
                        "评论数": [summary["size_counts"][k] for k in STEP2_SIZE_NEEDS],
                    }
                )
                st.plotly_chart(
                    px.bar(
                        s2_size_df,
                        x="尺寸需求",
                        y="评论数",
                        color="尺寸需求",
                        text="评论数",
                        title="买家真实电脑尺寸需求分布（Step 2/3）",
                    ),
                    width="stretch",
                )

            if "feature_ranking" in summary:
                st.subheader("Step 3 七大产品核心需求特征提及排序")
                feat_df = summary["feature_ranking"]
                c_fl, c_fr = st.columns([3, 2])
                with c_fl:
                    st.plotly_chart(
                        px.bar(
                            feat_df.sort_values("mention_count", ascending=True),
                            x="mention_count",
                            y="feature_name_zh",
                            orientation="h",
                            text="mention_pct",
                            title="各特征需求提及条数（及占比 %）",
                        ),
                        width="stretch",
                    )
                with c_fr:
                    st.dataframe(feat_df, width="stretch")

            _render_evidence_table(pred_df, str(pred_stage))

    with tab3:
        pred_df = st.session_state.get("pred_df")
        pred_stage = st.session_state.get("pred_stage")
        st.caption("⚠️ 严格评测隔离：此标签页仅在推理完成后加载 `ground_truth_for_eval/` 进行离线算分与错题复盘，不会回传给模型。")
        if pred_df is None:
            st.warning("请先在「1. 数据分析与导出」生成或加载预测结果。")
        else:
            gt_upload = st.file_uploader(
                "可选：上传自定义 Ground Truth CSV（留空则自动对比内置标准答案）",
                type=["csv"],
                key="gt_uploader",
            )
            gt_df = None
            if gt_upload is not None:
                gt_df = pd.read_csv(gt_upload, dtype=str, keep_default_na=False)
            elif pred_stage in STAGE_FILE_MAP:
                step_folder, _, gt_filename = STAGE_FILE_MAP[pred_stage]
                gt_path = _resolve_dataset_file(step_folder, "ground_truth_for_eval", gt_filename)
                if gt_path.exists():
                    gt_df = load_csv_utf8(gt_path)

            if gt_df is None:
                st.error("未找到对应的标准答案文件。")
            elif pred_stage == "step1":
                eval_res = evaluate_step1(pred_df, gt_df)
                sm = eval_res["summary_metrics"]
                fe = eval_res["format_errors"]

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("a/b/c 准确率", f"{sm['step1_abc_accuracy_pct']}%", f"{sm['correct_abc_count']}/{eval_res['total_rows']}")
                k2.metric("尺寸需求准确率", f"{sm['buyer_laptop_size_accuracy_pct']}%", f"{sm['correct_size_count']}/{eval_res['total_rows']}")
                k3.metric("16寸判断准确率", f"{sm['is_16_inch_accuracy_pct']}%", f"{sm['correct_16_count']}/{eval_res['total_rows']}")
                k4.metric("三列联合全对率", f"{sm['joint_all_3_accuracy_pct']}%", f"{sm['correct_all_3_count']}/{eval_res['total_rows']}")
                total_fmt_err = sum(fe.values())
                k5.metric("格式违规总数", total_fmt_err, "0 违规达标" if total_fmt_err == 0 else "需检查枚举")

                c_a, c_b = st.columns(2)
                with c_a:
                    st.markdown("**分型号准确率对比**")
                    st.dataframe(pd.DataFrame(eval_res["model_breakdown"]), width="stretch")
                    st.markdown("**`step1_abc_label` 混淆矩阵（行=标准答案，列=预测值）**")
                    st.dataframe(eval_res["abc_confusion_matrix"], width="stretch")
                with c_b:
                    st.markdown("**市场占比对比（真实占比 vs 预测占比）**")
                    st.dataframe(eval_res["proportion_comparison"], width="stretch")

                st.subheader(f"错题复盘明细（共 {sm['mismatch_count']} 条不完全一致）")
                mismatches = eval_res["mismatches_df"]
                if len(mismatches) == 0:
                    st.success("🎉 200 条全部三列完全匹配！")
                else:
                    st.dataframe(mismatches, width="stretch", height=380)
                    st.download_button(
                        label="⬇️ 导出错题排查明细 CSV",
                        data=_df_to_csv_bytes(mismatches),
                        file_name="step1_mismatches.csv",
                        mime="text/csv",
                    )
            else:
                eval_res = evaluate_step2_or_step3(
                    pred_df, gt_df, include_step3_features=(pred_stage == "step3")
                )
                fe = eval_res["format_errors"]
                total_fmt_err = sum(fe.values())
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("样本总条数", f"{eval_res['total_rows']:,}")
                k2.metric(
                    "平均单列准确率",
                    f"{eval_res['mean_column_accuracy_pct']}%",
                    f"共 {len(eval_res['column_metrics_df'])} 个输出列",
                )
                k3.metric(
                    "全部字段联合全对率",
                    f"{eval_res['joint_exact_accuracy_pct']}%",
                    f"{eval_res['joint_exact_count']}/{eval_res['total_rows']}",
                )
                k4.metric("格式违规总数", total_fmt_err, "0 违规达标" if total_fmt_err == 0 else "需检查枚举")

                c_a, c_b = st.columns(2)
                with c_a:
                    st.markdown("**逐字段准确率**")
                    st.dataframe(eval_res["column_metrics_df"], width="stretch")
                with c_b:
                    st.markdown("**市场占比对比（真实占比 vs 预测占比）**")
                    st.dataframe(eval_res["proportion_comparison"], width="stretch")

                st.subheader(f"错题复盘明细（共 {eval_res['mismatch_count']} 条存在差异）")
                mismatches = eval_res["mismatches_df"]
                if len(mismatches) == 0:
                    st.success("🎉 全部字段 100% 匹配！")
                else:
                    st.dataframe(mismatches.head(300), width="stretch", height=380)
                    st.download_button(
                        label=f"⬇️ 导出 {pred_stage}_mismatches.csv",
                        data=_df_to_csv_bytes(mismatches),
                        file_name=f"{pred_stage}_mismatches.csv",
                        mime="text/csv",
                    )

    with tab4:
        st.subheader("新品上线前「卖点质检与决策交接台」（产品 + 市场 + 文案协同）")
        pred_df = st.session_state.get("pred_df")
        if pred_df is None:
            st.warning("请先在「1. 数据分析与导出」加载分析结果。")
            return

        selected_model = st.selectbox(
            "选择本次待上线评估的自家型号（切换对比标准版拦截 vs 加大版放行）",
            options=list(INTERNAL_PRODUCT_SPECS.keys()),
            index=0,
        )
        spec_info = INTERNAL_PRODUCT_SPECS[selected_model]
        st.info(f"**当前型号内部规格摘要：** {spec_info['spec_doc_ref']}")

        review_table = build_positioning_review_table(
            pred_df, selected_model=selected_model, tags_by_id=st.session_state.get("tags_by_id")
        )

        st.markdown(
            "👇 下表展示了 **全组共同验收案例** 效果：当切换为 **Model A 标准版（max 15.0\"）** 时，"
            "市场想用的“可装 16 寸笔记本”会自动标红拦截为 **与规格冲突**；而竞品公开资料未写的参数严格标为 **`未知 (Unknown)`**。"
        )
        edited_table = st.data_editor(
            review_table,
            width="stretch",
            num_rows="fixed",
            column_config={
                "产品核验确认": st.column_config.CheckboxColumn("产品确认规格无误"),
                "市场最终决定": st.column_config.SelectboxColumn(
                    "市场最终决定",
                    options=["建议采纳", "暂缓（待补测试）", "严禁上线（拦截）", "人工否决（品牌调性等）"],
                    required=True,
                ),
                "人工决策理由/备注": st.column_config.TextColumn("人工决策理由/备注", width="large"),
                "复核人": st.column_config.TextColumn("复核人签名"),
            },
            disabled=[
                "卖点编号",
                "候选卖点",
                "目标型号",
                "提及评论数",
                "样本占比(%)",
                "质检状态",
                "自家规格核验依据",
                "需补充材料/拦截说明",
                "竞品公开参数对比",
                "溯源评论ID",
                "代表原话摘录",
            ],
        )

        with st.expander("查看质检状态高亮视图", expanded=False):
            st.dataframe(
                edited_table.style.map(_status_badge, subset=["质检状态"]),
                width="stretch",
            )

        edited_export = edited_table.copy()
        edited_export["导出时间"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.download_button(
            label="⬇️ 导出最终「卖点评审交接表」CSV（交付文案同事）",
            data=_df_to_csv_bytes(edited_export),
            file_name=f"selling_points_review_{selected_model.split()[0]}.csv",
            mime="text/csv",
            type="primary",
        )


if __name__ == "__main__":
    main()
