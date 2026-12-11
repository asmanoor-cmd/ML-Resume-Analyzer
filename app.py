"""ML-Based Resume Screening System — Focused Candidate Screening Web Application."""

from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_NAME,
    APP_SUBTITLE,
    CV_COMPARISON_RESULTS,
    DATASET_FEATURE_SUMMARY,
    DATASET_INFO,
    EDUCATION_CATEGORIES,
    EDUCATION_ENCODING,
    FEATURE_LABELS,
    FIELD_BOUNDS,
    LOGO_PATH,
    MODEL_COMPARISON_RESULTS,
    TUNED_XGBOOST_METRICS,
)
from utils.prediction import (
    generate_analysis_report,
    get_feature_importances,
    load_model,
    predict_candidate,
)
from utils.preprocessing import (
    load_education_encoder,
    load_scaler,
    validate_candidate_inputs,
)
from utils.ui import apply_plotly_theme, configure_page, render_hero, render_kpi_card

configure_page("Candidate Screening")

# ---------------------------------------------------------------------------
# Header / Hero Section
# ---------------------------------------------------------------------------
header_logo, header_hero = st.columns([0.85, 6.15], vertical_alignment="center")
with header_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=104)
with header_hero:
    render_hero(
        eyebrow="Traditional ML Candidate Screening",
        title=APP_NAME,
        subtitle=(
            f"{APP_SUBTITLE}. Enter a candidate's six structured profile attributes below to "
            "predict whether they are Likely Shortlisted or Not Likely Shortlisted using our "
            "trained XGBoost classifier."
        ),
    )

# Verify saved model, scaler, and encoder load properly
try:
    load_model()
    load_scaler()
    load_education_encoder()
except Exception as exc:
    st.error(f"Could not load trained ML artifacts: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Step 1: Candidate Input Form (Exact 6 Model Features)
# ---------------------------------------------------------------------------
st.markdown("### 1. Candidate Screening Form")
st.caption(
    "Provide the candidate's profile attributes. Inputs are encoded and scaled using the exact "
    "saved LabelEncoder and StandardScaler before XGBoost prediction."
)

edu_options = ["— Select Education Level —"] + EDUCATION_CATEGORIES

with st.form("candidate_screening_form"):
    candidate_name = st.text_input(
        "Candidate Name (Optional)",
        placeholder="e.g., Ayesha Khan",
    )

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        years_experience = st.number_input(
            "Years of Experience *",
            min_value=int(FIELD_BOUNDS["years_experience"][0]),
            max_value=int(FIELD_BOUNDS["years_experience"][1]),
            value=None,
            step=1,
            placeholder="e.g., 6",
            help="Total years of relevant experience (dataset range: 0–15 years).",
        )

        education_selection = st.selectbox(
            "Education Level *",
            options=edu_options,
            index=0,
            help="Highest completed education level from the dataset categories.",
        )

        resume_length = st.number_input(
            "Resume Length (words) *",
            min_value=int(FIELD_BOUNDS["resume_length"][0]),
            max_value=int(FIELD_BOUNDS["resume_length"][1]),
            value=None,
            step=10,
            placeholder="e.g., 575",
            help="Approximate resume word count (dataset range: 150–900 words).",
        )

    with col_right:
        skills_match_score = st.number_input(
            "Skills Match Score (0–100%) *",
            min_value=float(FIELD_BOUNDS["skills_match_score"][0]),
            max_value=float(FIELD_BOUNDS["skills_match_score"][1]),
            value=None,
            step=0.5,
            format="%.1f",
            placeholder="e.g., 84.5",
            help="Candidate role skills match score out of 100 (dataset range: 0.5–100.0%).",
        )

        project_count = st.number_input(
            "Project Count *",
            min_value=int(FIELD_BOUNDS["project_count"][0]),
            max_value=int(FIELD_BOUNDS["project_count"][1]),
            value=None,
            step=1,
            placeholder="e.g., 10",
            help="Number of completed projects (dataset range: 0–25).",
        )

        github_activity = st.number_input(
            "GitHub Activity (contributions) *",
            min_value=int(FIELD_BOUNDS["github_activity"][0]),
            max_value=int(FIELD_BOUNDS["github_activity"][1]),
            value=None,
            step=10,
            placeholder="e.g., 325",
            help="GitHub contributions count (dataset range: 0–842).",
        )

    submitted = st.form_submit_button("Predict Shortlisting Status", use_container_width=True)

# ---------------------------------------------------------------------------
# Step 2: Validation & Real Model Inference
# ---------------------------------------------------------------------------
if submitted:
    selected_edu = None if education_selection == "— Select Education Level —" else education_selection
    raw_inputs = {
        "years_experience": years_experience,
        "skills_match_score": skills_match_score,
        "education_level": selected_edu,
        "project_count": project_count,
        "resume_length": resume_length,
        "github_activity": github_activity,
    }

    errors = validate_candidate_inputs(raw_inputs)
    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            clean_name = candidate_name.strip() or "Candidate"
            result = predict_candidate(raw_inputs)
            report_md = generate_analysis_report(
                candidate_name=clean_name,
                candidate_inputs=raw_inputs,
                prediction_result=result,
            )
            st.session_state["screening_output"] = {
                "candidate_name": clean_name,
                "inputs": raw_inputs,
                "result": result,
                "report_md": report_md,
            }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ---------------------------------------------------------------------------
# Step 3: Prediction Results & Candidate Profile Graphs
# ---------------------------------------------------------------------------
output = st.session_state.get("screening_output")
if output is not None:
    res = output["result"]
    inputs = output["inputs"]
    prob_yes = res["probability_shortlisted"]
    prob_no = res["probability_not_shortlisted"]
    confidence = res["prediction_confidence"]

    st.markdown("---")
    st.markdown("### 2. Screening Prediction Results")

    conf_text = (
        f"Prediction Confidence: <strong>{confidence * 100:.1f}%</strong> "
        f"(Shortlist Probability: <strong>{prob_yes * 100:.1f}%</strong>)"
        if confidence is not None and prob_yes is not None
        else "Prediction confidence is not available for this model."
    )

    if res["is_shortlisted"]:
        st.markdown(
            f"""
            <div class="result-card result-shortlisted">
                <div class="result-title">Predicted Status: Likely Shortlisted — {escape(output['candidate_name'])}</div>
                <div class="result-sub">
                    Based on the trained XGBoost screening model, this candidate profile is
                    <strong>Likely Shortlisted</strong>. {conf_text}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card result-not-shortlisted">
                <div class="result-title">Predicted Status: Not Likely Shortlisted — {escape(output['candidate_name'])}</div>
                <div class="result-sub">
                    Based on the trained XGBoost screening model, this candidate profile is
                    <strong>Not Likely Shortlisted</strong>. {conf_text}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "**Decision-Support Notice:** This prediction is generated by a traditional ML model "
        "(XGBoost) trained on historical screening records and should be used as decision support "
        "alongside human review."
    )

    # Candidate Information Cards
    c_card1, c_card2, c_card3 = st.columns(3, gap="medium")
    with c_card1:
        st.markdown(
            f"""
            <div class="glass-panel" style="height:100%;">
                <div style="font-size:0.76rem;color:#A1A1AA;text-transform:uppercase;letter-spacing:0.06em;">
                    Experience &amp; Education
                </div>
                <div style="font-size:1.3rem;font-weight:800;color:#E9D5FF;margin-top:0.35rem;">
                    {int(inputs['years_experience'])} yrs · {escape(inputs['education_level'])}
                </div>
                <div style="font-size:0.85rem;color:#CBD5E1;margin-top:0.35rem;">
                    Resume Length: <strong>{int(inputs['resume_length'])} words</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_card2:
        st.markdown(
            f"""
            <div class="glass-panel" style="height:100%;">
                <div style="font-size:0.76rem;color:#A1A1AA;text-transform:uppercase;letter-spacing:0.06em;">
                    Skills Match Score
                </div>
                <div style="font-size:1.3rem;font-weight:800;color:#C084FC;margin-top:0.35rem;">
                    {float(inputs['skills_match_score']):.1f}%
                </div>
                <div style="font-size:0.85rem;color:#CBD5E1;margin-top:0.35rem;">
                    Entered role skills alignment score
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_card3:
        st.markdown(
            f"""
            <div class="glass-panel" style="height:100%;">
                <div style="font-size:0.76rem;color:#A1A1AA;text-transform:uppercase;letter-spacing:0.06em;">
                    Projects &amp; GitHub Activity
                </div>
                <div style="font-size:1.3rem;font-weight:800;color:#A855F7;margin-top:0.35rem;">
                    {int(inputs['project_count'])} projects · {int(inputs['github_activity'])} contributions
                </div>
                <div style="font-size:0.85rem;color:#CBD5E1;margin-top:0.35rem;">
                    Portfolio &amp; GitHub activity count
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Row 1 Graphs: Confidence Gauge + Candidate Profile Radar
    g_col1, g_col2 = st.columns([1.0, 1.25], gap="large")
    with g_col1:
        if prob_yes is not None and prob_no is not None:
            m1, m2 = st.columns(2)
            m1.metric("Likely Shortlisted", f"{prob_yes * 100:.1f}%")
            m2.metric("Not Likely Shortlisted", f"{prob_no * 100:.1f}%")

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob_yes * 100, 1),
                    number={"suffix": "%", "font": {"color": "#F8FAFC", "size": 34}},
                    title={
                        "text": "Shortlist Probability (XGBoost)",
                        "font": {"color": "#D8B4FE", "size": 14},
                    },
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#A1A1AA"},
                        "bar": {"color": "#10B981" if res["is_shortlisted"] else "#F43F5E"},
                        "bgcolor": "rgba(16, 10, 30, 0.78)",
                        "bordercolor": "rgba(168, 85, 247, 0.4)",
                        "steps": [
                            {"range": [0, 50], "color": "rgba(244, 63, 94, 0.14)"},
                            {"range": [50, 100], "color": "rgba(16, 185, 129, 0.14)"},
                        ],
                    },
                )
            )
            apply_plotly_theme(fig_gauge, height=285)
            fig_gauge.update_layout(margin=dict(l=36, r=36, t=54, b=24))
            st.plotly_chart(fig_gauge, use_container_width=True)

    with g_col2:
        ref_map = {row["Feature"]: row for row in DATASET_FEATURE_SUMMARY}
        radar_specs = [
            ("Years Experience", "years_experience", f"{int(inputs['years_experience'])} yrs"),
            ("Skills Match", "skills_match_score", f"{float(inputs['skills_match_score']):.1f}%"),
            ("Project Count", "project_count", f"{int(inputs['project_count'])}"),
            ("Resume Length", "resume_length", f"{int(inputs['resume_length'])} words"),
            ("GitHub Activity", "github_activity", f"{int(inputs['github_activity'])}"),
        ]

        theta_labels = [spec[0] for spec in radar_specs]
        candidate_pct = [
            min(100.0, round((float(inputs[spec[1]]) / ref_map[spec[1]]["Max"]) * 100.0, 1))
            for spec in radar_specs
        ]
        dataset_mean_pct = [
            round((ref_map[spec[1]]["Mean"] / ref_map[spec[1]]["Max"]) * 100.0, 1)
            for spec in radar_specs
        ]
        hover_labels = [f"{spec[0]}: {spec[2]}" for spec in radar_specs]

        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=candidate_pct + [candidate_pct[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="toself",
                fillcolor="rgba(168, 85, 247, 0.30)",
                line=dict(color="#C084FC", width=2.5),
                name=output["candidate_name"],
                text=hover_labels + [hover_labels[0]],
                hovertemplate="%{text}<br>Scale Index: %{r:.1f}%<extra></extra>",
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=dataset_mean_pct + [dataset_mean_pct[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="toself",
                fillcolor="rgba(233, 213, 255, 0.08)",
                line=dict(color="#E9D5FF", width=1.8, dash="dot"),
                name="Training Dataset Avg",
            )
        )
        fig_radar.update_layout(
            title="Candidate Profile vs. Training Dataset Range",
            polar=dict(
                bgcolor="rgba(12, 8, 24, 0.65)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(168, 85, 247, 0.22)"),
                angularaxis=dict(gridcolor="rgba(168, 85, 247, 0.22)"),
            ),
        )
        apply_plotly_theme(fig_radar, height=375)
        fig_radar.update_layout(
            margin=dict(l=84, r=84, t=60, b=56),
            legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # Row 2: Relative Feature Bar Chart + Exact Feature Details Table
    detail_col1, detail_col2 = st.columns([1.2, 1.0], gap="large")
    with detail_col1:
        metric_names = [spec[0] for spec in radar_specs]
        entered_texts = [spec[2] for spec in radar_specs]
        ratio_to_avg = [
            round((float(inputs[spec[1]]) / ref_map[spec[1]]["Mean"]) * 100.0, 1)
            for spec in radar_specs
        ]
        fig_bar = go.Figure(
            go.Bar(
                x=ratio_to_avg,
                y=metric_names,
                orientation="h",
                text=[f"{txt} ({pct:.0f}% of avg)" for txt, pct in zip(entered_texts, ratio_to_avg)],
                textposition="auto",
                marker=dict(
                    color=["#A855F7" if pct >= 100 else "#6D28D9" for pct in ratio_to_avg],
                ),
            )
        )
        fig_bar.add_vline(
            x=100,
            line_dash="dash",
            line_color="#E9D5FF",
            annotation_text="Dataset Avg (100%)",
            annotation_position="top right",
            annotation_yshift=10,
        )
        fig_bar.update_layout(
            title="Candidate Features Relative to Dataset Average",
            xaxis_title="% of Training Dataset Average",
            yaxis=dict(autorange="reversed"),
        )
        apply_plotly_theme(fig_bar, height=330)
        fig_bar.update_layout(margin=dict(l=24, r=28, t=64, b=28))
        st.plotly_chart(fig_bar, use_container_width=True)

    with detail_col2:
        st.markdown("##### Relevant Feature Details (Model Input)")
        summary_df = pd.DataFrame(
            [
                {
                    "Feature": FEATURE_LABELS[col],
                    "Entered Value": (
                        f"{inputs[col]} (Encoded: {res['encoded_education']})"
                        if col == "education_level"
                        else f"{inputs[col]}"
                    ),
                    "Scaled (z-score)": round(float(scaled_val), 3),
                }
                for col, scaled_val in zip(res["features_df"].columns, res["scaled_values"])
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        safe_slug = (
            "".join(ch if ch.isalnum() else "_" for ch in output["candidate_name"]).strip("_")
            or "candidate"
        )
        with dl1:
            st.download_button(
                label="Download Report (.md)",
                data=output["report_md"],
                file_name=f"screening_report_{safe_slug}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="Download Report (.txt)",
                data=output["report_md"],
                file_name=f"screening_report_{safe_slug}.txt",
                mime="text/plain",
                use_container_width=True,
            )

# ---------------------------------------------------------------------------
# Step 4: Collapsible Model & Dataset Documentation (From Training Notebook)
# ---------------------------------------------------------------------------
st.write("")
with st.expander("Model & Dataset Evaluation Summary (from ML Resume Analyzer .ipynb)", expanded=False):
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dataset Size", f"{DATASET_INFO['rows']:,}", f"{DATASET_INFO['columns']} columns · 0 missing")
    with k2:
        render_kpi_card("Test Accuracy", f"{TUNED_XGBOOST_METRICS['test_accuracy'] * 100:.2f}%", "6,000 stratified test rows")
    with k3:
        render_kpi_card("Test Precision / Recall", f"{TUNED_XGBOOST_METRICS['test_precision']*100:.1f}% / {TUNED_XGBOOST_METRICS['test_recall']*100:.1f}%", "Positive class (Shortlisted)")
    with k4:
        render_kpi_card("Test F1 Score", f"{TUNED_XGBOOST_METRICS['test_f1']:.4f}", f"CV Best F1: {TUNED_XGBOOST_METRICS['cv_best_f1']:.4f}")

    st.write("")
    st.markdown("##### Baseline Model Comparison & 5-Fold Cross Validation")
    m_c1, m_c2 = st.columns(2, gap="large")
    with m_c1:
        st.dataframe(
            pd.DataFrame(MODEL_COMPARISON_RESULTS).style.format(
                {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1 Score": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
    with m_c2:
        st.dataframe(
            pd.DataFrame(CV_COMPARISON_RESULTS).style.format(
                {"Mean F1 Score": "{:.6f}", "Std F1 Score": "{:.6f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    ev1, ev2 = st.columns(2, gap="large")
    with ev1:
        cm = TUNED_XGBOOST_METRICS["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted: No (0)", "Predicted: Yes (1)"],
                y=["Actual: No (0)", "Actual: Yes (1)"],
                text=[[str(val) for val in row] for row in cm],
                texttemplate="%{text}",
                textfont={"size": 18, "color": "#FFFFFF"},
                colorscale=[[0, "#1A0B2E"], [0.5, "#6D28D9"], [1, "#C084FC"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(title="Tuned XGBoost Confusion Matrix (308 FP · 252 FN)")
        apply_plotly_theme(fig_cm, height=330)
        st.plotly_chart(fig_cm, use_container_width=True)

    with ev2:
        imp_df = get_feature_importances().sort_values("Importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Label",
            orientation="h",
            title="XGBoost Feature Importances (from resume_model.pkl)",
            color="Importance",
            color_continuous_scale=["#581C87", "#C084FC"],
            text=imp_df["Importance"].map(lambda v: f"{v * 100:.1f}%"),
        )
        apply_plotly_theme(fig_imp, height=330)
        st.plotly_chart(fig_imp, use_container_width=True)

    edu_map_str = ", ".join(f"{k} -> {v}" for k, v in EDUCATION_ENCODING.items())
    st.caption(
        f"Education LabelEncoder mapping: {edu_map_str}. "
        "Note: In the original training notebook, StandardScaler was fit before train_test_split; "
        "the saved scaler and tuned XGBoost model are used consistently here for inference."
    )
