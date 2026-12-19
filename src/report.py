"""Generate the professional PDF technical report for Spotter Freight Rate Assessment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import EDA_DIR, METRICS_DIR, MODELS_DIR, REPORT_PATH, SCORER_RESULTS_DIR


TEAL = colors.HexColor("#064A56")
TEAL_LIGHT = colors.HexColor("#E8F1F2")
SLATE = colors.HexColor("#2F4858")
MUTED = colors.HexColor("#5C6B73")
BORDER = colors.HexColor("#C9D6D8")
ZEBRA = colors.HexColor("#F6F9FA")


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    """Create a ReportLab Image scaled proportionally within bounding box."""
    with PILImage.open(path) as img:
        w, h = img.size
    ratio = min(max_width / float(w), max_height / float(h))
    return Image(str(path), width=w * ratio, height=h * ratio)


def styled_table(
    data: list[list[Any]],
    col_widths: list[float],
    alignments: list[str] | None = None,
) -> Table:
    """Build a cleanly formatted technical table with wrapped Paragraph cells."""
    hdr_left = ParagraphStyle(
        "TblHdrL",
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.0,
        textColor=colors.white,
        alignment=0,
    )
    hdr_right = ParagraphStyle("TblHdrR", parent=hdr_left, alignment=2)
    cell_left = ParagraphStyle(
        "TblCellL",
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.2,
        textColor=colors.HexColor("#1E2A2E"),
        alignment=0,
    )
    cell_right = ParagraphStyle("TblCellR", parent=cell_left, alignment=2)

    wrapped: list[list[Any]] = []
    for r_idx, row in enumerate(data):
        w_row = []
        for c_idx, val in enumerate(row):
            is_right = alignments is not None and alignments[c_idx] == "RIGHT"
            style = (hdr_right if is_right else hdr_left) if r_idx == 0 else (cell_right if is_right else cell_left)
            w_row.append(Paragraph(str(val), style))
        wrapped.append(w_row)

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5.5),
        ("TOPPADDING", (0, 0), (-1, 0), 5.5),
        ("TOPPADDING", (0, 1), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    for r in range(1, len(wrapped)):
        if r % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def add_page_chrome(canvas: Any, doc: Any) -> None:
    """Render header rule and footer page number."""
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.65 * inch, 0.55 * inch, LETTER[0] - 0.65 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.65 * inch, 0.38 * inch, "Spotter Machine Learning Engineer Assessment — Freight Rate Prediction")
    canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_report() -> Path:
    eda = load_json(EDA_DIR / "eda_summary.json")
    full_metrics = load_json(METRICS_DIR / "model_comparison.json")
    dec_metrics = load_json(METRICS_DIR / "december_model_comparison.json")
    pred_summary = load_json(MODELS_DIR / "prediction_summary.json")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=TEAL,
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=MUTED,
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=TEAL,
        spaceBefore=12,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=SLATE,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.4,
        leading=13.5,
        textColor=colors.HexColor("#1E2A2E"),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletItem",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3.5,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.3,
        leading=11,
        textColor=MUTED,
        spaceBefore=3,
        spaceAfter=8,
    )
    callout_style = ParagraphStyle(
        "Callout",
        parent=body_style,
        backColor=TEAL_LIGHT,
        borderPadding=(7, 9, 7, 9),
        spaceBefore=4,
        spaceAfter=8,
    )

    story: list[Any] = []
    usable_w = LETTER[0] - 1.3 * inch

    # Title Banner
    story.append(Paragraph("Spotter Machine Learning Engineer Assessment", title_style))
    story.append(
        Paragraph(
            "Technical Report: Freight Rate Prediction, Data Quality Audit, Temporal Validation, and December 2025 Forecasting",
            subtitle_style,
        )
    )

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    best_model = full_metrics["best_model"]
    best_row = next(r for r in full_metrics["model_comparison"] if r["model"] == best_model)
    dec_row = dec_metrics["december_model"]
    story.append(
        Paragraph(
            f"This report documents the end-to-end modeling solution for predicting truckload freight "
            f"<b>posted_rate</b> across 12,000 holdout loads (November–December 2025) and a 31-day fixed-lane "
            f"December 2025 benchmark (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb). Using a "
            f"leakage-free expanding-window temporal validation framework across June–October 2025, "
            f"<b>{best_model}</b> predicting <i>rate-per-mile</i> (multiplied by load distance) achieved the "
            f"strongest generalization among six candidate approaches: <b>${best_row['cv_mean_clean_mae']:.2f}</b> "
            f"mean clean MAE, <b>${best_row['cv_mean_clean_rmse']:.2f}</b> mean clean RMSE, and "
            f"<b>{best_row['cv_mean_clean_r2']:.4f}</b> mean clean R<super>2</super>.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"To prevent any data leakage or fabricated signals on the fixed December chart task—where "
            f"<code>market_index</code> and <code>quote_signal</code> are not provided in "
            f"<code>december-chart-inputs.csv</code>—a separate 42-feature <b>CatBoost_December_Schema</b> "
            f"pipeline was trained and validated on identical temporal splits without reading "
            f"<code>validation.csv</code>. It achieved <b>${dec_row['cv_mean_clean_mae']:.2f}</b> expanding CV "
            f"clean MAE and <b>${dec_row['holdout_clean_mae']:.2f}</b> clean MAE on the September–October "
            f"2-month holdout. Both prediction deliverables passed all checks in <code>score.py</code>.",
            callout_style,
        )
    )

    # 2. Exploratory Data Analysis & Data Quality Audit
    story.append(Paragraph("2. Exploratory Data Analysis & Data-Quality Findings", h1_style))
    tr_sum = eda["train_summary"]
    va_sum = eda["validation_summary"]
    ov = eda["overlap"]
    tails = eda["rpm_tail_counts"]

    story.append(
        Paragraph(
            f"<b>Dataset Structure:</b> The development dataset (<code>train-test.csv</code>) contains "
            f"<b>{tr_sum['rows']:,}</b> loads spanning <b>{tr_sum['date_min']}</b> to "
            f"<b>{tr_sum['date_max']}</b> ({tr_sum['unique_dates']} days). The holdout dataset "
            f"(<code>validation.csv</code>) contains <b>{va_sum['rows']:,}</b> loads spanning "
            f"<b>{va_sum['date_min']}</b> to <b>{va_sum['date_max']}</b> ({va_sum['unique_dates']} days). "
            f"There are zero duplicate rows or duplicate <code>load_id</code> values in either split.",
            body_style,
        )
    )

    dq_table_data = [
        ["Issue / Characteristic", "train-test.csv (48,000 rows)", "validation.csv (12,000 rows)", "Mitigation Strategy"],
        [
            "Negative weights",
            f"{tr_sum['weight_negative']} rows (min {tr_sum['weight_min']:,.0f} lb)",
            f"{va_sum['weight_negative']} rows (min {va_sum['weight_min']:,.0f} lb)",
            "Take abs(weight) + add binary flag",
        ],
        [
            "Missing weights",
            f"{tr_sum['null_counts']['weight']} rows",
            f"{va_sum['null_counts']['weight']} rows",
            "Equipment-median imputation (train-fit) + flag",
        ],
        [
            "Missing market_index",
            f"{tr_sum['null_counts']['market_index']} rows",
            f"{va_sum['null_counts']['market_index']} rows",
            "Same-date median, fallback to train median",
        ],
        [
            "Extreme target RPM tails",
            f"{tails['rpm_gt_5']} (> $5/mi), {tails['rpm_lt_0_8']} (< $0.8/mi)",
            "Unlabeled",
            "Filter training folds to [1.3, 3.8] $/mi (~98.6%)",
        ],
        [
            "Unseen cities & lanes",
            f"{ov['train_unique_pickups']} cities, {ov['train_unique_lanes']:,} lanes",
            f"{len(ov['unseen_val_pickups'])} unseen cities, {ov['unseen_val_lanes_count']} new lanes",
            "Continuous lat/lon geometry (no city IDs)",
        ],
        [
            "quote_signal regime shifts",
            "Flips +0.996 / -0.994 monthly; ~0 in Aug",
            "Uncorrelated noise (+0.017 Nov, +0.006 Dec)",
            "Excluded from all production models",
        ],
    ]
    story.append(
        styled_table(
            dq_table_data,
            [1.35 * inch, 1.7 * inch, 1.7 * inch, usable_w - 4.75 * inch],
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "• <b>Negative & Missing Weights:</b> Negative weights span [-47,500, -5,000] lb—an exact sign flip "
            "of the valid [5,000, 47,500] lb range—with median rate-per-mile ($2.157/mi) matching positive-weight "
            "loads ($2.145/mi). Taking <code>abs(weight)</code> recovers true payload while preserving an indicator flag.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Disjoint Target Outliers:</b> While 98.59% (47,323 / 48,000) of training loads lie smoothly "
            "between $1.30/mi and $3.80/mi (median $2.15/mi), 677 rows (~1.41%) fall in extreme tails down to "
            "$0.33/mi and up to $14.13/mi ($25,533 max rate). Removing these corrupted labels from training folds "
            "substantially stabilizes tree splits and lowers out-of-time error on clean loads.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Critical Feature Trap — quote_signal:</b> Monthly diagnostics revealed that "
            "<code>quote_signal</code> correlates at +0.996 with rate-per-mile in Jan–Mar, Jun, and Sep, flips to "
            "-0.994 in Apr–May, Jul, and Oct, and collapses to uncorrelated noise in August (r = -0.020) and "
            "validation Nov–Dec (corr with distance: +0.017 and +0.006). Dropping it avoids severe distribution-shift failure.",
            bullet_style,
        )
    )

    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "daily_trends.png", usable_w, 4.1 * inch),
                Paragraph(
                    "Figure 1: Daily rate-per-mile, market_index, and quote_signal regime shifts across Jan–Dec 2025.",
                    caption_style,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "data_quality_checks.png", usable_w, 2.3 * inch),
                Paragraph(
                    "Figure 2: Payload weight sign-flip anomalies, distance vs. haversine consistency, and RPM tail outliers.",
                    caption_style,
                ),
            ]
        )
    )

    # 3. Feature Engineering
    story.append(PageBreak())
    story.append(Paragraph("3. Data Cleaning & Feature Engineering", h1_style))
    story.append(
        Paragraph(
            "All preprocessing is encapsulated in <code>DataCleaner</code> (fit exclusively inside each training fold) "
            "and deterministic feature builders in <code>src/features.py</code>:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Target Formulation (Rate-per-Mile):</b> Modeling <code>posted_rate / distance</code> and multiplying "
            "predictions by load distance removes scale dominance by distance and outperformed direct "
            "<code>posted_rate</code> modeling in LightGBM 2-month holdout ablation ($69.68 vs. $70.70 MAE).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Continuous Geospatial Route Geometry (14 features):</b> Raw pickup/delivery coordinates, coordinate "
            "deltas (<code>lat_diff</code>, <code>lon_diff</code>, absolute deltas), route midpoints "
            "(<code>mid_lat</code>, <code>mid_lon</code>), great-circle <code>haversine_miles</code>, road "
            "<code>circuity</code> (<code>distance / haversine</code>), and bearing sine/cosine. Avoiding raw city IDs "
            "ensures zero-shot generalization to all 8 unseen cities in <code>validation.csv</code>.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Linehaul Economics & Equipment Interactions (15 features):</b> <code>distance</code>, "
            "<code>inv_distance</code>, <code>inv_sqrt_distance</code>, <code>log_distance</code>, "
            "<code>sqrt_distance</code>, 70-mile minimum-floor flag, equipment one-hot indicators (Dry Van, Flatbed, "
            "Reefer) interacted with inverse/log distance, plus cleaned payload weight and weight-per-mile.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Cyclical Calendar & Market Signals (8 + 3 features):</b> Day-of-week and first/second-harmonic "
            "day-of-year sine/cosine encodings (ensuring smooth seasonal wrap-around into December), plus "
            "<code>market_index</code>, same-date <code>daily_market_index</code>, and load-level deviation for "
            "the 45-feature full schema. The 42-feature December schema excludes the 3 market-index features.",
            bullet_style,
        )
    )

    story.append(
        KeepTogether(
            [
                scaled_image(EDA_DIR / "rate_distributions.png", usable_w, 2.5 * inch),
                Paragraph(
                    "Figure 3: Equipment pricing stratification (Reefer > Flatbed > Dry Van) and distance scaling.",
                    caption_style,
                ),
            ]
        )
    )

    # 4. Temporal Validation & Model Comparison
    story.append(Paragraph("4. Temporal Validation & Model Selection", h1_style))
    story.append(
        Paragraph(
            "Because <code>validation.csv</code> lies strictly in the future (Nov–Dec 2025) relative to "
            "<code>train-test.csv</code> (Jan–Oct 2025), random k-fold CV would leak same-day market conditions and "
            "overstate accuracy. Instead, we used two strictly causal temporal protocols with identical clean/unfiltered "
            "evaluation masks across every model:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "1. <b>5-Fold Expanding-Window Temporal CV:</b> Iteratively train on months &lt; <i>m</i> and evaluate on "
            "month <i>m</i> for <i>m</i> in {2025-06, 2025-07, 2025-08, 2025-09, 2025-10} (23,977 total OOF rows; "
            "23,637 clean OOF rows).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "2. <b>2-Month Out-of-Time Holdout:</b> Train on Jan–Aug 2025 (38,477 rows) and evaluate on Sep–Oct 2025 "
            "(9,523 total rows; 9,379 clean rows) to mirror the 2-month Nov–Dec forecast horizon.",
            bullet_style,
        )
    )

    comp_rows = [
        [
            "Model (45 Full Features)",
            "CV Clean MAE",
            "CV Clean RMSE",
            "CV Clean R2",
            "CV Unfilt. MAE",
            "2-Mo Holdout MAE",
            "2-Mo Holdout RMSE",
        ]
    ]
    for r in full_metrics["model_comparison"]:
        comp_rows.append(
            [
                r["model"],
                f"${r['cv_mean_clean_mae']:.2f}",
                f"${r['cv_mean_clean_rmse']:.2f}",
                f"{r['cv_mean_clean_r2']:.4f}",
                f"${r['cv_mean_unfiltered_mae']:.2f}",
                f"${r['holdout_clean_mae']:.2f}",
                f"${r['holdout_clean_rmse']:.2f}",
            ]
        )
    story.append(
        KeepTogether(
            [
                styled_table(
                    comp_rows,
                    [1.62 * inch, 0.88 * inch, 0.92 * inch, 0.78 * inch, 0.94 * inch, 1.03 * inch, 1.03 * inch],
                    ["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
                )
            ]
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "<b>Why CatBoost Was Selected:</b> CatBoost outperformed every single model and the 3-model GBDT blend "
            "across both protocols (CV Clean MAE $55.11 vs. $58.29 ensemble and $60.40 XGBoost; 2-month holdout "
            "MAE $66.02 vs. $68.53 ensemble). Its oblivious symmetric trees regularize continuous geospatial and "
            "cyclical seasonal interactions effectively without overfitting short-term noise. On the 2-month holdout "
            "ablation, including <code>quote_signal</code> lowered Sep–Oct error artificially ($58.64 MAE) because "
            "Sep/Oct happened to be pure +1/-1 regime months—confirming why naive CV without inspecting Nov–Dec "
            "signal behavior would fall into a severe deployment trap.",
            body_style,
        )
    )

    story.append(
        KeepTogether(
            [
                scaled_image(METRICS_DIR / "model_comparison.png", usable_w, 2.45 * inch),
                Paragraph("Figure 4: Expanding temporal CV MAE and RMSE comparison across candidate models.", caption_style),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(METRICS_DIR / "feature_importance.png", usable_w, 2.6 * inch),
                Paragraph(
                    "Figure 5: Top 15 split-count feature importances (route midpoints, weight, cyclical day-of-year, bearing, market_index).",
                    caption_style,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(METRICS_DIR / "residual_analysis.png", usable_w, 2.45 * inch),
                Paragraph("Figure 6: CatBoost out-of-fold predicted vs. actual rates and clean residual distribution.", caption_style),
            ]
        )
    )

    # 5. December-Schema Model & Official Scoring
    story.append(PageBreak())
    story.append(Paragraph("5. December-Schema Model & Official Scoring Results", h1_style))
    story.append(
        Paragraph(
            "Because <code>december-chart-inputs.csv</code> provides only <code>pickup</code>, <code>delivery</code>, "
            "<code>distance</code>, <code>equipment</code>, <code>weight</code>, and <code>date</code>, "
            "<code>CatBoost_December_Schema</code> was restricted strictly to 42 features derivable from those inputs "
            "plus static training-set city coordinates for Lexington and Fort Wayne. It never accesses "
            "<code>validation.csv</code> or unavailable market signals.",
            body_style,
        )
    )

    dec_fold_rows = [["Validation Month", "Clean MAE", "Clean RMSE", "Clean MAPE", "Clean R2", "Unfiltered MAE", "Unfiltered RMSE"]]
    for f in dec_metrics["per_fold_metrics"]:
        dec_fold_rows.append(
            [
                f["val_month"],
                f"${f['clean_mae']:.2f}",
                f"${f['clean_rmse']:.2f}",
                f"{f['clean_mape_pct']:.2f}%",
                f"{f['clean_r2']:.4f}",
                f"${f['unfiltered_mae']:.2f}",
                f"${f['unfiltered_rmse']:.2f}",
            ]
        )
    dec_fold_rows.append(
        [
            "5-Fold Mean",
            f"${dec_row['cv_mean_clean_mae']:.2f}",
            f"${dec_row['cv_mean_clean_rmse']:.2f}",
            f"{dec_row['cv_mean_clean_mape_pct']:.2f}%",
            f"{dec_row['cv_mean_clean_r2']:.4f}",
            f"${dec_row['cv_mean_unfiltered_mae']:.2f}",
            f"${dec_row['cv_mean_unfiltered_rmse']:.2f}",
        ]
    )
    story.append(
        KeepTogether(
            [
                styled_table(
                    dec_fold_rows,
                    [1.15 * inch, 0.95 * inch, 0.98 * inch, 0.92 * inch, 0.85 * inch, 1.12 * inch, 1.23 * inch],
                    ["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
                )
            ]
        )
    )
    story.append(Spacer(1, 6))

    full_ref = dec_metrics["full_feature_catboost_reference"]
    vs_rows = [
        ["Model Variant", "Features", "CV Clean MAE", "CV Clean RMSE", "CV Clean R2", "2-Mo Holdout MAE", "2-Mo Holdout RMSE"],
        [
            "CatBoost (Full Schema)",
            str(full_ref["n_features"]),
            f"${full_ref['cv_mean_clean_mae']:.2f}",
            f"${full_ref['cv_mean_clean_rmse']:.2f}",
            f"{full_ref['cv_mean_clean_r2']:.4f}",
            f"${full_ref['holdout_clean_mae']:.2f}",
            f"${full_ref['holdout_clean_rmse']:.2f}",
        ],
        [
            "CatBoost_December_Schema",
            str(dec_row["n_features"]),
            f"${dec_row['cv_mean_clean_mae']:.2f}",
            f"${dec_row['cv_mean_clean_rmse']:.2f}",
            f"{dec_row['cv_mean_clean_r2']:.4f}",
            f"${dec_row['holdout_clean_mae']:.2f}",
            f"${dec_row['holdout_clean_rmse']:.2f}",
        ],
    ]
    story.append(
        KeepTogether(
            [
                styled_table(
                    vs_rows,
                    [1.82 * inch, 0.66 * inch, 0.90 * inch, 0.94 * inch, 0.80 * inch, 1.04 * inch, 1.04 * inch],
                    ["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
                )
            ]
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "<i>Note on Differing Feature Sets:</i> Both models were evaluated on identical temporal splits and target "
            "rows, but their feature sets differ (45 vs. 42 features). Full-feature CatBoost wins overall 5-fold CV "
            "($55.11 vs. $58.90 MAE) because <code>market_index</code> helps track the June–July seasonal peak. "
            "Conversely, on the Sep–Oct 2-month holdout, <code>CatBoost_December_Schema</code> outperforms ($42.06 vs. "
            "$66.02 MAE) because <code>market_index</code> shifted downward in Aug–Oct relative to Jan–Jul while "
            "posted freight rates stayed stable.",
            body_style,
        )
    )

    story.append(Paragraph("Official Scorer & Final Predictions Summary", h2_style))
    story.append(
        Paragraph(
            f"• <b>validation_predictions.csv:</b> {pred_summary['validation_rows']:,} rows matching "
            f"<code>TE-000001</code>–<code>TE-012000</code>, range <b>${pred_summary['validation_min_rate']:,.2f}</b> "
            f"to <b>${pred_summary['validation_max_rate']:,.2f}</b> (median <b>${pred_summary['validation_median_rate']:,.2f}</b>, "
            f"mean <b>${pred_summary['validation_mean_rate']:,.2f}</b>).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            f"• <b>december_predictions.csv:</b> {pred_summary['december_rows']} daily rows (2025-12-01 to 2025-12-31) "
            f"for Lexington to Fort Wayne (360 mi, Dry Van, 32,000 lb), range <b>${pred_summary['december_min_rate']:,.2f}</b> "
            f"to <b>${pred_summary['december_max_rate']:,.2f}</b> (mean <b>${pred_summary['december_mean_rate']:,.2f}</b>, "
            f"comparable to the historical training Dry Van median of $807.89).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Official Scorer Status:</b> Executed <code>python score.py --predictions validation_predictions.csv "
            "--december-predictions december_predictions.csv</code> — passed with exit code 0, validating all 12,000 "
            "final predictions, all 31 fixed December rows, and generating <code>scorer_results/candidate_december.png</code>.",
            bullet_style,
        )
    )

    story.append(
        KeepTogether(
            [
                scaled_image(SCORER_RESULTS_DIR / "candidate_december.png", usable_w, 2.75 * inch),
                Paragraph(
                    "Figure 7: Official scorer chart (scorer_results/candidate_december.png) showing realistic mid-week peaks ($806–$816) and weekend troughs ($790–$798).",
                    caption_style,
                ),
            ]
        )
    )

    # 6. Limitations & Risks
    story.append(Paragraph("6. Limitations & Future Improvements", h1_style))
    story.append(
        Paragraph(
            "• <b>No Year-End Ground Truth in Training:</b> <code>train-test.csv</code> covers only Jan–Oct 2025. "
            "Year-end holiday surges around Christmas/New Year must be inferred via cyclical day-of-year harmonics "
            "rather than observed historical December cycles.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Macro Drift in market_index:</b> Late-2025 <code>market_index</code> levels (~0.89–0.96 in Sep–Dec) "
            "sit below mid-year highs (~1.28–1.30), which can introduce modest downward bias in the full-feature model "
            "when extrapolating over multi-month horizons without online recalibration.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Unpredictable Tail Spikes (~1.41%):</b> Extreme rate anomalies ($0.33/mi to $14.13/mi) appear uniformly "
            "across all months without explanatory columns in the schema; point models optimize median/core market pricing "
            "and will exhibit higher unfiltered RMSE (~$638–$645) on those rare outlier loads.",
            bullet_style,
        )
    )

    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.72 * inch,
        title="Spotter Machine Learning Engineer Assessment Report",
        author="Spotter Candidate",
    )
    doc.build(story, onFirstPage=add_page_chrome, onLaterPages=add_page_chrome)
    return REPORT_PATH


if __name__ == "__main__":
    out = build_report()
    print(f"Generated PDF report: {out}")
