"""CSV (pandas) and PDF (ReportLab) report export."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from database import database as db
from src import analytics
from utils import config


def export_predictions_csv(path: Path, df: pd.DataFrame | None = None) -> Path:
    df = db.query_predictions() if df is None else df
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return Path(path)


def export_model_comparison_csv(path: Path) -> Path:
    src = config.TRAINING_REPORT_DIR / "model_comparison.csv"
    if not src.exists():
        raise FileNotFoundError("No model comparison found - run training first.")
    pd.read_csv(src).to_csv(path, index=False, encoding="utf-8-sig")
    return Path(path)


def build_pdf_report(path: Path) -> Path:
    """Model details, dataset info, evaluation metrics, prediction statistics and charts."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    story = [Paragraph("Hand Gesture Recognition System - Report", st["Title"]),
             Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", st["Normal"]), Spacer(1, 12)]

    def table(rows, widths=None):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3a3d44")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f7")])]))
        return t

    meta_f = config.MODELS_DIR / "model_metadata.json"
    comp, _, _ = analytics.load_training_tables()
    story.append(Paragraph("1. Model details", st["Heading2"]))
    if meta_f.exists():
        m = json.loads(meta_f.read_text(encoding="utf-8"))
        s = m.get("samples", {})
        rows = [["Item", "Value"], ["Best model (validation)", m["best_model"]["name"]],
                ["Selection rule", m["best_model"]["selected_by"]], ["Classes", ", ".join(m["classes"])],
                ["Datasets", ", ".join(m.get("datasets", []))],
                ["Samples train/val/test", f"{s.get('train')}/{s.get('val')}/{s.get('test')}"],
                ["Feature version / count", f"{m.get('feature_version')} / {m.get('n_features')}"],
                ["Trained", m.get("created", "")], ["scikit-learn / Python", f"{m.get('sklearn_version')} / {m.get('python_version')}"]]
        story.append(table([[Paragraph(str(c), st["BodyText"]) for c in r] for r in rows], [5 * cm, 12 * cm]))
    else:
        story.append(Paragraph("No trained models found. Run training_model.py first.", st["Normal"]))

    story += [Spacer(1, 10), Paragraph("2. Evaluation metrics", st["Heading2"])]
    if comp is not None:
        cols = ["model", "val_accuracy", "val_precision_macro", "val_recall_macro", "val_f1_macro", "test_accuracy",
                "train_time_s", "predict_ms_per_sample"]
        rows = [["Model", "Val acc", "Val prec", "Val rec", "Val F1", "Test acc", "Train s", "ms/sample"]]
        for _, r in comp[cols].iterrows():
            rows.append([r["model"]] + [f"{r[c]:.3f}" for c in cols[1:]])
        story.append(table(rows))
        cmf = config.TRAINING_REPORT_DIR / "confusion_matrix.png"
        if cmf.exists():
            story += [Spacer(1, 8), Image(str(cmf), width=13 * cm, height=10.8 * cm)]
    else:
        story.append(Paragraph("No evaluation results available.", st["Normal"]))

    df = db.query_predictions()
    story += [PageBreak(), Paragraph("3. Prediction statistics", st["Heading2"])]
    if df.empty:
        story.append(Paragraph("No predictions recorded yet.", st["Normal"]))
    else:
        story.append(Paragraph(f"Total predictions: {len(df)} | images: {(df.input_type == 'image').sum()} | "
                               f"videos: {(df.input_type == 'video').sum()} | mean confidence: "
                               f"{df.confidence.mean():.3f}", st["Normal"]))
        g = df.groupby("predicted_gesture").agg(count=("prediction_id", "size"), mean_conf=("confidence", "mean"))
        rows = [["Gesture", "Count", "Mean confidence"]] + [[i, int(r["count"]), f"{r.mean_conf:.3f}"] for i, r in
                                                            g.sort_values("count", ascending=False).iterrows()]
        story += [Spacer(1, 6), table(rows, [7 * cm, 3 * cm, 4 * cm])]

    story += [PageBreak(), Paragraph("4. Charts", st["Heading2"])]
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("gesture_distribution", "daily_activity", "model_accuracy", "class_performance",
                     "training_duration"):
            fig = analytics.single_figure(kind, df)
            f = Path(tmp) / f"{kind}.png"
            fig.savefig(f)
            story += [Image(str(f), width=15 * cm, height=7.7 * cm), Spacer(1, 6)]
        SimpleDocTemplate(str(path), pagesize=A4, title="Hand Gesture Recognition Report",
                          leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm).build(story)
    return Path(path)
