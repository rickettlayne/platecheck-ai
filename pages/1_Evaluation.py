"""Evaluation view: model details and held-out test metrics, kept off the main check page."""

import csv
import html
import json
import os
from pathlib import Path

import streamlit as st

from src.model import owner_pass_threshold
from src.ui import eyebrow, sidebar

ROOT = Path(__file__).resolve().parents[1]
MODEL_META = Path(os.environ.get("PLATECHECK_MODEL_DIR", ROOT / "models")) / "appearance.json"
RESULTS = Path(os.environ.get("PLATECHECK_RESULTS_DIR", ROOT / "results"))
NAMES = {"acceptable": "Acceptable", "appearance_review": "Needs review"}
GOOD, BAD, PANEL, LINE = "#3FB37F", "#E5534B", "#1D1E20", "#5A4A2A"


def name(label: str) -> str:
    """Plain-English class name for display."""
    return NAMES.get(label, label.replace("_", " ").capitalize())


def confusion_html(labels: list[str], matrix: list[list[int]]) -> str:
    """A 2x2 confusion matrix as a themed grid: right answers green, mistakes red."""
    peak = max(max(row) for row in matrix) or 1
    head = "".join(f"<div style='text-align:center;opacity:.75;padding:6px;'>{name(c)}</div>"
                   for c in labels)
    rows = ""
    for i, (label, row) in enumerate(zip(labels, matrix)):
        cells = ""
        for j, value in enumerate(row):
            colour = GOOD if i == j else BAD
            alpha = int(40 + 180 * value / peak)
            cells += (f"<div style='background:{colour}{alpha:02X};border:1px solid {LINE};"
                      f"border-radius:12px;height:110px;display:flex;flex-direction:column;"
                      f"align-items:center;justify-content:center;'>"
                      f"<div style='font-size:2.2rem;font-weight:700;'>{value}</div>"
                      f"<div style='font-size:.8rem;opacity:.85;'>"
                      f"{'correct' if i == j else 'mistake'}</div></div>")
        rows += (f"<div style='display:flex;align-items:center;justify-content:flex-end;"
                 f"padding-right:12px;opacity:.75;text-align:right;'>{name(label)}</div>{cells}")
    return f"""
<div style="max-width:560px;">
  <div style="display:grid;grid-template-columns:130px 1fr 1fr;gap:10px;">
    <div></div>
    <div style="grid-column:2 / span 2;text-align:center;font-weight:600;">Model predicted</div>
    <div style="font-weight:600;align-self:end;text-align:right;padding-right:12px;">Actual</div>
    {head}{rows}
  </div>
</div>"""


st.set_page_config(page_title="PlateCheck AI · Evaluation", page_icon="📊", layout="wide")
sidebar()
eyebrow("PLATECHECK AI  ·  MODEL EVALUATION")
st.title("How the model was tested")

if not MODEL_META.is_file():
    st.info("Model not trained. Run `python -m src.train`, then `python -m src.evaluate`.")
    st.stop()

meta = json.loads(MODEL_META.read_text())
version = meta["model_version"].split("-head-")[-1]
a, b, c = st.columns(3)
a.metric("Model trained", f"{version[:4]}-{version[4:6]}-{version[6:8]}" if version[:8].isdigit()
         else version, help=meta["model_version"])
owner = owner_pass_threshold()
b.metric("Pass mark", f"{owner if owner is not None else meta['threshold']:.2f}",
         help=f"Trained value {meta['threshold']:.2f}" if owner is not None else None)
c.metric("Random seed", meta["training"]["seed"])
st.caption((f"Pass mark set by the owner after testing (the model chose {meta['threshold']:.2f} by "
            f"{meta['threshold_source']}). " if owner is not None else
            f"Pass mark chosen by {meta['threshold_source']}. ") + f"Model: {meta['architecture']}.")

st.subheader("Photos in each split")
splits = meta["split_counts"]  # {split: {label: count}}
st.dataframe(
    [{"Class": name(label), **{part.capitalize(): splits.get(part, {}).get(label, 0)
                               for part in ("train", "val", "test")}}
     for label in meta["classes"]],
    hide_index=True, width="content")

metrics_path = RESULTS / "evaluation/metrics.json"
if not metrics_path.is_file():
    st.info("No test results yet. Run `python -m src.evaluate` once training is final.")
    st.stop()
metrics = json.loads(metrics_path.read_text())
if metrics["model_version"] != meta["model_version"]:
    st.warning("These test results belong to an older model. Re-run the evaluation.")

st.subheader(f"Held-out test set ({metrics['test_images']} photos)")
x, y, z = st.columns(3)
x.metric("Test accuracy", f"{metrics['accuracy']:.0%}",
         f"{(metrics['accuracy'] - metrics['majority_baseline']['accuracy']) * 100:+.0f} points vs baseline")
y.metric("Baseline (always the most common class)", f"{metrics['majority_baseline']['accuracy']:.0%}")
z.metric("Separate egg bites tested", metrics["test_groups"])

matrix_column, table_column = st.columns([1.1, 1], gap="large")
with matrix_column:
    st.markdown("**Confusion matrix**")
    cm = metrics["confusion_matrix"]
    st.markdown(confusion_html(cm["labels"], cm["rows_true_cols_predicted"]),
                unsafe_allow_html=True)
with table_column:
    st.markdown("**By class**")
    st.dataframe(
        [{"Class": name(label), "Precision": f"{v['precision']:.0%}",
          "Recall": f"{v['recall']:.0%}", "F1": f"{v['f1']:.2f}", "Photos": v["support"]}
         for label, v in metrics["per_class"].items()],
        hide_index=True, width="stretch")
    st.caption("Recall for Needs review is how many flawed egg bites were caught. "
               "Precision is how often a flag was right.")
st.caption(html.escape(metrics["note"]))

crossval_path = RESULTS / "evaluation/crossval.json"
if crossval_path.is_file():
    cv = json.loads(crossval_path.read_text())
    st.subheader(f"{cv['folds']}-fold cross-validation ({cv['photos']} photos)")
    columns = st.columns(3)
    columns[0].metric("ROC AUC", f"{cv['roc_auc_acceptable']:.2f}")
    at = cv.get("at_model_threshold")
    if at:
        columns[1].metric(f"Good egg bites passed (pass ≥ {at['threshold']:.2f})",
                          f"{at['acceptable_passed']} of {at['acceptable_total']}")
        columns[2].metric("Defects caught", f"{at['review_caught']} of {at['review_total']}")
    else:
        recall = cv["at_threshold_0_5"]["recall"]
        for column, (label, value) in zip(columns[1:], recall.items()):
            column.metric(f"{name(label)} recall at 0.5", f"{value:.0%}")
    st.caption(cv["note"])

predictions = RESULTS / "predictions.csv"
if predictions.is_file():
    st.subheader("Saved checks")
    with open(predictions, newline="") as handle:
        st.dataframe(list(csv.DictReader(handle)), width="stretch", hide_index=True)
    st.download_button("Export saved checks (CSV)", predictions.read_bytes(),
                       "platecheck-predictions.csv", "text/csv")
