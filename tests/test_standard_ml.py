"""Automated protocol, anti-leakage, split, and notebook validation tests for standard-ml."""
import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "COE305_Abdalraouf_Standard_ML.ipynb"

FORBIDDEN_CV_TOKENS = [
    "GridSearchCV",
    "RandomizedSearchCV",
    "cross_val_score",
    "cross_validate",
    "KFold",
    "StratifiedKFold",
    "CalibratedClassifierCV",
    "RepeatedKFold",
    "LeaveOneOut",
    "probability=True",
]


def split_60_20_20(X, y, stratify_labels, seed=42):
    X_tv, X_test, y_tv, y_test, s_tv, _ = train_test_split(
        X, y, stratify_labels, test_size=0.20, random_state=seed, stratify=stratify_labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=seed, stratify=s_tv
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def test_notebook_exists_and_valid_json():
    assert NB_PATH.exists(), f"Missing notebook at {NB_PATH}"
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert len(nb.get("cells", [])) >= 15


def test_notebook_code_cells_parse_cleanly():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells, 1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}")


def test_notebook_contains_zero_cross_validation_apis():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        for token in FORBIDDEN_CV_TOKENS:
            assert token not in src, f"Forbidden CV API '{token}' found in cell {idx}"


def test_notebook_has_no_val_or_test_fit_transform():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    pattern = re.compile(r"fit_transform\s*\([^)]*(?:val|_te|test)", re.IGNORECASE)
    for idx, cell in enumerate(nb["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        assert not pattern.search(src), f"Potential leakage (fit_transform on val/test) in cell {idx}"


def test_60_20_20_stratified_classification_split():
    rng = np.random.default_rng(42)
    n = 1000
    X = rng.normal(size=(n, 8))
    y = np.array([0] * 600 + [1] * 250 + [2] * 150)
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_60_20_20(X, y, y, seed=42)

    assert (len(X_tr), len(X_val), len(X_te)) == (600, 200, 200)
    for split_y in (y_tr, y_val, y_te):
        props = np.bincount(split_y) / len(split_y)
        np.testing.assert_allclose(props, [0.60, 0.25, 0.15], atol=0.01)


def test_60_20_20_quintile_regression_split_and_no_bin_feature():
    rng = np.random.default_rng(42)
    n = 1030
    X = rng.normal(size=(n, 8))
    y = rng.gamma(shape=3.0, scale=12.0, size=n)
    quintiles = pd.qcut(y, q=5, labels=False, duplicates="drop")

    X_tr, X_val, X_te, y_tr, y_val, y_te = split_60_20_20(X, y, quintiles, seed=42)
    assert len(X_tr) + len(X_val) + len(X_te) == n
    assert X_tr.shape[1] == 8  # quintile bin never appended as a feature
    assert abs(len(X_tr) / n - 0.60) < 0.01
    assert abs(len(X_val) / n - 0.20) < 0.01
    assert abs(len(X_te) / n - 0.20) < 0.01
    assert abs(y_tr.mean() - y_val.mean()) < 3.0
    assert abs(y_tr.mean() - y_te.mean()) < 3.0


def test_train_only_preprocessing_prevents_leakage():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(loc=0.0, scale=1.0, size=(200, 12))
    X_tr[:, 1] = 0.0  # constant feature like Ionosphere col 2
    y_tr = rng.integers(0, 2, size=200)

    # Shifted val/test distribution to verify scaler stats come strictly from train
    X_val = rng.normal(loc=50.0, scale=10.0, size=(60, 12))
    X_val[:, 1] = 0.0

    pipe = Pipeline([
        ("var", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
        ("fs", SelectKBest(f_classif, k=6)),
        ("pca", PCA(n_components=4, random_state=42)),
    ])
    Z_tr = pipe.fit_transform(X_tr, y_tr)
    Z_val = pipe.transform(X_val)

    assert Z_tr.shape == (200, 4)
    assert Z_val.shape == (60, 4)
    # Scaler mean must reflect train (~0), NOT val (~50)
    assert np.all(np.abs(pipe.named_steps["scaler"].mean_) < 0.5)


def test_wilson_confidence_interval_bounds():
    z = 1.959963984540054
    k, n = 64, 71
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    lo, hi = center - half, center + half
    assert 0.0 < lo < p < hi < 1.0
    assert abs(p - 64 / 71) < 1e-12


def test_required_deliverables_when_executed():
    """Verify executed notebook outputs and CSVs when results/ exists."""
    res_dir = REPO_ROOT / "results"
    if not res_dir.exists():
        pytest.skip("Colab results/ not generated yet")
    expected_csvs = [
        "dataset_summary.csv",
        "task_a_drybean_val_results.csv",
        "task_a_drybean_test_summary.csv",
        "task_a_drybean_test_per_class.csv",
        "task_a_concrete_val_results.csv",
        "task_a_concrete_test_summary.csv",
        "task_b_svm_part21_fixed_c1.csv",
        "task_b_svm_part22_rbf_pairs.csv",
        "task_b_fs_pca_val_results.csv",
        "task_b_pca_variance.csv",
        "task_b_test_summary.csv",
        "task_c_cnn_layer_summary.csv",
        "task_c_cnn_val_results.csv",
        "task_c_cnn_test_per_class.csv",
        "task_c_frozen_comparison.csv",
    ]
    for name in expected_csvs:
        assert (res_dir / name).exists(), f"Missing expected result table: {name}"


def test_notebook_execution_counts_sequential_and_no_errors():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in code_cells]
    assert counts == list(range(1, len(code_cells) + 1)), f"Non-sequential execution_counts: {counts}"
    for idx, cell in enumerate(code_cells, 1):
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Error output in code cell {idx}"
    assert "".join(nb["cells"][-1].get("source", [])).strip(), "Trailing empty cell detected"
    title_src = "".join(nb["cells"][0].get("source", []))
    assert "Abdalraouf Alkabir" in title_src, "Missing student name in notebook title cell"
    assert "2309015482" in title_src, "Missing student ID in notebook title cell"
    assert "**Section:** `3`" in title_src, "Missing Section 3 in notebook title cell"
    for ph in ("[Full Name]", "[Student ID]", "[Section]"):
        assert ph not in title_src, f"Unreplaced placeholder {ph} in notebook title cell"


def test_report_required_sections_placeholders_and_no_repo_links():
    report_md = REPO_ROOT / "REPORT.md"
    assert report_md.exists(), "Missing REPORT.md"
    txt = report_md.read_text(encoding="utf-8")
    low = txt.lower()
    assert "Abdalraouf Alkabir" in txt, "Missing student name in REPORT.md"
    assert "2309015482" in txt, "Missing student ID in REPORT.md"
    assert "**Section:** `3`" in txt, "Missing Section 3 in REPORT.md"
    for ph in ("[Full Name]", "[Student ID]", "[Section]"):
        assert ph not in txt, f"Unreplaced placeholder {ph} in REPORT.md"
    for sec in (
        "## 1. Executive Summary",
        "## 2. Contents",
        "## 3. Methodology",
        "## 8. Challenges",
        "## 10. Verification Appendix",
        "## 11. References",
    ):
        assert sec in txt, f"Missing required section '{sec}' in REPORT.md"
    for forbidden in ("github.com", "http://", "https://", "best on test", "best test", "test-best"):
        assert forbidden not in low, f"Forbidden phrase/link '{forbidden}' in REPORT.md"
    assert "pending" not in low, "Dangling 'pending' text found in REPORT.md"


def test_report_pdf_exists_and_no_repo_links():
    report_pdf = REPO_ROOT / "REPORT.pdf"
    assert report_pdf.exists(), "Missing REPORT.pdf"
    raw = report_pdf.read_bytes()
    assert len(raw) > 100_000, f"REPORT.pdf unexpectedly small ({len(raw)} bytes)"
    assert b"github.com" not in raw.lower()
    assert b"https://" not in raw.lower()


def test_readme_portfolio_structure_and_author():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    first_line = readme.splitlines()[0].strip()
    assert first_line == "# Multi-Domain Prediction Lab"
    assert "Abdalraouf Alkabir" in readme
    for heading in (
        "## Overview",
        "## Problem Domains",
        "## Methods",
        "## Results",
        "## Repository Structure",
        "## How to Run",
        "## Reproducibility",
        "## Author",
    ):
        assert heading in readme, f"Missing heading '{heading}' in README.md"
    for line in readme.splitlines():
        if line.lstrip().startswith("#"):
            assert "coe305" not in line.lower(), f"Course code found in README heading: {line}"


def test_spec_lock_configs_present_in_results():
    res_dir = REPO_ROOT / "results"
    if not res_dir.exists():
        pytest.skip("results/ not present")
    bean_df = pd.read_csv(res_dir / "task_a_drybean_val_results.csv")
    conc_df = pd.read_csv(res_dir / "task_a_concrete_val_results.csv")
    expected_ann = ["ANN 1", "ANN 2", "ANN 3", "ANN 4", "ANN 5", "ANN 6"]
    assert list(bean_df["Config"]) == expected_ann
    assert list(conc_df["Config"]) == expected_ann

    p21_df = pd.read_csv(res_dir / "task_b_svm_part21_fixed_c1.csv")
    assert set(p21_df["Kernel"]) == {"linear", "rbf", "poly_deg2", "poly_deg3", "sigmoid"}
    assert (p21_df["C"] == 1.0).all()

    p22_df = pd.read_csv(res_dir / "task_b_svm_part22_rbf_pairs.csv")
    pairs = set(zip(p22_df["C"].astype(float), p22_df["Gamma"].astype(str)))
    assert pairs == {(1.0, "scale"), (0.1, "scale"), (10.0, "scale"), (1.0, "0.01"), (1.0, "1.0")}

    cnn_df = pd.read_csv(res_dir / "task_c_cnn_val_results.csv")
    assert list(cnn_df["Config"]) == ["CNN 1", "CNN 2", "CNN 3"]


