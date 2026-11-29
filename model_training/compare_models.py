import argparse
import importlib
import json
import os
import sys
import io
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/term_project_matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

import shapefile
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "model"
RESULTS = ROOT / "results"
GRAPH = ROOT / "graph"
NAMES = ("ridge", "randomforest", "logistic_regression", "histgradientboosting", "lightgbm")
ENCODING_EXPERIMENTS = {"randomforest": "categorical_encoding_search_v1",
                        "lightgbm": "categorical_encoding_search_v1"}
GOALS = {
    "validation_2024": {"ap": .45, "ap_vs_count_only": .02,
                        "roc_auc": .75, "brier_skill": .10,
                        "precision_at_25": .50, "recall_at_25": .45,
                        "f1_at_25": .47},
    "test_2025": {"ap": .45, "ap_vs_count_only": .02,
                  "roc_auc": .75, "brier_skill": .10,
                  "precision_at_25": .50, "recall_at_25": .45,
                  "f1_at_25": .47},
}
TOP_FRACTION = .25
AUX_FEATURES = ("자치구_유동인구", "자치구_20_30대유동인구비율", "유동인구_관측여부",
                "유동인구_경과분기", "자치구_임대료", "임대료_관측여부", "임대료_경과분기")
NEIGHBORHOOD_FEATURES = ("동내_총점포수", "동내_활성업종수", "동내_현재순개업률",
                         "동내_현재폐업률", "동내_동종업종점유율")
INDUSTRY_CONTEXT_FEATURES = ("서울_동종업종_폐업률", "서울_동종업종_4분기증감률",
                             "자치구_동종업종_폐업률", "자치구_동종업종_4분기증감률")
SIZE_LABELS = ["1-4", "5-19", "20-99", "100+"]


def size_bins(count: pd.Series) -> pd.Series:
    return pd.cut(count, bins=[0, 4, 19, 99, np.inf], labels=SIZE_LABELS)


def safe_ap(truth: np.ndarray, score: np.ndarray) -> float | None:
    return float(average_precision_score(truth, score)) if len(np.unique(truth)) == 2 else None


def json_safe(value):
    """Convert missing numeric results to JSON null for browser compatibility."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def count_only_reference() -> dict:
    """Training-free ranking comparator; uses the current store count only."""
    data = ROOT / "data/prepared/market_risk"
    columns = ["전체_점포_수", "1년뒤_순감소", "예측_대상_년분기_코드"]
    train = pd.read_csv(data / "train_2022_2023.csv", usecols=columns, encoding="utf-8-sig")
    def by_size(part: pd.DataFrame) -> dict:
        result = {}
        bins = size_bins(part["전체_점포_수"])
        for label in SIZE_LABELS:
            group = part.loc[bins.eq(label)]
            result[label] = {"rows": int(len(group)), "prevalence": float(group["1년뒤_순감소"].mean()),
                             "count_only_ap": safe_ap(group["1년뒤_순감소"].astype(int).to_numpy(),
                                                      group["전체_점포_수"].to_numpy())}
        return result
    folds = {}
    for quarter in [20231, 20232, 20233, 20234]:
        part = train.loc[train["예측_대상_년분기_코드"].eq(quarter)]
        folds[str(quarter)] = safe_ap(part["1년뒤_순감소"].astype(int).to_numpy(),
                                      part["전체_점포_수"].to_numpy())
    train_2023 = train.loc[train["예측_대상_년분기_코드"].floordiv(10).eq(2023)]
    output = {"2023_cv_fold_ap": folds, "2023_cv_mean_ap": float(np.mean(list(folds.values()))),
              "2023_by_store_size": by_size(train_2023)}
    for split, filename in (("validation_2024", "validation_2024.csv"),
                            ("test_2025", "test_2025.csv")):
        part = pd.read_csv(data / filename, usecols=columns, encoding="utf-8-sig")
        output[split] = {"ap": safe_ap(part["1년뒤_순감소"].astype(int).to_numpy(),
                                       part["전체_점포_수"].to_numpy()),
                         "prevalence": float(part["1년뒤_순감소"].mean()),
                         "by_store_size": by_size(part)}
    output["note"] = "Current store count ranked descending; no fitted model or probability; AP only"
    return output


def top_fraction_alerts(scores: np.ndarray, quarters: np.ndarray,
                        fraction: float = TOP_FRACTION) -> np.ndarray:
    """Select a fixed quota within each forecast quarter, without consulting outcomes."""
    predicted = np.zeros(len(scores), dtype=bool)
    for quarter in np.unique(quarters):
        indices = np.flatnonzero(quarters == quarter)
        chosen = indices[np.argsort(-scores[indices], kind="stable")[:int(np.ceil(fraction * len(indices)))]]
        predicted[chosen] = True
    return predicted


def top_fraction_metrics(truth: np.ndarray, scores: np.ndarray,
                         quarters: np.ndarray, fraction: float = TOP_FRACTION) -> dict:
    """Evaluate the fixed per-quarter warning quota on held-out outcomes."""
    predicted = top_fraction_alerts(scores, quarters, fraction)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return {"precision_at_25": precision, "recall_at_25": recall,
            "f1_at_25": float(2 * precision * recall / (precision + recall))
            if precision + recall else 0.0,
            "alert_fraction_at_25": float(predicted.mean()),
            "accuracy_at_25": float((tp + tn) / len(truth)),
            "specificity_at_25": float(tn / (tn + fp)) if tn + fp else np.nan,
            "false_positive_rate_at_25": float(fp / (fp + tn)) if fp + tn else np.nan,
            "balanced_accuracy_at_25": float((recall + tn / (tn + fp)) / 2)
            if tn + fp else np.nan,
            "tp_at_25": int(tp), "fp_at_25": int(fp), "fn_at_25": int(fn), "tn_at_25": int(tn)}


def add_comparable_metrics(table: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Score saved out-of-time predictions under one fixed ranking policy."""
    table = table.copy()
    for name in NAMES:
        for split, artifact in (("validation_2024", "validation_model.joblib"),
                                ("test_2025", "model.joblib")):
            columns = ["기준_년분기_코드", "1년뒤_순감소", "전체_점포_수",
                       "서비스_업종_코드", "자치구"]
            frame = pd.read_csv(ROOT / "data/prepared/market_risk" / f"{split}.csv",
                                usecols=columns, encoding="utf-8-sig")
            saved = joblib.load(BASE / name / artifact)
            signature = int(pd.util.hash_pandas_object(frame[columns], index=False).sum())
            if (saved.get("selection_protocol") != "rolling_asof_v4"
                    or saved.get("backtest_frame_signature") != signature):
                raise ValueError(f"{name} {split}: 저장 점수와 평가 행이 일치하지 않습니다")
            if name in ENCODING_EXPERIMENTS and saved.get("experiment_version") != ENCODING_EXPERIMENTS[name]:
                raise ValueError(f"{name} {split}: 인코딩 비교 실험을 위해 재학습하세요")
            scores = np.asarray(saved["backtest_scores"], dtype=float)
            if len(scores) != len(frame) or not np.isfinite(scores).all():
                raise ValueError(f"{name} {split}: 저장된 예측 점수가 유효하지 않습니다")
            truth = frame["1년뒤_순감소"].to_numpy(dtype=int)
            ranking = top_fraction_metrics(truth, scores,
                                           frame["기준_년분기_코드"].to_numpy())
            ranking["count_only_ap"] = reference[split]["ap"]
            ranking["ap_vs_count_only"] = float(average_precision_score(truth, scores)
                                                - reference[split]["ap"])
            mask = table["model"].eq(name) & table["split"].eq(split)
            if mask.sum() != 1:
                raise ValueError(f"{name} {split}: 비교 결과가 한 행이 아닙니다")
            for key, value in ranking.items():
                table.loc[mask, key] = value
    return table


def load_module(name: str):
    sys.path.insert(0, str(ROOT / "model_training"))
    return importlib.import_module(f"train_{name}")


def grade_market(frame: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    """Predeclared descriptive grade for one reference quarter at a time."""
    frame = frame.copy()
    frame["위험점수"] = np.asarray(scores, dtype=float)
    industry = frame.groupby("서비스_업종_코드", observed=True)
    risk_low = industry["위험점수"].transform(lambda values: values.quantile(1 / 3))
    risk_high = industry["위험점수"].transform(lambda values: values.quantile(2 / 3))
    peers_high = industry["전체_점포_수"].transform(lambda values: values.quantile(.75))
    sales_reliable = frame["매출_관측_비율"].ge(.8) & frame["점포당_매출"].notna()
    reliable_sales = frame["점포당_매출"].where(sales_reliable)
    sales_median = reliable_sales.groupby(frame["서비스_업종_코드"]).transform("median")
    sales_low = reliable_sales.groupby(frame["서비스_업종_코드"]).transform(lambda values: values.quantile(.25))
    district_rent = frame[["자치구", "자치구_임대료"]].drop_duplicates("자치구")["자치구_임대료"].dropna()
    if district_rent.empty:
        return np.full(len(frame), "자료부족", dtype=object), sales_reliable
    rent_median, rent_high = district_rent.quantile([.5, .75])
    status = np.full(len(frame), "자료부족", dtype=object)
    complete = frame["자치구_임대료"].notna()
    status[complete] = "보통"
    low = complete & ((frame["위험점수"] > risk_high) | (frame["자치구_임대료"] > rent_high)
                      | (sales_reliable & (frame["점포당_매출"] < sales_low)))
    high = complete & ~low & (frame["위험점수"] < risk_low) \
           & (frame["자치구_임대료"] <= rent_median) \
           & (frame["전체_점포_수"] <= peers_high) \
           & (~sales_reliable | (frame["점포당_매출"] >= sales_median))
    status[low] = "낮음"
    status[high] = "높음"
    return status, sales_reliable


def make_map_payload() -> dict:
    """Score the same latest input with every model; choose none automatically.

    The rule is descriptive and fixed before looking at the 2025 test outcomes;
    it is not a learned probability of an individual shop's survival.
    """
    first = load_module(NAMES[0])
    path = ROOT / "data/prepared/market_risk/forecast_2026q4.csv"
    needed = list(dict.fromkeys(first.FEATURES + ["기준_년분기_코드", "자치구", "행정동",
                                                   "매출_관측_비율", "점포당_매출", "자치구_임대료",
                                                   "전체_점포_수", "상권_수", "개업_점포_수",
                                                   "폐업_점포_수", "자치구_유동인구"]))
    frame = pd.read_csv(path, usecols=needed, encoding="utf-8-sig")
    if frame["기준_년분기_코드"].nunique() != 1 or int(frame["기준_년분기_코드"].iloc[0]) != 20254:
        raise ValueError("지도 입력은 2025년 4분기여야 합니다")
    for column in first.CATEGORICAL:
        frame[column] = frame[column].fillna("missing").astype(str)
    sales_reliable = frame["매출_관측_비율"].ge(.8) & frame["점포당_매출"].notna()

    area_path = ROOT / "data/raw/서울시_상권분석서비스_영역-상권.zip"
    with zipfile.ZipFile(area_path) as archive:
        payload = {entry.rsplit(".", 1)[-1]: archive.read(entry) for entry in archive.namelist()}
    reader = shapefile.Reader(shp=io.BytesIO(payload["shp"]), shx=io.BytesIO(payload["shx"]),
                              dbf=io.BytesIO(payload["dbf"]), encoding="utf-8")
    xy = {}
    for record in reader.iterRecords():
        row = record.as_dict()
        key = (row["SIGNGU_CD_"], row["ADSTRD_CD_"])
        xy.setdefault(key, []).append((float(row["XCNTS_VALU"]), float(row["YDNTS_VALU"])))
    converter = Transformer.from_crs("EPSG:5181", "EPSG:4326", always_xy=True)
    centers = {}
    for key, points in xy.items():
        x, y = np.mean(points, axis=0)
        longitude, latitude = converter.transform(x, y)
        centers[key] = (round(latitude, 6), round(longitude, 6))

    raw_store = next((ROOT / "data/raw/점포-상권").glob("*2025*.csv"))
    labels = pd.read_csv(raw_store, encoding="cp949",
                         usecols=["서비스_업종_코드", "서비스_업종_코드_명"])
    labels = labels.drop_duplicates("서비스_업종_코드")
    names = dict(zip(labels["서비스_업종_코드"].astype(str), labels["서비스_업종_코드_명"].astype(str)))

    rows = []
    kept_indices = []
    missing_centers = 0
    for i, item in enumerate(frame.itertuples(index=False)):
        district, dong = item.자치구, item.행정동
        point = centers.get((district, dong))
        if point is None:
            missing_centers += 1
            continue
        code = str(item.서비스_업종_코드)
        kept_indices.append(i)
        rows.append({"자치구": district, "행정동": dong, "업종": names.get(code, code),
                     "업종코드": code, "위도": point[0], "경도": point[1],
                     "점포수": int(item.전체_점포_수),
                     "최근분기개업": int(item.개업_점포_수),
                     "최근분기폐업": int(item.폐업_점포_수),
                     "자치구유동인구": int(item.자치구_유동인구)
                     if pd.notna(item.자치구_유동인구) else None,
                     "매출관측비율": round(float(item.매출_관측_비율), 2),
                     "매출근거충분": bool(sales_reliable.iat[i]),
                     "점포당매출": round(float(item.점포당_매출)) if sales_reliable.iat[i] else None,
                     "자치구임대료": round(float(item.자치구_임대료), 1)
                     if pd.notna(item.자치구_임대료) else None})
    model_results = {}
    for name in NAMES:
        module = load_module(name)
        if module.FEATURES != first.FEATURES:
            raise ValueError(f"{name}: 모델별 지도 입력 변수 목록이 다릅니다")
        saved = joblib.load(BASE / name / "final_model.joblib")
        if saved.get("selection_protocol") != "rolling_asof_v4" or saved["features"] != module.FEATURES:
            raise ValueError(f"{name}: 새 학습 결과가 아닙니다")
        if name in ENCODING_EXPERIMENTS and saved.get("experiment_version") != ENCODING_EXPERIMENTS[name]:
            raise ValueError(f"{name}: 인코딩 비교 실험을 위해 재학습하세요")
        scores = (module.predict_scores(saved["model"], frame[module.FEATURES])
                  if hasattr(module, "predict_scores")
                  else saved["model"].predict_proba(frame[module.FEATURES])[:, 1])
        scores = np.asarray(scores, dtype=float)
        if len(scores) != len(frame) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"{name}: 지도 예측 점수가 잘못되었습니다")
        grades, _ = grade_market(frame, scores)
        model_results[name] = {
            "scores": np.round(scores[kept_indices] * 100, 1).tolist(),
            "grades": grades[kept_indices].tolist(),
        }
        del saved
        print(f"[지도] {name}: 동일한 2025Q4 입력 {len(kept_indices):,}행 점수 계산", flush=True)
    return {"schema_version": 2, "input_quarter": 20254, "target_quarter": 20264,
            "score_meaning": "one-year dong-industry net-decline risk score; not calibrated closure probability",
            "suitability_rule": "high: risk bottom third within industry, district rent <= city median, store count <= industry 75th percentile; reliable observed sales below industry median prevent high; missing sales marked as evidence-limited, not imputed",
            "missing_center_rows": missing_centers, "rows": rows,
            "model_results": model_results}


def suitability_audit(name: str) -> dict:
    """Check whether predeclared map grades track later net decline by quarter."""
    module = load_module(name)
    report = {}
    for split, artifact in (("validation_2024", "validation_model.joblib"),
                            ("test_2025", "model.joblib")):
        frame = module.read_split(f"{split}.csv")
        saved = joblib.load(BASE / name / artifact)
        signature_columns = ["기준_년분기_코드", module.TARGET, "전체_점포_수",
                             "서비스_업종_코드", "자치구"]
        signature = int(pd.util.hash_pandas_object(frame[signature_columns], index=False).sum())
        if (saved.get("selection_protocol") != "rolling_asof_v4"
                or saved.get("backtest_frame_signature") != signature):
            raise ValueError(f"{name} {split}: 저장 예측과 평가 데이터가 일치하지 않습니다")
        scores = np.asarray(saved["backtest_scores"], dtype=float)
        if len(scores) != len(frame):
            raise ValueError(f"{name} {split}: 예측 점수 행 수 불일치")
        grades = np.empty(len(frame), dtype=object)
        for quarter, part in frame.groupby("기준_년분기_코드", sort=True):
            locations = part.index.to_numpy()
            grades[locations], _ = grade_market(part, scores[locations])
        truth = frame[module.TARGET].astype(int).to_numpy()
        report[split] = {
            grade: {"rows": int((grades == grade).sum()),
                    "net_decline_rate": float(truth[grades == grade].mean())
                    if (grades == grade).any() else None}
            for grade in ("높음", "보통", "낮음", "자료부족")
        }
        report[split]["overall_net_decline_rate"] = float(truth.mean())
        report[split]["interpretation"] = "Retrospective association, not causal evidence that opening a shop succeeds"
        print(f"[검토 등급 확인] {split}: "
              + ", ".join(f"{grade} {report[split][grade]['rows']:,}행, 순감소율 "
                          f"{report[split][grade]['net_decline_rate']}"
                          for grade in ("높음", "보통", "낮음")), flush=True)
    return report


def asof_family_test() -> dict:
    """Select a family from completed 2024 folds before each 2025-origin score."""
    path = ROOT / "data/prepared/market_risk/test_2025.csv"
    signature_columns = ["기준_년분기_코드", "1년뒤_순감소", "전체_점포_수",
                         "서비스_업종_코드", "자치구"]
    frame = pd.read_csv(path, usecols=signature_columns, encoding="utf-8-sig")
    signature = int(pd.util.hash_pandas_object(frame[signature_columns], index=False).sum())
    scores_by_model, thresholds_by_model, folds_by_model = {}, {}, {}
    for name in NAMES:
        saved = joblib.load(BASE / name / "model.joblib")
        if (saved.get("selection_protocol") != "rolling_asof_v4"
                or saved.get("backtest_frame_signature") != signature):
            raise ValueError(f"{name}: 2025년 시험 데이터 서명 불일치")
        scores_by_model[name] = np.asarray(saved["backtest_scores"], dtype=float)
        thresholds_by_model[name] = np.asarray(saved["backtest_thresholds"], dtype=float)
        metadata = json.loads((RESULTS / name / "setting.json").read_text(encoding="utf-8"))
        folds_by_model[name] = metadata["backtest_quarters"]["validation_2024"]
        if len(scores_by_model[name]) != len(frame) or len(thresholds_by_model[name]) != len(frame):
            raise ValueError(f"{name}: 시험 점수 길이 불일치")
    combined_scores = np.empty(len(frame), dtype=float)
    combined_thresholds = np.empty(len(frame), dtype=float)
    selected_quarters = []
    for origin in sorted(frame["기준_년분기_코드"].unique()):
        candidates = []
        for name in NAMES:
            completed = [row for row in folds_by_model[name] if row["target_quarter"] <= origin]
            if not completed:
                raise ValueError(f"{origin}: 완료된 2024년 검증 분기가 없습니다")
            candidates.append((float(np.mean([row["ap"] for row in completed])),
                               -float(np.mean([row["brier"] for row in completed])),
                               float(np.mean([row["roc_auc"] for row in completed])), name))
        best_ap, _, _, selected_name = max(candidates)
        mask = frame["기준_년분기_코드"].eq(origin).to_numpy()
        combined_scores[mask] = scores_by_model[selected_name][mask]
        combined_thresholds[mask] = thresholds_by_model[selected_name][mask]
        selected_quarters.append({"input_quarter": int(origin), "selected_model": selected_name,
                                  "completed_2024_folds": int(sum(row["target_quarter"] <= origin for row in folds_by_model[selected_name])),
                                  "available_validation_mean_ap": best_ap})
        print(f"[시점별 모델 종류] 입력 {origin}: 2024년 완료 폴드만 사용 → {selected_name}", flush=True)
    truth = frame["1년뒤_순감소"].astype(int).to_numpy()
    summary = load_module("ridge").metrics(truth, combined_scores, combined_thresholds)
    return {"quarter_choices": selected_quarters, "test_2025": summary,
            "note": "Each 2025 origin uses only 2024 validation folds completed by that origin; no 2025 outcome selects the model family"}


def error_audit(name: str) -> dict:
    """Describe errors by size and industry without selecting a new model."""
    module = load_module(name)
    result = {}
    for split, artifact_name in (("validation_2024", "validation_model.joblib"),
                                 ("test_2025", "model.joblib")):
        saved = joblib.load(BASE / name / artifact_name)
        if list(saved["features"]) != module.FEATURES or saved.get("selection_protocol") != "rolling_asof_v4":
            raise ValueError(f"{name}: 이전 평가 방식의 모델입니다. train_{name}.py를 다시 실행하세요")
        frame = module.read_split("validation_2024.csv" if split == "validation_2024" else "test_2025.csv")
        signature_columns = ["기준_년분기_코드", module.TARGET, "전체_점포_수",
                             "서비스_업종_코드", "자치구"]
        signature = int(pd.util.hash_pandas_object(frame[signature_columns], index=False).sum())
        score = np.asarray(saved["backtest_scores"], dtype=float)
        thresholds = np.asarray(saved["backtest_thresholds"], dtype=float)
        if (signature != saved["backtest_frame_signature"] or len(score) != len(frame)
                or len(thresholds) != len(frame)
                or not np.array_equal(saved["backtest_input_quarters"], frame["기준_년분기_코드"].to_numpy())):
            raise ValueError(f"{name} {split}: 저장된 분기별 예측과 현재 평가 데이터가 다릅니다")
        truth = frame[module.TARGET].astype(int).to_numpy()
        alert = top_fraction_alerts(score, frame["기준_년분기_코드"].to_numpy())
        quota_metrics = top_fraction_metrics(truth, score, frame["기준_년분기_코드"].to_numpy())
        n = frame["전체_점포_수"]
        size = size_bins(n)
        segments = {}
        for label in size.cat.categories:
            mask = size.eq(label).to_numpy()
            if mask.sum() == 0:
                continue
            tn, fp, fn, tp = confusion_matrix(truth[mask], alert[mask], labels=[0, 1]).ravel()
            segments[str(label)] = {"rows": int(mask.sum()), "prevalence": float(truth[mask].mean()),
                                    "ap": safe_ap(truth[mask], score[mask]),
                                    "count_only_ap": safe_ap(truth[mask], n.to_numpy()[mask]),
                                    "fp": int(fp), "fn": int(fn),
                                    "alert_fraction": float(alert[mask].mean()),
                                    "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
                                    "precision": float(tp / (tp + fp)) if tp + fp else None,
                                    "recall": float(tp / (tp + fn)) if tp + fn else None}
        by_industry = pd.DataFrame({"industry": frame["서비스_업종_코드"].to_numpy(),
                                    "false_alarm": alert & (truth == 0), "negative": truth == 0})
        grouped = by_industry.groupby("industry").agg(rows=("negative", "size"),
                                                        negatives=("negative", "sum"),
                                                        fp=("false_alarm", "sum"))
        grouped = grouped.loc[grouped["negatives"].ge(200)].copy()
        grouped["fp_rate"] = grouped["fp"] / grouped["negatives"]
        worst = grouped.sort_values(["fp_rate", "negatives"], ascending=False).head(5)
        result[split] = {"by_store_size": segments,
                         "policy_feasibility_diagnostic": {
                             **quota_metrics,
                             "meets_precision_recall_goals": bool(
                                 quota_metrics["precision_at_25"] >= GOALS[split]["precision_at_25"]
                                 and quota_metrics["recall_at_25"] >= GOALS[split]["recall_at_25"]),
                             "note": "Fixed top-25% quota per input quarter; outcomes used for evaluation only",
                         },
                         "highest_false_alarm_industries_min_200_negatives": worst.reset_index().to_dict("records")}
        print(f"[오차 분석] {name} {split}: 점포 규모별 AP·점포수 단독 AP·FP/FN", flush=True)
        print(pd.DataFrame(segments).T.to_string(), flush=True)
        print(f"  분기별 상위 25%: 정밀도 {quota_metrics['precision_at_25']:.3f}, "
              f"재현율 {quota_metrics['recall_at_25']:.3f}, "
              f"F1 {quota_metrics['f1_at_25']:.3f}; "
              f"정밀도·재현율 목표 동시 충족: "
              f"{result[split]['policy_feasibility_diagnostic']['meets_precision_recall_goals']}",
              flush=True)
        print(f"  오경고율 상위 업종(음성 200행 이상): {worst.index.tolist()}", flush=True)
    return result


def feature_ablation(name: str, removed: tuple[str, ...], label: str) -> dict:
    """Fixed-setting paired 4-fold CV; never tune against 2024/2025."""
    module = load_module(name)
    metadata = json.loads((RESULTS / name / "setting.json").read_text(encoding="utf-8"))
    setting = metadata["selected_setting"]
    if (metadata.get("feature_set") != "district_auxiliary_neighborhood_city_v3"
            or metadata.get("selection_protocol") != "rolling_asof_v4"):
        raise ValueError(f"{name}: 새 시점 검증 방식으로 다시 학습해야 합니다")
    index = next((i for i, candidate in enumerate(module.settings(), 1) if candidate == setting), None)
    if index is None:
        raise ValueError(f"{name}: 저장된 설정이 현재 학습 코드와 다릅니다")
    original_numeric, original_features = module.NUMERIC, module.FEATURES
    train = module.read_split("train_2022_2023.csv")
    y = train[module.TARGET].astype(int).to_numpy()
    quarters = [20231, 20232, 20233, 20234]
    selected_cv = pd.read_csv(RESULTS / name / "cv.csv")
    selected_cv = selected_cv.loc[selected_cv["setting"].eq(index)].set_index("target_quarter")
    if set(selected_cv.index) != set(quarters):
        raise ValueError(f"{name}: 저장된 4폴드 결과가 없습니다")
    full_ap = [float(selected_cv.loc[quarter, "ap"]) for quarter in quarters]
    output = {"all": {"fold_ap": full_ap, "mean_ap": float(np.mean(full_ap))}}
    try:
        module.NUMERIC = [c for c in original_numeric if c not in removed]
        module.FEATURES = module.NUMERIC + module.CATEGORICAL
        fold_ap = []
        for quarter in quarters:
            valid = train["예측_대상_년분기_코드"].eq(quarter).to_numpy()
            asof = int(train.loc[valid, "기준_년분기_코드"].min())
            fit = train["예측_대상_년분기_코드"].le(asof).to_numpy()
            assert train.loc[fit, "예측_대상_년분기_코드"].max() <= asof
            model = module.make_model(setting)
            model.fit(train.loc[fit, module.FEATURES], y[fit])
            if hasattr(module, "predict_scores"):
                scores = module.predict_scores(model, train.loc[valid, module.FEATURES])
            else:
                scores = model.predict_proba(train.loc[valid, module.FEATURES])[:, 1]
            fold_ap.append(float(average_precision_score(y[valid], scores)))
            print(f"[변수군 비교] {name} {label} {quarter}: AP {fold_ap[-1]:.4f}", flush=True)
        output[label] = {"fold_ap": fold_ap, "mean_ap": float(np.mean(fold_ap))}
    finally:
        module.NUMERIC, module.FEATURES = original_numeric, original_features
    output["mean_ap_difference"] = output["all"]["mean_ap"] - output[label]["mean_ap"]
    output["note"] = "2023 fixed-setting paired CV; removed-feature hyperparameters were not retuned"
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-errors", action="store_true", help="기존 모델의 규모·업종별 FP/FN 분석")
    parser.add_argument("--ablate-auxiliary", action="store_true", help="2023년 4폴드에서 자치구 보조 변수 효과 비교")
    parser.add_argument("--ablate-neighborhood", action="store_true", help="2023년 4폴드에서 동네 경쟁·변동 변수 효과 비교")
    parser.add_argument("--ablate-industry-context", action="store_true", help="2023년 4폴드에서 서울·자치구 동종업종 추세 변수 효과 비교")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    GRAPH.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in NAMES:
        path = RESULTS / name / "metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} 없음: 해당 train_모델명.py를 먼저 실행하세요")
        metadata = json.loads((RESULTS / name / "setting.json").read_text(encoding="utf-8"))
        if metadata.get("selection_protocol") != "rolling_asof_v4":
            raise ValueError(f"{name}: 이전 방식의 평가 결과입니다. {len(NAMES)}개 모델을 모두 다시 학습하세요")
        if name in ENCODING_EXPERIMENTS and metadata.get("experiment_version") != ENCODING_EXPERIMENTS[name]:
            raise ValueError(f"{name}: 인코딩 비교 실험을 위해 train_{name}.py를 다시 실행하세요")
        model_rows = pd.read_csv(path)
        model_rows["experiment_version"] = metadata.get("experiment_version", "previous_encoding")
        rows.append(model_rows)
    reference = count_only_reference()
    table = add_comparable_metrics(pd.concat(rows, ignore_index=True), reference)
    required = {"accuracy", "balanced_accuracy", "specificity", "false_positive_rate"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"저장된 모델 지표에 새 평가 항목 {sorted(missing)}이 없습니다. "
                         f"{len(NAMES)}개 train_모델명.py를 다시 실행하세요")
    goal_metrics = tuple(GOALS["validation_2024"])
    for metric in goal_metrics:
        limits = table["split"].map({split: values[metric] for split, values in GOALS.items()})
        table[f"{metric}_목표달성"] = table[metric].ge(limits)
    table["전체목표달성"] = table[[f"{metric}_목표달성" for metric in goal_metrics]].all(axis=1)
    table.to_csv(RESULTS / "comparison.csv", index=False)
    cv = pd.DataFrame([{
        "model": name, "cv_mean_ap": pd.read_csv(RESULTS / name / "cv.csv")
        .groupby("setting")["ap"].mean().max(),
    } for name in NAMES]).sort_values("cv_mean_ap", ascending=False)
    cv.to_csv(RESULTS / "selection_by_cv.csv", index=False)
    selection = {
        "cv_ranking_metric": "mean 2023 expanding-fold AP",
        "final_model_decided": False,
        "model_choice": "user_selected_in_map_for_comparison",
        "models": list(NAMES),
        "evaluation_policy": "top 25% of scores within each input quarter; equal alert budget across models",
        "goals": GOALS,
        "count_only_reference": reference,
        "note": "No final model selected. The map compares five model scores on identical 2025Q4 inputs. Prior experiments inspected both 2024 and 2025 outcomes, so neither is a fresh independent holdout.",
    }
    if args.audit_errors:
        print("[점포수 단독 순위 기준] 2023 CV 평균 AP "
              f"{selection['count_only_reference']['2023_cv_mean_ap']:.4f}", flush=True)
        for split in ("validation_2024", "test_2025"):
            print(f"  {split}: AP {selection['count_only_reference'][split]['ap']:.4f}", flush=True)
        selection["error_audit"] = {name: error_audit(name) for name in NAMES}
        selection["count_only_vs_models"] = {}
        for split in ("validation_2024", "test_2025"):
            count_ap = selection["count_only_reference"][split]["ap"]
            best_model = table.loc[table["split"].eq(split)].sort_values("ap", ascending=False).iloc[0]
            selection["count_only_vs_models"][split] = {
                "count_only_ap": count_ap, "best_model": str(best_model["model"]),
                "best_model_ap": float(best_model["ap"]),
                "best_model_minus_count_only_ap": float(best_model["ap"] - count_ap),
            }
            print(f"[점포수 비교] {split}: 최고 모델 {best_model['model']} AP {best_model['ap']:.4f}, "
                  f"점포수 단독 AP {count_ap:.4f}, 차이 {best_model['ap'] - count_ap:+.4f}", flush=True)
    if args.ablate_auxiliary:
        selection["auxiliary_ablation"] = {
            name: feature_ablation(name, AUX_FEATURES, "without_district_auxiliary") for name in NAMES}
        print("[변수군 비교] 평균 AP 차이 (양수면 자치구 보조 변수 추가가 유리)", flush=True)
        for name, values in selection["auxiliary_ablation"].items():
            print(f"  {name}: {values['mean_ap_difference']:+.4f}", flush=True)
    if args.ablate_neighborhood:
        selection["neighborhood_ablation"] = {
            name: feature_ablation(name, NEIGHBORHOOD_FEATURES, "without_neighborhood") for name in NAMES}
        print("[변수군 비교] 평균 AP 차이 (양수면 동네 변수 추가가 유리)", flush=True)
        for name, values in selection["neighborhood_ablation"].items():
            print(f"  {name}: {values['mean_ap_difference']:+.4f}", flush=True)
    if args.ablate_industry_context:
        selection["industry_context_ablation"] = {
            name: feature_ablation(name, INDUSTRY_CONTEXT_FEATURES, "without_industry_context") for name in NAMES}
        print("[변수군 비교] 평균 AP 차이 (양수면 업종 추세 변수 추가가 유리)", flush=True)
        for name, values in selection["industry_context_ablation"].items():
            print(f"  {name}: {values['mean_ap_difference']:+.4f}", flush=True)
    print(f"[지도] {len(NAMES)}개 모델 모두 동일한 2025Q4 입력으로 점수 생성", flush=True)
    selection["asof_family_test"] = asof_family_test()
    selection["suitability_audit"] = {name: suitability_audit(name) for name in NAMES}
    selection["map_data"] = make_map_payload()
    (RESULTS / "selection.json").write_text(
        json.dumps(json_safe(selection), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8")
    print("2023년 4폴드 AP 순위 (입력 2023Q4 이후에만 사용 가능)", flush=True)
    print("최종 모델 미선정: 검증·시험 지표와 지도 점수를 모델별로 비교", flush=True)
    print(cv.to_string(index=False), flush=True)
    print("2024 검증 및 2025 회고 시험 지표", flush=True)
    print(table[["model", "split", "prevalence", "ap", "count_only_ap", "ap_vs_count_only",
                 "roc_auc", "brier_skill", "precision_at_25", "recall_at_25", "f1_at_25",
                 "accuracy", "balanced_accuracy", "specificity", "false_positive_rate",
                 "accuracy_at_25", "balanced_accuracy_at_25", "specificity_at_25",
                 "false_positive_rate_at_25", "alert_fraction_at_25", "전체목표달성"]]
          .to_string(index=False), flush=True)
    for split in ("validation_2024", "test_2025"):
        part = table[table["split"].eq(split)]
        print(f"{split}에서 모든 목표를 동시에 달성한 모델: "
              f"{part.loc[part[[f'{metric}_목표달성' for metric in goal_metrics]].all(axis=1), 'model'].tolist()}", flush=True)
    sys.path.insert(0, str(GRAPH))
    from model_comparison import create as create_comparison_chart
    create_comparison_chart(table, selection)


if __name__ == "__main__":
    main()
