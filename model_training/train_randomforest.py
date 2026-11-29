from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/term_project_matplotlib")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/prepared/market_risk"
MODEL_NAME = "randomforest"
OUT = ROOT / "model" / MODEL_NAME
RESULTS = ROOT / "results" / MODEL_NAME
GRAPH = ROOT / "graph"
TARGET = "1년뒤_순감소"
CV_FOLDS = 4
EXPERIMENT_VERSION = "categorical_encoding_search_v1"
NUMERIC = [
    "상권_수", "전체_점포_수", "개업_점포_수", "폐업_점포_수", "매출_금액",
    "매출_관측_비율", "직장인구_평균", "직장인구_관측_비율", "점포당_매출",
    "현재_순개업_수", "현재_폐업_비율", "분기", "1분기_점포_증감",
    "4분기_점포_증감", "최근4분기_폐업_합계", "최근4분기_개업_합계",
    "최근4분기_폐업_발생횟수", "최근4분기_이력수", "현재_개업률",
    "최근4분기_순개업률", "최근4분기_폐업률", "최근4분기_개업률",
    "최근2분기_순개업", "최근4분기_순개업", "과거대비_최근순개업변화",
    "점포당_직장인구",
    "자치구_유동인구", "자치구_20_30대유동인구비율",
    "유동인구_관측여부", "유동인구_경과분기",
    "자치구_임대료", "임대료_관측여부", "임대료_경과분기",
    "동내_총점포수", "동내_활성업종수", "동내_현재순개업률",
    "동내_현재폐업률", "동내_동종업종점유율",
    "서울_동종업종_폐업률", "서울_동종업종_4분기증감률",
    "자치구_동종업종_폐업률", "자치구_동종업종_4분기증감률",
]
for lag in (1, 2, 3, 4):
    NUMERIC.extend([
        f"{lag}분기전_전체_점포_수", f"{lag}분기전_개업_점포_수",
        f"{lag}분기전_폐업_점포_수", f"{lag}분기전_매출_금액",
        f"{lag}분기전_관측", f"{lag}분기_상대점포증감",
        f"{lag}분기전_폐업률", f"{lag}분기전_개업률",
    ])
CATEGORICAL = ["서비스_업종_코드", "자치구"]
FEATURES = NUMERIC + CATEGORICAL
FORBIDDEN_PREFIXES = ("미래", "다음_", "1년뒤_")
assert not any(column.startswith(FORBIDDEN_PREFIXES) for column in FEATURES)


def read_split(name: str) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"전처리 결과가 없습니다: {path}. 먼저 preprocessing/prepare_market_data.py 실행")
    needed = FEATURES + [TARGET, "예측_대상_년분기_코드", "기준_년분기_코드"]
    frame = pd.read_csv(path, usecols=needed, encoding="utf-8-sig")
    if frame[needed].columns.tolist() != needed:
        missing = set(needed) - set(frame.columns)
        if missing:
            raise ValueError(f"필요한 열이 없습니다: {missing}")
    if frame[TARGET].isna().any():
        raise ValueError(f"{name}: 정답 결측")
    for column in CATEGORICAL:
        frame[column] = frame[column].fillna("missing").astype(str)
    return frame


def make_model(setting: dict) -> Pipeline:
    encoding = setting["encoding"]
    categorical = (OneHotEncoder(handle_unknown="ignore") if encoding == "onehot"
                   else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ], sparse_threshold=1.0 if encoding == "onehot" else 0)
    estimator = RandomForestRegressor(
        n_estimators=setting["n_estimators"], max_depth=setting["max_depth"],
        min_samples_leaf=setting["min_samples_leaf"], max_features=setting["max_features"],
        max_samples=.7, bootstrap=True, n_jobs=4, random_state=42,
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def settings() -> list[dict]:
    base = [
        {"n_estimators": 80, "max_depth": 16, "min_samples_leaf": 40, "max_features": .7},
        {"n_estimators": 140, "max_depth": 20, "min_samples_leaf": 25, "max_features": .8},
        {"n_estimators": 220, "max_depth": 20, "min_samples_leaf": 40, "max_features": .7},
        {"n_estimators": 300, "max_depth": 24, "min_samples_leaf": 60, "max_features": .8},
    ]
    return [{**setting, "encoding": encoding} for encoding in ("ordinal", "onehot")
            for setting in base]


def predict_scores(model, features: pd.DataFrame) -> np.ndarray:
    return np.clip(np.asarray(model.predict(features), dtype=float), 0.0, 1.0)


def metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("모델 예측 확률이 [0,1]을 벗어났습니다")
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    prevalence = float(np.mean(y))
    brier = float(brier_score_loss(y, probability))
    return {
        "rows": len(y), "prevalence": prevalence,
        "ap": float(average_precision_score(y, probability)),
        "ap_lift": float(average_precision_score(y, probability) / prevalence),
        "roc_auc": float(roc_auc_score(y, probability)), "brier": brier,
        "brier_skill": float(1 - brier / (prevalence * (1 - prevalence))),
        "threshold": float(threshold) if np.ndim(threshold) == 0 else np.nan,
        "threshold_min": float(np.min(threshold)), "threshold_max": float(np.max(threshold)),
        "alert_fraction": float(predicted.mean()),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "accuracy": float((tp + tn) / len(y)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else np.nan,
        "balanced_accuracy": float(((tp / (tp + fn)) + (tn / (tn + fp))) / 2)
        if tp + fn and tn + fp else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_from_cv(y: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, candidates = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    alert_fraction = np.divide(recall[:-1] * np.sum(y), precision[:-1] * len(y),
                               out=np.full_like(f1, np.inf), where=precision[:-1] > 0)
    eligible = np.flatnonzero(alert_fraction <= .35 + 1e-12)
    if len(eligible) == 0:
        raise ValueError("교차검증에서 경고 비율 35% 이하인 임계값이 없습니다")
    meets_goals = eligible[(precision[eligible] >= .55) & (recall[eligible] >= .70)]
    pool = meets_goals if len(meets_goals) else eligible
    return float(candidates[pool[np.nanargmax(f1[pool])]])


def top25_metrics(y: np.ndarray, scores: np.ndarray, quarters: np.ndarray) -> dict:
    """Evaluate a fixed 25% warning quota separately in each input quarter."""
    selected = np.zeros(len(y), dtype=bool)
    for quarter in np.unique(quarters):
        indices = np.flatnonzero(quarters == quarter)
        count = int(np.ceil(.25 * len(indices)))
        selected[indices[np.argsort(-scores[indices], kind="stable")[:count]]] = True
    tn, fp, fn, tp = confusion_matrix(y, selected, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return {"precision_at_25": precision, "recall_at_25": recall,
            "f1_at_25": float(2 * precision * recall / (precision + recall))
            if precision + recall else 0.0,
            "alert_fraction_at_25": float(selected.mean()),
            "accuracy_at_25": float((tp + tn) / len(y)),
            "specificity_at_25": float(tn / (tn + fp)) if tn + fp else np.nan,
            "false_positive_rate_at_25": float(fp / (fp + tn)) if fp + tn else np.nan,
            "balanced_accuracy_at_25": float((recall + tn / (tn + fp)) / 2)
            if tn + fp else np.nan,
            "tp_at_25": int(tp), "fp_at_25": int(fp),
            "fn_at_25": int(fn), "tn_at_25": int(tn)}


def plot_metrics(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    columns = ("ap", "roc_auc", "brier_skill", "precision_at_25", "recall_at_25",
               "f1_at_25", "accuracy", "balanced_accuracy", "specificity",
               "false_positive_rate_at_25")
    for axis, column in zip(axes.flat, columns):
        axis.bar(["2024 valid", "2025 test"], [item[column] for item in rows], color=["#5277b8", "#ec9b4b"])
        axis.set_title(column)
        axis.set_ylim(bottom=0)
    fig.suptitle(MODEL_NAME + " — annual dong-industry decline")
    fig.tight_layout()
    fig.savefig(GRAPH / f"{MODEL_NAME}_metrics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    GRAPH.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"[1/6] {MODEL_NAME}: 데이터 로드 및 미래 열 배제", flush=True)
    train = read_split("train_2022_2023.csv")
    validation = read_split("validation_2024.csv")
    test = read_split("test_2025.csv")
    historical = pd.concat([train, validation], ignore_index=True)
    target = train[TARGET].astype(int).to_numpy()
    cv_quarters = sorted(train["예측_대상_년분기_코드"].unique())[-CV_FOLDS:]
    if len(cv_quarters) != CV_FOLDS or cv_quarters != [20231, 20232, 20233, 20234]:
        raise ValueError("2023년 1~4분기 네 폴드가 필요합니다")
    candidates = []
    print(f"[2/6] 2023년 확대형 교차검증: {len(settings())}개 설정 × {len(cv_quarters)}개 폴드", flush=True)
    for index, setting in enumerate(settings(), 1):
        fold_rows, pooled_y, pooled_probability = [], [], []
        for quarter in cv_quarters:
            is_validation = train["예측_대상_년분기_코드"].eq(quarter).to_numpy()
            input_quarter = int(train.loc[is_validation, "기준_년분기_코드"].min())
            is_training = train["예측_대상_년분기_코드"].le(input_quarter).to_numpy()
            if not is_training.any():
                raise ValueError("교차검증 시점에 학습 가능한 정답이 없습니다")
            model = make_model(setting)
            t = time.perf_counter()
            model.fit(train.loc[is_training, FEATURES], target[is_training])
            probability = predict_scores(model, train.loc[is_validation, FEATURES])
            result = metrics(target[is_validation], probability, .5)
            train_probability = predict_scores(model, train.loc[is_training, FEATURES])
            result["train_ap"] = float(average_precision_score(target[is_training], train_probability))
            result["train_valid_ap_gap"] = result["train_ap"] - result["ap"]
            result.update({"setting": index, "target_quarter": int(quarter),
                           "validation_input_quarter": input_quarter,
                           "latest_train_target_quarter": int(train.loc[is_training, "예측_대상_년분기_코드"].max()),
                           "train_rows": int(is_training.sum()), "fit_seconds": round(time.perf_counter() - t, 2)})
            assert result["latest_train_target_quarter"] <= result["validation_input_quarter"]
            fold_rows.append(result)
            pooled_y.append(target[is_validation])
            pooled_probability.append(probability)
            print(f"  설정 {index}, 목표 {quarter}: 학습 AP {result['train_ap']:.4f}, 검증 AP {result['ap']:.4f}, "
                  f"차이 {result['train_valid_ap_gap']:+.4f}, AUC {result['roc_auc']:.4f}, "
                  f"{result['fit_seconds']:.1f}초", flush=True)
        candidates.append((float(np.mean([row["ap"] for row in fold_rows])), index, setting,
                           fold_rows, np.concatenate(pooled_y), np.concatenate(pooled_probability)))
    best = max(candidates, key=lambda item: (item[0], -item[1]))
    threshold = threshold_from_cv(best[4], best[5])
    pd.DataFrame([row for candidate in candidates for row in candidate[3]]).to_csv(RESULTS / "cv.csv", index=False)
    print(f"  2023년 4폴드 기준 설정 {best[1]}, 평균 AP {best[0]:.4f}, "
          f"경고 35% 제한 임계값 {threshold:.4f}; 2024년은 시점별 완료 폴드만 사용", flush=True)
    validation_candidates = []
    print("[추가 검증] 2024년 4분기 × 4개 설정; 2025년 설정 선택 전용", flush=True)
    for index, setting in enumerate(settings(), 1):
        fold_rows, pooled_y, pooled_probability = [], [], []
        for origin in sorted(validation["기준_년분기_코드"].unique()):
            current = validation.loc[validation["기준_년분기_코드"].eq(origin)]
            eligible = train["예측_대상_년분기_코드"].le(origin)
            fitted = train.loc[eligible]
            if fitted.empty or fitted["예측_대상_년분기_코드"].max() > origin:
                raise ValueError("2024 설정 평가의 학습 정답 시점이 잘못되었습니다")
            model = make_model(setting)
            t = time.perf_counter()
            model.fit(fitted[FEATURES], fitted[TARGET].astype(int))
            probability = predict_scores(model, current[FEATURES])
            y = current[TARGET].astype(int).to_numpy()
            result = metrics(y, probability, .5)
            result.update({"setting": index, "target_quarter": int(origin + 10),
                           "validation_input_quarter": int(origin),
                           "latest_train_target_quarter": int(fitted["예측_대상_년분기_코드"].max()),
                           "train_rows": len(fitted),
                           "fit_seconds": round(time.perf_counter() - t, 2)})
            fold_rows.append(result)
            pooled_y.append(y)
            pooled_probability.append(probability)
            print(f"  설정 {index}, 목표 {origin + 10}: AP {result['ap']:.4f}, "
                  f"AUC {result['roc_auc']:.4f}, {result['fit_seconds']:.1f}초", flush=True)
        validation_candidates.append((float(np.mean([row["ap"] for row in fold_rows])), index,
                                      setting, fold_rows, np.concatenate(pooled_y),
                                      np.concatenate(pooled_probability)))
    best_2024 = max(validation_candidates, key=lambda item: (item[0], -item[1]))
    final_threshold = threshold_from_cv(best_2024[4], best_2024[5])
    results = []
    rolling_details = {}
    for number, (name, frame, available) in enumerate((
        ("validation_2024", validation, train),
        ("test_2025", test, historical),
    ), start=3):
        print(f"[{number}/6] {name}: 입력 분기마다 과거 정답만 사용해 재학습·평가", flush=True)
        probabilities = np.empty(len(frame), dtype=float)
        thresholds = np.empty(len(frame), dtype=float)
        details = []
        latest_model = None
        latest_setting = None
        for origin in sorted(frame["기준_년분기_코드"].unique()):
            origin = int(origin)
            mask = frame["기준_년분기_코드"].eq(origin).to_numpy()
            current = frame.loc[mask]
            # The 2024 Q1 forecast can use only the 2023 Q1 CV result.
            # Later quarters progressively gain one more completed CV fold.
            choices = []
            for candidate in (candidates if name == "validation_2024" else validation_candidates):
                eligible_folds = [row for row in candidate[3] if row["target_quarter"] <= origin]
                if not eligible_folds:
                    continue
                count = sum(int(row["rows"]) for row in eligible_folds)
                mean_ap = float(np.mean([row["ap"] for row in eligible_folds]))
                choices.append((mean_ap, -candidate[1], candidate, count, len(eligible_folds)))
            if not choices:
                raise ValueError(f"{name} {origin}: 시점 이전에 완료된 CV 폴드가 없습니다")
            selected = max(choices, key=lambda value: (value[0], value[1]))
            chosen, cv_rows = selected[2], selected[3]
            local_threshold = threshold_from_cv(chosen[4][:cv_rows], chosen[5][:cv_rows])
            eligible = available["예측_대상_년분기_코드"].le(origin)
            fitted = available.loc[eligible]
            if fitted.empty:
                raise ValueError(f"{name} {origin}: 학습 가능한 과거 정답이 없습니다")
            latest = int(fitted["예측_대상_년분기_코드"].max())
            if latest > origin or max(row["target_quarter"] for row in chosen[3][:selected[4]]) > origin:
                raise AssertionError("모델 설정·임계값·학습 정답에 미래 정보가 사용되었습니다")
            model = make_model(chosen[2])
            t = time.perf_counter()
            model.fit(fitted[FEATURES], fitted[TARGET].astype(int))
            score = predict_scores(model, current[FEATURES])
            elapsed = round(time.perf_counter() - t, 2)
            probabilities[mask] = score
            thresholds[mask] = local_threshold
            quarter_result = metrics(current[TARGET].astype(int).to_numpy(), score, local_threshold)
            quarter_result.update({
                "input_quarter": origin, "target_quarter": origin + 10,
                "setting_index": chosen[1], "selected_setting": chosen[2],
                "available_cv_folds": selected[4], "cv_mean_ap_available": selected[0],
                "train_rows": len(fitted), "latest_train_target_quarter": latest,
                "fit_seconds": elapsed,
            })
            details.append(quarter_result)
            latest_model, latest_setting = model, chosen[2]
            print(f"  입력 {origin} → 목표 {origin + 10}: CV {selected[4]}폴드, "
                  f"설정 {chosen[1]}, 임계값 {local_threshold:.4f}, 학습 {len(fitted):,}행, "
                  f"AP {quarter_result['ap']:.4f}, P {quarter_result['precision']:.4f}, "
                  f"R {quarter_result['recall']:.4f}, {elapsed:.1f}초", flush=True)
        if not np.isfinite(probabilities).all() or not np.isfinite(thresholds).all():
            raise ValueError(f"{name}: 분기별 예측값 또는 임계값이 비었습니다")
        result = metrics(frame[TARGET].astype(int).to_numpy(), probabilities, thresholds)
        result.update(top25_metrics(frame[TARGET].astype(int).to_numpy(), probabilities,
                                    frame["기준_년분기_코드"].to_numpy()))
        result.update({
            "model": MODEL_NAME, "split": name, "train_rows": details[-1]["train_rows"],
            "input_quarter": int(frame["기준_년분기_코드"].min()),
            "latest_train_target_quarter": details[-1]["latest_train_target_quarter"],
            "fit_seconds": round(sum(row["fit_seconds"] for row in details), 2),
            "quarter_count": len(details), "selection_protocol": "rolling_asof_v4",
        })
        results.append(result)
        rolling_details[name] = details
        signature_columns = ["기준_년분기_코드", TARGET, "전체_점포_수",
                             "서비스_업종_코드", "자치구"]
        signature = int(pd.util.hash_pandas_object(
            frame[signature_columns], index=False).sum())
        joblib.dump({
            "model": latest_model, "features": FEATURES, "threshold": float(details[-1]["threshold"]),
            "setting": latest_setting, "latest_train_target_quarter": details[-1]["latest_train_target_quarter"],
            "selection_protocol": "rolling_asof_v4",
            "experiment_version": EXPERIMENT_VERSION,
            "backtest_scores": probabilities, "backtest_thresholds": thresholds,
            "backtest_input_quarters": frame["기준_년분기_코드"].to_numpy(),
            "backtest_frame_signature": signature,
        }, OUT / ("validation_model.joblib" if name == "validation_2024" else "model.joblib"))
        print(f"  합산 AP {result['ap']:.4f}, AUC {result['roc_auc']:.4f}, Brier {result['brier']:.4f}, "
              f"P {result['precision']:.4f}, R {result['recall']:.4f}, F1 {result['f1']:.4f}; "
              f"FP {result['fp']:,}, FN {result['fn']:,}", flush=True)
        print(f"  임계값 기준 정확도 {result['accuracy']:.4f}, 균형 정확도 {result['balanced_accuracy']:.4f}, "
              f"특이도 {result['specificity']:.4f}, 오경고율 {result['false_positive_rate']:.4f}", flush=True)
        print(f"  분기별 상위 25%: 정밀도 {result['precision_at_25']:.4f}, "
              f"재현율 {result['recall_at_25']:.4f}, F1 {result['f1_at_25']:.4f}, "
              f"정확도 {result['accuracy_at_25']:.4f}, 균형 정확도 {result['balanced_accuracy_at_25']:.4f}, "
              f"특이도 {result['specificity_at_25']:.4f}, 오경고율 {result['false_positive_rate_at_25']:.4f}, "
              f"경고 비율 {result['alert_fraction_at_25']:.2%}", flush=True)
    pd.DataFrame(results).to_csv(RESULTS / "metrics.csv", index=False)
    plot_metrics(results)
    print("[5/6] 2026년 지도 예측용 최종 재학습", flush=True)
    forecast_input = int(pd.read_csv(DATA / "forecast_2026q4.csv", usecols=["기준_년분기_코드"], encoding="utf-8-sig")["기준_년분기_코드"].min())
    all_labeled = pd.concat([historical, test], ignore_index=True)
    final_eligible = all_labeled["예측_대상_년분기_코드"].le(forecast_input)
    final_data = all_labeled.loc[final_eligible]
    final_latest = int(final_data["예측_대상_년분기_코드"].max())
    if final_latest > forecast_input:
        raise AssertionError("미래 정답이 최종 학습에 들어갔습니다")
    final_model = make_model(best_2024[2])
    final_model.fit(final_data[FEATURES], final_data[TARGET].astype(int))
    joblib.dump({"model": final_model, "features": FEATURES, "threshold": final_threshold,
                 "setting": best_2024[2], "latest_train_target_quarter": final_latest,
                 "selection_protocol": "rolling_asof_v4",
                 "experiment_version": EXPERIMENT_VERSION,
                 "forecast_input_quarter": forecast_input, "train_rows": len(final_data)},
                OUT / "final_model.joblib")
    print(f"  {len(final_data):,}행 학습; 마지막 관측 정답 {final_latest}, 예측 입력 {forecast_input}", flush=True)
    (RESULTS / "setting.json").write_text(json.dumps({
        "model": MODEL_NAME, "selected_setting": best_2024[2],
        "cv_mean_ap": next(candidate[0] for candidate in candidates if candidate[1] == best_2024[1]),
        "validation_2024_mean_ap": best_2024[0],
        "validation_setting_folds": [row for candidate in validation_candidates for row in candidate[3]],
        "threshold": final_threshold,
        "selection_source": "2023 CV for 2024 origins; completed 2024 validation folds for 2025 origins and final snapshot",
        "selection_protocol": "rolling_asof_v4",
        "experiment_version": EXPERIMENT_VERSION,
        "threshold_policy": "maximize CV F1 subject to at most 35% CV alerts; prefer P>=0.55 and R>=0.70 if feasible",
        "evaluation_policy": "rank top 25% within each forecast input quarter; compare AP to current-store-count ranking",
        "backtest_quarters": rolling_details,
        "feature_set": "district_auxiliary_neighborhood_city_v3",
        "test_is_fresh_independent": False,
        "score_type": "binary-label forest regression average; not calibrated probability",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[6/6] 저장 완료: {OUT.relative_to(ROOT)} / 총 {time.perf_counter()-started:.1f}초", flush=True)


if __name__ == "__main__":
    main()
