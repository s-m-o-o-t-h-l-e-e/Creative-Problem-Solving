from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "prepared"
KEY = ["기준_년분기_코드", "상권_코드", "서비스_업종_코드"]
AREA_KEY = KEY[:2]
SALES_COLUMNS = [
    "당월_매출_금액", "당월_매출_건수", "주중_매출_금액", "주말_매출_금액",
    "시간대_11~14_매출_금액", "시간대_17~21_매출_금액",
    "연령대_20_매출_금액", "연령대_30_매출_금액",
]
WORKER_COLUMNS = [
    "총_직장_인구_수", "연령대_20_직장_인구_수",
    "연령대_30_직장_인구_수", "연령대_40_직장_인구_수",
]
HISTORY_COLUMNS = ["점포_수", "전체_점포_수", "개업_점포_수", "폐업_점포_수",
                   "매출_당월_매출_금액", "매출_관측여부"]
HISTORY_KEYS = ["_분기_순번", "상권_코드", "서비스_업종_코드"]


def read_yearly_csvs(folder: str, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted((RAW / folder).glob("*.csv"))
    if len(files) != 5:
        raise ValueError(f"{folder}: 2021~2025년 CSV 5개가 필요합니다. 현재 {len(files)}개")
    frames = []
    for path in files:
        frame = pd.read_csv(path, encoding="cp949", usecols=columns, low_memory=False)
        year_match = re.search(r"20\d{2}", path.name)
        if not year_match or not (frame["기준_년분기_코드"] // 10).eq(int(year_match.group())).all():
            raise ValueError(f"{path.name}: 파일명 연도와 기준_년분기_코드가 일치하지 않습니다.")
        print(f"  {path.name}: {len(frame):,}행", flush=True)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def next_quarter(code: pd.Series) -> pd.Series:
    year = code // 10
    quarter = code % 10
    if not quarter.between(1, 4).all():
        raise ValueError("기준_년분기_코드에 1~4 이외 분기가 있습니다.")
    return (year + (quarter == 4).astype("int64")) * 10 + quarter.mod(4) + 1


def ensure_unique(frame: pd.DataFrame, key: list[str], name: str) -> None:
    if frame[key].isna().any().any():
        raise ValueError(f"{name}: 연결 키에 결측값이 있습니다.")
    duplicates = frame.duplicated(key).sum()
    if duplicates:
        raise ValueError(f"{name}: 연결 키 중복 {duplicates:,}행")


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    path = OUT / filename
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  저장: {path.relative_to(ROOT)} ({len(frame):,}행)", flush=True)


def add_past_quarter_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Join exact t-1/t-4/t-8 records; gaps remain missing, never become zero."""
    result = frame.copy()
    code = result["기준_년분기_코드"]
    result["_분기_순번"] = (code // 10) * 4 + (code % 10) - 1
    history_source = result[HISTORY_KEYS + HISTORY_COLUMNS]
    ensure_unique(history_source, HISTORY_KEYS, "과거 분기 연결 원본")
    original_rows = len(result)
    for lag in (1, 4, 8):
        previous = history_source.copy()
        previous["_분기_순번"] += lag
        previous = previous.rename(columns={col: f"{lag}분기전_{col}" for col in HISTORY_COLUMNS})
        result = result.merge(previous, on=HISTORY_KEYS, how="left", validate="one_to_one", sort=False)
        if len(result) != original_rows:
            raise AssertionError(f"{lag}분기 전 병합으로 행 수가 변했습니다.")
        result[f"{lag}분기전_자료_관측여부"] = result[f"{lag}분기전_전체_점포_수"].notna().astype("int8")
        result[f"{lag}분기전_매출_관측여부"] = result[f"{lag}분기전_매출_관측여부"].fillna(0).astype("int8")
        print(f"  {lag}분기 전 관측: {result[f'{lag}분기전_자료_관측여부'].sum():,}/{original_rows:,}행", flush=True)
    for lag in (4, 8):
        for col in ("점포_수", "전체_점포_수", "폐업_점포_수"):
            result[f"{lag}분기_{col}_변화"] = result[col] - result[f"{lag}분기전_{col}"]
    return result.drop(columns="_분기_순번")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/7] 2021~2025년 점포 CSV 병합", flush=True)
    stores = read_yearly_csvs("점포-상권")
    ensure_unique(stores, KEY, "점포")
    store_counts = stores[["점포_수", "유사_업종_점포_수", "프랜차이즈_점포_수"]]
    if store_counts.isna().any().any() or store_counts.lt(0).any().any():
        raise ValueError("점포 수 열에 결측 또는 음수가 있습니다.")
    total_stores = stores["점포_수"] + stores["프랜차이즈_점포_수"]
    if not total_stores.eq(stores["유사_업종_점포_수"]).all():
        raise ValueError("원본의 전체 점포 수 = 점포_수 + 프랜차이즈_점포_수 관계가 깨졌습니다.")
    stores["전체_점포_수"] = total_stores
    observed_rate = stores["전체_점포_수"].gt(0)
    rate_difference = (
        stores.loc[observed_rate, "폐업_률"]
        - 100 * stores.loc[observed_rate, "폐업_점포_수"]
        / stores.loc[observed_rate, "전체_점포_수"]
    ).abs()
    if rate_difference.isna().any() or rate_difference.gt(0.6).any():
        raise ValueError("폐업_률과 폐업_점포_수/전체_점포_수가 일치하지 않는 원본 행이 있습니다.")
    raw_zero_total_closure = int((stores["전체_점포_수"].eq(0) & stores["폐업_점포_수"].gt(0)).sum())
    print(f"  원본 주의: 전체 점포 0개지만 폐업 기록 양수인 행 {raw_zero_total_closure:,}개", flush=True)
    if len(stores) != 1_528_872:
        print("  참고: 이전에 확인한 1,528,872행과 원본 행 수가 다릅니다.", flush=True)

    print("[2/7] 같은 분기·상권·업종 매출 병합", flush=True)
    sales = read_yearly_csvs("추정매출-상권", KEY + SALES_COLUMNS)
    ensure_unique(sales, KEY, "매출")
    sales["매출_관측여부"] = 1
    sales = sales.rename(columns={c: f"매출_{c}" for c in SALES_COLUMNS})
    features = stores.merge(sales, on=KEY, how="left", validate="one_to_one", sort=False)
    if len(features) != len(stores):
        raise AssertionError("매출 병합 후 행 수가 변했습니다.")
    features["매출_관측여부"] = features["매출_관측여부"].fillna(0).astype("int8")

    print("[3/7] 같은 분기·상권 직장인구 병합 (2026년 제외)", flush=True)
    worker_path = next((RAW / "직장인구-상권").glob("*.csv"))
    workers = pd.read_csv(worker_path, encoding="cp949", usecols=AREA_KEY + WORKER_COLUMNS)
    workers = workers[workers["기준_년분기_코드"].between(20211, 20254)].copy()
    ensure_unique(workers, AREA_KEY, "직장인구")
    workers["직장인구_관측여부"] = 1
    workers = workers.rename(columns={c: f"직장인구_{c}" for c in WORKER_COLUMNS})
    features = features.merge(workers, on=AREA_KEY, how="left", validate="many_to_one", sort=False)
    if len(features) != len(stores):
        raise AssertionError("직장인구 병합 후 행 수가 변했습니다.")
    features["직장인구_관측여부"] = features["직장인구_관측여부"].fillna(0).astype("int8")
    features["예측_대상_년분기_코드"] = next_quarter(features["기준_년분기_코드"])

    print("[4/7] 이전 1·4·8분기 이력과 변화량 생성", flush=True)
    features = add_past_quarter_features(features)

    print("[5/7] 통합 특성 CSV 저장", flush=True)
    write_csv(features, "seoul_quarterly_features_2021_2025.csv")

    print("[6/7] 다음 분기 폐업 관측값 연결", flush=True)
    future = stores[KEY + ["점포_수", "전체_점포_수", "폐업_점포_수"]].copy()
    future["예측_대상_년분기_코드"] = future["기준_년분기_코드"]
    future = future.drop(columns="기준_년분기_코드")
    future = future.rename(columns={
        "점포_수": "다음_분기_점포_수",
        "전체_점포_수": "다음_분기_전체_점포_수",
        "폐업_점포_수": "다음_분기_폐업_점포_수",
    })
    labeled = features.merge(
        future,
        on=["예측_대상_년분기_코드", "상권_코드", "서비스_업종_코드"],
        how="left", validate="one_to_one", sort=False,
    )
    labeled["다음_분기_폐업_발생"] = (
        labeled["다음_분기_폐업_점포_수"].gt(0).where(
            labeled["다음_분기_폐업_점포_수"].notna()
        )
    ).astype("boolean")
    target_year = labeled["예측_대상_년분기_코드"] // 10
    observed = labeled["다음_분기_폐업_점포_수"].notna()
    missing_target = labeled.loc[~observed, KEY + [
        "상권_코드_명", "서비스_업종_코드_명", "점포_수", "프랜차이즈_점포_수",
        "전체_점포_수", "예측_대상_년분기_코드",
    ]].copy()
    missing_target["목표_미관측_사유"] = "다음 분기 동일 상권·업종 행 없음"
    missing_target.loc[
        missing_target["예측_대상_년분기_코드"].eq(20261), "목표_미관측_사유"
    ] = "2026년 1분기 점포 원본 없음"
    write_csv(missing_target, "seoul_unlabeled_target_rows.csv")
    splits = {
        "seoul_train_target_2021_2023.csv": observed & target_year.between(2021, 2023),
        "seoul_validation_target_2024.csv": observed & target_year.eq(2024),
        "seoul_test_target_2025.csv": observed & target_year.eq(2025),
    }

    print("[7/7] 목표 연도 기준 시계열 분할 및 검증", flush=True)
    report = {
        "feature_rows": int(len(features)),
        "feature_unique_keys": bool(not features.duplicated(KEY).any()),
        "sales_observed_rows": int(features["매출_관측여부"].sum()),
        "worker_observed_rows": int(features["직장인구_관측여부"].sum()),
        "past_quarter_observed_rows": {
            str(lag): int(features[f"{lag}분기전_자료_관측여부"].sum()) for lag in (1, 4, 8)
        },
        "observed_target_rows": int(observed.sum()),
        "missing_next_quarter_rows": int((~observed).sum()),
        "missing_target_reason_counts": {
            str(reason): int(count) for reason, count in
            missing_target["목표_미관측_사유"].value_counts().items()
        },
        "store_count_definition": {
            "전체_점포_수": "점포_수 + 프랜차이즈_점포_수; 원본 유사_업종_점포_수와 전체 행 일치",
            "점포_수": "원본 명칭 그대로 보존; 전체 점포 수로 사용하지 않음",
        },
        "raw_zero_total_with_positive_closure": raw_zero_total_closure,
        "splits": {},
    }
    for filename, mask in splits.items():
        part = labeled.loc[mask].copy()
        if part.empty or part.duplicated(KEY).any():
            raise AssertionError(f"{filename}: 비었거나 키가 중복되었습니다.")
        write_csv(part, filename)
        report["splits"][filename] = {
            "rows": int(len(part)),
            "positive_events": int(part["다음_분기_폐업_발생"].sum()),
            "positive_fraction": float(part["다음_분기_폐업_발생"].mean()),
            "target_quarters": sorted(part["예측_대상_년분기_코드"].unique().tolist()),
        }
    selected = sum(int(mask.sum()) for mask in splits.values())
    if selected != int(observed.sum()):
        raise AssertionError("관측된 목표 행이 분할 과정에서 누락되었습니다.")
    if 20261 not in features["예측_대상_년분기_코드"].values:
        raise AssertionError("2025년 4분기에서 2026년 1분기로의 분기 변환 실패")
    with (OUT / "seoul_data_preparation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
