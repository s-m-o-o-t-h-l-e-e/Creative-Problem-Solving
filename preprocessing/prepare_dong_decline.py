from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "prepared" / "seoul_quarterly_features_2021_2025.csv"
AREAS = ROOT / "data" / "raw" / "서울시_상권분석서비스_영역-상권.zip"
OUT = ROOT / "data" / "prepared" / "dong_decline"
KEY = ["기준_년분기_코드", "자치구", "행정동", "서비스_업종_코드"]
HISTORY = ["전체_점포_수", "개업_점포_수", "폐업_점포_수", "매출_금액"]
TARGET = "다음_분기_순감소"


def read_area_locations() -> pd.DataFrame:
    with zipfile.ZipFile(AREAS) as archive:
        payload = {name.rsplit(".", 1)[-1]: archive.read(name) for name in archive.namelist()}
    reader = shapefile.Reader(
        shp=io.BytesIO(payload["shp"]), shx=io.BytesIO(payload["shx"]),
        dbf=io.BytesIO(payload["dbf"]), encoding="utf-8",
    )
    areas = pd.DataFrame([{
        "상권_코드": int(row["TRDAR_CD"]),
        "자치구": row["SIGNGU_CD_"], "행정동": row["ADSTRD_CD_"],
    } for row in (record.as_dict() for record in reader.iterRecords())])
    if areas["상권_코드"].duplicated().any() or areas[["자치구", "행정동"]].isna().any().any():
        raise ValueError("상권-행정동 매핑이 비었거나 중복됩니다.")
    return areas


def read_source() -> pd.DataFrame:
    columns = ["기준_년분기_코드", "상권_코드", "서비스_업종_코드",
               "전체_점포_수", "개업_점포_수", "폐업_점포_수",
               "매출_당월_매출_금액", "매출_관측여부",
               "직장인구_총_직장_인구_수", "직장인구_관측여부"]
    source = pd.read_csv(SOURCE, usecols=columns, encoding="utf-8-sig")
    if source.duplicated(["기준_년분기_코드", "상권_코드", "서비스_업종_코드"]).any():
        raise ValueError("입력 상권×업종×분기 키가 중복됩니다.")
    if source[["전체_점포_수", "개업_점포_수", "폐업_점포_수"]].isna().any().any():
        raise ValueError("점포·개업·폐업 건수가 비었습니다.")
    return source


def aggregate_dong(source: pd.DataFrame, areas: pd.DataFrame) -> pd.DataFrame:
    joined = source.merge(areas, on="상권_코드", how="left", validate="many_to_one", sort=False)
    if joined[["자치구", "행정동"]].isna().any().any():
        raise ValueError("행정동을 찾지 못한 상권이 있습니다.")
    group = joined.groupby(KEY, sort=False, observed=True)
    result = group.agg(
        상권_수=("상권_코드", "nunique"),
        전체_점포_수=("전체_점포_수", "sum"),
        개업_점포_수=("개업_점포_수", "sum"),
        폐업_점포_수=("폐업_점포_수", "sum"),
        매출_금액=("매출_당월_매출_금액", "sum"),
        매출_관측_상권수=("매출_관측여부", "sum"),
        직장인구_평균=("직장인구_총_직장_인구_수", "mean"),
        직장인구_관측_상권수=("직장인구_관측여부", "sum"),
    ).reset_index()
    result.loc[result["매출_관측_상권수"].eq(0), "매출_금액"] = np.nan
    result["매출_관측_비율"] = result["매출_관측_상권수"] / result["상권_수"]
    result["직장인구_관측_비율"] = result["직장인구_관측_상권수"] / result["상권_수"]
    result["_분기순번"] = (result["기준_년분기_코드"] // 10) * 4 + result["기준_년분기_코드"] % 10 - 1
    result["분기"] = result["기준_년분기_코드"] % 10
    result["점포당_매출"] = result["매출_금액"] / result["전체_점포_수"].replace(0, np.nan)
    result["현재_순개업_수"] = result["개업_점포_수"] - result["폐업_점포_수"]
    result["현재_폐업_비율"] = result["폐업_점포_수"] / (result["전체_점포_수"] + 1)
    if len(result) > len(source) or result.duplicated(KEY).any():
        raise AssertionError("행정동 집계 결과 키가 잘못되었습니다.")
    return result


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    keys = ["_분기순번", "자치구", "행정동", "서비스_업종_코드"]
    history = result[keys + HISTORY]
    for lag in (1, 2, 3, 4):
        previous = history.copy()
        previous["_분기순번"] += lag
        previous = previous.rename(columns={col: f"{lag}분기전_{col}" for col in HISTORY})
        size = len(result)
        result = result.merge(previous, on=keys, how="left", validate="one_to_one", sort=False)
        if len(result) != size:
            raise AssertionError("이력 병합으로 행 수가 변했습니다.")
        result[f"{lag}분기전_관측"] = result[f"{lag}분기전_전체_점포_수"].notna().astype("int8")
    result["1분기_점포_증감"] = result["전체_점포_수"] - result["1분기전_전체_점포_수"]
    result["4분기_점포_증감"] = result["전체_점포_수"] - result["4분기전_전체_점포_수"]
    recent_closures = result[["폐업_점포_수"] + [f"{lag}분기전_폐업_점포_수" for lag in (1, 2, 3)]]
    recent_openings = result[["개업_점포_수"] + [f"{lag}분기전_개업_점포_수" for lag in (1, 2, 3)]]
    result["최근4분기_폐업_합계"] = recent_closures.sum(axis=1, min_count=1)
    result["최근4분기_개업_합계"] = recent_openings.sum(axis=1, min_count=1)
    result["최근4분기_폐업_발생횟수"] = recent_closures.gt(0).sum(axis=1)
    result["최근4분기_이력수"] = recent_closures.notna().sum(axis=1)
    return result


def add_target(frame: pd.DataFrame) -> pd.DataFrame:
    future = frame[["_분기순번", "자치구", "행정동", "서비스_업종_코드",
                    "전체_점포_수", "개업_점포_수", "폐업_점포_수"]].copy()
    future["_분기순번"] -= 1
    future = future.rename(columns={name: f"다음_분기_{name}" for name in
                                    ("전체_점포_수", "개업_점포_수", "폐업_점포_수")})
    result = frame.merge(future, on=["_분기순번", "자치구", "행정동", "서비스_업종_코드"],
                         how="left", validate="one_to_one", sort=False)
    result["예측_대상_년분기_코드"] = (
        result["기준_년분기_코드"] // 10 + result["분기"].eq(4).astype(int)
    ) * 10 + result["분기"].mod(4) + 1
    observed = result["다음_분기_전체_점포_수"].notna()
    event = (result["다음_분기_전체_점포_수"].lt(result["전체_점포_수"])
             & result["다음_분기_폐업_점포_수"].gt(result["다음_분기_개업_점포_수"]))
    result[TARGET] = event.where(observed).astype("boolean")
    result["다음_분기_점포_증감"] = result["다음_분기_전체_점포_수"] - result["전체_점포_수"]
    return result.drop(columns="_분기순번")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/5] 2021~2025년 기존 전처리 특성표와 상권 위치 읽기", flush=True)
    source, areas = read_source(), read_area_locations()
    print(f"  원본 특성 {len(source):,}행, 상권 위치 {len(areas):,}개", flush=True)
    print("[2/5] 행정동×업종×분기 집계", flush=True)
    aggregate = aggregate_dong(source, areas)
    del source
    print(f"  집계 {len(aggregate):,}행", flush=True)
    print("[3/5] 정확한 이전 1~4분기 이력 추가", flush=True)
    featured = add_history(aggregate)
    del aggregate
    featured.to_csv(OUT / "dong_quarter_features.csv", index=False, encoding="utf-8-sig")
    print(f"  미래 정답을 제외한 전체 특성: {len(featured):,}행", flush=True)
    print("[4/5] 다음 분기 순감소 정답과 목표 연도별 분할", flush=True)
    labeled = add_target(featured)
    del featured
    year = labeled["예측_대상_년분기_코드"] // 10
    observed = labeled[TARGET].notna()
    active = labeled["전체_점포_수"].gt(0)
    splits = {
        "train_2021_2023.csv": observed & active & year.between(2021, 2023),
        "validation_2024.csv": observed & active & year.eq(2024),
        "test_2025.csv": observed & active & year.eq(2025),
        "forecast_2026q1.csv": active & labeled["예측_대상_년분기_코드"].eq(20261),
    }
    print("[5/5] 학습·검증·회고 시험·예측 입력 저장", flush=True)
    report = {"original_area_rows": 1_528_872, "dong_quarter_rows": len(labeled),
              "missing_next_quarter": int((~observed).sum()),
              "inactive_dong_industry_rows": int((~active).sum()), "splits": {}}
    target_only = ["다음_분기_전체_점포_수", "다음_분기_개업_점포_수",
                   "다음_분기_폐업_점포_수", "다음_분기_점포_증감", TARGET]
    for filename, mask in splits.items():
        part = labeled.loc[mask].copy()
        if filename.startswith("forecast"):
            part = part.drop(columns=target_only)
        part.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
        report["splits"][filename] = {"rows": len(part),
            "positive_fraction": float(part[TARGET].mean()) if TARGET in part else None}
        print(f"  {filename}: {len(part):,}행"
              + (f", 순감소 {part[TARGET].mean():.2%}" if TARGET in part else ""), flush=True)
    (OUT / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
