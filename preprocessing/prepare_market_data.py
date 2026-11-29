from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "preprocessing"))
import prepare_data
import prepare_dong_decline
import prepare_annual_dong_decline
import verify_market_data

SOURCE = ROOT / "data/prepared/annual_dong_decline"
DONG_SOURCE = ROOT / "data/prepared/dong_decline/dong_quarter_features.csv"
OUTPUT = ROOT / "data/prepared/market_risk"
FILES = ("train_2022_2023.csv", "validation_2024.csv", "test_2025.csv", "forecast_2026q4.csv")
AUX = ROOT / "data/raw/자치구_보조자료"


def read_neighborhood() -> pd.DataFrame:
    """Aggregate current-quarter peers before any future-label row filtering."""
    keys = ["기준_년분기_코드", "자치구", "행정동"]
    cols = keys + ["전체_점포_수", "개업_점포_수", "폐업_점포_수"]
    source = pd.read_csv(DONG_SOURCE, usecols=cols, encoding="utf-8-sig")
    group = source.groupby(keys, sort=False)
    peer = group.agg(
        동내_총점포수=("전체_점포_수", "sum"),
        동내_활성업종수=("전체_점포_수", lambda values: int(values.gt(0).sum())),
        _동내개업수=("개업_점포_수", "sum"),
        _동내폐업수=("폐업_점포_수", "sum"),
    ).reset_index()
    denominator = peer["동내_총점포수"].clip(lower=1)
    peer["동내_현재순개업률"] = (peer["_동내개업수"] - peer["_동내폐업수"]) / denominator
    peer["동내_현재폐업률"] = peer["_동내폐업수"] / denominator
    return peer.drop(columns=["_동내개업수", "_동내폐업수"])


def read_industry_context() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Current and exactly four-quarter-old industry totals, without labels."""
    cols = ["기준_년분기_코드", "자치구", "서비스_업종_코드",
            "전체_점포_수", "폐업_점포_수"]
    source = pd.read_csv(DONG_SOURCE, usecols=cols, encoding="utf-8-sig")
    results = []
    for keys, prefix in (
        (["기준_년분기_코드", "서비스_업종_코드"], "서울_동종업종"),
        (["기준_년분기_코드", "자치구", "서비스_업종_코드"], "자치구_동종업종"),
    ):
        totals = source.groupby(keys, as_index=False, sort=False).agg(
            _점포수=("전체_점포_수", "sum"), _폐업수=("폐업_점포_수", "sum")
        )
        totals["_분기순번"] = quarter_index(totals["기준_년분기_코드"])
        old = totals[[*keys[1:], "_분기순번", "_점포수"]].copy()
        old["_분기순번"] += 4
        old = old.rename(columns={"_점포수": "_4분기전점포수"})
        totals = totals.merge(old, on=[*keys[1:], "_분기순번"],
                              how="left", validate="one_to_one", sort=False)
        totals[f"{prefix}_폐업률"] = totals["_폐업수"] / totals["_점포수"].clip(lower=1)
        totals[f"{prefix}_4분기증감률"] = (
            (totals["_점포수"] - totals["_4분기전점포수"])
            / totals["_4분기전점포수"].clip(lower=1)
        )
        results.append(totals[keys + [f"{prefix}_폐업률", f"{prefix}_4분기증감률"]])
    return tuple(results)


def add_industry_context(frame: pd.DataFrame, sources: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    size = len(frame)
    for source, keys in zip(sources, (
        ["기준_년분기_코드", "서비스_업종_코드"],
        ["기준_년분기_코드", "자치구", "서비스_업종_코드"],
    )):
        frame = frame.merge(source, on=keys, how="left", validate="many_to_one", sort=False)
        if len(frame) != size:
            raise AssertionError("업종 추세 연결로 행 수가 바뀌었습니다")
    if frame["서울_동종업종_폐업률"].isna().any() or frame["자치구_동종업종_폐업률"].isna().any():
        raise ValueError("현재 분기의 동종 업종 추세가 없습니다")
    return frame


def add_neighborhood(frame: pd.DataFrame, peer: pd.DataFrame) -> pd.DataFrame:
    keys = ["기준_년분기_코드", "자치구", "행정동"]
    result = frame.merge(peer, on=keys, how="left", validate="many_to_one", sort=False)
    if len(result) != len(frame) or result["동내_총점포수"].isna().any():
        raise ValueError("동네 단위 현재 분기 자료 연결 실패")
    result["동내_동종업종점유율"] = result["전체_점포_수"] / result["동내_총점포수"].clip(lower=1)
    if result["동내_동종업종점유율"].gt(1).any():
        raise AssertionError("동종업종 점유율이 1을 초과했습니다")
    return result


def quarter_index(codes: pd.Series) -> pd.Series:
    codes = codes.astype(int)
    if not codes.mod(10).between(1, 4).all():
        raise ValueError("보조 자료의 분기 코드가 잘못되었습니다")
    return codes.floordiv(10) * 4 + codes.mod(10) - 1


def read_auxiliary() -> pd.DataFrame:
    """Load district-level demand/cost proxies; never use a future quarter."""
    foot = pd.read_csv(AUX / "유동인구_자치구.csv", encoding="utf-8-sig")
    rent = pd.read_csv(AUX / "임대료_자치구.csv", encoding="utf-8-sig")
    rent = rent.loc[rent["자치구_코드_명"].ne("서울시 전체")].copy()
    extracted = rent["기준_년분기_코드"].str.extract(r"^(\d{4})년 ([1-4])분기$")
    if extracted.isna().any().any():
        raise ValueError("임대료 분기 문자열을 해석할 수 없습니다")
    rent["기준_년분기_코드"] = extracted[0].astype(int) * 10 + extracted[1].astype(int)
    foot = foot.rename(columns={"자치구_코드_명": "자치구", "총_유동인구_수": "자치구_유동인구",
                                "연령대_20_유동인구_수": "자치구_20대유동인구",
                                "연령대_30_유동인구_수": "자치구_30대유동인구"})
    rent = rent.rename(columns={"자치구_코드_명": "자치구", "전체임대료": "자치구_임대료"})
    pieces = []
    for source, columns in ((foot, ["자치구_유동인구", "자치구_20대유동인구", "자치구_30대유동인구"]),
                            (rent, ["자치구_임대료"])):
        if source.duplicated(["자치구", "기준_년분기_코드"]).any():
            raise ValueError("자치구·분기 보조 자료 키가 중복되었습니다")
        source["_보조분기"] = quarter_index(source["기준_년분기_코드"])
        pieces.append(source[["자치구", "_보조분기"] + columns])
    return pieces


def add_auxiliary(frame: pd.DataFrame, sources: list[pd.DataFrame]) -> pd.DataFrame:
    frame = frame.copy()
    frame["_원래순서"] = np.arange(len(frame))
    frame["_입력분기"] = quarter_index(frame["기준_년분기_코드"])
    for source, prefix, values in (
        (sources[0], "유동인구", ["자치구_유동인구", "자치구_20대유동인구", "자치구_30대유동인구"]),
        (sources[1], "임대료", ["자치구_임대료"]),
    ):
        right = source.rename(columns={"_보조분기": f"_{prefix}_관측분기"})
        frame = pd.merge_asof(
            frame.sort_values("_입력분기"), right.sort_values(f"_{prefix}_관측분기"),
            left_on="_입력분기", right_on=f"_{prefix}_관측분기", by="자치구",
            direction="backward", allow_exact_matches=True,
        )
        observed = frame[f"_{prefix}_관측분기"].notna()
        frame[f"{prefix}_관측여부"] = frame[f"_{prefix}_관측분기"].eq(frame["_입력분기"]).astype("int8")
        frame[f"{prefix}_경과분기"] = frame["_입력분기"] - frame[f"_{prefix}_관측분기"]
        if (frame.loc[observed, f"{prefix}_경과분기"] < 0).any():
            raise AssertionError("미래 보조 자료가 입력 특성에 들어갔습니다")
        frame = frame.drop(columns=f"_{prefix}_관측분기")
    frame["자치구_20_30대유동인구비율"] = (
        (frame["자치구_20대유동인구"] + frame["자치구_30대유동인구"])
        / frame["자치구_유동인구"].replace(0, np.nan)
    )
    if len(frame) != frame["_원래순서"].nunique():
        raise AssertionError("보조 자료 연결로 행 수가 바뀌었습니다")
    return frame.sort_values("_원래순서").drop(columns=["_원래순서", "_입력분기"]).reset_index(drop=True)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Rates and trends use only current and past-quarter values."""
    frame = frame.copy()
    current = frame["전체_점포_수"].astype(float)
    denominator = current.clip(lower=1)
    frame["현재_개업률"] = frame["개업_점포_수"] / denominator
    frame["최근4분기_순개업률"] = (
        frame["최근4분기_개업_합계"] - frame["최근4분기_폐업_합계"]
    ) / denominator
    frame["최근4분기_폐업률"] = frame["최근4분기_폐업_합계"] / denominator
    frame["최근4분기_개업률"] = frame["최근4분기_개업_합계"] / denominator
    for lag in (1, 2, 3, 4):
        previous = frame[f"{lag}분기전_전체_점포_수"]
        frame[f"{lag}분기_상대점포증감"] = (current - previous) / previous.clip(lower=1)
        frame[f"{lag}분기전_폐업률"] = (
            frame[f"{lag}분기전_폐업_점포_수"] / previous.clip(lower=1)
        )
        frame[f"{lag}분기전_개업률"] = (
            frame[f"{lag}분기전_개업_점포_수"] / previous.clip(lower=1)
        )
    frame["최근2분기_순개업"] = (
        frame["개업_점포_수"] + frame["1분기전_개업_점포_수"]
        - frame["폐업_점포_수"] - frame["1분기전_폐업_점포_수"]
    )
    frame["최근4분기_순개업"] = frame["최근4분기_개업_합계"] - frame["최근4분기_폐업_합계"]
    frame["과거대비_최근순개업변화"] = (
        frame["최근2분기_순개업"]
        - frame["2분기전_개업_점포_수"] - frame["3분기전_개업_점포_수"]
        + frame["2분기전_폐업_점포_수"] + frame["3분기전_폐업_점포_수"]
    )
    frame["점포당_직장인구"] = frame["직장인구_평균"] / denominator
    numeric = frame.select_dtypes(include="number").columns
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    return frame


def main() -> None:
    print("[1/6] 원본 CSV에서 서울 상권 분기 자료 재생성", flush=True)
    prepare_data.main()
    print("[2/6] 행정동·업종별 시점 자료 재생성", flush=True)
    prepare_dong_decline.main()
    print("[3/6] 1년 뒤 점포 순감소 정답 재생성", flush=True)
    prepare_annual_dong_decline.main()
    print("[4/6] 관측 정답과 시간 분할 확인", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = read_auxiliary()
    peer = read_neighborhood()
    industry_context = read_industry_context()
    print("  자치구 보조 자료: 유동인구·임대료 (관측 시점 이전 값만 연결)", flush=True)
    print("  동네 특성: 정답 행 제외 이전 전체 분기 자료에서 계산", flush=True)
    report = {"target": "1년뒤_순감소", "source": "2021~2025 서울시 점포·매출·직장인구 원본",
              "auxiliary": "자치구 평균 유동인구·임대료; 두 자료 모두 2025Q2까지; 미래값 사용 금지",
              "neighborhood": "동·분기 전체 업종 점포수·활성업종수·현재 변동률; 정답 필터 이전 자료에서 생성",
              "industry_context": "같은 분기 서울·자치구 동종 업종 폐업률 및 정확한 4분기 점포 증감률; 미래 정답 열 미사용",
              "spatial_caveat": "2023 상권영역을 전 연도에 적용; 2024 경계 변경과 완전한 일치 미검증",
              "splits": {}}
    for filename in FILES:
        print(f"[5/6] 현재·과거 분기 특성 생성: {filename}", flush=True)
        frame = pd.read_csv(SOURCE / filename, encoding="utf-8-sig")
        frame = add_features(frame)
        frame = add_neighborhood(frame, peer)
        frame = add_industry_context(frame, industry_context)
        frame = add_auxiliary(frame, sources)
        if filename.startswith("forecast"):
            assert "1년뒤_순감소" not in frame.columns
        elif frame["1년뒤_순감소"].isna().any():
            raise ValueError(f"{filename}: 정답 결측")
        if not filename.startswith("forecast"):
            if not (frame["예측_대상_년분기_코드"] > frame["기준_년분기_코드"]).all():
                raise ValueError(f"{filename}: 정답이 입력 시점보다 미래가 아닙니다")
        frame.to_csv(OUTPUT / filename, index=False, encoding="utf-8-sig")
        report["splits"][filename] = {
            "rows": len(frame), "positive_rate": None if filename.startswith("forecast") else float(frame["1년뒤_순감소"].mean()),
            "foot_traffic_current_quarter_fraction": float(frame["유동인구_관측여부"].mean()),
            "rent_current_quarter_fraction": float(frame["임대료_관측여부"].mean()),
            "foot_traffic_max_age_quarters": int(frame["유동인구_경과분기"].max()),
            "rent_max_age_quarters": int(frame["임대료_경과분기"].max()),
        }
        print(f"  {len(frame):,}행 저장", flush=True)
    (OUTPUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    verify_market_data.main()
    print("[6/6] 전처리 완료", flush=True)


if __name__ == "__main__":
    main()
