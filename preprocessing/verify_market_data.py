from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data/prepared/dong_decline/dong_quarter_features.csv"
DATA = ROOT / "data/prepared/market_risk"
KEY = ["_분기순번", "자치구", "행정동", "서비스_업종_코드"]
VALUES = ["전체_점포_수", "개업_점포_수", "폐업_점포_수"]


def main() -> None:
    print("[검증] 다음 4개 분기 원본으로 모든 학습·검증·시험 정답 재구성", flush=True)
    history = pd.read_csv(SOURCE, usecols=KEY + VALUES, encoding="utf-8-sig")
    if history.duplicated(KEY).any():
        raise ValueError("행정동·업종·분기 키 중복")
    names = ("train_2022_2023.csv", "validation_2024.csv", "test_2025.csv")
    columns = ["기준_년분기_코드", "예측_대상_년분기_코드", "자치구", "행정동",
               "서비스_업종_코드", "전체_점포_수", "1년뒤_순감소"]
    labeled = pd.concat([
        pd.read_csv(DATA / name, usecols=columns, encoding="utf-8-sig") for name in names
    ], ignore_index=True)
    labeled["_분기순번"] = (
        labeled["기준_년분기_코드"] // 10 * 4 + labeled["기준_년분기_코드"] % 10 - 1
    )
    reconstructed = labeled
    for step in (1, 2, 3, 4):
        future = history.copy()
        future["_분기순번"] -= step
        future = future.rename(columns={column: f"{step}후_{column}" for column in VALUES})
        reconstructed = reconstructed.merge(future, on=KEY, how="left", validate="many_to_one", sort=False)
    future_columns = [f"{step}후_{column}" for step in (1, 2, 3, 4) for column in VALUES]
    missing = int(reconstructed[future_columns].isna().any(axis=1).sum())
    opening = reconstructed[[f"{step}후_개업_점포_수" for step in (1, 2, 3, 4)]].sum(axis=1)
    closing = reconstructed[[f"{step}후_폐업_점포_수" for step in (1, 2, 3, 4)]].sum(axis=1)
    count_decline = reconstructed["4후_전체_점포_수"].lt(reconstructed["전체_점포_수"])
    closures_exceed_openings = closing.gt(opening)
    expected = count_decline & closures_exceed_openings
    mismatches = int((expected != reconstructed["1년뒤_순감소"].astype(bool)).sum())
    lead = int((reconstructed["예측_대상_년분기_코드"]
                <= reconstructed["기준_년분기_코드"]).sum())
    key = ["자치구", "행정동", "서비스_업종_코드"]
    q4 = history.loc[history["_분기순번"].eq(2023 * 4 + 3), key + ["전체_점포_수"]]
    q1 = history.loc[history["_분기순번"].eq(2024 * 4), key + ["전체_점포_수"]]
    continuity = q4.merge(q1, on=key, how="outer", indicator=True,
                          suffixes=("_2023q4", "_2024q1"), validate="one_to_one")
    matched = continuity["_merge"].eq("both")
    previous = continuity.loc[matched, "전체_점포_수_2023q4"]
    next_count = continuity.loc[matched, "전체_점포_수_2024q1"]
    abrupt = (next_count - previous).abs().gt(previous.clip(lower=1) * .5)
    report = {"checked_rows": len(reconstructed), "missing_future_quarters": missing,
              "label_mismatches": mismatches, "invalid_time_order": lead,
              "target_definition_audit": {
                  "store_count_decline_only_rows": int((count_decline & ~closures_exceed_openings).sum()),
                  "closures_exceed_openings_only_rows": int((~count_decline & closures_exceed_openings).sum()),
                  "both_conditions_positive_rows": int(expected.sum()),
                  "neither_condition_rows": int((~count_decline & ~closures_exceed_openings).sum()),
                  "meaning": "1-year net store-count decline AND 4-quarter excess reported closures; not observed overcapacity",
              },
              "mapped_2023q4_to_2024q1_key_continuity": {
                  "matched": int(matched.sum()),
                  "only_2023q4": int(continuity["_merge"].eq("left_only").sum()),
                  "only_2024q1": int(continuity["_merge"].eq("right_only").sum()),
                  "matched_over_50pct_store_count_change": int(abrupt.sum()),
                  "limitation": "2023 area-to-dong map applied to both years; continuity does not validate 2024 boundary equivalence or explain changes",
              }}
    (DATA / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report, flush=True)
    if missing or mismatches or lead:
        raise AssertionError("전처리 검증 실패")


if __name__ == "__main__":
    main()
