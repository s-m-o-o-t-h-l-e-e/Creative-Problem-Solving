from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "prepared" / "dong_decline" / "dong_quarter_features.csv"
OUT = ROOT / "data" / "prepared" / "annual_dong_decline"
KEY = ["_분기순번", "자치구", "행정동", "서비스_업종_코드"]
TARGET = "1년뒤_순감소"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/3] 행정동×업종 분기 특성 읽기", flush=True)
    frame = pd.read_csv(SOURCE, encoding="utf-8-sig")
    if frame.duplicated(KEY).any():
        raise ValueError("행정동·업종·분기 키가 중복됩니다.")
    source = frame[KEY + ["전체_점포_수", "개업_점포_수", "폐업_점포_수"]]
    print("[2/3] 다음 1~4분기 정답 전용 열 연결", flush=True)
    for step in (1, 2, 3, 4):
        future = source.copy()
        future["_분기순번"] -= step
        future = future.rename(columns={name: f"미래{step}분기_{name}" for name in
                                        ("전체_점포_수", "개업_점포_수", "폐업_점포_수")})
        size = len(frame)
        frame = frame.merge(future, on=KEY, how="left", validate="one_to_one", sort=False)
        if len(frame) != size:
            raise AssertionError("미래 분기 정답 연결로 행 수가 변했습니다.")
    future_cols = [f"미래{step}분기_{name}" for step in (1, 2, 3, 4)
                   for name in ("전체_점포_수", "개업_점포_수", "폐업_점포_수")]
    observed = frame[future_cols].notna().all(axis=1)
    frame["미래1년_개업_합계"] = frame[[f"미래{step}분기_개업_점포_수" for step in (1, 2, 3, 4)]].sum(
        axis=1, min_count=4)
    frame["미래1년_폐업_합계"] = frame[[f"미래{step}분기_폐업_점포_수" for step in (1, 2, 3, 4)]].sum(
        axis=1, min_count=4)
    frame["미래1년_점포_증감"] = frame["미래4분기_전체_점포_수"] - frame["전체_점포_수"]
    event = (frame["미래1년_점포_증감"].lt(0)
             & frame["미래1년_폐업_합계"].gt(frame["미래1년_개업_합계"]))
    frame[TARGET] = event.where(observed).astype("boolean")
    frame["예측_대상_년분기_코드"] = frame["기준_년분기_코드"] + 10
    active = frame["전체_점포_수"].gt(0)
    target_year = frame["예측_대상_년분기_코드"] // 10
    masks = {
        "train_2022_2023.csv": observed & active & target_year.between(2022, 2023),
        "validation_2024.csv": observed & active & target_year.eq(2024),
        "test_2025.csv": observed & active & target_year.eq(2025),
        "forecast_2026q4.csv": active & frame["기준_년분기_코드"].eq(20254),
    }
    print("[3/3] 시간순 분할 저장", flush=True)
    report = {"source_rows": len(frame), "missing_four_future_quarters": int((~observed).sum()),
              "missing_because_2026_raw_absent": int(((~observed) & target_year.eq(2026)).sum()),
              "missing_inside_2022_2025": int(((~observed) & target_year.between(2022, 2025)).sum()),
              "inactive_dong_industry_rows": int((~active).sum()), "splits": {}}
    target_cols = future_cols + ["미래1년_개업_합계", "미래1년_폐업_합계",
                                 "미래1년_점포_증감", TARGET]
    for filename, mask in masks.items():
        part = frame.loc[mask].copy()
        if filename.startswith("forecast"):
            part = part.drop(columns=target_cols)
        part = part.drop(columns="_분기순번")
        part.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
        report["splits"][filename] = {"rows": len(part),
            "positive_fraction": float(part[TARGET].mean()) if TARGET in part else None}
        print(f"  {filename}: {len(part):,}행"
              + (f", 순감소 {part[TARGET].mean():.2%}" if TARGET in part else ""), flush=True)
    (OUT / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
