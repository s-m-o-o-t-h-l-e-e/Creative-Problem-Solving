"use strict";

// const MAP_CLIENT_ID = "Naver_MAP_CLIENT_ID";
const errorMessage = document.getElementById("map-error");
const statusMessage = document.getElementById("map-status");
const locateButton = document.getElementById("locate-button");
const zoomInButton = document.getElementById("zoom-in-button");
const zoomOutButton = document.getElementById("zoom-out-button");
const modelSelect = document.getElementById("model-select");
const industrySelect = document.getElementById("industry-select");
const districtSelect = document.getElementById("district-select");
const candidateSection = document.getElementById("candidate-section");
const candidateList = document.getElementById("candidate-list");
const riskSummary = document.getElementById("risk-summary");
const searchPanel = document.getElementById("search-panel");
const panelToggle = document.getElementById("panel-toggle");
const panelToggleArrow = panelToggle.querySelector(".panel-toggle-arrow");
const panelToggleText = panelToggle.querySelector(".panel-toggle-text");
const MODEL_LABELS = {
  ridge: "Ridge", randomforest: "Random Forest",
  logistic_regression: "Logistic Regression",
  histgradientboosting: "HistGradientBoosting",
  lightgbm: "LightGBM"
};
const GRADE_LABELS = {
  "높음": "우선 검토", "보통": "추가 확인",
  "낮음": "신중 검토", "자료부족": "자료 부족"
};
const MIN_ZOOM = 6;
const MAX_ZOOM = 18;
let sdkFailed = false;
let mapCreated = false;
let map;
let locationMarker;
let riskRows = [];
let baseRows = [];
let modelResults = {};
let pendingTraining = new Set();
let riskDataState = "loading";
let riskMarkers = [];
let riskInfoWindow;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, character => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[character]);
}

panelToggle.addEventListener("click", () => {
  const collapsed = document.body.classList.toggle("panel-collapsed");
  searchPanel.inert = collapsed;
  panelToggle.setAttribute("aria-expanded", String(!collapsed));
  panelToggle.setAttribute("aria-label", collapsed ? "검색 패널 열기" : "검색 패널 닫기");
  panelToggle.title = collapsed ? "검색 패널 열기" : "검색 패널 닫기";
  panelToggleArrow.textContent = collapsed ? "›" : "‹";
  panelToggleText.textContent = collapsed ? "열기" : "접기";
});

function clearRiskMarkers() {
  for (const marker of riskMarkers) marker.setMap(null);
  riskMarkers = [];
}

function addRiskMarker(latitude, longitude, html, onClick) {
  const marker = new window.naver.maps.Marker({
    map,
    position: new window.naver.maps.LatLng(latitude, longitude),
    icon: { content: html, anchor: new window.naver.maps.Point(0, 15) }
  });
  window.naver.maps.Event.addListener(marker, "click", () => onClick(marker));
  riskMarkers.push(marker);
}

function groupRows(rows, keyFunction) {
  const groups = new Map();
  for (const row of rows) {
    const key = keyFunction(row);
    if (!groups.has(key)) groups.set(key, { name: key, count: 0, high: 0, lat: 0, lng: 0 });
    const group = groups.get(key);
    group.count += 1;
    group.high += row["창업검토"] === "높음" ? 1 : 0;
    group.lat += row["위도"];
    group.lng += row["경도"];
  }
  return [...groups.values()].map(group => ({
    ...group, lat: group.lat / group.count, lng: group.lng / group.count
  }));
}

function quantile(values, fraction) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * fraction;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

function getGradeContext(row) {
  const peers = riskRows.filter(item => item["업종코드"] === row["업종코드"]);
  const rents = [...new Map(baseRows.filter(item => item["자치구임대료"] !== null)
    .map(item => [item["자치구"], Number(item["자치구임대료"])] )).values()];
  const sales = peers.filter(item => item["매출근거충분"] && item["점포당매출"] !== null)
    .map(item => Number(item["점포당매출"]));
  return {
    riskHigh: quantile(peers.map(item => Number(item["위험점수"])), 2 / 3),
    rentMedian: quantile(rents, .5),
    rentHigh: quantile(rents, .75),
    salesLow: quantile(sales, .25)
  };
}

function gradeExplanation(row, context) {
  const grade = row["창업검토"];
  if (grade === "높음") return "같은 업종의 다른 동네보다 점포 감소 위험이 낮은 편이고, 구 임대료와 동종 점포 수도 검토 기준에 맞습니다." +
    (row["매출근거충분"] ? " 관측된 매출도 같은 업종의 중간 이상입니다." : "");
  if (grade === "자료부족") return "구 단위 임대료 자료가 없어 색을 판단하기 어렵습니다.";
  if (grade === "보통") return "신중히 볼 위험 신호는 없지만, 우선 검토에 필요한 조건을 모두 충족하지는 않았습니다.";
  const reasons = [];
  // JSON 점수는 소수 첫째 자리로 반올림되어 있어 경계값 근처는 단정하지 않는다.
  if (context.riskHigh !== null && row["위험점수"] > context.riskHigh + .1) {
    reasons.push("같은 업종의 서울 동네 중 점포 감소 위험이 높은 편입니다");
  }
  if (context.rentHigh !== null && row["자치구임대료"] > context.rentHigh + .1) {
    reasons.push("구 단위 임대료가 서울에서 높은 편입니다");
  }
  if (row["매출근거충분"] && context.salesLow !== null &&
      row["점포당매출"] < context.salesLow - 1) {
    reasons.push("관측된 점포당 매출이 같은 업종에서 낮은 편입니다");
  }
  return reasons.length ? `${reasons.join(". ")}.` :
    "같은 업종의 점수, 구 임대료 또는 관측 매출에서 신중히 볼 신호가 있습니다.";
}

function showDetails(row) {
  const context = getGradeContext(row);
  const grade = GRADE_LABELS[row["창업검토"]] || "자료 부족";
  const gradeClass = { "높음": "high", "보통": "medium", "낮음": "low", "자료부족": "missing" }[row["창업검토"]];
  const rentLevel = row["자치구임대료"] === null ? "자료 없음" :
    row["자치구임대료"] > context.rentHigh ? "높은 편" :
      row["자치구임대료"] > context.rentMedian ? "중간 수준" : "낮은 편";
  const sales = row["점포당매출"] === null ? `등급 비교에 필요한 관측 범위 미달 (관측 상권 ${Math.round(row["매출관측비율"] * 100)}%)` :
    `${Number(row["점포당매출"]).toLocaleString()}원 (매출 관측 상권 ${Math.round(row["매출관측비율"] * 100)}%)`;
  const footTraffic = row["자치구유동인구"] === null ? "자료 없음" :
    `약 ${Math.round(Number(row["자치구유동인구"]) / 10000).toLocaleString()}만 (구 전체 분기 누적 추정치)`;
  const content = `<div class="risk-popup">` +
    `<div class="popup-heading"><div><strong>${escapeHtml(row["자치구"])} ${escapeHtml(row["행정동"])}</strong>` +
    `<span>${escapeHtml(row["업종"])}</span></div><span class="popup-grade grade-${gradeClass}">${escapeHtml(grade)}</span></div>` +
    `<div class="popup-score-block"><span>1년 뒤 점포 감소 위험</span><b>${row["위험점수"].toFixed(1)}점 <small>/ 100점</small></b>` +
    `<small>점수가 낮을수록 점포 수가 줄어들 위험이 낮게 예측됩니다.</small></div>` +
    `<div class="popup-reason"><b>왜 ‘${escapeHtml(grade)}’인가요?</b>` +
    `<p>${escapeHtml(gradeExplanation(row, context))}</p>` +
    `<small>색은 점수만이 아니라 같은 업종의 다른 동네, 임대료·점포 수·매출도 함께 비교합니다.</small>` +
    `${row["매출근거충분"] ? "" : "<small>매출 관측 범위가 좁아 등급의 별도 매출 조건은 적용하지 않았습니다. 관측된 매출은 예측 점수의 입력으로 사용될 수 있습니다.</small>"}</div>` +
    `<div class="popup-facts"><p><span>2025년 말 점포</span><strong>${row["점포수"].toLocaleString()}개</strong></p>` +
    `<p><span>2025년 4분기 개업 / 폐업</span><strong>${row["최근분기개업"]}개 / ${row["최근분기폐업"]}개</strong></p>` +
    `<small>한 분기의 개업·폐업 건수만으로 1년 뒤 결과를 정하지 않습니다.</small></div>` +
    `<details class="popup-extra"><summary>매출·유동량·임대료 자료 보기</summary>` +
    `<p>점포당 추정매출: ${sales}</p><p>구 전체 유동량: ${footTraffic}</p>` +
    `<p>구 전체 임대료 수준: ${rentLevel} (서울 자치구끼리 비교)</p>` +
    `<small>유동량·임대료는 2025년 2분기까지의 자료입니다. 유동량은 고유 방문자 수가 아니고, 임대료는 이 점포의 월세가 아닙니다.</small></details>` +
    `<p class="popup-note">2025년 말 자료로 2026년 말의 변화를 예측했습니다. 지도 위치는 2023년 상권 자료로 잡은 동네 대표 지점입니다. 점수는 개별 가게의 폐업 확률이나 창업 성공 확률이 아닙니다.</p></div>`;
  if (!riskInfoWindow) riskInfoWindow = new window.naver.maps.InfoWindow({
    borderWidth: 0, backgroundColor: "#fff"
  });
  riskInfoWindow.setContent(content);
  riskInfoWindow.open(map, new window.naver.maps.LatLng(row["위도"], row["경도"]));
}

function renderRiskMarkers() {
  if (!map) return;
  clearRiskMarkers();
  candidateList.replaceChildren();
  candidateSection.hidden = true;
  if (riskDataState !== "ready") return;
  if (!riskRows.length) {
    riskSummary.textContent = "① 예측 모델과 ② 업종을 선택해 주세요.";
    return;
  }
  if (!industrySelect.value) {
    riskSummary.textContent = `${MODEL_LABELS[modelSelect.value]} 선택됨 · 업종을 선택해 주세요.`;
    return;
  }
  const rows = riskRows.filter(row => row["업종코드"] === industrySelect.value &&
    (!districtSelect.value || row["자치구"] === districtSelect.value));
  const high = rows.filter(row => row["창업검토"] === "높음").length;
  const missing = rows.filter(row => row["창업검토"] === "자료부족").length;
  riskSummary.textContent = rows.length
    ? `${districtSelect.value || "서울"}의 ${industrySelect.selectedOptions[0].textContent}: ${rows.length.toLocaleString()}개 동네 중 먼저 살펴볼 곳 ${high}개${missing ? ` · 자료 부족 ${missing}개` : ""}`
    : "선택한 지역에 해당 업종 자료가 없습니다. 자치구를 바꿔 주세요.";
  candidateSection.hidden = rows.length === 0;
  const gradeOrder = { "높음": 0, "보통": 1, "낮음": 2, "자료부족": 3 };
  const ranked = [...rows].sort((a, b) => (gradeOrder[a["창업검토"]] - gradeOrder[b["창업검토"]]) ||
    (Number(b["매출근거충분"]) - Number(a["매출근거충분"])) ||
    (a["위험점수"] - b["위험점수"]));
  for (const row of ranked.slice(0, 8)) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const name = document.createElement("strong");
    name.textContent = `${row["자치구"]} ${row["행정동"]}`;
    const summary = document.createElement("span");
    summary.textContent = `${GRADE_LABELS[row["창업검토"]]} · 위험 ${row["위험점수"].toFixed(1)}점${row["매출근거충분"] ? "" : " · 매출 자료 부족"}`;
    button.append(name, summary);
    button.addEventListener("click", () => {
      map.panTo(new window.naver.maps.LatLng(row["위도"], row["경도"]));
      map.setZoom(14, true);
      showDetails(row);
    });
    item.append(button);
    candidateList.append(item);
  }
  if (map.getZoom() <= 11 && !districtSelect.value) {
    for (const group of groupRows(rows, row => row["자치구"])) {
      const html = `<span class="risk-badge"><strong>${escapeHtml(group.name)}</strong><small>우선 검토 ${group.high} / 전체 ${group.count}</small></span>`;
      addRiskMarker(group.lat, group.lng, html, () => {
        map.panTo(new window.naver.maps.LatLng(group.lat, group.lng));
        map.setZoom(12, true);
      });
    }
  } else {
    for (const row of rows) {
      const grade = { "높음": "high", "보통": "medium", "낮음": "low", "자료부족": "missing" }[row["창업검토"]];
      const html = `<span class="risk-badge area grade-${grade}" title="${escapeHtml(row["행정동"])}: ${escapeHtml(GRADE_LABELS[row["창업검토"]])}, 위험 ${row["위험점수"].toFixed(0)}점">${escapeHtml(row["행정동"])} <small>${row["위험점수"].toFixed(0)}점</small></span>`;
      addRiskMarker(row["위도"], row["경도"], html, marker => {
        map.panTo(marker.getPosition());
        showDetails(row);
      });
    }
  }
}

async function loadRiskScores() {
  riskDataState = "loading";
  riskSummary.textContent = "다섯 모델의 지도 자료를 확인하는 중입니다.";
  let stage = "접속 주소 확인";
  try {
    if (!/^https?:$/.test(window.location.protocol)) {
      throw new Error("파일을 직접 열면 모델 자료를 읽을 수 없습니다. term_project에서 python3 -m http.server 8000 실행 후 http://localhost:8000/maps/map.html 로 접속하세요.");
    }
    stage = "모델 JSON 요청";
    const response = await fetch("/results/selection.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`모델 비교 결과 HTTP ${response.status}`);
    stage = "모델 JSON 해석";
    const selection = await response.json();
    stage = "모델 데이터 검증";
    const data = selection.map_data;
    if (!data || data.schema_version !== 2 || data.input_quarter !== 20254 ||
        !Array.isArray(data.rows) || !data.model_results || selection.final_model_decided !== false) {
      throw new Error("새 비교 결과가 없습니다. 다섯 모델 학습 후 compare_models.py를 실행하세요.");
    }
    baseRows = data.rows;
    modelResults = data.model_results;
    pendingTraining = new Set(selection.pending_training || []);
    stage = "모델 선택란 구성";
    const expectedModels = ["ridge", "randomforest", "logistic_regression", "histgradientboosting", "lightgbm"];
    for (const name of expectedModels) {
      const result = modelResults[name];
      if (!result || !Array.isArray(result.scores) || !Array.isArray(result.grades) ||
          result.scores.length !== baseRows.length || result.grades.length !== baseRows.length) {
        throw new Error(`${name} 지도 점수가 누락되었거나 행 수가 맞지 않습니다.`);
      }
      const option = document.createElement("option");
      option.value = name;
      option.textContent = pendingTraining.has(name) ? `${MODEL_LABELS[name]} (재학습 전)` : MODEL_LABELS[name];
      modelSelect.append(option);
    }
    modelSelect.options[0].textContent = "모델을 선택하세요";
    modelSelect.disabled = false;
    stage = "업종 선택란 구성";
    const industries = new Map(baseRows.map(row => [row["업종코드"], row["업종"]]));
    for (const [code, name] of [...industries].sort((a, b) => a[1].localeCompare(b[1], "ko"))) {
      const option = document.createElement("option");
      option.value = code;
      option.textContent = name;
      industrySelect.append(option);
    }
    stage = "자치구 선택란 구성";
    for (const name of [...new Set(baseRows.map(row => row["자치구"]))].sort((a, b) => a.localeCompare(b, "ko"))) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      districtSelect.append(option);
    }
    industrySelect.options[0].textContent = "업종을 선택하세요";
    industrySelect.disabled = false;
    districtSelect.disabled = false;
    riskDataState = "ready";
    riskSummary.textContent = "① 예측 모델과 ② 업종을 선택해 주세요.";
  } catch (error) {
    riskDataState = "error";
    riskSummary.textContent = `모델 자료 로딩 실패 (${stage}): ${error.message}`;
    console.error("모델 자료 로딩 실패", stage, error);
  }
}

function showMapError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function showStatus(message) {
  statusMessage.textContent = message;
  statusMessage.hidden = !message;
}

function changeZoom(delta) {
  if (!map) return;
  const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, map.getZoom() + delta));
  map.setZoom(nextZoom, true);
}

function moveToCurrentLocation() {
  if (!map) return;
  if (!navigator.geolocation) {
    showStatus("이 브라우저에서는 현재 위치를 사용할 수 없습니다.");
    return;
  }
  locateButton.disabled = true;
  showStatus("현재 위치를 확인하는 중입니다.");
  navigator.geolocation.getCurrentPosition(
    ({ coords }) => {
      locateButton.disabled = false;
      const position = new window.naver.maps.LatLng(coords.latitude, coords.longitude);
      if (locationMarker) {
        locationMarker.setPosition(position);
      } else {
        locationMarker = new window.naver.maps.Marker({
          map,
          position,
          icon: {
            content: '<span class="location-dot" aria-label="현재 위치"></span>',
            anchor: new window.naver.maps.Point(8, 8)
          }
        });
      }
      map.panTo(position);
      if (map.getZoom() < 15) map.setZoom(15, true);
      showStatus("");
    },
    error => {
      locateButton.disabled = false;
      const reasons = {
        1: "위치 권한이 거부되었습니다. 브라우저의 위치 권한을 허용해 주세요.",
        2: "현재 위치를 확인할 수 없습니다. 위치 서비스와 네트워크 연결을 확인해 주세요.",
        3: "위치 확인 시간이 초과되었습니다. 다시 눌러 주세요."
      };
      showStatus(reasons[error.code] || "현재 위치를 확인하지 못했습니다.");
    },
    { enableHighAccuracy: false, timeout: 12000, maximumAge: 60000 }
  );
}

zoomInButton.addEventListener("click", () => changeZoom(1));
zoomOutButton.addEventListener("click", () => changeZoom(-1));
locateButton.addEventListener("click", moveToCurrentLocation);
modelSelect.addEventListener("change", () => {
  if (riskInfoWindow) riskInfoWindow.close();
  const result = modelResults[modelSelect.value];
  riskRows = result ? baseRows.map((row, index) => ({
    ...row, "위험점수": result.scores[index], "창업검토": result.grades[index]
  })) : [];
  renderRiskMarkers();
});
industrySelect.addEventListener("change", () => {
  if (riskInfoWindow) riskInfoWindow.close();
  renderRiskMarkers();
});
districtSelect.addEventListener("change", () => {
  if (riskInfoWindow) riskInfoWindow.close();
  if (map && districtSelect.value && riskRows.length) {
    const matching = riskRows.filter(row => row["자치구"] === districtSelect.value);
    if (matching.length) {
      const latitude = matching.reduce((sum, row) => sum + row["위도"], 0) / matching.length;
      const longitude = matching.reduce((sum, row) => sum + row["경도"], 0) / matching.length;
      map.panTo(new window.naver.maps.LatLng(latitude, longitude));
      map.setZoom(12, true);
    }
  }
  renderRiskMarkers();
});

window.navermap_authFailure = function () {
  sdkFailed = true;
  showMapError("지도 인증에 실패했습니다. Dynamic Map 설정과 등록된 Web 서비스 URL을 확인해 주세요.");
};

function initializeMap(deadline) {
  if (sdkFailed || mapCreated) return;
  if (window.naver && window.naver.maps && typeof window.naver.maps.Map === "function") {
    try {
      map = new window.naver.maps.Map("map", {
        center: new window.naver.maps.LatLng(37.5665, 126.9780),
        zoom: 11,
        minZoom: MIN_ZOOM,
        maxZoom: MAX_ZOOM,
        zoomControl: false
      });
      mapCreated = true;
      locateButton.disabled = false;
      zoomInButton.disabled = false;
      zoomOutButton.disabled = false;
      window.naver.maps.Event.addListener(map, "zoom_changed", renderRiskMarkers);
      window.naver.maps.Event.addListener(map, "click", () => {
        if (riskInfoWindow) riskInfoWindow.close();
      });
      loadRiskScores();
    } catch (error) {
      showMapError(`지도를 표시하지 못했습니다: ${error.message}`);
    }
    return;
  }
  if (Date.now() < deadline) {
    window.setTimeout(() => initializeMap(deadline), 100);
    return;
  }
  showMapError(`지도 SDK 응답은 받았지만 지도 객체가 준비되지 않았습니다. 접속 주소: ${window.location.origin}. 브라우저 콘솔의 인증 오류를 확인해 주세요.`);
}

const sdkScript = document.createElement("script");
sdkScript.src = `https://oapi.map.naver.com/openapi/v3/maps.js?ncpKeyId=${encodeURIComponent(MAP_CLIENT_ID)}`;
sdkScript.async = true;
sdkScript.onload = function () {
  initializeMap(Date.now() + 6000);
};
sdkScript.onerror = function () {
  sdkFailed = true;
  showMapError("지도 SDK 연결에 실패했습니다. 네트워크 연결을 확인해 주세요.");
};
document.head.appendChild(sdkScript);
