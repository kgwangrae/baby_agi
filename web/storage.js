"use strict";
let storageBusy = false, loadingOptions = false, storageOptions;
function storageControls() {
  const ready = connected && current?.phase === "ready" && !storageBusy;
  $("backup").disabled = $("includeCookies").disabled = !ready;
  $("storageFields").disabled = !ready || !storageOptions;
  const scope = $("scope").value;
  $("restore").disabled = !scope || !$("zip").files.length;
  $("reset").disabled = !scope || scope === "workspace";
  const phase = current?.phase;
  $("storageNotice").hidden = !connected || phase === "ready";
  if (!$("storageNotice").hidden) setText("storageNotice", "백업·복원과 초기화는 시작 전에만 할 수 있어요. 종료한 뒤 앱을 다시 열어 주세요.");
  $("trendNotice").hidden = phase !== "ready";
  $("trend").disabled = !connected || current?.phase !== "running";
  if (storageBusy) $("start").disabled = true;
}
const scopeDescriptions = {
  workspace: "화면 관찰 설정·추론 모델 선택·활동 기록을 포함한 저장 상태와 놀이방 작업 파일을 함께 복원해요. 직접 넣은 자료도 교체되고 백업에 없는 지원 파일은 지워져요. 웹 쿠키는 유지해요.",
  playroom: "백업 대상인 놀이방 파일만 바꿔요. 직접 넣은 자료도 지워질 수 있어요. 하위 폴더와 지원하지 않는 파일은 유지돼요.",
  cookies: "Baby가 보관한 웹 쿠키만 바꿔요. 복원한 쿠키는 다음에 공개 웹을 허용하면 해당 사이트로 전송될 수 있어요. 신뢰하는 백업만 선택하세요.",
  all: "활동 기록까지 바뀌어요. 앞선 실행을 비교하려면 ‘실험 상태(활동 기록 유지)’를 선택하세요.",
  experiment: "이 폴더의 활동 기록은 남겨요.",
  episodes: "사건 기억과 장기 보관 기억을 바꿔요. 최근 대화·수첩·직전 판단에는 같은 단서가 남을 수 있어요.",
  context: "최근 대화를 바꿔도 직전 판단과 속생각, 수첩, 사건 기억에는 같은 단서가 남을 수 있어요.",
  facts: "사실 수첩만 바꿔요. 최근 대화와 사건 기억에는 같은 내용이 남을 수 있어요.",
  diary: "날짜별 일기만 바꿔요. 자유 메모와 사건 기억은 유지해요.",
  emotion: "학습한 정서 기억을 바꿔요. 다음 시작 때 기본 정서 기억이 생길 수 있고 직전 기분은 유지돼요.",
  notes: "자유 메모와 휴지통을 함께 바꿔요. 사실 수첩과 날짜별 일기는 남아요.",
  custom: "Baby가 저장한 코드와 서랍 순서를 바꿔요. 내장 도구의 기능과 작업 파일, 사용량은 그대로예요. 기억에 코드가 남을 수 있어요.",
  logs: "실행별 추론·도구 사용 기록을 바꿔요. Baby가 회상하는 사건은 별도로 보관돼요.",
  settings: "실험 설정과 최근 변경 내역을 바꿔요. 몸 상태와 기억은 유지돼요.",
  runtime: "기분과 몸 상태, 직전 판단·예측, 중단된 작업의 저장 기록, 놀이방 사용량, 화면 관찰 권한과 추론 모델 선택을 바꿔요. 실험 설정은 유지해요.",
};
function describeScope() {
  const scope = $("scope").value;
  $("scopeHint").hidden = !scope;
  setText("resetHint", scope === "workspace" ? "이 범위는 복원만 가능해요. 초기화하려면 저장 상태와 놀이방 작업 파일을 따로 선택하세요."
    : "초기화하면 ZIP을 사용하지 않고 선택한 자료를 지워요.");
  if (!scope) return;
  let description = scope === "memory"
    ? storageOptions.memory.map(k => storageOptions.labels[k]).join(", ") + ". 마지막 질문과 직전 판단, 몸 상태와 실험 설정은 남아요."
    : scopeDescriptions[scope] || storageOptions.labels[scope];
  if (scope === "all" || scope === "experiment") {
    description = "기억 전체, 몸 상태·직전 판단, 자작 도구·서랍 순서, 화면 관찰 권한·추론 모델 선택·실험 설정을 바꿔요.\n"
      + description + "\n놀이방 작업 파일과 웹 쿠키는 유지해요.";
  }
  const last = current?.state?.last_experience;
  const tool = last?.tool_result;
  const args = tool?.args;
  const pending = {
    read_diary_file: ["일기 본문", "diary"], list_diary_files: ["일기 목록", "diary"],
    read_note: ["메모 본문", "notes"], search_notes: ["메모·일기 검색 결과", "notes", "diary"],
    files: ["작업 파일 조회 결과", "playroom"], drawer: ["서랍 조회 결과", "custom"],
    observe: args?.target === "file" && ["파일 관찰 결과", "playroom"],
    // 코드 본문에서 read_file을 직접 불러도 직전 실행 결과는 파일과 별도로 남는다.
    python: ["코드 실행 결과", "playroom", args?.id && "custom"],
  }[tool?.name];
  const selected = scope === "memory" ? storageOptions.memory : [scope];
  if (last?.model_read === false && tool?.status === "success" && Array.isArray(pending)
      && selected.some(key => pending.includes(key))) {
    description += "\n직전 판단에 남은 " + pending[0] + "도 다음 추론에 전달될 수 있어요.";
  }
  setText("scopeHint", description);
}
$("storage").ontoggle = async () => {
  if (!$("storage").open || storageOptions || loadingOptions) return;
  loadingOptions = true;
  setText("storageResult", "");
  try {
    storageOptions = await api("storage-options", {});
    const groups = {
      "여러 항목 함께": {experiment: "실험 상태(활동 기록 유지)", all: "저장 상태 전체",
        workspace: "저장 상태 + 놀이방 작업 파일", memory: "기억 전체"},
      "개별 항목": storageOptions.labels,
    };
    for (const [title, labels] of Object.entries(groups)) {
      const group = node("optgroup");
      group.label = title;
      for (const [key, label] of Object.entries(labels)) group.append(new Option(label, key));
      $("scope").append(group);
    }
    describeScope();
    storageControls();
  } catch (e) {
    setText("storageResult", "범위를 불러오지 못했어요. 백업·복원을 접었다 다시 열어 주세요. " + e.message);
  } finally { loadingOptions = false; }
};
$("scope").onchange = () => {
  describeScope();
  storageControls();
  setText("storageResult", "");
};
$("zip").onchange = () => {
  storageControls();
  setText("storageResult", "");
};
async function storageAction(action, scope, version, file, confirmed = []) {
  storageBusy = true;
  controls();
  const output = action === "backup" ? "backupResult" : "storageResult";
  const target = $("scope").selectedOptions[0].text;
  setText(output, action === "backup" ? "전체 ZIP을 만들고 있어요."
    : target + (action === "restore" ? " · 복원 중이에요." : " · 초기화 중이에요."));
  const stillHere = watchMemoryResult($(output));
  try {
    if (action === "backup") {
      const cookies = $("includeCookies").checked;
      const response = await api(action, { version, include_cookies: cookies });
      await offerDownload(response, $(output), cookies ? "웹 쿠키를 포함한 백업" : "웹 쿠키를 제외한 백업");
      $("includeCookies").checked = false;
    } else {
      const result = action === "restore"
        ? await api(action, file, {"X-Baby-Version": String(version), "X-Baby-Scope": scope, "X-Baby-Empty": confirmed.join(",")})
        : await api(action, {scope, version});
      if (result.confirm_empty) {
        const names = result.confirm_empty.map(key => storageOptions.empty_labels[key]).join(" · ");
        const pending = "아직 복원하지 않았어요. 복원하면 비워지는 항목 · " + names;
        // 큰 ZIP을 확인하는 동안 다른 창을 열었다면 그 창의 조작을 가로채지 않는다.
        if (!stillHere() || current.version !== version || current.phase !== "ready") {
          setText(output, pending + "\n범위를 확인하고 ‘선택 범위 복원’을 다시 누르세요.");
          return;
        }
        setText(output, pending);
        $(output).focus({preventScroll: true});
        $(output).scrollIntoView({block: "nearest"});
        const detail = node("span", "아래 항목은 ZIP에서 가져올 자료가 없어 복원하면 현재 자료가 모두 지워져요.");
        detail.append(node("strong", names), node("span", "복원 범위 · " + target), node("span", file.name, "filename"));
        dialog("현재 자료를 지우고 복원할까요?", detail, "지우고 복원",
          () => storageAction(action, scope, version, file, result.confirm_empty), { danger: true });
        return;
      }
      render(result);
      const done = action === "restore" ? "복원했어요.\n" + file.name : "초기화했어요.";
      const cleared = confirmed.length ? "\n비운 항목 · " + confirmed.map(key => storageOptions.empty_labels[key]).join(" · ") : "";
      setText(output, [target + " · " + done + cleared, result.storage_notice].filter(Boolean).join("\n"));
    }
  } catch (e) { setText(output, e.message); }
  finally {
    storageBusy = false;
    controls();
    if (stillHere()) $(output).scrollIntoView({block: "nearest"});
  }
}
$("backup").onclick = () => storageAction("backup", "all", current.version);
for (const [action, verb] of [["reset", "초기화"], ["restore", "복원"]]) {
  $(action).onclick = () => {
    const scope = $("scope").value, version = current.version, file = $("zip").files[0];
    const target = $("scope").selectedOptions[0].text;
    const restoring = action === "restore";
    const effect = restoring
      ? "선택한 범위의 자료를 이 파일에 저장된 내용으로 교체해요."
      : "선택한 자료를 지워요." + (file ? " 선택한 ZIP은 사용하지 않아요." : "");
    const detail = node("span", effect);
    if (restoring) detail.append(node("strong", file.name, "filename"));
    detail.append(node("span", $("scopeHint").textContent));
    detail.append(node("small", scope === "cookies" ? "현재 쿠키를 남기려면 먼저 웹 쿠키를 포함해 백업하세요."
      : "현재 상태를 보관하려면 취소하고 ‘전체 ZIP 백업’을 누르세요."));
    dialog(target + " · " + verb + "할까요?", detail, verb, () => storageAction(action, scope, version, file), { danger: true });
  };
}
$("trend").onclick = async () => {
  const canOpen = () => !$("trend").disabled && $("trend").getClientRects().length &&
    !document.querySelector("dialog[open]");
  try {
    const {points, total} = await api("trend", {});
    if (!canOpen()) return;
    if (!points.length) return dialog("정서 변화", "이번 실행에서 기록한 상태가 아직 없어요.", "닫기");
    showTrend(points, total);
  } catch (e) { if (canOpen()) dialog("정서 변화", e.message, "닫기"); }
};
// 활동 목록은 그래프와 별도로 갱신된다. 늦게 도착하거나 목록에서 빠진 작업도 반영한다.
function syncTrendLink() {
  const jump = $("trendLink");
  if (!jump) return;
  const {turn, step, after} = jump.dataset, group = $("turn-" + turn);
  const result = after === "tool" || after === "recall";
  const selector = result ? `[data-result-for="${step}"]` : `.inference[data-index="${step}"]`;
  const target = group?.querySelector(step ? selector : ".turn");
  jump.hidden = !target;
  $("trendMissing").hidden = !turn || !!target;
  jump.onclick = () => {
    $("reader").close();
    jumpToTrace(turn, false, target);
  };
}
function showTrend(points, total) {
  const body = node("div", null, "trend"), canvas = node("canvas"), slider = node("input");
  const caption = node("p"), legend = node("div", null, "legend");
  const series = [
    {column: 2, label: "유쾌도", color: "#a33c1c", dash: []},
    {column: 3, label: "기분", color: "#116b75", dash: [7, 4]},
  ];
  for (const line of series) {
    line.readout = node("strong");
    legend.append(line.readout);
  }
  const n = points.length, first = total - n + 1;
  const jump = node("button", "활동 보기 ›", "link");
  jump.id = "trendLink";
  const missing = node("small", "현재 활동 목록에 이 기록이 없어요.");
  missing.id = "trendMissing";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "세로축은 −1에서 +1까지의 정서 값, 가로축은 기록 순서입니다. 실선은 유쾌도, 점선은 기분입니다.");
  slider.type = "range"; slider.min = 0; slider.max = n - 1; slider.value = slider.max;
  slider.hidden = n === 1;
  slider.setAttribute("aria-label", "상태 기록 선택");
  const left = 48, right = Math.max(22, String(total).length * 5), height = 240;
  // 손잡이 중심과 그래프의 첫 점·끝 점을 맞춘다.
  slider.style.marginLeft = (left - 8) + "px";
  slider.style.width = "calc(100% - " + (left + right - 16) + "px)";
  function draw() {
    const width = canvas.clientWidth, dpr = window.devicePixelRatio || 1;
    if (!width) return;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d"), i = +slider.value;
    const span = width - left - right;
    const x = j => left + span * (n === 1 ? 0.5 : j / (n - 1));
    const y = v => 110 - v * 84;
    ctx.scale(dpr, dpr);
    ctx.font = "13px " + getComputedStyle(body).fontFamily;
    ctx.fillStyle = "#45515a"; ctx.textAlign = "right";
    for (const level of [1, 0.5, 0, -0.5, -1]) {
      ctx.fillText(level > 0 ? "+" + level : String(level), left - 8, y(level) + 4);
      ctx.strokeStyle = level ? "#e3e7ea" : "#8996a0";
      ctx.beginPath(); ctx.moveTo(left, y(level)); ctx.lineTo(width - right, y(level)); ctx.stroke();
    }
    ctx.textAlign = "center";
    const ticks = Math.min(n, width < 440 ? 3 : 5);
    for (let tick = 0; tick < ticks; tick++) {
      const j = Math.round(tick * (n - 1) / Math.max(1, ticks - 1));
      ctx.fillText(String(first + j), x(j), 214);
    }
    ctx.fillText("기록 순서", left + span / 2, 236);
    ctx.fillStyle = "#88939d"; ctx.fillRect(x(i), y(1), 1, 168);
    for (const {column, label, color, dash, readout} of series) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 2.5; ctx.setLineDash(dash); ctx.beginPath();
      points.forEach((p, j) => j ? ctx.lineTo(x(j), y(p[column])) : ctx.moveTo(x(j), y(p[column])));
      ctx.stroke();
      const v = points[i][column];
      ctx.beginPath(); ctx.arc(x(i), y(v), dash.length ? 4 : 7, 0, 2 * Math.PI); ctx.fill();
      readout.textContent = label + " " + score(v);
    }
    const [stamp, turn, , , step, after] = points[i];
    const moment = {tool: "도구 처리 후", recall: "기억 조회 후", speech: "발화 후"}[after];
    const label = `기록 ${first + i} / ${total}` + (turn ? " · 작업 " + turn : "") +
      (step ? " · 추론 " + step + (moment ? " · " + moment : " 직후") : "");
    caption.textContent = label + "\n" + stamp.replace("T", " ");
    jump.dataset.turn = turn || "";
    jump.dataset.step = step || "";
    jump.dataset.after = after || "";
    syncTrendLink();
    slider.setAttribute("aria-valuetext", [caption.textContent, ...series.map(s => s.readout.textContent)].join(", "));
  }
  slider.oninput = draw;
  canvas.onclick = e => {
    const rect = canvas.getBoundingClientRect();
    slider.value = Math.round((e.clientX - rect.left - left) / (rect.width - left - right) * (n - 1));
    draw();
  };
  const selection = node("div", null, "trendSelection");
  selection.append(caption, jump, missing);
  const windowNote = first > 1 ? `창을 열 때의 최근 ${n}개 기록이에요. ` : "창을 열 때까지의 기록이에요. ";
  body.append(legend, node("small", "세로축 · +1 유쾌 / 0 중립 / −1 불쾌"),
    canvas, slider, selection, node("small", windowNote + "가로축은 시간 간격과 관계없이 기록한 순서예요."),
    details("유쾌도와 기분은 어떻게 다른가요?", {
      "유쾌도": "기본 설정에서는 새 반응을 더 많이 반영해요.",
      "기분": "기본 설정에서는 직전 기분의 비중이 더 커서 천천히 변해요.",
      "비교할 때": "실험 설정에서 직전 정서와 기분의 비중을 바꾸면 두 선이 변하는 속도도 달라져요.",
    }));
  setText("readerTitle", "정서 변화");
  $("readerBody").replaceChildren(body);
  $("reader").showModal();
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  $("reader").addEventListener("close", () => observer.disconnect(), {once: true});
  draw();
}
