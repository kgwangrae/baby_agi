"use strict";
let storageBusy = false, storageOptions;
function storageControls() {
  const ready = connected && current?.phase === "ready" && !storageBusy;
  $("backup").disabled = !ready;
  $("storageFields").disabled = !ready || !storageOptions;
  $("restore").disabled = !$("zip").files.length;
  $("trend").disabled = !connected || current?.phase !== "running";
  if (storageBusy) $("start").disabled = true;
}
const scopeDescriptions = {
  all: "기억·최근 대화·일기·자유 메모·몸 상태·직전 판단·화면 관찰 설정·추론 모델 선택·실험 설정과 활동 기록까지 바꿔요. 앞선 실행 기록을 남기려면 ‘실험 상태(활동 기록 유지)’를 선택하세요.",
  experiment: "기억·최근 대화·일기·자유 메모·몸 상태·직전 판단·화면 관찰 설정·추론 모델 선택·실험 설정을 바꿔요. 이 폴더의 활동 기록은 남겨요.",
  episodes: "다시 떠올릴 사건과 장기 보관 기억. 최근 대화·수첩·직전 판단에는 같은 단서가 남을 수 있어요.",
  context: "최근 대화를 바꿔도 직전 판단과 속생각, 수첩, 사건 기억에는 같은 단서가 남을 수 있어요.",
  emotion: "학습한 정서 기억. 다음 시작 때 기본 정서 기억이 생길 수 있고 직전 기분은 유지돼요.",
  notes: "자유 메모와 휴지통을 함께 바꿔요. 사실 수첩과 날짜별 일기는 남아요.",
  logs: "실행별 추론·도구 사용 기록. Baby가 회상하는 사건은 별도로 보관돼요.",
  settings: "실험 설정과 최근 변경 내역. 몸 상태와 기억은 유지돼요.",
  runtime: "몸 상태, 기분, 직전 판단·예측, 처리 중이던 쓰기, 화면 관찰 상태와 추론 모델 선택",
};
function describeScope() {
  const scope = $("scope").value;
  let description = scope === "memory"
    ? storageOptions.memory.map(k => storageOptions.labels[k]).join(", ") + ". 마지막 질문과 직전 판단, 몸 상태와 실험 설정은 남아요."
    : scopeDescriptions[scope] || storageOptions.labels[scope];
  const last = current?.state?.last_experience;
  const tool = last?.tool_result;
  const pending = {
    read_diary_file: ["일기 본문", "diary"], list_diary_files: ["일기 목록", "diary"],
    read_note: ["메모 본문", "notes"], search_notes: ["메모·일기 검색 결과", "notes", "diary"],
  }[tool?.name];
  if (last?.model_read === false && tool?.status === "success" && pending
      && (scope === "memory" || pending.includes(scope))) {
    description += " 중단 전에 읽은 " + pending[0]
      + " 내용이 직전 판단에 남아 다음 대화에 전달될 수 있어요. 비교할 때는 읽기를 마친 뒤 만든 백업을 쓰세요.";
  }
  setText("scopeHint", description);
}
$("storage").ontoggle = async () => {
  if (!$("storage").open || storageOptions) return;
  try {
    storageOptions = await api("storage-options", {});
    const labels = { ...storageOptions.labels, memory: "기억 전체", experiment: "실험 상태(활동 기록 유지)", all: "모두" };
    for (const [key, label] of Object.entries(labels)) $("scope").add(new Option(label, key));
    describeScope();
    storageControls();
  } catch (e) { setText("storageResult", e.message); }
};
$("scope").onchange = describeScope;
$("zip").onchange = storageControls;
async function storageAction(action, scope, version, file) {
  storageBusy = true;
  controls();
  setText("storageResult", "처리 중이에요.");
  try {
    if (action === "backup") {
      const response = await api(action, { version });
      const link = node("a", "ZIP 다시 다운로드");
      link.href = URL.createObjectURL(await response.blob());
      link.download = response.headers.get("Content-Disposition").match(/filename="([^"]+)"/)[1];
      $("storageResult").replaceChildren("전체 백업을 만들었어요. ", link);
      link.click();
      setTimeout(() => { URL.revokeObjectURL(link.href); link.remove(); }, 60000);
    } else {
      const result = action === "restore"
        ? await api(action, file, {"X-Baby-Version": String(version), "X-Baby-Scope": scope})
        : await api(action, {scope, version});
      render(result);
      const target = $("scope").selectedOptions[0].text;
      const done = action === "restore" ? "복원했어요." : "초기화했어요.";
      setText("storageResult", result.storage_notice || target + " · " + done);
    }
  } catch (e) { setText("storageResult", e.message); }
  finally { storageBusy = false; controls(); }
}
$("backup").onclick = () => storageAction("backup", "all", current.version);
for (const [action, verb] of [["reset", "초기화"], ["restore", "복원"]]) {
  $(action).onclick = () => {
    const scope = $("scope").value, version = current.version, file = $("zip").files[0];
    const target = $("scope").selectedOptions[0].text;
    const effect = action === "reset" ? "현재 저장값을 지워요."
      : file.name + "에 저장된 시점으로 교체해요. 당시 비어 있던 파트는 비워요.";
    dialog(target + " " + verb + "할까요?", $("scopeHint").textContent + " · " + effect +
      " 지금 상태로 돌아오려면 먼저 전체 ZIP을 받으세요.", verb, () => storageAction(action, scope, version, file));
  };
}
$("trend").onclick = async () => {
  try {
    const {points, total} = await api("trend", {});
    if (document.querySelector("dialog[open]")) return;
    if (!points.length) return dialog("정서 변화", "이번 실행에서 기록한 상태가 아직 없어요.", "닫기");
    showTrend(points, total);
  } catch (e) { dialog("정서 변화", e.message, "닫기"); }
};
// 활동 목록은 그래프와 별도로 갱신된다. 늦게 도착하거나 목록에서 빠진 작업도 반영한다.
function syncTrendLink() {
  const jump = $("trendLink");
  if (jump) jump.hidden = !jump.dataset.turn || !$("turn-" + jump.dataset.turn);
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
  jump.onclick = () => {
    const turn = points[+slider.value][1];
    $("reader").close();
    jumpToTrace(turn);
  };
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
    const [stamp, turn] = points[i];
    const label = `기록 ${first + i} / ${total}` + (turn ? " · 작업 " + turn : "");
    caption.textContent = label + "\n" + stamp.replace("T", " ");
    jump.dataset.turn = turn || "";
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
  selection.append(caption, jump);
  const windowNote = first > 1 ? `이번 실행의 최근 ${n}개 기록이에요. ` : "";
  body.append(legend, node("small", "정서 값 · +1 유쾌 / 0 중립 / −1 불쾌"),
    canvas, slider, selection, node("small", windowNote + "가로 간격이 같아도 실제로 지난 시간은 달라요."));
  setText("readerTitle", "정서 변화");
  $("readerBody").replaceChildren(body);
  $("reader").showModal();
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  $("reader").addEventListener("close", () => observer.disconnect(), {once: true});
  draw();
}
