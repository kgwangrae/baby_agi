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
  all: "기억·최근 대화·일기·몸 상태·직전 판단·화면 관찰 설정·실험 설정과 활동 기록까지 바꿔요. 앞선 실행 기록을 남기려면 ‘실험 상태(활동 기록 유지)’를 선택하세요.",
  experiment: "기억·최근 대화·일기·몸 상태·직전 판단·화면 관찰 설정·실험 설정을 바꿔요. 이 폴더의 활동 기록은 남겨요.",
  episodes: "다시 떠올릴 사건과 장기 보관 기억. 최근 대화·수첩·직전 판단에는 같은 단서가 남을 수 있어요.",
  context: "최근 대화를 바꿔도 직전 판단과 속생각, 수첩, 사건 기억에는 같은 단서가 남을 수 있어요.",
  emotion: "학습한 정서 기억. 다음 시작 때 기본 정서 기억이 생길 수 있고 직전 기분은 유지돼요.",
  logs: "실행별 추론·도구 사용 기록. Baby가 회상하는 사건은 별도로 보관돼요.",
  settings: "실험 설정과 최근 변경 내역. 몸 상태와 기억은 유지돼요.",
  runtime: "몸 상태, 기분, 직전 판단·예측, 처리 중이던 쓰기와 화면 관찰 상태",
};
function describeScope() {
  const scope = $("scope").value;
  let description = scope === "memory"
    ? storageOptions.memory.map(k => storageOptions.labels[k]).join(", ") + ". 마지막 질문과 직전 판단, 몸 상태와 실험 설정은 남아요."
    : scopeDescriptions[scope] || storageOptions.labels[scope];
  const last = current?.state?.last_experience;
  const tool = last?.tool_result;
  if (["diary", "memory"].includes(scope) && last?.model_read === false && tool?.status === "success"
      && ["read_diary_file", "list_diary_files"].includes(tool.name)) {
    description += " 중단 전에 읽은 일기 " + (tool.name === "read_diary_file" ? "본문" : "목록")
      + "이 직전 판단에 남아 다음 대화에 전달될 수 있어요. 비교할 때는 읽기를 마친 뒤 만든 백업을 쓰세요.";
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
    const {points} = await api("trend", {});
    if (!points.length) return dialog("정서 변화", "이번 실행에서 기록한 상태가 아직 없어요.", "닫기");
    const body = node("div"), canvas = node("canvas"), slider = node("input"), caption = node("p");
    canvas.width = 620; canvas.height = 210;
    canvas.setAttribute("aria-label", "유쾌도와 기분의 변화. 아래 조절기로 각 시점의 값을 읽을 수 있습니다.");
    slider.type = "range"; slider.min = 0; slider.max = points.length - 1; slider.value = slider.max;
    slider.setAttribute("aria-label", "상태 기록 선택");
    const x = i => 24 + 572 * i / Math.max(1, points.length - 1);
    const y = v => 105 - v * 90;
    function draw() {
      const i = +slider.value, [stamp, turn, valence, mood] = points[i], ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, 620, 210);
      for (const level of [-1, 0, 1]) {
        ctx.fillStyle = "#45515a"; ctx.fillText(String(level), 2, y(level) + 3);
        ctx.fillStyle = "#d6dbde"; ctx.fillRect(24, y(level), 572, 1);
      }
      for (const [index, color] of [[2, "#ad4828"], [3, "#246e7a"]]) {
        ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = 3; ctx.beginPath();
        points.forEach((p, j) => j ? ctx.lineTo(x(j), y(p[index])) : ctx.moveTo(x(j), y(p[index])));
        ctx.stroke(); ctx.beginPath(); ctx.arc(x(i), y(points[i][index]), 5, 0, 2 * Math.PI); ctx.fill();
      }
      caption.textContent = stamp.replace("T", " ") + " · 작업 " + turn + " · 유쾌도 " + score(valence) + " · 기분 " + score(mood);
    }
    slider.oninput = draw;
    canvas.onclick = e => {
      const rect = canvas.getBoundingClientRect();
      slider.value = Math.round(((e.clientX - rect.left) / rect.width * 620 - 24) / 572 * (points.length - 1));
      draw();
    };
    body.append(node("p", "가로축은 이번 실행의 상태 기록 순서예요(최근 400개). 기록 사이의 시간은 일정하지 않아요. 주황은 유쾌도, 청록은 기분이에요."), canvas, slider, caption);
    draw();
    setText("readerTitle", "정서 변화"); $("readerBody").replaceChildren(body); $("reader").showModal();
  } catch (e) { dialog("정서 변화", e.message, "닫기"); }
};
