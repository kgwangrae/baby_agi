"use strict";
const $ = (id) => document.getElementById(id);
const key = location.hash.slice(1);
const phases = {
  ready: "시작 전",
  loading: "준비 중",
  running: "실행 중",
  closing: "종료 중",
  closed: "종료됨",
  failed: "실행 중단",
};
const activities = {
  user: "메시지를 처리하고 있어요",
  thought: "혼자 생각하고 있어요",
  digest: "기억을 정리하고 있어요",
  cold_review: "장기기억을 다시 정리하고 있어요",
};
let current,
  since = 0,
  busy = false,
  connected = false,
  initialized = false,
  error = "";
let pendingSend = null;
// 탭을 새로 열어도 작성 중인 글과 접수 여부가 불명확한 전송 번호를 함께 복구한다.
const draftKey = "baby-" + key;
function saveDraft() {
  try {
    if (!$("message").value && !pendingSend) sessionStorage.removeItem(draftKey);
    else sessionStorage.setItem(draftKey, JSON.stringify({ text: $("message").value, pendingSend }));
  } catch {
    /* 브라우저가 탭 저장을 막아도 대화는 계속한다. */
  }
}
const labels = {
  time: "시각",
  asleep: "수면 중",
  sleep_source: "잠든 계기",
  sleep_pressure: "수면 압력",
  arousal_barrier: "각성 장벽",
  thought_readiness: "생각할 여력",
  fatigue_delta: "피로 변화",
  emotion: "정서",
  error: "오류",
  expression: "계산식",
  thought: "속생각",
  kind: "종류",
  response: "응답",
  source_ids: "출처 ID",
  source_excerpt: "기억 일부",
  tool_result: "도구 결과",
  name: "이름",
  status: "처리 상태",
  result: "결과",
  args: "입력",
  experience: "판단 기록",
  model_read: "결과를 넘긴 뒤 모델 응답을 정상적으로 받았나요?",
  goal: "목표",
  origin: "계기",
  burden_before: "직전 부담",
  burden: "부담",
  emotion_token: "정서",
  valence: "유쾌도",
  arousal: "각성",
  fatigue: "피로",
  surprise: "예측 오차",
  body_before_reasoning: "추론 전",
  body_after_reasoning: "추론 후",
  memory_id: "기억 ID",
  text: "내용",
  expected_emotions: "정서 예측",
  JOY: "기쁨",
  SAD: "슬픔",
  ANG: "분노",
};
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
const burdenScore = n => Number.isFinite(n) ? n.toFixed(2) : "보고 없음";
function value(data) {
  const box = node("div", null, "value");
  if (data && typeof data === "object" && Object.keys(data).length) {
    for (const [k, v] of Object.entries(data)) {
      if (k === "model_read" && !data.tool_result) continue;
      const isBurden = data.body_before_reasoning && (k === "burden" || k === "burden_before");
      box.append(node("b", Array.isArray(data) ? Number(k) + 1 : labels[k] || k), value(isBurden ? burdenScore(v) : v));
    }
  } else {
    box.textContent =
      data == null || data === ""
        ? "기록 없음"
        : typeof data === "boolean"
          ? data
            ? "예"
            : "아니요"
          : typeof data === "object"
            ? "없음"
            : String(data);
  }
  return box;
}
// 긴 기록은 열었을 때의 내용으로 읽는다. 뒤에서 새 추론이 끝나도 읽던 위치를 유지한다.
function readButton(title, data, caption = "전체 보기") {
  const button = node("button", caption, "read");
  button.onclick = () => {
    setText("readerTitle", title);
    const content = typeof data === "function" ? data() : data;
    $("readerBody").replaceChildren(content instanceof Node ? content : value(content));
    $("reader").showModal();
    $("readerBody").scrollTop = 0;
  };
  return button;
}
$("closeReader").onclick = () => $("reader").close();
$("reader").onclose = () => $("readerBody").replaceChildren();

function isLong(data) {
  const text = typeof data === "string" ? data : JSON.stringify(data, null, 1) || "";
  return text.length > 480 || text.split("\n", 15).length === 15;
}
function compact(title, data) {
  if (!isLong(data)) return value(data);
  const box = node("div", null, "compact");
  const preview = typeof data === "string" ? data :
    data.thought || data.Baby || data["처리 안내"] || data.goal || data.source_excerpt;
  if (preview) box.append(node("div", preview, "excerpt"));
  box.append(readButton(title, data));
  return box;
}

// 갱신 시각만 바뀌어도 사용자가 읽거나 선택한 긴 기록이 사라지지 않게 한다.
const displayed = new Map();
function fill(id, data) {
  const signature = JSON.stringify(data);
  if (displayed.has(id) && displayed.get(id) === signature) return;
  const title = $(id).closest("details")?.querySelector("summary")?.textContent;
  $(id).replaceChildren(title && id !== "scores" ? compact(title, data) : value(data));
  displayed.set(id, signature);
}
function details(title, data) {
  const el = node("details");
  el.append(node("summary", title), compact(title, data));
  return el;
}
async function api(path, data, headers = {}) {
  let response;
  try {
    response = await fetch("/" + path, {
      method: "POST",
      headers: { "X-Baby": key, "Content-Type": data instanceof Blob ? "application/zip" : "application/json", ...headers },
      body: data instanceof Blob ? data : JSON.stringify(data),
      signal: ["backup", "restore", "reset", "remove", "model-import"].includes(path) ? undefined
        : AbortSignal.timeout(path === "export" ? 120000 : path === "model-delete" ? 45000 : path === "model-select" ? 25000 : 15000),
    });
  } catch {
    throw new Error("응답을 받지 못했어요. Baby 실행 창이 열려 있는지 확인해 주세요.");
  }
  if (response.ok && ["export", "backup"].includes(path)) return response;
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "실행 창을 확인해 주세요.");
  return result;
}
function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text;
}
function warn(message) {
  setText("warning", message);
  $("warning").hidden = !message;
}
function dialog(title, text, action, callback, deleting = false) {
  $("deleteCheck").hidden = !deleting;
  $("confirmation").value = "";
  $("confirm").disabled = deleting;
  $("confirm").classList.toggle("danger", deleting);
  $("dialogTitle").textContent = title;
  $("detail").textContent = text;
  $("back").hidden = !callback;
  $("confirm").textContent = action;
  $("confirm").onclick = () => {
    $("dialog").close();
    callback?.();
  };
  $("dialog").showModal();
}
$("back").onclick = () => $("dialog").close();
$("help").onclick = () =>
  dialog(
    "대화창에서 쓸 수 있는 명령어",
    "/상태   몸과 정서 확인\n/기억   최근 기억 보기\n/사실   사실 수첩 보기\n/사실 저장 항목 = 내용   직접 저장하기 (같은 항목은 덮어써요)\n/자자 · /일어나   재우기 · 깨우기\n/화면 켜기 · /화면 끄기   관찰 설정\n\n탭을 닫아도 Baby는 계속 실행돼요. 끝낼 때는 종료를 눌러 주세요.",
    "확인",
  );

// 좁은 창에서 상태를 보고 있으면 대화 높이가 0이 된다. 그동안은 읽던 위치를 유지한다.
let following = true;
function bottom() {
  following = true;
  $("thread").scrollTop = $("thread").scrollHeight;
  $("latest").hidden = true;
}
new ResizeObserver(() => {
  if (following && $("thread").clientHeight) bottom();
}).observe($("thread"));
function nearBottom() {
  const t = $("thread");
  return t.scrollHeight - t.scrollTop - t.clientHeight < 75;
}
$("latest").onclick = bottom;
$("thread").onscroll = () => {
  if (!$("thread").clientHeight) return;
  following = nearBottom();
  if (following) $("latest").hidden = true;
};
let checkingModels = false;
let importingModel = false;
function controls() {
  const active = connected && current?.phase === "running" && !busy;
  $("send").disabled = !active || !$("message").value.trim();
  setText("send", pendingSend && busy ? "보내는 중" : "보내기");
  $("start").disabled = !connected || busy || checkingModels || !!current?.installing;
  $("quit").disabled = !connected || busy || ["closed", "closing"].includes(current?.phase);
  $("stopStep").disabled = $("cancel").disabled = !active || current?.cancel;
  $("message").readOnly = current?.phase !== "running";
  $("observe").disabled = busy;
  $("recentExperiment").inert = busy;
  recordControls();
  storageControls();
  settingControls();
  modelControls();
  $("refreshModel").hidden = current?.phase !== "running" || !current.state.automatic_model;
  $("refreshModel").disabled = modelsLocked() || !active || !!current?.activity || !!current?.pending.length;
  for (const id of ["sleepBtn", "eyesBtn"]) {
    $(id).hidden = current?.phase !== "running";
    $(id).disabled = !active || !!current?.pending.length;
  }
}
function render(data) {
  if (current && data.version < current.version) return;
  const storageChanged = current?.phase === "ready" && data.version > current.version;
  const observeChanged = current?.observe !== data.observe;
  const wasLive = current?.phase === "running";
  const stateChanged = !!data.state;
  if (!stateChanged) data.state = current.state;
  current = data;
  const { phase, state, pending } = data;
  const live = phase === "running",
    t = $("thread");
  if (!initialized || (storageChanged && observeChanged)) {
    $("observe").checked = data.observe;
    initialized = true;
  }
  if (storageChanged) {
    if (revision) clearPreview();
    if (storageOptions) describeScope();
    invalidateRecords();
    if (!$("memory").hidden) records(0, false);
  }
  acknowledge(data.accepted);
  syncModels();
  $("modelBadge").hidden = !live || !state.model_label;
  setText("modelBadge", state.model_label || "");
  setText("phase", phases[phase]);
  $("phase").classList.toggle("live", live);
  setText("stateTitle", live ? "지금 상태" : state.body_state ? "마지막 상태" : "아직 저장된 상태가 없어요");
  $("unsent").hidden = phase !== "failed" || !pending.length;
  if (!$("unsent").hidden && !$("unsent").lastElementChild.childElementCount)
    $("unsent").lastElementChild.replaceChildren(value(pending));
  const modelNotes = [data.install_note];
  if (importingModel && !$("modelDialog").open) modelNotes.push("모델 등록이 끝날 때까지 이 탭을 열어 두세요.");
  if (data.model_pending && !data.installing && ["ready", "loading", "running"].includes(phase)) {
    const when = phase === "running" ? "다음 작업 전에 적용" : "시작할 때 적용";
    modelNotes.push(when + " · " + modelSummary(data.model_choices));
  }
  $("modelInstallNote").hidden = !modelNotes.some(Boolean);
  setText("modelInstallNote", modelNotes.filter(Boolean).join("\n"));
  if ($("modelDialog").open && data.installing && $("modelProgress").textContent)
    setText("modelProgress", data.install_note + "\n이 창을 닫아도 돼요. 완료될 때까지 탭은 열어 두세요.");
  renderLifecycle(data);
  if (stateChanged) {
    renderState(state);
    renderSettings(data);
  }
  const before = t.lastElementChild;
  data.events.forEach(appendEvent);
  if (data.events.length) syncTrendLink();
  renderProgress(data);
  $("empty").hidden = !live || !!t.childElementCount;
  if (live && !wasLive) {
    resize();
    if (!$("memory").hidden) records(recordPage);
    if (!document.querySelector("dialog[open]") && $("message").getClientRects().length && document.activeElement === document.body)
      $("message").focus();
  }
  if (following && data.events.length) bottom();
  else if (t.lastElementChild !== before) $("latest").hidden = false;
  controls();
}
function renderLifecycle(data) {
  const { phase, problem } = data;
  const live = phase === "running";
  $("remote").hidden = !data.remote;
  if (data.remote)
    setText("remote", "추론 설정에 따라 대화·기억·화면 요약·대화창 상태가 " + data.remote + " 서버로 전송돼요.");
  $("setup").hidden = phase !== "ready";
  $("cleanup").hidden = phase !== "ready";
  if (phase !== "ready" && revision) clearPreview();
  $("intro").hidden = live || (phase !== "ready" && (since > 0 || data.events.length > 0));
  setText(
    "welcome",
    {
      ready: "Baby와 대화해 보세요",
      loading: "대화를 준비하고 있어요",
      failed: "Baby가 멈췄어요",
      closing: "작업을 마치고 있어요",
      closed: "Baby를 종료했어요",
    }[phase] || "",
  );
  setText(
    "hint",
    {
      ready: "이 컴퓨터에 저장된 기억이 있으면 불러와요.",
      loading: "처음에는 모델을 불러오는 데 시간이 걸릴 수 있어요.",
      closing: "실행 창을 닫지 말고 기다려 주세요.",
      closed: "이 탭을 닫아도 돼요.",
    }[phase] || "",
  );
  $("thread").hidden = !$("intro").hidden;
  $("composer").hidden = !live && !(phase === "failed" && $("message").value);
  if (phase === "closed") {
    $("message").value = "";
    pendingSend = null;
    error = "";
    saveDraft();
  }
  let note = "";
  if (phase === "failed") {
    const fix = problem.startsWith("ModuleNotFoundError")
      ? "baby_agi 환경에 아래 패키지를 설치한 뒤"
      : "아래 오류를 해결한 뒤";
    note = "필요한 내용을 복사한 뒤 오른쪽 위에서 ‘종료’를 누르세요. " + fix + " Baby를 다시 실행하세요.";
  } else if ($("intro").hidden && phase === "closed") {
    note = "종료했어요. 이 탭을 닫아도 돼요.";
  } else if ($("intro").hidden && phase === "closing") {
    note = "받은 메시지를 처리하고 종료하는 중이에요. 실행 창을 닫지 마세요.";
  }
  warn([note, problem, error].filter(Boolean).join("\n"));
}
function renderProgress(data) {
  const { phase, activity, pending } = data;
  const live = phase === "running";
  const trace = $("turn-" + data.turn);
  // 판단이 끝난 뒤 저장하는 동안에는 이전 작업의 중단 버튼을 남기지 않는다.
  const active = live && activity && !trace?.querySelector(".outcome");
  const call = active && data.reasoning;
  const running = call ? `추론 ${call.index} 진행 중` : "";
  const progress = data.cancel ? "진행 중인 단계가 끝나면 멈춰요" : running || activities[activity];
  setText("activity", active ? progress || "" : "");
  $("liveTrace").hidden = !active || !(call || trace);
  $("liveStep").hidden = !call;
  $("latestStep").hidden = !call || !trace?.querySelector(".inference");
  setText("stepTime", call ? `작업 ${data.turn} · ${running} · ${call.seconds}초` : "");
  setText("stopStep", data.cancel ? "중단 요청됨" : "작업 중단");
  $("cancel").hidden = !active;
  $("cancel").title = "지금 단계가 끝나면 이 작업을 멈춰요. 이미 저장한 내용은 그대로 남아요.";
  const commands = {
    "/모델 확인": "설치 모델 확인",
    "/화면 끄기": "화면 관찰 끄기",
    "/화면 켜기": "화면 관찰 켜기",
    "/자자": "재우기",
    "/일어나": "깨우기",
  };
  const waiting = pending.map((text) => (Object.hasOwn(commands, text) ? commands[text] : text));
  setText("queued", waiting.length ? "대기 " + waiting.length + "건 · " + waiting[0].slice(0, 20) : "");
  $("queued").title = waiting.join("\n");
  const setting = pending.find((text) => Object.hasOwn(commands, text));
  $("settingsWait").hidden = !live || !pending.length;
  setText(
    "settingsWait",
    setting
      ? "앞선 작업이 끝나면 ‘" + commands[setting] + "’가 적용돼요. 그때까지는 지금 설정을 사용해요."
      : "대기 중인 메시지를 처리한 뒤 설정을 바꿀 수 있어요.",
  );
}
// 비활성 탭은 다른 탭의 신호를 덮지 않는다. 초안이나 키 입력은 상태 조회에 싣지 않는다.
let typingUntil = 0;
function chatPresence() {
  if (current?.phase !== "running" || current.state?.settings?.CHAT_PRESENCE_IN_PROMPT === 0
      || document.hidden || !document.hasFocus() || !$("message").getClientRects().length
      || document.querySelector("dialog[open]")) {
    typingUntil = 0;
    return;
  }
  return document.activeElement === $("message") && performance.now() < typingUntil ? "typing" : "focused";
}
let polling = false;
async function poll() {
  if (polling || current?.phase === "closed") return;
  polling = true;
  try {
    const data = await api("state", {
      since, version: current?.version ?? -1, request_id: pendingSend?.id, presence: chatPresence(),
    });
    connected = true;
    try {
      render(data);
    } catch (e) {
      warn("화면을 갱신하지 못했어요. 탭을 새로고침해 주세요. " + e.message);
      console.error(e);
    }
  } catch (e) {
    connected = false;
    setText("phase", "연결 끊김");
    $("phase").classList.remove("live");
    setText("stateTitle", "마지막 상태");
    warn("연결을 다시 시도하고 있어요. " + e.message);
    controls();
  } finally {
    polling = false;
  }
}
// 응답을 받기 전에 탭을 새로 열어도 같은 전송 번호로 접수 여부를 확인한다.
// 기다리는 사이 사용자가 새로 쓴 글은 이전 요청의 응답으로 지우지 않는다.
function acknowledge(id) {
  if (!pendingSend || pendingSend.id !== id) return;
  if (!pendingSend.edited && $("message").value === pendingSend.text) {
    $("message").value = "";
    resize();
  }
  pendingSend = null;
  error = "";
  saveDraft();
}
async function act(action, extra = {}) {
  if (busy) return;
  busy = true;
  error = "";
  controls();
  let id = crypto.randomUUID();
  if (extra.typed) {
    typingUntil = 0;
    if (pendingSend?.text === extra.text) id = pendingSend.id;
    pendingSend = { id, text: extra.text };
    saveDraft();
    controls();
  }
  try {
    await api("action", { action, id, ...extra });
    if (extra.typed) acknowledge(id);
  } catch (e) {
    if (!extra.typed || pendingSend?.id === id) {
      error = e.message;
      warn(error);
    }
  } finally {
    await poll();
    busy = false;
    controls();
  }
}
$("start").onclick = () => act("start", {
  version: current.version, observe: $("observe").checked, omit_recent: omittedTurns(),
});
$("quit").onclick = () => {
  let note = "Baby를 계속 실행하려면 이 탭만 닫으세요.";
  if (importingModel) note = "종료하거나 이 탭을 닫으면 모델 등록이 중단될 수 있어요.";
  else if (current?.installing) note = "종료하면 진행 중인 모델 설치가 중단될 수 있어요.";
  else if (current?.phase === "failed") note = "필요한 오류 내용과 대화를 복사했는지 확인해 주세요.";
  dialog(
    "Baby를 종료할까요?",
    [
      current?.phase === "running" ? "이미 받은 메시지까지 처리한 뒤 종료해요." : "",
      current?.phase === "ready" && current.model_pending ? "시작 전에 종료하면 이번 모델 선택은 저장되지 않아요." : "",
      $("message").value ? "작성 중인 글은 사라져요. 필요한 내용은 먼저 복사해 주세요." : "",
      note,
    ]
      .filter(Boolean)
      .join("\n\n"),
    "종료하기",
    () => act("quit"),
  );
};
$("latestStep").onclick = $("liveTrace").onclick = () => jumpToTrace(current.turn, true);
$("stopStep").onclick = $("cancel").onclick = () => act("cancel", { turn: current.turn });
$("sleepBtn").onclick = () => act("send", { text: current.state.body_state.asleep ? "/일어나" : "/자자" });
$("prepareModel").onclick = async () => {
  checkingModels = true;
  controls();
  try {
    const { names } = await api("model-plan", {});
    if (!["ready", "running"].includes(current.phase) || $("dialog").open) return;
    if (names.length) {
      dialog("추론 모델을 받을까요?", names.join("\n") +
        "\n\n이 컴퓨터의 Ollama에 설치합니다. 모델 크기에 따라 수 GB에서 수십 GB의 디스크 공간이 필요해요.\n설치가 끝나면 다음 작업부터 적용해요.",
        "다운로드", () => act("prepare_models", { names }));
    } else {
      dialog("추론 모델 준비 완료", "이 장비에서 쓸 추론 모델이 모두 설치돼 있어요.", "닫기");
    }
  } catch (e) {
    if (!$("dialog").open) dialog("추론 모델 준비", e.message, "닫기");
  } finally {
    checkingModels = false;
    controls();
  }
};
$("refreshModel").onclick = () => act("send", { text: "/모델 확인" });
$("modelBadge").onclick = () => {
  document.querySelector('[data-view="status"]').click();
  if (matchMedia("(max-width: 800px)").matches && !document.body.classList.contains("inspecting"))
    $("inspect").click();
  if (!$("modelPanel").hidden) $("modelPanel").open = true;
  $("modelInfo").focus();
};
$("eyesBtn").onclick = () => {
  if (current.state.eyes_enabled) act("send", { text: "/화면 끄기" });
  else
    dialog(
      "화면 관찰을 켤까요?",
      "깨어 있을 때 마우스가 있는 화면을 캡처해요. 화면 내용이 기억에 남을 수 있어요.",
      "켜기",
      () => act("send", { text: "/화면 켜기" }),
    );
};
function resize() {
  const input = $("message");
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
  controls();
}
try {
  const draft = JSON.parse(sessionStorage.getItem(draftKey));
  $("message").value = draft?.text || "";
  pendingSend = draft?.pendingSend || null;
} catch {
  /* 탭 저장을 사용할 수 없는 경우 빈 입력으로 시작한다. */
}
function noteTyping() {
  typingUntil = performance.now() + 3000;
}
$("message").addEventListener("compositionupdate", noteTyping);
$("message").onblur = () => { typingUntil = 0; };
$("message").oninput = () => {
  noteTyping();
  if (pendingSend) pendingSend.edited = true;
  saveDraft();
  resize();
};
$("message").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!e.repeat && !$("send").disabled) $("chatForm").requestSubmit();
  }
};
$("chatForm").onsubmit = (e) => {
  e.preventDefault();
  if (!$("send").disabled) act("send", { text: $("message").value, typed: true });
  $("message").focus();
};
$("inspect").onclick = () => {
  const open = document.body.classList.toggle("inspecting");
  $("inspect").setAttribute("aria-expanded", String(open));
  $("inspect").textContent = open ? "대화로" : "상태와 기록";
  if (!open) {
    resize();
    if (following) bottom();
  }
};
const tabs = document.querySelectorAll("[data-view]");
for (const button of tabs)
  button.onclick = () => {
    for (const other of tabs) {
      other.setAttribute("aria-pressed", String(other === button));
      $(other.dataset.view).hidden = other !== button;
    }
    if (
      button.dataset.view === "memory" &&
      connected &&
      !shownCategory &&
      !["closed", "closing"].includes(current?.phase)
    )
      records(0);
  };
document.addEventListener("DOMContentLoaded", () => {
  controls();
  poll();
  setInterval(poll, 900);
});
