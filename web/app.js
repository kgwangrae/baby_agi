"use strict";
const $ = (id) => document.getElementById(id);
const key = location.hash.slice(1);
const updateHelp = "오른쪽 위에서 ‘종료’를 누르고 프로젝트 폴더에서 baby_agi 환경을 업데이트한 뒤 다시 실행하세요.\n"
  + "macOS 터미널 · bash Baby.command update\nWindows Miniforge Prompt · Baby.cmd update";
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
  observation: "선택한 대상을 다시 보고 있어요",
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
// 시작 전 이 탭에서 거부한 권한만 기억한다. 새로고침이나 복원으로 다시 켜지지 않게 한다.
const deniedAtStart = {};
for (const id of ["observe", "publicWeb"]) {
  const storageKey = draftKey + "-off-" + id;
  try {
    deniedAtStart[id] = sessionStorage.getItem(storageKey) === "1";
  } catch { /* 탭 저장이 막혀 있으면 이 페이지 안에서만 유지한다. */ }
  $(id).addEventListener("change", () => {
    deniedAtStart[id] = !$(id).checked;
    try {
      if (deniedAtStart[id]) sessionStorage.setItem(storageKey, "1");
      else sessionStorage.removeItem(storageKey);
    } catch { /* 현재 화면에서 고른 값은 그대로 쓴다. */ }
  });
}
function saveDraft() {
  try {
    if (!$("message").value && !$("speaker").value && !pendingSend) sessionStorage.removeItem(draftKey);
    else sessionStorage.setItem(draftKey, JSON.stringify({ text: $("message").value, speaker: $("speaker").value, pendingSend }));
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
  source: "출처",
  source_ids: "출처 ID",
  body_arousal: "몸의 각성 수준",
  body_fatigue: "피로",
  body_sleep_pressure: "수면 압력",
  body_asleep: "수면 중",
  current_weight: "검색한 기억을 뺀 입력의 비중",
  embedding_mode: "검색용 벡터 생성 방식",
  embedding_chunks: "검색용으로 나눈 구간 수",
  reviewed_at: "마지막 검토 시각",
  reviewed_through: "검토한 마지막 경험의 시각",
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
  surprise: "놀람",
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
$("reader").onclose = () => {
  // 그래프를 닫자마자 선택한 기록을 열면 이전 창의 close가 뒤늦게 도착한다.
  if (!$("reader").open) $("readerBody").replaceChildren();
};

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
function dialog(title, text, action, callback, { deleting = false, danger = deleting } = {}) {
  $("deleteCheck").hidden = !deleting;
  $("confirmation").value = "";
  $("confirm").disabled = deleting;
  $("confirm").classList.toggle("danger", danger);
  $("dialogTitle").textContent = title;
  $("detail").replaceChildren(text);
  $("back").hidden = !callback;
  $("confirm").textContent = action;
  $("confirm").onclick = () => {
    $("dialog").close();
    callback?.();
  };
  $("dialog").showModal();
}
$("back").onclick = () => $("dialog").close();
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
  $("stopPlayroom").disabled = !active;
  $("pauseChat").disabled = !active;
  if (current?.lan) {
    const waiting = !active || current.chat.paused || current.lan.connecting || !!current.lan.invite || !!lanCodeId;
    $("manageLan").disabled = $("lanCancel").disabled = $("lanCopy").disabled = !active;
    $("lanIp").disabled = $("lanInvite").disabled = $("lanJoin").disabled = $("lanConnect").disabled = waiting;
    $("lanLinks").inert = !active;
  }
  $("speaker").readOnly = $("message").readOnly = current?.phase !== "running";
  $("observe").disabled = busy;
  $("publicWeb").disabled = busy || !current?.public_web;
  $("chatSetup").inert = busy;
  $("recentExperiment").inert = busy;
  recordControls();
  storageControls();
  settingControls();
  modelControls();
  $("refreshModel").hidden = current?.phase !== "running" || !current.state.automatic_model;
  $("refreshModel").disabled = modelsLocked() || !active || !!current?.activity || !!current?.pending.length;
  $("sleepBtn").hidden = $("eyesBtn").hidden = current?.phase !== "running";
  $("sleepBtn").disabled = !active || !!current?.pending.length;
  $("eyesBtn").disabled = !active || current.screen_pending === "screen_off"
    || (!current.state.eyes_enabled && !current.screen_pending && !!current.pending.length);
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
  if (!initialized) {
    $("chatLimit").value = data.chat_limit_default;
    $("publicWeb").checked = data.public_web && !deniedAtStart.publicWeb;
    if (!data.public_web) setText("webWarning", "config.py에서 공개 웹을 껐어요. 항구와 밤하늘은 볼 수 있어요.");
  }
  if (!initialized || (storageChanged && observeChanged)) {
    $("observe").checked = data.observe && !deniedAtStart.observe;
    initialized = true;
  }
  if (storageChanged) {
    if (revision) clearPreview();
    if (storageOptions) describeScope();
    invalidateRecords();
    if (!$("memory").hidden) records(0);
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
  if (data.events.length) {
    appendEvents(data.events);
    syncTrendLink();
  }
  renderProgress(data);
  $("empty").hidden = !live || !!t.childElementCount || !!pending.length || !!data.activity;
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
  const chat = data.chat;
  $("chatStatus").hidden = !live || !chat;
  if (live && chat) {
    const mode = chat.paused ? " · 멈춤" : chat.limit && chat.used >= chat.limit ? " · 한도 도달" : "";
    setText("chatIdentity", `${chat.name} · ${chat.room}`);
    setText("chatUsage", `자동 전송 ${chat.used}/${chat.limit || "무제한"}${mode}`);
    setText("chatMembers", `${data.lan ? "연결된" : "등록된"} 상대 · ${chat.peers.join(", ") || "없음"}`);
    setText("chatPauseHelp", data.lan
      ? "멈추면 초대와 승인 대기가 취소돼요. 기존 연결은 유지하고 앱에 이미 도착한 말은 처리해요."
      : "멈춰도 이미 받은 말은 처리해요.");
    setText("pauseChat", chat.paused ? "연결 재개" : "연결 멈추기");
  }
  renderLan(live && data.lan, chat?.paused);
  $("remote").hidden = !data.remote;
  if (data.remote)
    setText("remote", "추론 설정에 따라 대화·기억·관찰 요약·도구 결과·대화창 상태가 " + data.remote + " 서버로 전송돼요.");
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
    $("speaker").value = $("message").value = "";
    pendingSend = null;
    error = "";
    saveDraft();
  }
  let note = "";
  if (phase === "failed") {
    note = problem.startsWith("ModuleNotFoundError") ? updateHelp
      : "필요한 내용을 복사한 뒤 오른쪽 위에서 ‘종료’를 누르세요. 아래 오류를 해결한 뒤 Baby를 다시 실행하세요.";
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
  const room = data.state.playroom;
  const idle = live && !activity && !pending.length;
  const tab = idle && room?.tab_open;
  const repeat = idle && room?.repeat_seconds;
  $("stopPlayroom").hidden = !(tab || repeat);
  setText("stopPlayroom", [tab && "탭 닫기", repeat && "예약 중단"].filter(Boolean).join("·"));
  const timing = repeat === "auto" ? "대화·자율 사고 때 관찰" : repeat + "초마다 관찰";
  const background = [tab && "놀이방 탭 열림", repeat && timing].filter(Boolean).join(" · ");
  setText("activity", active ? progress || "" : background);
  $("liveTrace").hidden = !active || !(call || trace);
  $("liveStep").hidden = !call;
  $("latestStep").hidden = !call || !trace?.querySelector(".inference");
  setText("stepTime", call ? `작업 ${data.turn} · ${running} · ${call.seconds}초` : "");
  setText("stopStep", data.cancel ? "중단 요청됨" : "작업 중단");
  $("cancel").hidden = !active;
  $("stopStep").title = $("cancel").title = "지금 단계가 끝나면 작업과 예약 관찰을 멈추고 놀이방 탭을 닫아요. 저장한 내용은 남아요.";
  const [first = ""] = pending;
  const preview = Array.from(first).slice(0, 20).join("");
  setText("queued", pending.length ? `대기 ${pending.length}건 · ${preview}${preview === first ? "" : "…"}` : "");
  $("queued").title = pending.join("\n");
  const setting = data.pending_control;
  // 켜기 요청이 대기하는 동안에는 몸 상태가 그대로여도 취소할 수 있다.
  const eyesAction = data.state.eyes_enabled ? "끄기" : data.screen_pending === "screen_on" ? "켜기 취소" : "켜기";
  setText("eyesBtn", eyesAction);
  $("eyesBtn").setAttribute("aria-label", "화면 관찰 권한 " + eyesAction);
  $("settingsWait").hidden = !live || !pending.length;
  let wait = setting
    ? "앞선 작업이 끝나면 ‘" + setting + "’가 적용돼요. 그때까지는 지금 설정을 사용해요."
    : "대기 중인 메시지를 처리한 뒤 나머지 설정을 바꿀 수 있어요.";
  if (data.screen_pending === "screen_off") {
    wait = data.state.eyes_enabled
      ? "진행 중인 단계가 끝나면 화면 관찰부터 끄고 대기 중인 말을 처리해요."
      : "켜기 요청을 취소했어요. 화면 관찰은 꺼진 채로 유지돼요.";
  }
  setText("settingsWait", wait);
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
  const polledInvite = lanCodeId;
  try {
    const data = await api("state", {
      since, version: current?.version ?? -1, request_id: pendingSend?.id, presence: chatPresence(),
    });
    connected = true;
    try {
      // 초대를 발급하기 전에 시작한 조회가 늦게 돌아와 새 코드를 지우지 않도록 한다.
      if (polledInvite && polledInvite === lanCodeId && data.lan?.invite !== polledInvite) clearLanCode();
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
  // 전송 중 다음 말을 쓰더라도 이전 발화자의 이름이 따라가지 않게 한다.
  if (!pendingSend.speakerEdited && $("speaker").value === pendingSend.speaker) $("speaker").value = "";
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
  const lan = action.startsWith("lan_");
  if (lan) setText("lanFeedback", "");
  controls();
  let id = crypto.randomUUID();
  if (extra.typed) {
    typingUntil = 0;
    if (pendingSend?.text === extra.text && pendingSend.speaker === extra.speaker) id = pendingSend.id;
    pendingSend = { id, text: extra.text, speaker: extra.speaker };
    saveDraft();
    controls();
  }
  try {
    await api("action", { action, id, ...extra });
    if (extra.typed) acknowledge(id);
  } catch (e) {
    if (lan && $("lanDialog").open) setText("lanFeedback", e.message);
    else if (!extra.typed || pendingSend?.id === id) {
      error = e.message;
      warn(error);
      if (action === "start" && extra.name && current?.phase === "ready") $("chatSetup").open = true;
    }
  } finally {
    await poll();
    busy = false;
    controls();
  }
}
$("chatSetup").ontoggle = () => {
  // 누락된 입력란으로 이동한 직후에는 시작 버튼 쪽으로 다시 스크롤하지 않는다.
  if ($("chatSetup").open && !$("chatSetup").querySelector("input:focus"))
    $("start").scrollIntoView({ block: "nearest" });
};
$("chatSetup").oninput = () => {
  const room = $("chatRoom").value.trim(), name = $("chatName").value.trim();
  const lan = $("lanChat").checked;
  $("localSetup").hidden = $("localHistory").hidden = $("chatRoom").disabled = lan;
  $("lanSetup").hidden = !lan;
  $("chatRoom").required = !lan && !!name;
  $("chatName").required = lan || !!room;
  $("chatRoom").setCustomValidity($("chatRoom").required && !room ? "방 이름을 적으세요." : "");
  $("chatName").setCustomValidity($("chatName").required && !name ? "이 기기의 Baby 이름을 적으세요." : "");
  const label = lan ? `기기 간 직접 연결 · ${name || "Baby 이름 입력"}`
    : `대화방 · ${name || "Baby 이름 입력"} · ${room || "방 이름 입력"}`;
  const limit = $("chatLimit").valueAsNumber;
  const usage = $("chatLimit").validity.valid && limit !== current?.chat_limit_default
    ? ` · 자동 전송 ${limit ? limit + "회" : "무제한"}` : "";
  setText("chatSetupLabel", lan || room || name ? label + usage : "대화방·기기 간 연결 · 선택");
};
$("start").onclick = () => {
  const lan = $("lanChat").checked;
  const room = lan ? "" : $("chatRoom").value.trim(), name = $("chatName").value.trim();
  if (lan || room || name) {
    const invalid = [$("chatRoom"), $("chatName"), $("chatLimit")].find(input => !input.validity.valid);
    if (invalid) {
      $("chatSetup").open = true;
      invalid.scrollIntoView({ block: "center" });
      invalid.reportValidity();
      return;
    }
  }
  act("start", {
    version: current.version, observe: $("observe").checked, public_web: $("publicWeb").checked, omit_recent: omittedTurns(),
    room, name, lan, send_limit: room || name ? $("chatLimit").valueAsNumber : current.chat_limit_default,
  });
};
$("pauseChat").onclick = () => act("pause_chat", { paused: !current.chat.paused });

// 초대 키는 발급한 탭의 암호 입력란에만 둔다. 상태 조회와 채팅 초안에는 넣지 않는다.
let lanCodeId = "", lanExpiry;
function clearLanCode() {
  clearTimeout(lanExpiry);
  lanCodeId = $("lanCode").value = "";
  $("lanSecret").hidden = true;
  setText("lanFeedback", "");
}
function renderLan(lan, paused) {
  $("manageLan").hidden = !lan;
  if (!lan) {
    if (lanCodeId) clearLanCode();
    if ($("lanDialog").open) $("lanDialog").close();
    return;
  }
  const count = lan.links.filter(link => !link.approved).length;
  setText("manageLan", count ? `승인 요청 ${count}건` : "연결 관리");
  $("manageLan").classList.toggle("primary", !!count);
  setText("lanNotice", paused ? "송수신을 멈췄어요. 대화창에서 연결을 재개하세요."
    : lan.connecting ? "상대 기기에 연결하고 있어요." : lan.notice);
  $("lanOffer").hidden = !lan.invite;
  $("lanIssue").hidden = !!lan.invite;
  setText("lanAddress", lan.address);
  $("lanSecret").hidden = !lanCodeId || lanCodeId !== lan.invite;
  setText("lanCodeHelp", $("lanSecret").hidden
    ? "코드는 만든 탭에서만 복사할 수 있어요. 잃어버렸다면 초대를 취소하고 다시 만드세요."
    : "비밀키가 들어 있어요. 신뢰하는 한 사람에게만 전달하세요. 한 번 사용하거나 3분이 지나면 만료돼요.");

  // 같은 상대의 버튼은 그대로 두어 상태 조회 때마다 초점과 스크롤이 움직이지 않게 한다.
  const list = $("lanLinks");
  const rows = new Map(Array.from(list.children, row => [row.dataset.link, row]));
  for (const link of lan.links) {
    let row = rows.get(link.id);
    if (!row) {
      row = node("div", null, "line");
      row.dataset.link = link.id;
      const target = node("div"), actions = node("div", null, "actions");
      target.append(node("strong", link.name), node("small"));
      const approve = node("button", "승인", "primary"), drop = node("button");
      approve.dataset.action = "lan_approve";
      drop.dataset.action = "lan_drop";
      actions.append(approve, drop);
      row.append(target, actions);
      list.append(row);
    }
    rows.delete(link.id);
    const status = link.active ? "연결됨" : link.approved ? "상대 승인 대기" : "승인 필요";
    const info = row.querySelector("small"), label = `${link.ip} · ${status}`;
    if (info.textContent !== label) info.textContent = label;
    row.querySelector("[data-action=lan_approve]").hidden = link.approved;
    const drop = row.querySelector("[data-action=lan_drop]");
    const action = link.active ? "연결 끊기" : link.approved ? "요청 취소" : "거절";
    if (drop.textContent !== action) drop.textContent = action;
  }
  for (const row of rows.values()) row.remove();
}
$("manageLan").onclick = () => {
  $("lanDialog").showModal();
  $("lanBody").scrollTop = 0;
};
$("closeLan").onclick = () => $("lanDialog").close();
$("lanDialog").onclose = () => {
  $("lanJoin").value = "";
  setText("lanFeedback", "");
};
$("lanInvite").onclick = async () => {
  if (busy || !$("lanIp").reportValidity()) return;
  busy = true;
  controls();
  setText("lanFeedback", "");
  try {
    const { id, code } = await api("invite", { ip: $("lanIp").value.trim() });
    lanCodeId = id;
    $("lanCode").value = code;
    lanExpiry = setTimeout(clearLanCode, 180000);
  } catch (e) {
    setText("lanFeedback", e.message);
  } finally {
    await poll();
    busy = false;
    controls();
  }
};
$("lanCopy").onclick = async () => {
  const input = $("lanCode");
  if (!input.value) return;
  try {
    await navigator.clipboard.writeText(input.value);
    setText("lanFeedback", "복사했어요. 전달한 뒤 클립보드에서 지워 주세요.");
  } catch {
    setText("lanFeedback", "이 창에서 코드 복사를 다시 눌러 주세요. 계속 실패하면 초대를 취소하고 상대 기기에서 초대해 보세요.");
  }
};
$("lanCancel").onclick = () => act("lan_cancel", { link: current.lan.invite });
$("lanLinks").onclick = event => {
  const button = event.target.closest("button[data-action]");
  if (button) act(button.dataset.action, { link: button.closest("[data-link]").dataset.link });
};
$("lanConnect").onclick = () => {
  if (busy || !$("lanJoin").reportValidity()) return;
  const code = $("lanJoin").value.trim();
  $("lanJoin").value = "";
  act("lan_connect", { code });
};
for (const [field, button] of [["lanIp", "lanInvite"], ["lanJoin", "lanConnect"]]) {
  $(field).onkeydown = event => {
    if (event.key === "Enter" && !event.repeat && !event.isComposing) $(button).click();
  };
}
window.addEventListener("pagehide", () => {
  clearLanCode();
  $("lanJoin").value = "";
});
$("quit").onclick = () => {
  let note = "Baby를 계속 실행하려면 이 탭만 닫으세요.";
  if (importingModel) note = "종료하거나 이 탭을 닫으면 모델 등록이 중단될 수 있어요.";
  else if (current?.installing) note = "종료하면 진행 중인 설치가 중단될 수 있어요.";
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
$("stopPlayroom").onclick = () => act("stop_playroom", { turn: current.turn });
$("sleepBtn").onclick = () => act(current.state.body_state.asleep ? "wake" : "sleep");
$("prepareModel").onclick = async () => {
  checkingModels = true;
  controls();
  try {
    const { names } = await api("model-plan", {});
    if (!["ready", "running"].includes(current.phase) || $("dialog").open) return;
    if (names.length) {
      dialog("추론 모델을 받을까요?", names.join("\n") +
        "\n\n이 컴퓨터의 Ollama에 설치합니다. 모델 크기에 따라 수 GB에서 수십 GB의 디스크 공간이 필요해요.\n설치가 끝나면 다음 작업부터 적용해요.",
        "다운로드", () => prepareAndShow("prepare_models", { names }));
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
$("refreshModel").onclick = () => act("refresh_model");
function showModelSettings() {
  document.querySelector('[data-view="status"]').click();
  if (matchMedia("(max-width: 800px)").matches && !document.body.classList.contains("inspecting"))
    $("inspect").click();
}
$("openSetup").onclick = () => {
  showModelSettings();
  $("filePanel").open = true;
  const first = $($("modelPanel").hidden ? "filePanel" : "modelPanel").querySelector("summary");
  first.focus();
  first.scrollIntoView({ block: "start" });
};
$("modelBadge").onclick = () => {
  showModelSettings();
  if (!$("modelPanel").hidden) $("modelPanel").open = true;
  $("modelInfo").focus();
};
$("eyesBtn").onclick = () => {
  if (current.state.eyes_enabled || current.screen_pending === "screen_on") act("screen_off");
  else
    dialog(
      "화면 관찰 권한을 켤까요?",
      "깨어 있을 때 Baby가 마우스 포인터가 있는 화면을 볼 수 있어요. 화면 내용이 기억에 남을 수 있어요.",
      "켜기",
      () => act("screen_on"),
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
  $("speaker").value = draft?.speaker || "";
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
$("speaker").oninput = () => {
  if (pendingSend) pendingSend.speakerEdited = true;
  saveDraft();
};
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
  if (!$("send").disabled) act("send", { text: $("message").value, speaker: $("speaker").value, typed: true });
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
