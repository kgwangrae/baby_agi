"use strict";
// 적용 전 입력은 폴링으로 덮지 않는다. 다른 탭의 변경은 비교한 뒤 다시 편집한다.
let specs = {}, baseSettings = {}, appliedSettings = {}, logSignature = "";
const inputs = new Map(), groups = new Map();
function settingValue(key, overrides) {
  return overrides[key] ?? specs[key].default;
}
function settingText(key, n) {
  if (n == null) return "미설정";
  if (key === "RECENT_STEP_LIMIT" && n === 0) return "0 끔";
  if (key === "RECENT_ACTIVITY_SECONDS" && n === 0) return "0 시간 제한 없음";
  if (specs[key]?.toggle) return n ? "켜짐" : "꺼짐";
  if (key === "CONTACT_PREFERENCE") {
    if (n === 0) return "0 중립";
    return n < 0 ? n + " 혼자" : "+" + n + " 교류";
  }
  return String(n);
}
// 숫자 입력란에서 붙여 넣은 ‘−’가 사라지면 선호 방향이 뒤집힌다.
function preferenceValue(input) {
  const text = input.value.trim().replace(/^−/, "-");
  return /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) ? Number(text) : NaN;
}
function changeText(entry) {
  return Object.entries(entry.changes).map(([key, pair]) =>
    (specs[key]?.label || key) + " " + pair.map(n => settingText(key, n)).join(" → ")).join(" · ");
}
function draftSettings() {
  const values = {};
  for (const [key, input] of inputs) {
    const n = key === "CONTACT_PREFERENCE" ? preferenceValue(input)
      : specs[key].toggle ? Number(input.checked) : input.valueAsNumber;
    if (n !== specs[key].default) values[key] = n;
  }
  return values;
}
function sameSettings(a, b) {
  return Object.keys(specs).every(key => settingValue(key, a) === settingValue(key, b));
}
function loadSettings(values) {
  baseSettings = appliedSettings;
  for (const [key, input] of inputs) {
    const n = settingValue(key, values);
    if (specs[key].toggle) input.checked = Boolean(n);
    else input.value = n;
  }
  updateExamples();
}
function updateExamples() {
  const speed = inputs.get("SLEEP_SPEED"), half = inputs.get("SLEEP_RECOVERY_HALF_LIFE");
  if (speed && half) {
    const n = speed.valueAsNumber;
    const seconds = (half.valueAsNumber / n).toLocaleString("ko-KR", { maximumFractionDigits: 2 });
    setText("hint-SLEEP_RECOVERY_HALF_LIFE", speed.validity.valid && half.validity.valid && n > 1
      ? `입력한 ${n}배속으로 다른 활동 없이 약 ${seconds}초 쉬면 남은 피로가 절반이 됩니다.`
      : specs.SLEEP_RECOVERY_HALF_LIFE.hint);
  }
  const preference = inputs.get("CONTACT_PREFERENCE");
  if (preference) {
    const n = preferenceValue(preference), { min, max } = specs.CONTACT_PREFERENCE;
    preference.setCustomValidity(n >= min && n <= max ? "" : `${min}부터 ${max} 사이의 숫자를 입력해 주세요.`);
    for (const pick of preference.parentElement.querySelectorAll("button")) {
      pick.setAttribute("aria-pressed", String(Number(pick.value) === n));
    }
  }
  for (const [key, input] of inputs) {
    const spec = specs[key], n = input.valueAsNumber;
    if (spec.min_nonzero) input.setCustomValidity(n > 0 && n < spec.min_nonzero ? spec.hint : "");
  }
  const weight = inputs.get("CURRENT_VIEW_WEIGHT");
  if (weight && !weight.disabled) {
    const n = weight.valueAsNumber;
    setText("blendExample", weight.validity.valid ? blendLabel(n) : "");
    $("blendNote").hidden = !weight.validity.valid || n === 0 || n === 1;
  }
  const gain = inputs.get("SURPRISE_ENCODING_GAIN"), threshold = inputs.get("LEARNING_THRESHOLD");
  if (gain && threshold) {
    // 기쁨 1을 예측하고 슬픔 1로 반응한 예시. 나머지 감정은 모두 0이다.
    const predictedWeight = gain.valueAsNumber;
    const valid = gain.validity.valid && threshold.validity.valid;
    const learns = valid && 2 / 3 > threshold.valueAsNumber;
    setText("gainFormula", learns
      ? `반응(−1) × ${score(100 * (1 - predictedWeight))}% + 예측(+1) × ${score(100 * predictedWeight)}%` : "");
    setText("gainExample", !valid ? "" : learns
      ? "저장할 유쾌도 " + score(-1 + 2 * predictedWeight)
      : "오차가 기준을 넘지 않아 정서 기억을 갱신하지 않아요.");
  }
}
function buildSettings() {
  for (const [key, spec] of Object.entries(specs)) {
    if (!groups.has(spec.group)) {
      const section = node("details");
      section.append(node("summary", spec.group));
      $("fields").append(section);
      groups.set(spec.group, section);
    }
    const row = node("div", null, "setting");
    const input = node("input");
    input.id = "set-" + key;
    if (spec.toggle) {
      input.type = "checkbox";
    } else if (key === "CONTACT_PREFERENCE") {
      input.type = "text";
      input.inputMode = "decimal";
      input.required = true;
    } else {
      input.type = "number";
      input.min = spec.min;
      input.max = spec.max;
      input.step = spec.integer ? "1" : "any";
      input.required = true;
    }
    input.disabled = !!spec.fixed_hint;
    input.setAttribute("aria-describedby", "hint-" + key + " now-" + key);
    const label = node("label", spec.label);
    label.htmlFor = input.id;
    const hint = node("small", spec.fixed_hint || spec.hint);
    hint.id = "hint-" + key;
    const currentValue = node("small");
    currentValue.id = "now-" + key;
    row.append(label, input, currentValue, hint);
    if ((key === "CURRENT_VIEW_WEIGHT" && !spec.fixed_hint) || key === "SURPRISE_ENCODING_GAIN") {
      const note = node("div", null, "example");
      const example = node("strong");
      const blend = key === "CURRENT_VIEW_WEIGHT";
      example.id = blend ? "blendExample" : "gainExample";
      example.setAttribute("aria-live", "polite");
      input.setAttribute("aria-describedby", hint.id + " " + currentValue.id + " " + example.id);
      if (blend) {
        const detail = node("div", "두 입력 모두 이번 말을 포함해요. 두 입력의 벡터를 섞어 정서 기억을 한 번 검색해요.");
        detail.id = "blendNote";
        note.append(example, detail);
      } else {
        const formula = node("div");
        formula.id = "gainFormula";
        note.append(node("div", "기쁨 1(유쾌도 +1)을 예상했는데 슬픔 1(−1)로 반응했다면"),
          node("div", "예측 오차 = (1 + 1 + 0) ÷ 3 = 2/3"), formula, example);
      }
      row.append(note);
    }
    if (key === "SLEEP_SPEED") {
      const rates = node("div", null, "rates");
      for (const speed of [1, 5, 20]) {
        const pick = node("button", speed + "배");
        pick.type = "button";
        pick.onclick = () => { input.value = speed; input.dispatchEvent(new Event("input", { bubbles: true })); };
        rates.append(pick);
      }
      row.append(rates);
    }
    if (key === "CONTACT_PREFERENCE") {
      const choices = node("div", null, "preferences");
      for (const n of [spec.min, spec.default, 0, spec.max]) {
        const pick = node("button", n === spec.default ? n + " 기본" : settingText(key, n));
        pick.type = "button";
        pick.value = n;
        pick.onclick = () => {
          input.value = pick.value;
          input.dispatchEvent(new Event("input", { bubbles: true }));
        };
        choices.append(pick);
      }
      row.insertBefore(choices, hint);
    }
    groups.get(spec.group).append(row);
    inputs.set(key, input);
  }
}
function omittedTurns() {
  return Array.from($("recentTurns").querySelectorAll("input:checked"), input => Number(input.value));
}
function showOmissions() {
  const n = omittedTurns().length, total = $("recentTurns").childElementCount;
  $("omitAll").checked = n > 0 && n === total;
  $("omitAll").indeterminate = n > 0 && n < total;
  $("recentExperiment").querySelector("summary").textContent =
    "첫 질문에서 최근 대화 제외" + (n ? ` · ${n}/${total}건` : "");
  $("screenHint").hidden = !n || !$("observe").checked;
}
$("observe").onchange = $("recentTurns").onchange = showOmissions;
$("recentExperiment").ontoggle = () => {
  if ($("recentExperiment").open) $("recentExperiment").scrollIntoView({ block: "start" });
};
$("omitAll").onchange = () => {
  for (const input of $("recentTurns").querySelectorAll("input")) input.checked = $("omitAll").checked;
  showOmissions();
};
let recentPreview, recentStart;
function renderRecent(turns, limit) {
  // 문답이 그대로라면 한도가 바뀌어도 여전히 보이는 선택은 유지한다.
  const preview = JSON.stringify(turns);
  const start = Math.max(0, turns.length - limit);
  if (preview === recentPreview && start === recentStart) return showOmissions();
  const selected = preview === recentPreview ? omittedTurns() : [];
  recentPreview = preview;
  recentStart = start;
  const visible = turns.slice(start);
  $("recentExperiment").hidden = !visible.length;
  $("recentOff").hidden = !turns.length || limit !== 0;
  setText("recentRange", start ? `저장된 ${turns.length}건 중 최근 ${visible.length}건을 참고할 수 있어요. ` : "");
  $("omitAll").parentElement.hidden = visible.length < 2;
  $("recentTurns").replaceChildren(...visible.map((turn, index) => {
    const number = start + index + 1;
    const label = node("label"), input = node("input");
    input.type = "checkbox";
    input.value = number;
    input.checked = selected.includes(number);
    const stamp = activityTime(turn.time, turn.reply_end || turn.reply_time);
    const text = [`${number}번` + (stamp ? " · " + stamp : ""), turn.dad && (turn.speaker || "나") + " · " + turn.dad,
      turn.baby && "Baby · " + turn.baby, turn.notice, turn.thought && "속생각 · " + turn.thought];
    label.append(input, node("span", text.filter(Boolean).join("\n")));
    return label;
  }));
  showOmissions();
}
function renderSettings(data) {
  if (data.recent) renderRecent(data.recent, data.recent_limit);
  if (data.controls) specs = data.controls;
  const ready = Object.keys(specs).length > 0;
  $("settingsForm").hidden = !ready;
  $("settingsIntro").hidden = ready;
  const saved = data.saved_conditions || [];
  const preview = $("savedConditions");
  preview.hidden = !saved.length;
  if (saved.length) {
    const more = saved.length > 1 ? ` 외 ${saved.length - 1}개` : "";
    preview.querySelector("summary").textContent = `시작 시 적용 · ${saved[0]}${more}`;
    preview.querySelector("p").textContent = [...saved.slice(1), "모델은 상태 탭에서, 실험 설정은 시작 후 실험 탭에서 바꿀 수 있어요."].join("\n");
  }
  if (!ready) return;
  const editing = inputs.size && !sameSettings(draftSettings(), baseSettings);
  appliedSettings = data.state.settings || {};
  if (!inputs.size) {
    buildSettings();
    loadSettings(appliedSettings);
  } else if (!sameSettings(baseSettings, appliedSettings)) {
    if (!editing || sameSettings(draftSettings(), appliedSettings)) loadSettings(appliedSettings);
  }
  const speed = settingValue("SLEEP_SPEED", appliedSettings);
  const asleep = data.state.body_state?.asleep;
  setText("speedNote", speed === 1 ? "" : asleep ? `수면 ${speed}배속` : `잠들면 ${speed}배속`);
  const log = data.state.setting_log || [];
  const signature = JSON.stringify(log);
  if (signature !== logSignature) {
    $("changes").replaceChildren(...log.slice().reverse().map(entry =>
      node("p", entry.time + "\n" + changeText(entry))));
    $("changeLog").hidden = !log.length;
    logSignature = signature;
  }
}
function settingSummaries(draft) {
  // 적용 대기 중인 값은 새로 접속한 탭의 입력값과 다를 수 있다.
  const queued = current.pending_settings;
  const changes = new Map(), edits = new Map();
  for (const [key, s] of Object.entries(specs)) {
    const range = s.min_nonzero ? `0 또는 ${s.min_nonzero}~${s.max}` : `${s.min}~${s.max}`;
    const now = settingValue(key, appliedSettings), next = settingValue(key, queued || draft);
    if (!s.fixed_hint && now !== s.default) changes.set(s.group, (changes.get(s.group) || 0) + 1);
    if (!s.fixed_hint && now !== next) edits.set(s.group, (edits.get(s.group) || 0) + 1);
    const applied = settingText(key, now);
    const change = queued && now !== next ? ` → 적용 대기 ${settingText(key, next)}` : "";
    const summary = `적용 ${applied}${change} · 기본 ${settingText(key, s.default)}`;
    setText("now-" + key, s.fixed_hint ? `저장된 비중 ${applied}` : summary + (s.toggle ? "" : " · 범위 " + range));
  }
  for (const [name, section] of groups) {
    const changed = changes.get(name);
    const summary = section.querySelector("summary");
    let label = changed ? `${name} · 기본값과 다른 항목 ${changed}개` : name;
    if (name === specs.RECENT_STEP_LIMIT?.group && changed) {
      const steps = settingValue("RECENT_STEP_LIMIT", appliedSettings);
      const seconds = settingValue("RECENT_ACTIVITY_SECONDS", appliedSettings);
      label = name + (steps ? ` · ${steps}건 · ${seconds ? seconds + "초" : "시간 제한 없음"}` : " · 끔");
    }
    if (name === specs.CONTACT_PREFERENCE?.group) {
      label = name + " · " + settingText("CONTACT_PREFERENCE", settingValue("CONTACT_PREFERENCE", appliedSettings));
      if (appliedSettings.CONTACT_PREFERENCE_IN_PROMPT === 0) label += " · 가림";
      if (appliedSettings.CHAT_PRESENCE_IN_PROMPT === 0) label += " · 대화창 상태 끔";
    }
    if (edits.has(name)) label += ` · ${queued ? "적용 대기" : "수정 중"} ${edits.get(name)}개`;
    if (summary.textContent !== label) summary.textContent = label;
  }
}
function settingControls() {
  if (!inputs.size) return;
  const stale = !sameSettings(baseSettings, appliedSettings);
  const locked = !connected || current.phase !== "running" || busy || current.settings_pending;
  $("fields").disabled = locked;
  $("defaults").disabled = locked;
  $("revert").disabled = locked;
  const draft = draftSettings();
  settingSummaries(draft);
  const dirty = !sameSettings(draft, appliedSettings);
  $("apply").disabled = locked || stale || !dirty;
  setText("settingsNote", current.settings_pending ? "진행 중인 작업이 끝나면 적용해요." :
    stale ? "다른 탭에서 값이 바뀌었어요. 적용값을 다시 불러온 뒤 수정해 주세요." :
    current.settings_error || (dirty ? "아직 적용하지 않은 변경이 있어요." : ""));
}
$("settingsForm").oninput = () => { updateExamples(); settingControls(); };
$("defaults").onclick = () => { loadSettings({}); settingControls(); };
$("revert").onclick = () => { loadSettings(appliedSettings); settingControls(); };
$("settingsForm").onsubmit = (e) => {
  e.preventDefault();
  for (const input of inputs.values()) {
    if (!input.validity.valid) {
      input.closest("details").open = true;
      input.reportValidity();
      return;
    }
  }
  if (!$("apply").disabled) act("settings", { base: baseSettings, values: draftSettings() });
};
