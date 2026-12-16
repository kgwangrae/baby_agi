"use strict";
// 적용 전 입력은 폴링으로 덮지 않는다. 다른 탭의 변경은 비교한 뒤 다시 편집한다.
let specs = {}, baseSettings = {}, appliedSettings = {}, logSignature = "";
const inputs = new Map(), groups = new Map();
function settingValue(key, overrides) {
  return overrides[key] ?? specs[key].default;
}
function changeText(entry) {
  return Object.entries(entry.changes).map(([key, pair]) =>
    (specs[key]?.label || key) + " " + pair.join(" → ")).join(" · ");
}
function draftSettings() {
  const values = {};
  for (const [key, input] of inputs) {
    const n = input.valueAsNumber;
    if (n !== specs[key].default) values[key] = n;
  }
  return values;
}
function sameSettings(a, b) {
  return Object.keys(specs).every(key => settingValue(key, a) === settingValue(key, b));
}
function loadSettings(values) {
  baseSettings = appliedSettings;
  for (const [key, input] of inputs) input.value = settingValue(key, values);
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
    input.type = "number";
    input.min = spec.min;
    input.max = spec.max;
    input.step = spec.integer ? "1" : "any";
    input.required = true;
    input.disabled = !!spec.fixed_hint;
    input.setAttribute("aria-describedby", "hint-" + key + " now-" + key);
    const label = node("label", spec.label);
    label.htmlFor = input.id;
    const hint = node("small", spec.fixed_hint || spec.hint);
    hint.id = "hint-" + key;
    const currentValue = node("small");
    currentValue.id = "now-" + key;
    row.append(label, input, currentValue, hint);
    if (key === "SLEEP_SPEED") {
      const rates = node("div", null, "rates");
      for (const speed of [1, 5, 20]) {
        const pick = node("button", speed + "배");
        pick.type = "button";
        pick.onclick = () => { input.value = speed; settingControls(); };
        rates.append(pick);
      }
      row.append(rates);
    }
    groups.get(spec.group).append(row);
    inputs.set(key, input);
  }
}
function renderSettings(data) {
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
    preview.querySelector("p").textContent = [...saved.slice(1), "시작 후 실험 탭에서 바꿀 수 있어요."].join("\n");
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
  for (const key of inputs.keys()) {
    const s = specs[key];
    setText("now-" + key, s.fixed_hint ? `저장된 비중 ${settingValue(key, appliedSettings)}` : `적용 ${settingValue(key, appliedSettings)} · 기본 ${s.default} · 범위 ${s.min}~${s.max}`);
  }
  for (const [name, section] of groups) {
    const changed = Object.entries(specs).filter(([key, s]) =>
      s.group === name && !s.fixed_hint && settingValue(key, appliedSettings) !== s.default).length;
    const summary = section.querySelector("summary");
    const label = changed ? `${name} · 기본값과 다른 항목 ${changed}개` : name;
    if (summary.textContent !== label) summary.textContent = label;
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
function settingControls() {
  if (!inputs.size) return;
  const stale = !sameSettings(baseSettings, appliedSettings);
  const locked = !connected || current.phase !== "running" || busy || current.settings_pending;
  $("fields").disabled = locked;
  $("defaults").disabled = locked;
  $("revert").disabled = locked;
  const dirty = !sameSettings(draftSettings(), appliedSettings);
  $("apply").disabled = locked || stale || !dirty;
  setText("settingsNote", current.settings_pending ? "진행 중인 작업이 끝나면 적용해요." :
    stale ? "다른 탭에서 값이 바뀌었어요. 적용값을 다시 불러온 뒤 수정해 주세요." :
    current.settings_error || (dirty ? "아직 적용하지 않은 변경이 있어요." : ""));
}
$("settingsForm").oninput = settingControls;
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
