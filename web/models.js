"use strict";

// 화면 관찰을 켤 때와 끌 때 쓸 추론 모델을 따로 고른다. 고르는 것만으로는 바꾸거나 내려받지 않는다.
const slotPick = $("modelSlot"), modelPick = $("modelChoice");
const files = $("modelFiles"), alias = $("modelAlias");
const modelDialog = $("modelDialog");
const slotNames = { on: "켤 때", off: "끌 때" };
let catalog = null, catalogError = "", loadingCatalog = false;
let modelDirty = false, modelProblem = "", shownEyes = null, importSlot = "on";
let wasInstalling = false, wasPending = false;
function warnTransfer(event) {
  event.preventDefault();
  event.returnValue = true;
}
const sizeText = gb => gb.toFixed(1) + "GB";
function modelsShown() {
  return ["ready", "running"].includes(current?.phase) && !!current?.local_models;
}
function modelsLocked() {
  return !connected || busy || checkingModels || !!current?.installing
    || (current?.phase === "running" && current.model_pending);
}
function slotModels(slot) {
  const group = catalog?.slots[slot];
  return group ? [...group.recommended, ...group.installed.map(item => ({ ...item, installed: true }))] : [];
}
function pickedModel() {
  return slotModels(slotPick.value).find(item => item.name === modelPick.value);
}
function chosenModel(slot, name) {
  const models = slotModels(slot);
  // 다른 장비에서 고른 모델이 이 장비의 기본 모델과 같으면 기본 항목으로 본다.
  return models.find(item => item.name === name)
    || models.find(item => name && !item.name && item.tag.toLowerCase() === name.toLowerCase());
}
function requestedModel() {
  const name = current?.model_choices?.[slotPick.value] || "";
  return chosenModel(slotPick.value, name)?.name ?? name;
}
function modelLabel(slot, name) {
  return name ? chosenModel(slot, name)?.label || name : "기본 모델";
}
function modelSummary(choices) {
  return Object.keys(slotNames).map(slot => slotNames[slot] + " " + modelLabel(slot, choices[slot])).join(" · ");
}
function showChoice() {
  if (!catalog) return;
  const name = requestedModel();
  // 지웠거나 목록에 없는 모델도 지금 요청된 선택으로 보여 준다.
  if (!Array.from(modelPick.options).some(option => option.value === name))
    modelPick.add(new Option(name + " · 설치 목록에 없음", name), modelPick.options.length - 1);
  modelPick.value = name;
}
function fillModels() {
  const kept = modelDirty ? modelPick.value : null;
  const group = catalog?.slots[slotPick.value];
  modelPick.replaceChildren();
  if (!group) {
    modelPick.add(new Option(loadingCatalog ? "설치 목록 확인 중…" : "설치 목록 없음", ""));
    return;
  }
  const add = (label, items, text) => {
    if (!items.length) return;
    const box = document.createElement("optgroup");
    box.label = label;
    for (const item of items) {
      const option = new Option(text(item), item.name);
      box.append(option);
    }
    modelPick.append(box);
  };
  add("기본 및 비교 모델", group.recommended, item =>
    item.label + (item.installed ? "" : " · 미설치"));
  add("그 밖에 설치된 모델", group.installed, item => item.label);
  modelPick.add(new Option("새 GGUF 파일 등록…", "+"));
  if (kept != null && Array.from(modelPick.options).some(option => option.value === kept && !option.disabled))
    modelPick.value = kept;
  else {
    modelDirty = false;
    showChoice();
  }
}
async function loadCatalog() {
  loadingCatalog = true;
  catalogError = "";
  if (!catalog) fillModels();
  controls();
  try {
    catalog = await api("model-catalog", {});
  } catch (e) {
    catalogError = e.message;
  } finally {
    loadingCatalog = false;
    fillModels();
    controls();
  }
}
function syncModels() {
  if (!modelsShown()) return;
  const eyes = current.phase === "running" ? !!current.state.eyes_enabled : $("observe").checked;
  const settled = (wasInstalling && !current.installing) || (wasPending && !current.model_pending);
  wasInstalling = !!current.installing;
  wasPending = !!current.model_pending;
  if (modelDirty && modelPick.value === requestedModel()) modelDirty = false;
  if (eyes !== shownEyes && !modelDirty) {
    // 처음 열 때와 관찰 상태가 바뀔 때는 지금 상태에 쓸 모델부터 보여 준다.
    shownEyes = eyes;
    slotPick.value = eyes ? "on" : "off";
    fillModels();
  }
  // 설치나 전환이 끝나면 설치 여부가 달라졌을 수 있다.
  if (!loadingCatalog && (settled || (!catalog && !catalogError))) loadCatalog();
  else if (!modelDirty) showChoice();
}
function modelHint() {
  if (modelProblem) return modelProblem;
  if (catalogError)
    return "설치 목록을 읽지 못했어요. Ollama를 실행한 뒤 ‘목록 다시 확인’을 눌러 주세요.\n" + catalogError;
  const picked = pickedModel();
  if (!picked && modelPick.value && modelPick.value !== "+")
    return "설치 목록에서 찾을 수 없어요. 다른 모델을 고르거나 목록을 다시 확인하세요.";
  if (picked?.name === "" && !picked.installed && current?.model_choices?.[slotPick.value])
    return "기본값을 적용한 뒤 ‘추론 모델 준비’에서 빠진 모델을 받을 수 있어요.";
  if (picked?.name === "" && !picked.installed)
    return "기본 모델이 설치되지 않았어요. ‘추론 모델 준비’에서 받을 수 있어요.";
  const notes = [];
  if (picked?.experimental || modelPick.value === "+")
    notes.push("이 모델은 답변이 비거나 도구 호출 형식이 맞지 않을 수 있어요.");
  if (picked?.large)
    notes.push(catalog.kind === "nvidia"
      ? "기본 모델보다 커요. GPU 메모리가 부족하면 RAM을 함께 써서 느려질 수 있어요."
      : "기본 모델보다 커요. 통합 메모리가 부족하면 느려지거나 실행되지 않을 수 있어요.");
  return notes.join("\n");
}
function modelControls() {
  const shown = modelsShown();
  $("modelPanel").hidden = !shown;
  const locked = modelsLocked(), picked = pickedModel(), importing = modelPick.value === "+";
  const ready = shown && !!catalog && !loadingCatalog && !catalogError;
  slotPick.disabled = !shown || locked;
  modelPick.disabled = !ready || locked;
  $("reloadModels").disabled = !shown || locked || loadingCatalog;
  const reset = picked?.name === "" && !!current?.model_choices?.[slotPick.value];
  setText("applyModel", importing ? "GGUF 파일 등록…"
    : picked?.download ? "다운로드 후 적용" : reset ? "기본값 적용" : "적용");
  $("applyModel").disabled = !ready || locked || !(importing || (picked && (picked.download || modelDirty || reset)));
  setText("modelHint", shown ? modelHint() : "");
  modelPick.title = modelPick.selectedOptions[0]?.text || "";
  // 긴 모델명이 잘리는 좁은 화면에서도 다운로드 용량을 볼 수 있게 한다.
  setText("modelMeta", picked?.gb ? sizeText(picked.gb) + " · " + (picked.installed ? "설치됨" : "미설치") : "");
  const choices = current?.model_choices || {};
  setText("modelSummary", modelDirty ? "아직 적용하지 않은 선택이 있어요."
    : choices.on || choices.off ? modelSummary(choices) : catalog?.device || "기본 모델");
  $("prepareModel").hidden = !shown || !!(choices.on && choices.off);
  $("prepareModel").disabled = locked;
}
async function chooseModel(slot, name, download) {
  checkingModels = true;
  controls();
  try {
    await api("model-select", { slot, name, download });
  } catch (e) {
    modelProblem = e.message;
  } finally {
    checkingModels = false;
    controls();
    poll();
  }
}
function openImport(slot) {
  importSlot = slot;
  $("modelForm").reset();
  setText("fileSize", "");
  setText("modelError", "");
  setText("modelProgress", "");
  setText("modelPolicy", "등록이 끝나면 화면 관찰을 " + slotNames[slot] + " 쓰도록 적용해요. 메모리 여유를 확인하세요.");
  modelDialog.showModal();
}
slotPick.onchange = () => {
  modelDirty = false;
  modelProblem = "";
  fillModels();
  controls();
};
modelPick.onchange = () => {
  modelDirty = modelPick.value !== requestedModel();
  modelProblem = "";
  controls();
};
$("reloadModels").onclick = () => {
  modelProblem = "";
  loadCatalog();
};
$("applyModel").onclick = () => {
  const slot = slotPick.value, name = modelPick.value, picked = pickedModel();
  modelProblem = "";
  if (name === "+") return openImport(slot);
  if (!picked) return;
  if (!picked.download) return chooseModel(slot, name, false);
  const when = current.phase === "running" ? "다음 작업 전에" : "Baby를 시작할 때";
  const license = picked.tag.startsWith("exaone3.5:") ? "\nEXAONE 3.5는 비상업 연구용이에요." : "";
  dialog("모델을 받을까요?", picked.label + " · " + sizeText(picked.gb) + license
    + "\n\n이 컴퓨터의 Ollama에 설치합니다. 설치가 끝나면 화면 관찰을 " + slotNames[slot] + " 쓰도록 " + when + " 적용해요.",
    "다운로드", () => chooseModel(slot, name, true));
};
modelDialog.onclose = () => {
  files.value = "";
  // 등록하지 않고 닫으면 지금 요청된 모델을 다시 보여 준다.
  if (modelPick.value === "+") {
    modelDirty = false;
    showChoice();
    controls();
  }
};
$("closeModel").onclick = () => modelDialog.close();
alias.oninput = () => setText("modelError", "");
files.onchange = () => {
  const parts = Array.from(files.files);
  if (!parts.length) return setText("fileSize", "");
  const gb = bytes => (Math.ceil(bytes / 1e7) / 100).toLocaleString("ko-KR") + " GB";
  const total = parts.reduce((sum, f) => sum + f.size, 0);
  setText("fileSize", parts.length + "개 · 합계 " + gb(total) + "\n설치 공간 외에 임시 공간이 최대 "
    + gb(Math.max(...parts.map(f => f.size))) + " 필요해요.");
  alias.value = parts[0].name.toLowerCase().replace(/(-\d{5}-of-\d{5})?\.gguf$/, "")
    .replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "").slice(0, 63);
  setText("modelError", "");
};
$("modelForm").onsubmit = async e => {
  e.preventDefault();
  if (checkingModels || $("useModel").disabled) return;
  if (!connected || current.installing) return setText("modelError",
    connected ? "다른 설치를 마친 뒤 다시 시도하세요." : "앱에 다시 연결한 뒤 시도하세요.");
  const tag = "baby-" + alias.value + ":latest";
  if (Object.keys(slotNames).some(slot => slotModels(slot).some(item => item.name.toLowerCase() === tag))) {
    setText("modelError", tag + "이 이미 있어요. 모델 목록에서 선택하거나 등록 이름을 바꾸세요.");
    alias.focus();
    return;
  }
  checkingModels = true;
  controls();
  files.disabled = alias.disabled = $("useModel").disabled = true;
  setText("modelError", "");
  setText("closeModel", "창 닫기");
  setText("modelProgress", "파일 확인 중 · 등록이 끝날 때까지 이 탭을 열어 두세요.");
  importingGGUF = true;
  window.addEventListener("beforeunload", warnTransfer);
  try {
    const parts = Array.from(files.files);
    const info = { name: alias.value, files: parts.map(f => [f.name, f.size]) };
    for (const file of parts) {
      if (await file.slice(0, 4).text() !== "GGUF") throw Error(file.name + "의 GGUF 형식을 확인하세요.");
    }
    // 원본은 브라우저의 파일 참조로 전달한다. 큰 가중치를 자바스크립트 배열로 읽지 않는다.
    const body = new Blob([JSON.stringify(info) + "\n", ...parts]);
    await api("gguf-import", body, {"Content-Type": "application/octet-stream", "X-Baby-Slot": importSlot});
    modelDialog.close();
  } catch (e) {
    if (modelDialog.open) setText("modelError", e.message);
    else warn(e.message);
  } finally {
    importingGGUF = false;
    window.removeEventListener("beforeunload", warnTransfer);
    checkingModels = false;
    files.disabled = alias.disabled = $("useModel").disabled = false;
    setText("closeModel", "취소");
    setText("modelProgress", "");
    controls();
    poll();
  }
};
