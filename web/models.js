"use strict";

// 시각 모델을 켤 때와 끌 때 쓸 추론 모델을 따로 고른다. 고르는 것만으로는 바꾸거나 내려받지 않는다.
const slotPick = $("modelSlot"), modelPick = $("modelChoice");
const files = $("modelFiles"), folder = $("modelFolder");
const modelDialog = $("modelDialog");
const slotNames = { on: "켤 때", off: "끌 때" };
let catalog = null, catalogError = "", loadingCatalog = false;
let modelDirty = false, modelProblem = "", shownVlm = null, importSlot = "on";
let catalogRevision = -1, wasPending = false;
function warnTransfer(event) {
  event.preventDefault();
  event.returnValue = true;
}
const sizeText = gb => gb.toFixed(1) + "GB";
const modelKey = tag => tag.toLowerCase().replace(/:latest$/, "");
function modelsShown() {
  return ["ready", "running"].includes(current?.phase) && !!current?.local_models;
}
function modelsLocked() {
  return !connected || busy || checkingModels || !!current?.installing
    || (current?.phase === "running" && current.model_pending);
}
function ocrOnly() {
  // 실행 중에는 다음 작업에 예약한 선택과 현재 적용된 설정이 다를 수 있다.
  const choices = current?.phase === "running" ? current.state.model_choices : current?.model_choices;
  return choices?.vision === "ocr";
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
    || models.find(item => name && modelKey(item.tag) === modelKey(name));
}
function requestedModel() {
  const name = current?.model_choices?.[slotPick.value] || "";
  return chosenModel(slotPick.value, name)?.name ?? name;
}
function modelLabel(slot, name) {
  return name ? chosenModel(slot, name)?.label || name : "기본 모델";
}
function modelSummary(choices) {
  const summary = choices.on && choices.on === choices.off ? "켬·끔 모두 " + modelLabel("on", choices.on)
    : Object.keys(slotNames).map(slot => slotNames[slot] + " " + modelLabel(slot, choices[slot])).join(" · ");
  if (choices.vision === "ocr") return summary + " · OCR만 사용";
  return ocrOnly() ? summary + " · 시각 모델 허용" : summary;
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
  modelPick.add(new Option("새 모델 등록…", "+"));
  if (kept != null && Array.from(modelPick.options).some(option => option.value === kept && !option.disabled))
    modelPick.value = kept;
  else {
    modelDirty = false;
    showChoice();
  }
}
async function loadCatalog() {
  catalogRevision = current.model_revision;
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
  const vlmEnabled = !ocrOnly();
  // 두 번의 상태 조회 사이에 등록이나 삭제가 끝난 경우도 반영한다.
  const settled = catalogRevision !== current.model_revision || (wasPending && !current.model_pending);
  wasPending = !!current.model_pending;
  if (modelDirty && modelPick.value === requestedModel()) modelDirty = false;
  if (vlmEnabled !== shownVlm && !modelDirty) {
    // 처음 열 때와 시각 모델 설정이 바뀔 때는 지금 상태에 쓸 모델부터 보여 준다.
    shownVlm = vlmEnabled;
    slotPick.value = vlmEnabled ? "on" : "off";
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
  const same = picked?.digest && slotModels(slotPick.value).find(item =>
    item.tag !== picked.tag && item.digest === picked.digest);
  if (same) notes.push(same.tag + "와 모델 해시가 같아요.");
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
  const active = current?.phase === "running" ? current.state.model_info?.split("\n")[0] : "";
  const ocr = ocrOnly();
  const activeSlot = ocr ? "off" : "on";
  const retry = active && !current.model_pending && activeSlot === slotPick.value && !modelDirty
    && picked?.installed && picked.name && modelKey(active) !== modelKey(picked.tag);
  $("deleteModel").hidden = !picked?.installed || !picked.digest;
  $("deleteModel").disabled = !ready || locked;
  setText("applyModel", retry ? "다시 적용" : importing ? "모델 등록…"
    : picked?.download ? "다운로드 후 적용" : reset ? "기본값 적용" : "적용");
  $("applyModel").disabled = !ready || locked || !(importing || (picked && (picked.download || modelDirty || reset || retry)));
  setText("modelHint", shown ? modelHint() : "");
  modelPick.title = modelPick.selectedOptions[0]?.text || "";
  // 선택란이 좁아 이름이 잘려도 적용하거나 내려받을 모델의 전체 태그를 확인할 수 있게 한다.
  const tag = importing ? "" : picked?.tag || modelPick.value;
  setText("modelMeta", [tag, picked?.parameters, picked?.quantization, picked?.gb && sizeText(picked.gb),
    picked?.installed ? "설치됨" : picked?.gb && "미설치"].filter(Boolean).join(" · "));
  const choices = current?.model_choices || {};
  setText("modelSummary", modelDirty ? "아직 적용하지 않은 선택이 있어요."
    : current?.model_pending || (active && active === choices.on && active === choices.off) ? ""
    : choices.on || choices.off ? modelSummary(choices) : catalog?.device || "기본 모델");
  $("prepareModel").hidden = !shown || !!(choices.on && choices.off);
  $("prepareModel").disabled = locked;
  const info = current?.model_files;
  $("filePanel").hidden = !info || !["ready", "running"].includes(current.phase);
  if (!info) return;
  setText("embeddingName", info.embedding);
  setText("visionName", info.vision);
  setText("visionMode", ocr ? "글자 인식(OCR)만" : current.state.vision_unavailable
    ? "시각 모델을 불러오지 못해 OCR 사용" : "시각 모델 허용");
  setText("switchVision", ocr ? "시각 모델 허용" : "OCR만 사용");
  $("switchVision").disabled = locked;
  $("prepareBrowser").disabled = locked;
  for (const button of [$("prepareVision"), $("prepareEmbedding")]) {
    button.hidden = current.phase !== "ready";
    button.disabled = locked;
  }
}
$("switchVision").onclick = () => prepareAndShow("vision", { ocr: current.model_choices.vision !== "ocr" });
function showModelNote(panel) {
  // 두 설정을 함께 펼쳐도 진행 상황과 다시 시도할 버튼이 같은 곳에 보이게 한다.
  const note = $("modelInstallNote");
  $(panel).after(note);
  if (note.getClientRects().length && !document.querySelector("dialog[open]"))
    note.scrollIntoView({ block: "center" });
}
async function prepareAndShow(action, fields) {
  await act(action, fields);
  showModelNote(action === "prepare_models" ? "modelPanel" : "filePanel");
}
function prepareFile(kind) {
  dialog("모델 파일을 받을까요?", current.model_files[kind] + "\n캐시에 없는 파일을 내려받아요.",
    "다운로드", () => prepareAndShow("prepare_file", { kind }));
}
$("prepareBrowser").onclick = () => dialog("놀이방 브라우저를 준비할까요?",
  "기본 페이지를 열어 확인해요. 필요한 Chromium이 없으면 인터넷에서 내려받아요.\n\n공개 웹 탐색 권한은 바뀌지 않아요.",
  "확인 및 설치", () => prepareAndShow("prepare_file", { kind: "browser" }));
$("prepareVision").onclick = () => prepareFile("vision");
$("prepareEmbedding").onclick = () => prepareFile("embedding");
$("deleteModel").onclick = () => {
  const { tag, digest } = pickedModel();
  const detail = tag + "\n이 모델을 쓰도록 저장한 설정은 기본값으로 돌아가요."
    + "\n따로 보관한 모델 파일과 Baby의 기억은 그대로예요.";
  dialog("Ollama에서 삭제할까요?", detail, "삭제", async () => {
    modelProblem = "";
    checkingModels = true;
    controls();
    try {
      await api("model-delete", { name: tag, digest });
      modelDirty = false;
    } catch (e) {
      modelProblem = e.message;
    } finally {
      checkingModels = false;
      catalogRevision = -1;
      await poll();
      controls();
    }
  }, { danger: true });
};
async function chooseModel(slot, name, download) {
  checkingModels = true;
  controls();
  try {
    await api("model-select", { slot, name, download });
  } catch (e) {
    modelProblem = e.message;
  } finally {
    await poll();
    checkingModels = false;
    controls();
    if (!modelProblem) showModelNote("modelPanel");
  }
}
function openImport(slot) {
  importSlot = slot;
  $("modelForm").reset();
  showImports([]);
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
    + "\n\n이 컴퓨터의 Ollama에 설치합니다. 설치가 끝나면 시각 모델을 " + slotNames[slot] + " 쓰도록 " + when + " 적용해요.",
    "다운로드", () => chooseModel(slot, name, true));
};
let imports = [], registerOnly = false;
$("pickFiles").onclick = () => files.click();
$("pickFolder").onclick = () => folder.click();
modelDialog.onclose = () => {
  files.value = folder.value = "";
  imports = [];
  $("importList").replaceChildren();
  if (modelPick.value === "+") {
    modelDirty = false;
    showChoice();
    controls();
  }
};
$("closeModel").onclick = () => modelDialog.close();
const gb = bytes => (Math.ceil(bytes / 1e7) / 100).toLocaleString("ko-KR") + " GB";
const sumBytes = parts => parts.reduce((sum, part) => sum + part.size, 0);
const splitName = /^(.+)-(\d{5})-of-(\d{5})\.(gguf|safetensors)$/i;

function fileGroups(selected) {
  const groups = new Map();
  for (const file of selected) {
    if (!/\.gguf$/i.test(file.name)) continue;
    const match = file.name.match(splitName);
    const key = match ? match[1] + "-of-" + match[3] : file;
    if (!groups.has(key)) groups.set(key, { name: match?.[1] || file.name.slice(0, -5), parts: [] });
    groups.get(key).parts.push(file);
  }
  return [...groups.values()];
}
files.onchange = () => {
  folder.value = "";
  const groups = fileGroups(files.files);
  const skipped = files.files.length - groups.reduce((n, group) => n + group.parts.length, 0);
  showImports(groups, skipped ? "GGUF 외 " + skipped + "개는 제외했어요. Safetensors는 모델 폴더를 선택하세요." : "");
};
folder.onchange = () => {
  files.value = "";
  // 선택한 폴더 바로 아래의 모델 파일만 보낸다. 하위 폴더·코드·개인 파일은 제외한다.
  const parts = Array.from(folder.files).filter(f => f.webkitRelativePath.split("/").length === 2 &&
    (/^model(-\d{5}-of-\d{5})?\.safetensors$/.test(f.name) || catalog.support_files.includes(f.name)));
  if (!parts.length) return showImports([], "Safetensors 모델 파일이 있는 폴더를 선택하세요.");
  showImports([{ name: parts[0].webkitRelativePath.split("/")[0], parts, folder: true }]);
};
function fileProblem(group) {
  const names = group.parts.map(f => f.name);
  if (names.some(name => /-\d{5}-of-\d{5} \(\d+\)\.gguf$/i.test(name)))
    return "분할 파일 끝의 복사 번호를 지우고 원래 이름으로 선택하세요.";
  if (group.folder && (!names.includes("config.json") ||
      !names.some(name => ["tokenizer.json", "tokenizer.model"].includes(name))))
    return "config.json과 토크나이저가 있는 원본 폴더를 선택하세요.";
  const weights = names.filter(name => /\.(gguf|safetensors)$/i.test(name));
  if (!weights.length) return "model.safetensors 또는 분할 가중치가 필요해요.";
  const split = weights.map(name => name.match(splitName));
  if (split[0] || weights.length > 1) {
    const ids = new Set(split.map(m => Number(m?.[2])));
    if (ids.size !== weights.length || split.some(m => !m || Number(m[3]) !== weights.length ||
        Number(m[2]) < 1 || Number(m[2]) > weights.length))
      return "분할 파일이 빠졌거나 겹쳐요. 한 모델의 모든 조각을 확인하세요.";
  }
  return "";
}
function checkImports() {
  const names = new Set();
  let available = 0;
  for (const item of imports) {
    if (item.done) continue;
    const tag = "baby-" + item.input.value;
    let problem = item.problem;
    if (!problem && !item.input.validity.valid) problem = "영문 소문자나 숫자로 시작하세요. 마침표, 밑줄, 붙임표도 쓸 수 있어요.";
    if (!problem && (names.has(tag) || slotModels(importSlot).some(m => modelKey(m.tag) === tag)))
      problem = "같은 이름이 이미 있어요. 등록 이름을 바꾸세요.";
    item.skip = !!problem;
    item.note.textContent = problem || item.failure || "";
    item.note.classList.toggle("problem", !!item.note.textContent);
    if (!problem) {
      names.add(tag);
      available++;
    }
  }
  setText("useModel", registerOnly ? (available ? available + "개 등록" : "등록") : "등록 후 적용");
  $("useModel").disabled = !available || importingModel;
  setText("modelPolicy", !imports.length ? "" : registerOnly ? "등록 후 사용할 모델을 따로 선택하세요."
    : "등록하면 시각 모델을 " + slotNames[importSlot] + " 쓰도록 적용해요.");
}
function showImports(groups, message = "") {
  registerOnly = groups.length > 1 || !!message;
  $("fileHelp").hidden = !!groups.length;
  modelDialog.scrollTop = 0;
  setText("modelError", message);
  setText("modelProgress", "");
  const parts = groups.flatMap(group => group.parts);
  setText("fileSize", parts.length ? "선택 " + gb(sumBytes(parts)) + " · 설치 공간 외 임시 공간 최대 "
    + gb(Math.max(...parts.map(f => f.size))) : "");
  $("importList").replaceChildren();
  imports = groups.map((group, index) => {
    const box = node("div"), label = node("label", group.name + " · ");
    label.append(node("span", gb(sumBytes(group.parts))));
    const input = node("input"), line = node("div", "baby-", "alias"), note = node("small");
    input.id = label.htmlFor = index ? "modelAlias" + index : "modelAlias";
    input.setAttribute("aria-label", group.name + " 등록 이름");
    input.required = true;
    input.maxLength = 63;
    input.pattern = "[a-z0-9][a-z0-9._\\-]{0,62}";
    input.value = group.name.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "")
      .slice(0, 63).replace(/-+$/, "");
    line.append(input, ":latest");
    box.append(label, line, note);
    if (group.folder || group.parts.length > 1) {
      const list = node("details");
      list.append(node("summary", "등록 파일 " + group.parts.length + "개"));
      for (const part of group.parts) list.append(node("small", part.name));
      box.append(list);
    }
    $("importList").append(box);
    const item = { parts: group.parts, input, note, problem: fileProblem(group) };
    input.oninput = () => {
      item.failure = "";
      checkImports();
    };
    return item;
  });
  checkImports();
}
$("modelForm").onsubmit = async e => {
  e.preventDefault();
  if (checkingModels || !connected || current.installing) return;
  checkImports();
  const queue = imports.filter(item => !item.skip && !item.done);
  if (!queue.length) return;
  const headers = { "Content-Type": "application/octet-stream" };
  if (!registerOnly) headers["X-Baby-Slot"] = importSlot;
  importingModel = checkingModels = true;
  controls();
  files.disabled = folder.disabled = $("useModel").disabled = true;
  $("pickFiles").disabled = $("pickFolder").disabled = true;
  for (const item of imports) item.input.disabled = true;
  setText("closeModel", "창 닫기");
  window.addEventListener("beforeunload", warnTransfer);
  const failures = [];
  try {
    for (const item of queue) {
      const { parts, input, note } = item;
      setText("modelProgress", input.value + " · 파일 확인 중");
      try {
        const index = parts.find(f => f.name === "model.safetensors.index.json");
        if (index) {
          if (index.size > 16 * 1024 * 1024) throw Error("가중치 색인이 너무 커요. 원본 JSON 파일을 확인하세요.");
          // 색인에 적힌 경로를 열지 않고 선택한 파일명과 대조만 한다.
          const data = await index.text();
          let expected;
          try {
            expected = new Set(Object.values(JSON.parse(data).weight_map));
          } catch {
            throw Error("가중치 색인을 읽을 수 없어요. 원본 폴더를 확인하세요.");
          }
          const weights = parts.filter(f => f.name.endsWith(".safetensors"));
          if (expected.size !== weights.length || weights.some(f => !expected.has(f.name)))
            throw Error("가중치 색인과 실제 조각이 달라요. 원본 폴더를 확인하세요.");
        }
        for (const file of parts) {
          if (/\.gguf$/i.test(file.name) && await file.slice(0, 4).text() !== "GGUF")
            throw Error(file.name + "의 GGUF 형식을 확인하세요.");
        }
        const info = { name: input.value, files: parts.map(f => [f.name, f.size]) };
        // 파일 참조를 조합한다. 수십 GB의 가중치를 자바스크립트 배열로 읽지 않는다.
        await api("model-import", new Blob([JSON.stringify(info) + "\n", ...parts]), headers);
        item.done = true;
        note.classList.remove("problem");
        note.textContent = "등록 완료";
      } catch (error) {
        item.failure = error.message;
        failures.push(input.value + " · " + error.message);
      }
    }
    if (!modelDialog.open) modelProblem = failures.join("\n");
    else if (!registerOnly && !failures.length) modelDialog.close();
  } finally {
    importingModel = checkingModels = false;
    window.removeEventListener("beforeunload", warnTransfer);
    files.disabled = folder.disabled = false;
    $("pickFiles").disabled = $("pickFolder").disabled = false;
    for (const item of imports) item.input.disabled = !!item.done;
    setText("closeModel", registerOnly ? "닫기" : "취소");
    setText("modelProgress", "");
    if (modelDialog.open) {
      checkImports();
      const failed = imports.find(item => item.failure && !item.done);
      if (failed) failed.note.scrollIntoView({ block: "center" });
    }
    controls();
    poll();
  }
};
