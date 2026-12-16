"use strict";

const picker = $("modelPick"), files = $("modelFiles"), alias = $("modelAlias");
const modelDialog = $("modelDialog");
function warnTransfer(event) {
  event.preventDefault();
  event.returnValue = true;
}
function modelOptions() {
  const importing = picker.value === "+";
  $("modelImport").hidden = !importing;
  files.disabled = alias.disabled = !importing;
  files.required = alias.required = importing;
  setText("useModel", importing ? "등록 후 적용" : "적용");
  setText("modelPolicy", picker.value
    ? "이번 실행에만 고정해요. 화면 관찰을 켜도 같은 모델을 쓰므로 메모리 여유를 확인하세요."
    : "직접 선택을 해제하고 장비별 설정이나 환경변수로 돌아가요.");
  setText("modelError", "");
}
$("gguf").onclick = async () => {
  checkingModels = true;
  controls();
  $("modelForm").reset();
  picker.replaceChildren(new Option("설치 목록 확인 중…", ""));
  setText("fileSize", "");
  setText("modelError", "");
  setText("modelPolicy", "");
  $("modelImport").hidden = true;
  picker.disabled = $("useModel").disabled = true;
  modelDialog.showModal();
  try {
    const {names} = await api("gguf-models", {});
    const choice = current.model_choice;
    picker.replaceChildren(new Option("새 GGUF 파일 등록", "+"));
    if (choice) picker.add(new Option("기본 설정으로 돌아가기", ""));
    for (const name of names) picker.add(new Option(name, name));
    picker.value = names.includes(choice) ? choice : "+";
    modelOptions();
    picker.disabled = $("useModel").disabled = false;
  } catch (e) {
    // 목록이 없어도 이전에 고정한 모델은 해제할 수 있다.
    picker.replaceChildren(new Option(current.model_choice ? "기본 설정으로 돌아가기" : "설치 목록 없음", ""));
    if (current.model_choice) modelOptions();
    $("useModel").disabled = !current.model_choice;
    setText("modelError", "설치 목록을 읽지 못했어요. " + e.message);
  } finally {
    checkingModels = false;
    controls();
  }
};
picker.onchange = modelOptions;
modelDialog.onclose = () => { files.value = ""; };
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
  const name = picker.value;
  const tag = "baby-" + alias.value + ":latest";
  if (name === "+" && Array.from(picker.options).some(o => o.value.toLowerCase() === tag)) {
    setText("modelError", tag + "이 이미 있어요. 설치 목록에서 선택하거나 등록 이름을 바꾸세요.");
    alias.focus();
    return;
  }
  checkingModels = true;
  controls();
  picker.disabled = files.disabled = alias.disabled = $("useModel").disabled = true;
  setText("modelError", "");
  setText("closeModel", "창 닫기");
  setText("modelProgress", name === "+" ? "파일 확인 중 · 등록이 끝날 때까지 이 탭을 열어 두세요." : "모델 확인 중");
  try {
    if (name === "+") {
      importingGGUF = true;
      window.addEventListener("beforeunload", warnTransfer);
      const parts = Array.from(files.files);
      const info = { name: alias.value, files: parts.map(f => [f.name, f.size]) };
      for (const file of parts) {
        if (await file.slice(0, 4).text() !== "GGUF") throw Error(file.name + "의 GGUF 형식을 확인하세요.");
      }
      // 원본은 브라우저의 파일 참조로 전달한다. 큰 가중치를 자바스크립트 배열로 읽지 않는다.
      const body = new Blob([JSON.stringify(info) + "\n", ...parts]);
      await api("gguf-import", body, {"Content-Type": "application/octet-stream"});
    } else {
      await api("gguf-select", { name });
    }
    modelDialog.close();
  } catch (e) {
    if (modelDialog.open) setText("modelError", e.message);
    else warn(e.message);
  } finally {
    importingGGUF = false;
    window.removeEventListener("beforeunload", warnTransfer);
    checkingModels = false;
    picker.disabled = $("useModel").disabled = false;
    files.disabled = alias.disabled = name !== "+";
    setText("closeModel", "취소");
    setText("modelProgress", "");
    controls();
    poll();
  }
};
