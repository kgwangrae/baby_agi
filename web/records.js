"use strict";
// 조회에 실패하면 같은 종류의 마지막 목록은 남기되, 다른 종류의 결과와 섞지 않는다.
let recordPage = 0,
  recordRequest = 0,
  shownCategory = "",
  pages = 0;
let reading = false,
  exporting = false,
  reviewing = false,
  revision = "";
function recordControls() {
  const available = connected && !["closing", "closed"].includes(current?.phase);
  $("category").disabled = !available;
  $("refresh").disabled = !available || reading;
  $("prev").disabled = !available || reading || !recordPage;
  $("next").disabled = !available || reading || recordPage + 1 >= pages;
  $("export").disabled = !available || exporting;
  $("preview").disabled = !available || reviewing;
  $("remove").disabled = !available || reviewing || !revision;
}
function invalidateRecords() {
  ++recordRequest;
  reading = false;
  shownCategory = "";
  $("rows").replaceChildren();
  $("count").textContent = "";
  $("pages").hidden = true;
}
function recordCard(row) {
  const card = node("article", null, "record");
  if (row.meta) {
    const score = Number.isFinite(row.meta.valence) ? "유쾌도 " + row.meta.valence.toFixed(2) : "";
    card.append(node("small", [row.meta.time, score].filter(Boolean).join(" · ") || "기억"));
  } else card.append(node("strong", row.id));
  if (row.text.length > 180 || row.text.split("\n").length > 5) {
    card.append(
      node("div", row.text, "excerpt"),
      readButton(row.meta?.time || row.id, row.text, "전체 내용 보기"),
    );
  } else card.append(node("div", row.text));
  if (row.meta) {
    const { review_text, review_evidence_excerpt, ...meta } = row.meta;
    if (review_text) {
      card.append(details("현재의 회상 표현", {
        "회상": review_text, "마지막 검토": meta.reviewed_at, "관련 경험 ID": meta.review_evidence_id,
        ...(review_evidence_excerpt ? { "재정리에 사용한 경험 발췌": review_evidence_excerpt } : {}),
      }));
    }
    card.append(details("상세 정보", { ID: row.id, ...meta }));
  }
  return card;
}
async function records(page, resetScroll = true) {
  const id = ++recordRequest,
    key = $("category").value;
  if (shownCategory !== key) {
    $("rows").replaceChildren();
    $("pages").hidden = true;
    shownCategory = key;
    recordPage = pages = 0;
  }
  reading = true;
  recordControls();
  $("count").textContent = "기록을 읽고 있어요";
  try {
    const data = await api("records", { key, page });
    if (id !== recordRequest) return;
    if (!data.rows.length && page) return records(0);
    recordPage = page;
    pages = Math.ceil(data.total / data.size);
    const stamp = new Date().toLocaleTimeString("ko-KR");
    $("count").textContent =
      (data.total ? "전체 " + data.total.toLocaleString() + "건" : "저장된 기록이 없어요.") +
      " · " +
      stamp +
      " 조회";
    $("rows").replaceChildren(...data.rows.map(recordCard));
    $("pages").hidden = pages < 2;
    $("page").textContent = page + 1 + " / " + pages;
    if (resetScroll) $("memory").scrollTop = 0;
  } catch (e) {
    if (id !== recordRequest) return;
    const previous = $("rows").childElementCount ? "이전에 읽은 목록을 표시하고 있어요. " : "";
    $("count").textContent = previous + "기록을 읽지 못했어요. 새로고침해 주세요. " + e.message;
  } finally {
    if (id === recordRequest) {
      reading = false;
      recordControls();
    }
  }
}
$("category").onchange = () => records(0);
$("refresh").onclick = () => records(recordPage);
$("prev").onclick = () => records(recordPage - 1);
$("next").onclick = () => records(recordPage + 1);
$("export").onclick = async () => {
  exporting = true;
  recordControls();
  const status = $("downloadStatus");
  status.textContent = "기억을 한 파일로 모으고 있어요.";
  try {
    const response = await api("export", {});
    const filename = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1];
    if (!filename) throw Error("화면을 새로 열고 다시 받아 주세요.");
    const link = node("a", "다시 다운로드");
    link.download = filename;
    link.href = URL.createObjectURL(await response.blob());
    status.replaceChildren("브라우저의 다운로드 목록을 확인해 주세요. ", link);
    link.click();
    // 자동 다운로드가 차단돼도 같은 파일을 다시 받을 수 있게 한다.
    setTimeout(() => {
      URL.revokeObjectURL(link.href);
      link.remove();
    }, 60000);
  } catch (e) {
    status.textContent = "파일을 받지 못했어요. " + e.message;
  } finally {
    exporting = false;
    recordControls();
  }
};
function clearPreview() {
  revision = "";
  $("targets").replaceChildren();
  $("removeBox").hidden = true;
  $("cleanupResult").textContent = "";
}
$("preview").onclick = async () => {
  const version = current.version;
  clearPreview();
  reviewing = true;
  recordControls();
  $("cleanupResult").textContent = "기억을 확인하고 있어요";
  try {
    const data = await api("preview", {});
    if (current.phase !== "ready" || current.version !== version) return clearPreview();
    const names = { hot: "사건 기억", cold: "장기 보관 기억", emotion: "정서 기억" };
    for (const row of data.rows) {
      const card = node("article", null, "record");
      card.append(node("small", names[row.label] + " · " + row.id), node("div", row.document));
      $("targets").append(card);
    }
    revision = data.revision;
    $("cleanupResult").textContent = data.rows.length
      ? "삭제 대상 " + data.rows.length + "건"
      : "해당하는 기억이 없어요.";
    $("removeBox").hidden = !data.rows.length;
  } catch (e) {
    $("cleanupResult").textContent = "목록을 확인하지 못했어요. " + e.message;
  } finally {
    reviewing = false;
    recordControls();
  }
};
$("confirmation").oninput = () => {
  $("confirm").disabled = $("confirmation").value !== "삭제";
};
$("remove").onclick = () => {
  const version = current.version, reviewed = revision,
    count = $("targets").childElementCount;
  dialog(
    "기억 " + count + "건을 삭제할까요?",
    "방금 확인한 항목 전체가 지워져요. 삭제하면 되돌릴 수 없어요.",
    count + "건 삭제",
    async () => {
      const request = { version, revision: reviewed, confirmation: $("confirmation").value };
      clearPreview();
      reviewing = true;
      recordControls();
      $("cleanupResult").textContent = "삭제 결과를 확인하고 있어요";
      $("cleanup").scrollIntoView({ block: "start" });
      try {
        const result = await api("remove", request);
        render(result);
        $("cleanupResult").textContent = result.removed + "건을 삭제했어요.";
      } catch (e) {
        $("cleanupResult").textContent = "남은 항목을 다시 확인해 주세요. " + e.message;
      } finally {
        reviewing = false;
        recordControls();
      }
    },
    true,
  );
};
