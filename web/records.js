"use strict";
// 조회에 실패하면 같은 종류의 마지막 목록은 남기되, 다른 종류의 결과와 섞지 않는다.
let recordPage = 0,
  recordRequest = 0,
  shownCategory = "",
  pages = 0;
let reading = false,
  drawerReversed = false,
  exporting = false,
  reviewing = false,
  revision = "";
function recordControls() {
  const available = connected && !["closing", "closed"].includes(current?.phase);
  $("category").disabled = !available;
  $("refresh").disabled = !available || reading;
  $("prev").disabled = !available || reading || !recordPage;
  $("next").disabled = !available || reading || recordPage + 1 >= pages;
  $("export").disabled = $("reviewZip").disabled = !available || exporting;
  $("preview").disabled = !available || reviewing;
  $("remove").disabled = !available || reviewing || !revision;
  if (available && !reading && shownCategory === "custom" &&
      drawerReversed !== Boolean(current?.state?.settings?.DRAWER_REVERSED)) records(recordPage);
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
  if (shownCategory === "custom") {
    card.append(
      node("small", "서랍 " + row.position + "번 · 버전 " + row.version),
      node("strong", row.id),
      readButton(row.id + " · " + row.version, row.text, "코드 보기"),
    );
    return card;
  }
  const stamp = recordTime(row.meta?.time);
  if (row.meta) {
    const origin = shownCategory === "emotion" ? emotionMemoryLabel(row.id) : "";
    const valence = Number.isFinite(row.meta.valence) ? "유쾌도 " + score(row.meta.valence) : "";
    card.append(node("small", [origin, stamp, valence].filter(Boolean).join(" · ") || "기억"));
  } else card.append(node("strong", row.id));
  if (row.text.length > 180 || row.text.split("\n").length > 5) {
    card.append(
      node("div", row.text, "excerpt"),
      readButton(stamp || row.id, row.text, "전체 내용 보기"),
    );
  } else card.append(row.text ? node("div", row.text) : node("small", "내용이 비어 있어요."));
  if (row.meta) {
    const {review_text, review_evidence_excerpt, review_evidence_id, reviewed_at, embedding_view, ...meta} = row.meta;
    if (review_text || review_evidence_excerpt || reviewed_at) {
      const review = node("details");
      review.append(node("summary", review_text ? "현재 해석과 근거" : "현재 해석 · 보관 원문 사용"));
      if (reviewed_at) review.append(node("small", "마지막 검토 · " + recordTime(reviewed_at)));
      if (review_text) review.append(value(review_text));
      if (review_evidence_excerpt) review.append(node("b", "해석에 참고한 경험"), compact("경험 발췌", review_evidence_excerpt));
      card.append(review);
    }
    const info = node("details");
    info.append(node("summary", "상세 정보"), value({
      ID: row.id, ...meta, ...(review_evidence_id ? {"해석에 참고한 경험 ID": review_evidence_id} : {}),
    }));
    if (embedding_view) info.append(embedding_view === row.text
      ? node("small", "검색에 쓴 내용은 원문과 같아요.")
      : readButton("검색에 쓴 내용", embedding_view, "검색에 쓴 내용 보기"));
    card.append(info);
  }
  return card;
}
async function records(page, reveal = false) {
  const id = ++recordRequest,
    key = $("category").value;
  if (shownCategory !== key) {
    $("rows").replaceChildren();
    $("pages").hidden = true;
    shownCategory = key;
    recordPage = pages = 0;
  }
  if (key === "custom") drawerReversed = Boolean(current?.state?.settings?.DRAWER_REVERSED);
  reading = true;
  recordControls();
  $("count").textContent = "기록을 읽고 있어요";
  const stillHere = watchMemoryResult($("count"));
  try {
    const data = await api("records", { key, page });
    if (id !== recordRequest) return;
    if (!data.rows.length && page) return records(0, reveal && stillHere());
    reveal = reveal && stillHere();
    recordPage = page;
    pages = Math.ceil(data.total / data.size);
    const stamp = new Date().toLocaleTimeString("ko-KR");
    const count = key === "playroom" ? "조회 가능한 파일 " + data.total.toLocaleString() + "개"
      : data.drawer ? "자작 도구 " + data.total.toLocaleString() + "개"
      : data.total ? "전체 " + data.total.toLocaleString() + "건" : "저장된 기록이 없어요.";
    $("count").textContent = count + " · " + stamp + " 조회";
    $("rows").replaceChildren(...data.rows.map(recordCard));
    if (data.hint) $("rows").append(node("small", data.hint, "value"));
    if (data.drawer) {
      $("rows").prepend(readButton(
        "조회 당시 서랍 순서 · 도구 " + data.drawer.length + "개",
        () => data.drawer.map((title, i) => (i + 1) + ". " + title).join("\n"),
        data.reversed ? "서랍 순서 보기 · 뒤집기 적용" : "서랍 순서 보기",
      ));
    }
    $("pages").hidden = pages < 2;
    $("page").textContent = page + 1 + " / " + pages + "쪽";
  } catch (e) {
    if (id !== recordRequest) return;
    reveal = reveal && stillHere();
    const previous = $("rows").querySelector(".record, button") ? "이전에 읽은 목록을 표시하고 있어요. " : "";
    if (!previous) $("rows").replaceChildren();
    $("count").textContent = previous + "조회 실패 · " + e.message;
  } finally {
    if (id === recordRequest) {
      reading = false;
      recordControls();
      if (reveal) {
        if (document.activeElement === document.body) $("category").focus({preventScroll: true});
        const view = $("memory").getBoundingClientRect();
        const first = $("rows").firstElementChild || $("count");
        if ($("category").getBoundingClientRect().top < view.top ||
            first.getBoundingClientRect().bottom > view.bottom)
          $("category").scrollIntoView({block: "start"});
      }
    }
  }
}
$("category").onchange = () => records(0, true);
$("refresh").onclick = () => records(recordPage, true);
$("prev").onclick = () => records(recordPage - 1, true);
$("next").onclick = () => records(recordPage + 1, true);
$("export").onclick = () => downloadRecords(false);
$("reviewZip").onclick = () => downloadRecords(true);
// 응답을 기다리는 사이 다른 곳을 읽기 시작했다면 그 자리를 지킨다.
function watchMemoryResult(status) {
  const top = $("memory").scrollTop;
  return () => $("memory").scrollTop === top && status.getClientRects().length > 0 &&
    !status.closest("details:not([open])") &&
    !document.querySelector("dialog[open]");
}
async function downloadRecords(review) {
  exporting = true;
  recordControls();
  const status = $(review ? "reviewStatus" : "textStatus");
  status.textContent = review ? "최근 작업과 기억을 나눠 담고 있어요." : "기억을 한 파일로 모으고 있어요.";
  const stillHere = watchMemoryResult(status);
  try {
    const response = await api("export", { review });
    await offerDownload(response, status, review ? "검토용 ZIP" : "텍스트 파일");
  } catch (e) {
    status.textContent = "파일을 받지 못했어요. " + e.message;
  } finally {
    exporting = false;
    recordControls();
    if (stillHere()) status.scrollIntoView({block: "nearest"});
  }
}
// 자동 다운로드가 차단돼도 같은 파일을 다시 받을 수 있게 한다.
async function offerDownload(response, status, kind) {
  const filename = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1];
  if (!filename) throw Error("화면을 새로 열고 다시 받아 주세요.");
  const link = node("a", "다시 다운로드");
  link.download = filename;
  link.href = URL.createObjectURL(await response.blob());
  status.replaceChildren(node("strong", kind), node("small", filename), "브라우저 다운로드 목록을 확인하세요. ", link);
  link.click();
  setTimeout(() => {
    URL.revokeObjectURL(link.href);
    link.remove();
  }, 60000);
}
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
    for (const row of data.rows) {
      const card = node("article", null, "record");
      card.append(node("small", storageLabel(row.label) + " · " + row.id), node("div", row.document));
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
    { deleting: true },
  );
};
