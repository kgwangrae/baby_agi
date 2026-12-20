"use strict";
let turnLabel = "",
  labelTurn = 0;
function sleepDetails(record, body) {
  const seconds = n => Number(n.toFixed(2)) + "초";
  const last = record.last_activity;
  return {
    "피로": record.start_fatigue + " → " + body.fatigue,
    "쉬면서 줄어든 피로": record.fatigue_recovered,
    "활동으로 늘어난 피로": record.fatigue_added,
    "몸의 각성": record.start_arousal + " → " + body.arousal,
    ...(last ? {
      [`마지막 ${origins[last.origin]} 전후의 각성`]: `${last.arousal_before} → ${last.arousal_after}`,
      "그 뒤 쉰 시간(배속 반영)": seconds(last.rest_since),
    } : {}),
    [record.resumed ? "앱에서 수면을 이어 간 시간" : "잠든 뒤 실제 경과 시간"]: seconds(record.elapsed_seconds),
    "그중 실제로 쉰 시간": seconds(record.idle_seconds),
    "배속을 반영한 휴식 시간": seconds(record.recovery_seconds),
    "회복 기준": "추론과 기억 정리 등 작업에 쓴 시간은 빼고, 쉴 때마다 그때의 배속을 적용해요.",
  };
}
function renderState(s) {
  const b = s.body_state || {};
  $("stamp").textContent = s.time ? s.time + " 갱신" : "";
  $("noState").hidden = !!s.body_state;
  $("stateBody").hidden = !s.body_state;
  $("sleep").textContent = b.asleep ? (b.sleep_source === "manual" ? "직접 재움" : "잠든 중") : "깨어 있음";
  $("sleepBtn").textContent = b.asleep ? "깨우기" : "재우기";
  $("sleepProgress").hidden = !s.sleep;
  if (s.sleep) fill("sleepStats", sleepDetails(s.sleep, b));
  $("eyes").textContent = !s.eyes_enabled ? "꺼짐" : b.asleep ? "켬 · 잠든 동안 중지"
    : s.capture_failed ? "켬 · 최근 캡처 실패" : "켜짐";
  $("modelInfo").hidden = !s.model_info;
  const modelTitle = current.phase === "ready" ? "지난 실행의 추론 모델" : "추론 모델";
  $("modelInfo").textContent = s.model_info ? modelTitle + " · " + s.model_info : "";
  $("meters").replaceChildren();
  for (const [name, n] of [
    ["피로", b.fatigue],
    ["각성", b.arousal],
    ["생각할 여력", b.thought_readiness],
  ]) {
    const item = node("div", null, "metric"),
      line = node("div", null, "line");
    const label = Number.isFinite(n) ? n.toFixed(2) : "기록 없음";
    line.append(node("span", name), node("strong", label));
    item.append(line);
    if (Number.isFinite(n)) {
      const bar = node("meter");
      bar.setAttribute("aria-label", name);
      bar.value = n;
      item.append(bar);
    }
    $("meters").append(item);
  }
  const activity = { observation: "예약 관찰", rest: "휴식", user: "사용자 입력", thought: "자율 사고", digest: "기억 정리", cold_review: "장기기억 재정리" };
  const room = s.playroom;
  const targets = { screen: "화면", browser: "브라우저", file: "파일" };
  const watch = !room?.watch || room.watch === "auto" ? (s.eyes_enabled ? "기본 · 대화·자율 사고 때" : "꺼짐")
    : room.watch === "off" ? "꺼짐" : targets[room.watch] + " · " +
      (room.repeat_seconds === "auto" ? "대화·자율 사고 때" : room.repeat_seconds + "초 간격");
  function usage(used, limit, unit) {
    if (!Number.isFinite(used)) return "기록 없음";
    const amount = Math.floor(used * 100) / 100 + unit;
    if (!limit) return amount + " · 한도 없음";
    return amount + " / " + limit + unit + (used >= limit ? " · 한도 도달" : "");
  }
  fill("playroom", room ? {
    "브라우저·코드의 웹 연결": current.phase === "ready" ? "시작 화면에서 선택" : current.public_web ? "공개 웹 허용" : "놀이방 안에서만",
    "자동 관찰": b.asleep ? "잠든 동안 중지" : watch,
    "자율 사고 기준": (room.thought_seconds || s.settings?.THOUGHT_INTERVAL || specs.THOUGHT_INTERVAL?.default || 120)
      + "초" + (room.thought_seconds ? " · Baby가 선택" : ""),
    "브라우저 사용": usage(room.browser_seconds, s.settings?.BROWSER_SECONDS, "초"),
    "파일·코드 저장": usage(room.written_bytes, s.settings?.FILE_BYTES, "바이트"),
  } : "아직 사용 기록이 없어요.");
  fill("scores", {
    "직전 활동": activity[s.last_activity] || s.last_activity,
    "수면 압력": b.sleep_pressure,
    "각성 장벽": b.arousal_barrier,
    "피로 변화": b.fatigue_delta,
    "정서 각성": s.arousal,
    유쾌도: s.valence,
    기분: s.mood,
    "현재 정서에 반영된 놀람": s.surprise,
    "스스로 보고한 부담": burdenScore(s.burden),
    정서: s.emotion_token,
    "다음 말을 들을 때의 정서 예측": s.previous_expected_emotions,
  });
  const skipped = s.last_visual_summary === "[Fact teaching event. Screen observation skipped.]";
  $("screenNote").hidden = !s.last_visual_summary || skipped;
  fill(
    "screen",
    skipped
      ? "사실 수첩에 적을 때는 화면을 보지 않았어요."
      : s.last_visual_summary && s.last_visual_time
        ? s.last_visual_time + " 요약 갱신\n" + s.last_visual_summary
        : s.last_visual_summary || "저장된 요약이 없어요.",
  );
  fill("thought", {
    "받은 말": s.last_user_message,
    ...(s.last_response || !s.last_notice ? { Baby: s.last_response } : {}),
    ...(s.last_notice ? { "처리 안내": s.last_notice } : {}),
    속생각: s.last_inner_monologue,
  });
  fill("dream", s.last_inner_event);
  fill("experience", s.last_experience);
}
const toolNames = {
  drawer: "도구 서랍",
  browser: "브라우저",
  observe: "관찰",
  pace: "관찰·사고 간격",
  files: "놀이방 파일 읽기",
  write_file: "놀이방 파일 저장",
  edit_tool: "자작 도구 편집·서랍 정리",
  python: "파이썬 실행",
  calculate_math: "계산기",
  write_fact: "사실 저장",
  write_diary_file: "일기 쓰기",
  read_diary_file: "일기 읽기",
  list_diary_files: "일기 목록",
  write_note: "메모 쓰기·수정",
  read_note: "메모 읽기",
  search_notes: "메모·일기 검색",
  discard_note: "메모 버리기",
};
const outcomes = { success: "실행 완료", completed: "실행 완료", error: "실패", blocked: "미실행", unknown: "저장 여부를 확인할 수 없음" };
const lookupStates = { ok: "완료", empty: "결과 없음", partial: "일부 실패", error: "실패", blocked: "미실행", invalid: "잘못된 요청" };
function toolLabel(tool) {
  const action = tool.name === "edit_tool" && tool.args?.position != null ? "서랍 순서 변경" : toolNames[tool.name];
  if (tool.name === "drawer" && ["success", "completed"].includes(tool.status)) {
    if (!tool.args) return "도구 서랍 · 조회 완료";
    if (tool.args.id) return "도구 서랍 · 설명서 조회";
    return tool.args?.query ? "도구 서랍 · 검색 결과" : "도구 서랍 · 목록 조회";
  }
  if (tool.name === "python") {
    const status = tool.status === "success" || tool.status === "completed" ? "완료" : outcomes[tool.status] || tool.status;
    const calls = tool.usage?.python_io || [];
    const saved = calls.filter(io => io.name === "write_file" && io.status === "success").length;
    const missed = calls.filter(io => io.status === "blocked" || io.status === "error").length;
    return [action, status, saved && `파일 ${saved}개 저장`, missed && `처리하지 못한 요청 ${missed}건`].filter(Boolean).join(" · ");
  }
  return (action || tool.name) + " · " + (outcomes[tool.status] || tool.status);
}
function toolDetails({name, args, result, same_as_step}) {
  if (same_as_step) return { 입력: args, 결과: "추론 " + same_as_step + "과 같아요." };
  if (name === "calculate_math" && args?.expression != null && Object.keys(args).length === 1)
    return { 계산식: args.expression, 결과: result };
  const input = args != null ? { 입력: args } : {};
  return name === "python" ? { 결과: result, ...input } : { ...input, 결과: result };
}
function lookupLabel(lookup) {
  return "기억 추가 조회 · " + (lookupStates[lookup.status] || lookup.status);
}
const origins = {
  user: "대화",
  dream: "꿈",
  recall: "회상",
  thought: "혼자 생각하기",
  observation: "관찰",
};
const interruptions = {
  input: "새 입력을 받아 다음 판단으로 넘어갔어요.",
  control: "앱 설정을 적용하기 위해 작업을 멈췄어요.",
  cancel: "중단 요청으로 이 작업을 멈췄어요.",
  closed: "종료 요청으로 이 작업을 멈췄어요.",
};
const reasons = {
  answered: "답변을 마쳤어요.",
  quiet: "이번에는 답하지 않았어요.",
  interrupted: "작업을 멈췄어요.",
  budget: "이번 작업의 실행 한도에 도달했어요.",
  time_limit: "이번 작업의 시간 한도에 도달했어요.",
  timeout: "모델 응답 대기 시간이 지났어요.",
  rest: "더 생각할 여력이 없어 작업을 멈췄어요.",
  after_tool: "앞선 도구 요청을 처리한 뒤에는 추가 작업을 할 수 없어 멈췄어요.",
  state_error: "진행 상황을 저장하지 못해 멈췄어요. 저장 폴더의 여유 공간과 쓰기 권한을 확인해 주세요.",
  token_repeat: "응답에 같은 내용이 반복돼 Ollama가 생성을 중단했어요.",
  overloaded: "Ollama가 지금은 요청을 처리할 수 없어요.",
  error: "모델의 응답을 받지 못했어요. Ollama가 실행 중인지, 설정한 모델이 설치돼 있는지 확인해 주세요.",
  invalid: "모델의 응답을 읽지 못했어요.",
  truncated: "모델의 응답이 중간에 끊겼어요.",
};
const limits = {
  input: "다음 말이 이미 기다리고 있어요. 이번에는 답을 보내거나 도구를 실행할 수 없어요.",
  control: "앱 조작이 기다리고 있어 이번 추론에서 마치도록 요청했어요.",
  rest: "더 생각할 여력이 부족해 이번 추론에서 마치도록 요청했어요.",
  budget: "호출 횟수나 토큰 한도 때문에 이번 추론에서 마치도록 요청했어요.",
  after_tool: "앞선 도구 요청을 처리한 뒤 이번 추론에서 마치도록 요청했어요.",
};
const sleepTools = {
  manual: "직접 재워서 도구 사용 중지",
  rest: "수면 중 여력이 부족해 도구 사용 중지",
  calculator: "수면 중 계산기만 가능",
};
function traceLink(turn, step) {
  const link = node("button", step ? `활동 보기 · 추론 ${step.dataset.index} ›` : "활동 보기 ›", "link");
  link.onclick = () => jumpToTrace(turn, false, step);
  link.dataset.turn = turn;
  return link;
}
// 최근 대화는 작업 시작 시점을 기준으로, 수첩은 마지막으로 내용이 바뀐 시점을 기준으로 읽는다.
const contextByTurn = new WeakMap();
function addTrace(e) {
  const events = $("events");
  let group = $("turn-" + e.turn);
  if (!group) {
    group = node("section");
    group.id = "turn-" + e.turn;
    const subject = labelTurn === e.turn ? turnLabel : "활동 기록";
    const stamp = e.time.slice(11) + (e.turn ? " · 작업 " + e.turn : "");
    const header = node("div", stamp + " · " + (subject.length > 70 ? subject.slice(0, 70) + "…" : subject), "turn");
    header.tabIndex = -1;
    if (subject.length > 70) header.append(readButton(`작업 ${e.turn} · 받은 말`, subject, "받은 말 전체 보기"));
    group.append(header);
    events.prepend(group);
  }
  $("traceHint").hidden = true;
  const titles = {
    screen: "관찰 요약",
    retrieval_error: "기억을 읽지 못했어요",
    cold_review_done: "장기기억 재정리",
  };
  let title = titles[e.kind] || e.kind,
    content = e.value;
  if (e.kind === "delivery") {
    if (content.explicit === null) {
      group.append(node("div", "수신자 확인 불가 · 이 앱에서만 표시", "caption"));
      return;
    }
    const target = content.to === "here" ? "이 앱(here)" : content.to || (content.explicit ? "수신자 형식 오류" : "이 앱");
    const delivery = [content.explicit ? "수신자 직접 지정" : "수신자 생략", target];
    if (content.queued) delivery.push("수신함에 보냄");
    else if (content.queued === null) delivery.push("전송 결과 미확인");
    else if (content.to !== "here" && (content.explicit || content.to)) delivery.push("이 앱에서만 표시");
    group.append(node("div", delivery.join(" · "), "caption"));
    return;
  } else if (e.kind === "digest_result") {
    group.append(memoryDigest(e.value));
    return;
  } else if (e.kind === "cold_review_done") {
    group.append(coldReview(e.value));
    return;
  } else if (e.kind === "thought_assessment") {
    const step = group.querySelector('.inference[data-index="' + e.value.index + '"]');
    const panel = thoughtState(e.value);
    if (step) step.append(panel);
    else {
      const separate = node("details");
      separate.append(node("summary", "추론 " + e.value.index + " · 상태 변화"), panel);
      group.append(separate);
    }
    return;
  } else if (e.kind === "tool_assessment") {
    const panel = node("details");
    panel.append(node("summary", "도구 결과를 받은 뒤의 정서"), comparison(e.value, "tool"));
    group.append(panel);
    return;
  } else if (e.kind === "recall") {
    title = lookupLabel(e.value);
    if (Number.isInteger(e.value.new_source_count) && e.value.source_ids?.length)
      title += ` · 이번 작업에서 처음 찾은 기록 ${e.value.new_source_count}/${e.value.source_ids.length}건`;
    const lookup = e.value;
    const info = {
      검색어: lookup.query,
      ...(lookup.cached ? { "조회 방식": "이번 작업에서 이미 찾은 결과를 다시 사용했어요." } : {}),
      ...(lookup.status === "partial" ? { 주의: "일부 기억을 읽지 못해 결과가 빠졌을 수 있어요." } : {}),
      ...(lookup.elapsed_seconds != null ? { "걸린 시간(초)": lookup.elapsed_seconds } : {}),
    };
    if (lookup.matches?.length) {
      content = () => {
        const list = memoryDetails(lookup.matches, "조회 당시 내용");
        list.prepend(value(info));
        if (lookup.current_interpretation) list.append(value({ "조회 당시의 해석": lookup.current_interpretation }));
        return list;
      };
    } else {
      content = {
        ...info,
        ...(lookup.source_ids?.length ? { "기억 ID": lookup.source_ids } : {}),
        ...(lookup.message && !["ok", "empty", "partial", "error"].includes(lookup.status) ? { 상세: lookup.message } : {}),
      };
    }
  } else if (e.kind === "seed") {
    title = e.value.origin === "dream" ? "꿈의 단서" : "생각의 단서";
    content = { "떠올린 기억": e.value.excerpt, "기억 ID": e.value.source_ids, "앞선 생각": e.value.cue };
  } else if (e.kind === "previous_tool" || e.kind === "tool") {
    title = (e.kind === "previous_tool" ? "이전 작업에서 넘겨받은 결과 · " : "") + toolLabel(e.value);
    content = toolDetails(e.value);
    const usage = e.value.usage;
    if (usage?.setup_hint) content = { "사용자가 확인할 사항": usage.setup_hint, ...content };
    if (Number.isFinite(usage?.seconds)) content["처리 시간(초)"] = usage.seconds;
    if (usage?.fatigue_delta > 0) content["도구 실행 중 피로 증가"] = usage.fatigue_delta;
    if (Number.isFinite(usage?.amount))
      content[usage.unit === "bytes" ? "이번 저장(바이트)" : "실행 중 브라우저 사용(초)"] = usage.amount;
    if (Number.isFinite(usage?.total))
      content[usage.unit === "bytes" ? "누적 저장(바이트)" : "누적 브라우저 사용(초)"] = usage.total;
    if (Number.isInteger(usage?.web_requests)) content["웹 요청 전송 시도(회)"] = usage.web_requests;
    if (usage?.python_io?.length) {
      const calls = { list_files: "파일 목록", read_file: "읽기", write_file: "저장", web_read: "웹 읽기" };
      const reasons = {image: "이미지는 관찰 도구로 열 수 있어요.", text_name: "지원하지 않는 파일 이름이나 형식이에요."};
      const operations = usage.python_io.map(io => [
        calls[io.name] || io.name, io.file || io.host,
        Number.isFinite(io.count) ? io.count + "개" : "",
        Number.isFinite(io.bytes) ? io.bytes + "바이트 (누적 " + io.written_total + ")" : "",
        Number.isFinite(io.browser_seconds) ? io.browser_seconds + "초 (누적 " + io.browser_total + ")" : "",
        outcomes[io.status] || io.status, reasons[io.reason],
      ].filter(Boolean).join(" · "));
      // 코드가 출력한 문장과 실제로 저장한 파일이 다를 수 있다. 긴 코드보다 처리 내역을 먼저 보여 준다.
      content = { "코드의 파일·웹 사용": operations, ...content };
    }
    if (e.value.draft) content["도구 결과를 받기 전의 답변 초안"] = e.value.draft;
  } else if (e.kind === "inference") {
    const input = e.value.initial_context || contextByTurn.get(group) || {};
    const facts = e.value.facts ?? input.facts;
    contextByTurn.set(group, { recent: input.recent, facts });
    group.append(inferenceStep(e.value, e.value.recent ?? input.recent, facts));
    return;
  } else if (e.kind === "finish") {
    const internal = ["dream", "recall", "thought"].includes(e.value.origin);
    const result = e.value.dream_response && e.value.reason === "answered" ? "꿈속 발화"
      : e.value.spoke && e.value.reason === "quiet" ? "말한 뒤 조용히 생각을 마쳤어요."
      : internal && e.value.reason === "quiet" ? "조용히 생각을 마쳤어요."
      : interruptions[e.value.interruption] || reasons[e.value.reason] || e.value.reason;
    const count = `추론 ${e.value.calls}회 · ${e.value.seconds}초`;
    const header = group.querySelector(".turn");
    if (e.value.origin !== "user") header.append(" · " + (origins[e.value.origin] || e.value.origin));
    header.append(node("div", `${count} · ${result}`, "outcome"));
    const decisionLimit = limits[e.value.finish_only_reason];
    if (decisionLimit && ["answered", "quiet"].includes(e.value.reason)) {
      header.append(node("div", decisionLimit, "caption"));
    }
    if (e.value.dream_response) group.append(details("꿈속에서 한 말", e.value.dream_response));
    return;
  }
  const entry = typeof content === "function" || isLong(content) ? readButton(title, content, title) : details(title, content);
  if ((e.kind === "tool" || e.kind === "recall") && e.value.requested_at_call)
    entry.dataset.resultFor = e.value.requested_at_call;
  group.append(entry);
}
const axes = ["JOY", "SAD", "ANG"];
const score = n => String(Number(n.toPrecision(4)));
const stateScore = n => Number.isFinite(n) ? score(n) : "기록 없음";
function recordTime(stamp) {
  return String(stamp || "").replace(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_\d+)?$/, "$1-$2-$3 $4:$5:$6");
}
function memoryDigest(record) {
  const { id, source_ids: ids = [], archive_sources: sources, scanned, candidates, deleted, resumed } = record;
  const action = record.failed ? "정리 중 오류" : resumed ? "중단된 보관 마무리"
    : !id ? (candidates === 0 ? "보관 후보 없음" : "새로 보관한 기억 없음")
    : ids.length > 1 ? `${ids.length}건을 1건으로 요약` : ids.length ? "1건을 그대로 보관" : "장기 보관 완료";
  const title = "기억 정리 · " + action + (deleted ? ` · ${deleted}건 삭제` : "");
  const counts = [Number.isInteger(scanned) && `${scanned}건 확인`, candidates && `보관 후보 ${candidates}건`]
    .filter(Boolean).join(" · ");
  // 후보를 골랐거나 모델이 요약을 마쳤더라도 이동을 마친 기록이 있어야 보관 결과로 보여 준다.
  if (!id) return details(title, counts || "확인한 건수가 기록되지 않았어요.");
  const panel = node("details", null, "memoryReview");
  panel.append(node("summary", title));
  const full = record.archive_text;
  const raw = full || record.archive_excerpt || "";
  const text = raw.replace(/^\[DREAM HYPOTHESIS: not an observed event\]\s*/, "");
  const header = ids.length > 1 && text.match(/^\[CONSOLIDATED\](?: \[records: ([\d_]+) to ([\d_]+)\])?\s*/);
  const body = header ? text.slice(header[0].length) : text;
  const [first, last] = record.archive_period || (header ? header.slice(1) : []);
  const when = activityTime(recordTime(first), recordTime(last));
  if (text !== raw) panel.append(node("small", "꿈에서 떠올린 내용"));
  if (when) panel.append(node("small", (first === last ? "기록 시각 · " : "기록 기간 · ") + when));
  // 예전 발췌에는 생략 여부를 별도로 남기지 않았다. 본문의 말줄임표만으로 단정하지 않는다.
  if (!full && body) panel.append(node("small", "발췌 · 중간 생략 가능"));
  const needsPreview = text => text.length > 180 || text.split("\n").length > 5;
  if (full && needsPreview(body)) {
    panel.append(node("div", body, "excerpt"), readButton("보관 당시 내용", body, "전문 펼치기"));
  } else panel.append(value(body || "보관한 내용이 이 작업에 기록되지 않았어요."));
  if (counts) panel.append(node("small", counts));
  if (sources?.length) {
    const list = node("details");
    list.append(node("summary", `함께 요약한 사건 ${sources.length}건`), node("small", "요약 모델에 보낸 순서예요."));
    sources.forEach((source, i) => {
      const item = node("article", null, "record");
      const name = `사건 ${i + 1} · ${recordTime(source.time) || "기록 시각 없음"}`;
      item.append(node("strong", name));
      const parts = {
        ...(source.context ? { "받은 말": source.context } : {}),
        ...(source.thought ? { "Baby의 속생각": source.thought } : {}),
        ...(source.response ? { "Baby가 한 말": source.response } : {}),
      };
      const fields = Object.keys(parts);
      if (fields.length && needsPreview(Object.values(parts).join("\n"))) {
        const detail = value(parts);
        const raw = node("details");
        raw.append(node("summary", "사건 원문"), value(source.text));
        detail.append(raw);
        item.append(node("small", fields[0]), node("div", parts[fields[0]], "excerpt"),
          readButton(name, detail, "사건 자세히 보기"));
      } else if (fields.length) item.append(value(parts), readButton(name, source.text, "사건 원문 보기"));
      else if (needsPreview(source.text)) {
        item.append(node("div", source.text, "excerpt"), readButton(name, source.text, "사건 원문 보기"));
      } else item.append(value(source.text));
      list.append(item);
    });
    panel.append(list);
  } else if (ids.length > 1) {
    panel.append(node("small", resumed ? "이전에 보관한 요약이에요. 이번 기록에는 당시 사건의 원문이 없어요."
      : "예전 기록에는 사건 원문을 따로 남기지 않았어요."));
  }
  // 모델은 중요도순으로 읽는다. 이동할 때 사용한 ID 순서와 다를 수 있다.
  panel.append(details("기억 ID", {
    "보관한 기억": id, ...(ids.length > 1 ? { "원본 사건": sources?.map(item => item.id) || ids } : {}),
  }));
  return panel;
}
function coldReview(record) {
  const outcomes = {
    changed: "해석을 바꿨어요. 보관한 원문은 그대로예요.",
    unchanged: "기존 해석을 유지했어요.",
    empty: "이번에는 정리할 기억을 찾지 못했어요.",
    interrupted: "재정리를 중단했어요.",
    failed: "재정리를 완료하지 못했어요.",
  };
  const { status, id, previous, review, evidence_id, review_evidence_id } = record;
  let title = "장기기억 재정리";
  if (!id) return details(title, outcomes[status] || "재정리 결과를 확인하지 못했어요.");
  title += status === "unchanged" ? " · 유지" : review ? " · 변경" : " · 원문으로 복귀";
  const panel = node("details", null, "memoryReview");
  const heading = node("span", null, "stepHeading");
  heading.append(node("span", title));
  if (record.original_time) heading.append(node("small", recordTime(record.original_time)));
  const original = record.original_excerpt || record.original_text;
  heading.append(node("span", original || review || "내용이 기록되지 않았어요.", "excerpt"));
  const summary = node("summary");
  summary.append(heading);
  panel.append(summary);
  if (review && original && review !== original) {
    panel.append(node("b", "현재 해석", "caption"), node("div", review, "excerpt"));
  }
  if (evidence_id) {
    panel.append(node("b", "이번에 함께 읽은 경험", "caption"));
    if (record.evidence_time) panel.append(node("small", recordTime(record.evidence_time)));
    panel.append(node("div", record.evidence_summary || record.evidence_excerpt || "내용이 기록되지 않았어요.", "excerpt"));
  }
  const text = {
    "보관 원문": { "기록 시각": recordTime(record.original_time), "내용": record.original_text },
    ...(status === "changed" ? { "이전 해석": previous || "보관 원문 사용" } : {}),
    "현재 해석": review || "보관 원문 사용",
    ...(evidence_id ? { "이번에 함께 읽은 경험": {
      "기록 시각": recordTime(record.evidence_time), "실제 입력 발췌": record.evidence_excerpt,
    } } : {}),
    ...(review_evidence_id && review_evidence_id !== evidence_id ? {
      "현재 해석에 참고한 이전 경험": record.review_evidence_excerpt || "발췌 기록 없음",
    } : {}),
  };
  const detail = value(text);
  // 앞서 보여 준 원문·근거와 겹치는 실제 입력은 필요한 경우에만 펼쳐 본다.
  if (record.review_input) {
    const input = node("details");
    input.append(node("summary", "이번 재정리에 실제 넣은 내용"), value(record.review_input));
    detail.append(input);
  }
  const ids = node("details");
  ids.append(node("summary", "기억 ID"), value({
    "대상": id, ...(evidence_id ? { "이번 경험": evidence_id } : {}),
    ...(review_evidence_id ? { "현재 해석의 근거": review_evidence_id } : {}),
  }));
  detail.append(ids);
  panel.append(readButton(title, detail, "원문과 재정리 근거 보기"));
  return panel;
}
function thoughtState(update) {
  const a = update.assessment || {}, before = a.before || {}, after = a.after || {};
  const block = node("div", null, "thoughtState");
  const hasEmotion = a.estimate && a.before && a.after;
  block.append(node("div", hasEmotion
    ? "생각 뒤 유쾌도 " + stateScore(after.valence) + " · 각성 " + stateScore(after.arousal)
    : "추론 뒤 피로 " + stateScore(update.body_after?.fatigue) + " · 부담 " + burdenScore(update.burden), "caption"));
  const body = node("section", null, "comparison");
  body.append(node("strong", hasEmotion ? "이번 속생각을 반영한 변화" : "이번 추론의 상태"));
  const table = node("table");
  table.setAttribute("aria-label", "생각과 추론 전후의 상태");
  const header = table.createTHead().insertRow();
  for (const title of ["항목", "이전", "이후"]) {
    const cell = node("th", title);
    cell.scope = "col";
    header.append(cell);
  }
  const rows = table.createTBody();
  for (const [title, first, last, format = stateScore] of [
    ...(hasEmotion ? [
      ["유쾌도", before.valence, after.valence],
      ["정서 각성", before.arousal, after.arousal],
      ["기분", before.mood, after.mood],
    ] : []),
    ["피로", update.body_before?.fatigue, update.body_after?.fatigue],
    ["생각할 여력", update.body_before?.thought_readiness, update.body_after?.thought_readiness],
    ["모델이 보고한 부담", update.burden_before, update.burden, burdenScore],
  ]) {
    const row = rows.insertRow(), label = node("th", title);
    label.scope = "row";
    row.append(label, node("td", format(first)), node("td", format(last)));
  }
  body.append(table, node("p", (hasEmotion ? "정서는 속생각을 반영하기 전후예요. " : "")
    + "피로와 생각할 여력은 추론을 시작하기 전부터 비교했어요. 부담은 직전 보고와 이번 보고예요.", "explain"));
  const verdict = node("div", null, "verdict");
  if (a.failure) {
    verdict.append(node("strong", "속생각의 정서 평가를 마치지 못했어요."), node("div", a.failure));
  } else if (a.learning_reason === "no_input") {
    verdict.append(node("div", "정서 평가에 사용할 내용이 없어 비교하지 않았어요."));
  } else if (hasEmotion) {
    verdict.append(node("strong", "내부 정서 차이 " + stateScore(a.error)),
      node("div", "생각 직전 정서와 이번 속생각에서 추정한 반응을 비교했어요."),
      node("div", "지금의 정서는 바뀔 수 있어요. 같은 일을 여러 번 겪은 것처럼 학습하지 않도록 속생각은 새 외부 경험으로 정서 기억에 저장하지 않아요."));
  } else {
    verdict.append(node("div", "이번에는 새 속생각이 없어 정서를 다시 평가하지 않았어요."));
  }
  body.append(verdict);
  if (a.estimate && a.expected) {
    const math = node("details");
    math.append(node("summary", "정서 계산과 검색 근거"), comparisonTable(a, "thought"));
    if (Number.isFinite(a.raw_error)) {
      const gaps = axes.map(k => stateScore(a.gaps?.[k])).join(" + ");
      math.append(node("div", `(${gaps}) ÷ 3 ≈ ${thresholdScore(a.raw_error, a.smoothing_cutoff)}`));
      if (a.raw_error > 0 && a.raw_error < a.smoothing_cutoff)
        math.append(node("div", smoothingNote(a)));
    }
    if (a.embedding_view) {
      const input = node("details");
      input.append(node("summary", "검색에 쓴 내용"), value(a.embedding_view));
      math.append(input);
    }
    if (a.sources?.length) {
      const sources = node("details");
      sources.append(node("summary", "떠오른 정서 기억"), value(a.sources.map(source => ({
        "내용": source.excerpt, "비중": stateScore(source.share * 100) + "%",
        "유쾌도": source.valence, "기억 ID": source.id,
      }))));
      math.append(sources);
    }
    body.append(math);
  }
  block.append(readButton("추론 " + update.index + " · 상태 변화", body, "상태 변화 보기"));
  return block;
}
function thresholdScore(value, threshold) {
  // 반올림으로 기준값과의 대소 관계가 달라질 때만 원래 자릿수를 쓴다.
  const short = score(value);
  const sameSide = Math.sign(Number(short) - threshold) === Math.sign(value - threshold);
  return sameSide ? short : String(value);
}
function smoothingNote(a) {
  return `작은 흔들림에 덜 반응하도록 평균이 ${a.smoothing_cutoff} 미만이면 절반만 반영해요.`;
}
const emotionSources = {
  user: ["이번 말을 들었을 때", "듣기 전 예측", "들은 뒤 반응"],
  tool: ["도구 결과를 봤을 때", "결과를 보기 전 예측", "결과를 본 뒤 반응"],
  observation: ["관찰했을 때", "보기 전 예측", "관찰한 뒤 반응"],
  recall: ["기억이 떠올랐을 때", "떠올리기 직전 정서", "기억에서 구한 반응"],
  thought: ["생각했을 때", "생각 직전 정서", "속생각에서 구한 반응"],
};
function emotionMemoryLabel(id) {
  return id?.startsWith("seed_") ? "처음부터 있던 기억" : id?.startsWith("emo_") ? "경험으로 쌓인 기억" : "정서 기억";
}
function comparisonTable(a, source) {
  const table = node("table");
  const [title, before, after] = emotionSources[source];
  table.setAttribute("aria-label", title + "의 정서");
  const header = table.createTHead().insertRow();
  for (const name of ["Baby의 정서", ...axes.map(k => labels[k])]) {
    const th = node("th", name);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  function addRow(title, scores, highlight = 0) {
    const row = body.insertRow();
    const label = node("th", title);
    label.scope = "row";
    row.append(label);
    for (const k of axes) {
      const cell = row.insertCell();
      if (!scores) cell.textContent = "—";
      else if (highlight && scores[k] === highlight) cell.append(node("strong", score(scores[k])));
      else cell.textContent = score(scores[k]);
    }
  }
  addRow(before, a.expected);
  addRow(after, a.estimate);
  if (a.expected) addRow("절대 차이", a.gaps, Math.max(...Object.values(a.gaps)));
  return table;
}
function blendLabel(weight) {
  if (weight === 0) return "이번 말과 떠오른 사건을 함께 한 번만 읽어요.";
  if (weight === 1) return "떠오른 사건을 빼고 이번 상황만 읽어요.";
  return `사건 없이 ${score(weight * 100)}% + 사건과 함께 ${score((1 - weight) * 100)}%`;
}
function comparison(a, source = "user") {
  const box = node("section", null, "comparison");
  if (!a.estimate) {
    box.append(node("div", a.learning_reason === "no_input"
      ? "정서 평가에 사용할 내용이 없어 비교하지 않았어요."
      : "정서 평가 결과가 기록되지 않았어요.", "explain"));
    return box;
  }
  const v = score(a.valence), arousal = score(a.arousal);
  const reaction = a.valence > 0 ? `양수(${v})라 슬픔과 분노는`
    : a.valence < 0 ? `음수(${v})라 기쁨은` : "0이라 세 감정이 모두";
  const internal = source === "recall";
  const title = emotionSources[source][0];
  box.append(node("strong", title + "의 정서"), comparisonTable(a, source),
    node("div", `정서 기억에서 구한 유쾌도가 ${reaction} 0이에요.`, "explain"));
  if (a.current_weight > 0) {
    const blend = node("div", null, "explain");
    blend.append(node("strong", blendLabel(a.current_weight)),
      node("div", "짧은 말이 긴 회상에 묻히지 않도록 두 입력을 섞어 정서 기억을 한 번 검색했어요."));
    box.append(blend);
  } else if (a.current_weight === 0) {
    box.append(node("div", blendLabel(0), "explain"));
  }
  if (a.excluded_retrieved) {
    box.append(node("div", "비교 실험 중 · 검색한 과거 기록은 답변 모델에만 보내고 정서 계산에서는 뺐어요.", "explain"));
  }
  const verdict = node("div", null, "verdict");
  if (a.expected) {
    const gaps = axes.map(k => score(a.gaps[k])).join(" + ");
    verdict.append(node("strong", internal ? "내부 정서 차이 " + stateScore(a.error)
      : "예측 오차(RPE) " + thresholdScore(a.error, a.threshold)),
      node("div", `(${gaps}) ÷ 3 ≈ ${thresholdScore(a.raw_error, a.smoothing_cutoff)}`));
    if (a.raw_error > 0 && a.raw_error < a.smoothing_cutoff) {
      verdict.append(node("div", smoothingNote(a)));
    }
    verdict.append(node("div", internal ? "떠오른 기억은 새 외부 경험으로 학습하지 않아요." : a.stored != null
      ? `오차가 ${a.threshold}보다 커서 정서 기억에 유쾌도 ${score(a.stored)}를 저장했어요.`
      : `오차가 ${a.threshold}를 넘지 않아 정서 기억을 갱신하지 않았어요.`));
  } else {
    verdict.append(node("strong", "예측 오차를 계산하지 않았어요"),
      node("div", "비교할 예측이 없어 정서 기억을 갱신하지 않았어요."));
  }
  box.append(verdict);
  const math = node("details");
  math.append(node("summary", `정서 기억 ${a.sources.length}건과 계산 과정`));
  const list = node("ol");
  for (const source of a.sources) {
    const item = node("li");
    const type = emotionMemoryLabel(source.id);
    item.append(node("b", `${type} · 비중 ${score(source.share * 100)}% · 유쾌도 ${score(source.valence)}`));
    if (source.excerpt) item.append(node("div", source.excerpt));
    if (source.id) item.append(node("small", source.id));
    list.append(item);
  }
  const steps = node("ul");
  steps.append(node("li", `가까운 기억에 더 큰 비중을 두고 유쾌도를 평균했어요. 입력 직전 각성은 ${arousal}예요.`));
  steps.append(node("li", a.valence >= 0
    ? `기쁨은 유쾌도 × 직전 각성이에요. ${v} × ${arousal} ≈ ${score(a.estimate.JOY)}예요.`
    : `슬픔은 ${score(-a.valence)} × (1 − ${arousal}), 분노는 ${score(-a.valence)} × ${arousal}로 계산해요.`));
  if (a.expected && !internal) steps.append(node("li", "예측 오차(RPE)는 세 항목의 절대 차이를 평균한 값이에요."
    + (a.raw_error >= a.smoothing_cutoff ? " " + smoothingNote(a) : "")));
  if (a.stored != null) {
    const predicted = score(a.predicted_valence);
    steps.append(
      node("li", `예측한 기쁨에서 슬픔과 분노를 빼고 −1과 1 사이로 제한하면 예측 유쾌도(${predicted})가 나와요.`),
      node("li", `저장한 유쾌도 = ${v} × ${score(1 - a.gain)} + (${predicted}) × ${score(a.gain)} ≈ ${score(a.stored)}`),
    );
  }
  math.append(node("b", title + "의 상태 · " + a.after.label),
    node("div", [["valence", "유쾌도"], ["mood", "기분"], ["arousal", "각성"]].map(([key, label]) => {
      const before = Number.isFinite(a.before?.[key]) ? score(a.before[key]) + " → " : "";
      return label + " " + before + score(a.after[key]);
    }).join(" · ")),
    steps);
  if (a.embedding_view) math.append(readButton("정서 기억 검색에 넣은 내용", a.embedding_view, "검색에 쓴 내용 보기"));
  math.append(list);
  box.append(math);
  return box;
}
function appendForecast(el, step) {
  const titles = {
    user: "다음 말을 들을 때의 정서 예측",
    tool: "도구 결과를 볼 때의 정서 예측",
    intermediate: "생각하는 중에 낸 예측 · 다음 입력과 비교하지 않음",
    internal: "혼자 생각하며 낸 예측 · 다음 대화와 비교하지 않음",
  };
  const missing = {
    omitted: "모델이 예측 항목을 생략했어요.",
    empty: "모델이 예측을 비워 뒀어요.",
    invalid: "세 감정 중 값이 빠졌거나 0~1 범위의 숫자가 아닌 항목이 있어요.",
    recovered: "응답이 불완전해 대화만 복구했어요.",
  };
  if (!step.prediction && ["intermediate", "internal"].includes(step.prediction_target)) return;
  const forecast = step.prediction
    ? axes.map(k => labels[k] + " " + score(step.prediction[k])).join(" · ")
    : missing[step.prediction_issue] || "유효한 예측 없음";
  const block = node("div", null, "forecast");
  block.append(node("strong", titles[step.prediction_target] || "새 예측"), node("div", forecast));
  el.append(block);
}
const storageNames = new Map(Array.from($("category").options, option => [option.value, option.text]));
storageNames.set("diary", "일기 본문").set("diary_index", "일기 목록").set("recent", "최근 대화");
storageNames.set("activity", "이전 활동");
storageNames.set("note", "자유 메모").set("note_search", "메모·일기 검색 결과");
function storageLabel(storage) {
  return storageNames.get(storage) || "기억";
}
function stepLabel(item) {
  if (item.index === 0) return "첫 추론 전";
  return "추론 " + item.index + (item.end_index ? "~" + item.end_index : "");
}
function activityTime(time, end_time) {
  if (!time || !end_time || time === end_time) return time || end_time;
  return time + " ~ " + (time.slice(0, 11) === end_time.slice(0, 11) ? end_time.slice(11) : end_time);
}
function stepCount(items) {
  return items.reduce((sum, item) => sum + ((item.end_index ?? item.index) - item.index + 1), 0);
}
function memoryTags(step, earlier) {
  const tags = node("span", null, "memoryTags"), inputs = node("span");
  if (Number.isInteger(step.recent_count)) inputs.append(node("span", `최근 대화 ${step.recent_count}건`));
  const counts = new Map();
  for (const {storage} of step.memories) counts.set(storage, (counts.get(storage) || 0) + 1);
  for (const [storage, count] of counts)
    inputs.append(node("span", storageLabel(storage) + " " + count + "건", storage || ""));
  for (const source of step.context_sources || []) {
    if (source !== "recent" && source !== "activity") inputs.append(node("span", storageLabel(source)));
  }
  if (earlier?.length) inputs.append(node("span", `이전 활동 ${stepCount(earlier)}건`));
  if (step.recent_steps?.length) {
    inputs.append(node("span", `앞선 단계 ${stepCount(step.recent_steps)}개`));
  }
  if (inputs.childElementCount) tags.append(node("small", "추론 입력"), inputs);
  const count = step.assessment?.sources?.length;
  if (count) {
    const sources = node("span");
    sources.append(node("span", storageLabel("emotion") + " " + count + "건", "emotion"));
    tags.append(node("small", "정서 판단"), sources);
  }
  return tags;
}
const indexModes = new Map([["split", "전체 분할"], ["compact", "발췌"], ["raw", "원문 입력"]]);
function memoryDetails(memories, label = "모델에 보낸 내용") {
  const list = node("div");
  memories.forEach((memory, i) => {
    const item = node("article", null, "record");
    const mode = indexModes.get(memory.embedding_mode);
    const pieces = Number.isInteger(memory.embedding_chunks) ? ` · 입력 ${memory.embedding_chunks}개` : "";
    item.append(node("strong", (i + 1) + ". " + storageLabel(memory.storage)), value({ [label]: memory.text }));
    if (memory.original_text) {
      const original = node("details");
      original.append(node("summary", "가공 전 내용"), value(memory.original_text));
      item.append(original);
    }
    const metadata = {
      ...(memory.memory_id ? { "기억 ID": memory.memory_id } : {}),
      ...(["hot", "cold"].includes(memory.storage) ? { "검색 벡터를 만든 방식": (mode || "기록 없음") + pieces } : {}),
    };
    if (Object.keys(metadata).length) {
      const source = node("details");
      source.append(node("summary", "상세 정보"), value(metadata));
      item.append(source);
    }
    list.append(item);
  });
  return list;
}
function stepDetails({thought, spoken, dream_response, tool_result: tool, lookup, observed}) {
  return {
    ...(observed ? { "당시 본 장면": observed } : {}),
    ...(thought ? { 속생각: thought } : {}),
    ...(spoken ? { "Baby가 한 말": spoken } : {}),
    ...(dream_response ? { "꿈속에서 한 말": dream_response } : {}),
    ...(tool ? { [toolLabel(tool)]: toolDetails(tool) } : {}),
    ...(lookup ? { [lookupLabel(lookup)]: {
      검색어: lookup.query,
      ...(lookup.source_ids?.length ? { "출처 ID": lookup.source_ids } : {}),
      ...(lookup.message ? { 상세: lookup.message } : {}),
    } } : {}),
  };
}
function activityDetails(items) {
  return items.map(item => ({
    시점: [activityTime(item.time, item.end_time), origins[item.origin], stepLabel(item)].filter(Boolean).join(" · "),
    ...stepDetails(item),
    ...(item.unsent_draft ? { "보내지 않은 초안": item.unsent_draft } : {}),
    ...(item.ended_by ? { "작업을 마친 이유": interruptions[item.ended_by] || reasons[item.ended_by] } : {}),
  }));
}
function chatDetails({ peers, reply_to, paused, limit, used }, draft) {
  const stop = paused ? "연결 멈춤" : limit && used >= limit ? "한도 도달" : "";
  return {
    "추론 당시 등록된 상대": peers.join(" · ") || "없음",
    ...(draft ? { "초안의 기본 상대": reply_to || "이 앱" } : {
      "수신자 생략 시": stop && reply_to ? `이 앱에서만 표시 · 기본 상대 ${reply_to}` : reply_to || "이 앱",
      "대화방 전송": stop || (limit ? (limit - used) + "회 남음" : "무제한"),
    }),
  };
}
const drawerGuides = ["0 · 서랍 사용법만", "1 · 서랍 사용법과 계산기가 있다는 힌트", "2 · 내장 도구 설명서 전체"];
function inferenceStep(step, recent, facts) {
  const el = node("details", null, "inference");
  el.dataset.index = step.index;
  const heading = node("span", null, "stepHeading");
  const tags = [`추론 ${step.index}`];
  if (step.retry_of) tags.push("추론 " + step.retry_of + " 재시도");
  if (step.thought_repeats) tags.push("같은 속생각 " + step.thought_repeats + "회 연속");
  if (step.calculation_repeats) tags.push("같은 계산식과 결과 " + step.calculation_repeats + "회 연속");
  if (step.recall_seed === "withheld") tags.push("자동 회상 가림");
  if (step.drawer_input) {
    const name = step.drawer_items?.[0];
    tags.push(step.drawer_input === "manual" ? (toolNames[name] ? toolNames[name] + " " : "") + "설명서 입력" :
      step.drawer_input === "search" ? "서랍 검색 결과 입력" : "서랍 목록 입력");
  }
  if (step.drawer_repeats > 1) tags.push(`같은 요청과 결과 ${step.drawer_repeats}회 연속`);
  const draft = step.finish_only_reason === "input";
  if (draft) tags.push("초안만 가능");
  else if (step.drawer_input && step.status === "ok" && step.finish_only_reason) tags.push("마무리만 가능");
  else if (step.drawer_input && step.sleep_tools) tags.push(sleepTools[step.sleep_tools]);
  if (step.status !== "ok") {
    el.classList.add("failedStep");
    tags.push(step.status === "token_repeat" ? "응답 생성 중 반복" :
      step.status === "overloaded" ? "서버 일시 오류" :
      step.status === "time_limit" ? "작업 시간 초과" :
      step.status === "timeout" ? "응답 대기 시간 초과" : "응답 오류");
  } else if (step.continue_thinking) tags.push("추가 추론 요청");
  if (step.seconds != null) tags.push(step.seconds + "초");
  heading.append(node("span", tags.join(" · ")));
  if (step.omitted_recent?.length)
    heading.append(node("small", "첫 질문까지 제외 · 시작 화면의 " + step.omitted_recent.join(", ") + "번 문답"));
  const earlier = step.initial_context?.activity || step.earlier_activity;
  heading.append(memoryTags(step, earlier));
  if (step.assessment) {
    const a = step.assessment;
    const summary = !a.estimate ? "정서 평가 없음"
      : a.error == null ? "예측 없음" : a.kind === "internal" ? "내부 정서 차이 " + stateScore(a.error)
      : "예측 오차 " + thresholdScore(a.error, a.threshold);
    heading.append(node("span", summary, "briefError"));
  }
  if (step.thought) heading.append(node("span", step.thought, "excerpt"));
  const summary = node("summary");
  summary.append(heading);
  el.append(summary);
  if (step.error) el.append(value({ 오류: step.error }));
  if (step.assessment) {
    const source = step.assessment.kind === "internal" ? "recall" : step.origin === "observation" ? "observation" : "user";
    el.append(comparison(step.assessment, source));
  }
  if (step.thought) {
    el.append(node("b", "Baby가 적은 속생각", "caption"), compact("추론 " + step.index + " 속생각", step.thought));
  }
  if (step.status === "ok") appendForecast(el, step);
  const limit = limits[step.finish_only_reason] || sleepTools[step.sleep_tools];
  const times = [["입력 처리", step.prompt_ns], ["생성", step.generation_ns]]
    .filter(([, ns]) => Number.isFinite(ns)).map(([label, ns]) => label + " " + score(ns / 1e6) + "ms");
  el.append(value({
    ...(step.python_importable != null ? {
      "파이썬 실행 환경": step.python_importable ? "실행 모듈을 불러왔어요. 코드 실행 여부는 별도 기록에서 확인하세요."
        : "실행 모듈을 불러올 수 없어요. " + updateHelp,
    } : {}),
    ...(step.input_time ? { "입력 시각": step.input_time } : {}),
    ...(step.model ? { "요청한 추론 모델": step.model } : {}),
    ...(step.drawer_guide != null ? {
      "도구 안내 범위": drawerGuides[step.drawer_guide] + (step.guide_reversed ? " · 서랍 순서 뒤집기" : ""),
    } : {}),
    ...(step.chat ? chatDetails(step.chat, draft) : {}),
    ...(step.chat_presence ? {
      "추론에 보낸 대화창 상태": step.chat_presence === "typing" ? "대화창 활성 · 최근 입력 있음" : "대화창 활성",
    } : {}),
    ...(limit ? { "선택 제한": limit } : {}),
    ...(Number.isFinite(step.contact_preference) ? {
      "교류 선호도(기질)": settingText("CONTACT_PREFERENCE", step.contact_preference)
        + (step.contact_preference_in_prompt ? " · 추론에 전달" : " · 추론에서 가림"),
    } : {}),
    ...(step.status === "ok" ? { "모델이 보고한 부담": burdenScore(step.burden) } : {}),
  }));
  if (step.decision_hint)
    el.append(readButton("추론 " + step.index + "에 보낸 안내", step.decision_hint, "추론에 보낸 안내 보기"));
  if (step.ongoing) el.append(readButton("추론 " + step.index + "에 보낸 도구 상태와 한도", step.ongoing, "도구 상태와 한도 보기"));
  if (step.earlier_experience)
    el.append(readButton("추론 " + step.index + "에 넘긴 이전 작업 결과", step.earlier_experience, "이전 작업 결과 보기"));
  if (step.recent_limit === 0 && step.recent_steps?.length) {
    el.append(node("small", "최근 기록 한도는 0건이지만 방금 한 말이나 새로 받은 결과는 이번 입력에 포함돼요."));
  } else if (step.recent_used > 0) {
    const count = step.recent_count + stepCount(earlier || []) + stepCount(step.recent_steps || []);
    const usage = node("small", `최근 기록 ${step.recent_used}건 / 한도 ${step.recent_limit}건`);
    if (count > step.recent_used) usage.append(node("br"), "같은 판단의 대화와 활동은 한 건으로 세요.");
    el.append(usage);
  }
  if (step.observed) el.append(readButton(`추론 ${step.index}에 보낸 예약 관찰`, step.observed, "예약 관찰 보기"));
  if (step.recent_count > 0) {
    el.append(recent
      ? readButton(`추론 ${step.index}에 보낸 최근 대화 ${step.recent_count}건`, recent, "최근 대화 보기")
      : node("small", "첫 추론 기록이 없어 당시 보낸 최근 대화를 표시할 수 없어요."));
  }
  if (earlier?.length) {
    el.append(readButton(`추론 ${step.index}에 보낸 이전 활동`, () => activityDetails(earlier), "이전 활동 보기"));
  }
  if (step.recent_steps?.length) {
    const title = `추론 ${step.index}에 보낸 앞선 단계`
      + (step.earlier_steps_omitted ? ` · 최근 기록 한도로 처음 ${step.earlier_steps_omitted}단계 제외` : "");
    el.append(readButton(title, () => Object.fromEntries(step.recent_steps.map(item => {
      const label = [activityTime(item.time, item.end_time), stepLabel(item)].filter(Boolean).join(" · ");
      return item.spoken || item.dream_response || item.tool_result || item.lookup || item.observed
        ? [label, stepDetails(item)] : [label + " · 더 생각하기", item.thought];
    })), "앞선 단계 보기"));
  }
  if (step.memories.length) {
    el.append(readButton("추론 " + step.index + " · 사건 기억·일기·메모", () => memoryDetails(step.memories), `사건 기억·일기·메모 ${step.memories.length}건 보기`));
  } else if (step.initial_context && step.status === "ok") {
    el.append(node("small", "이번 추론에 포함된 사건 기억·일기·메모 0건"));
  }
  const input = step.initial_context;
  if (!input && step.context_sources?.includes("facts")) {
    el.append(facts
      ? readButton(`추론 ${step.index}에 보낸 사실 수첩`, facts, "사실 수첩 보기")
      : node("small", "앞선 기록이 없어 당시 보낸 사실 수첩을 표시할 수 없어요."));
  }
  const hasExperience = input?.experience && Object.keys(input.experience).length;
  if (input?.facts || input?.cue || hasExperience) {
    const title = "시작할 때 보낸 수첩과 단서";
    const context = {
      ...(input.facts ? { "사실 수첩": input.facts } : {}),
      ...(input.cue ? { "앞선 생각이나 단서": input.cue } : {}),
      ...(hasExperience ? { "직전 판단과 도구 결과": input.experience } : {}),
    };
    el.append(isLong(context) ? readButton(title, context, title) : details(title, context));
  }
  const tokens = [["입력", step.prompt_tokens], ["생성", step.generated_tokens], ["입력 재사용", step.cached_tokens]]
    .filter(([, count]) => Number.isInteger(count)).map(([name, count]) => name + " " + count);
  const budget = Number.isInteger(step.remaining_calls_before) && Number.isFinite(step.remaining_seconds_before);
  if (tokens.length || times.length || budget) {
    el.append(details("토큰 수와 처리 시간", {
      ...(budget ? { "시작할 때 남은 한도": `이번 추론 포함 ${step.remaining_calls_before}회 · ${step.remaining_seconds_before}초` } : {}),
      ...(tokens.length ? { "토큰": tokens.join(" · ") } : {}),
      ...(times.length ? { "모델 처리 시간": times.join(" · ") } : {}),
    }));
  }
  return el;
}
function jumpToTrace(turn, latest = false, step) {
  document.querySelector('[data-view="trace"]').click();
  if (matchMedia("(max-width: 800px)").matches && !document.body.classList.contains("inspecting"))
    $("inspect").click();
  const group = $("turn-" + turn);
  if (latest || step) {
    // 그래프와 말풍선에서 선택한 항목은 뒤에 발생한 오류보다 우선한다.
    const entries = group?.querySelectorAll(":scope > details > summary, :scope > button");
    const target = step?.matches("details") ? step.querySelector("summary") : step || entries?.[entries.length - 1];
    if (target) {
      target.focus({ preventScroll: true });
      target.scrollIntoView({ block: step ? "start" : "nearest" });
    } else {
      $("trace").scrollTop = 0;
      $("trace").focus({ preventScroll: true });
    }
    return;
  }
  if (!group) return;
  // 재시도 뒤에는 처음 실패한 호출보다 작업을 실제로 마친 판단을 먼저 연다.
  const last = Array.from(group.querySelectorAll(".inference")).at(-1);
  const failed = last?.classList.contains("failedStep") ? last : null;
  if (failed) failed.open = true;
  (failed || group).querySelector("summary, button")?.focus({ preventScroll: true });
  (failed || group).scrollIntoView({ block: "start" });
}
function appendEvents(batch) {
  const thread = $("thread"), events = $("events"), range = $("traceRange");
  const logs = "파일 기록을 켜 뒀다면 activity_logs/ 폴더에서 이전 기록을 찾아보세요.";
  const focus = document.activeElement;
  const pane = focus.closest("#thread, #trace");
  // 대화와 추론 단계가 같은 전송 목록을 쓴다. 혼자 생각하는 동안 대화만 전부 밀려날 수도 있다.
  const first = batch[0], gap = first.id > since + 1;
  const previous = !following && thread.lastElementChild;
  const top = previous && previous.getBoundingClientRect().top;
  if (gap) {
    thread.append(node("div", "최근 기록만 불러와 이 앞의 대화가 빠졌을 수 있어요. " + logs, "notice"));
    range.textContent = "최근 활동만 불러왔어요. " + logs;
    range.hidden = false;
  }
  batch.forEach(appendEvent);
  if (gap && first.turn && first.kind !== "user") {
    $("turn-" + first.turn)?.querySelector(".turn").append(node("div", "이 작업의 앞부분이 빠졌을 수 있어요.", "caption"));
  }
  if (thread.childElementCount > 400) {
    if (!$("threadLimit")) {
      const limit = node("div", "이 창에는 최근 대화와 안내 400건만 표시해요. " + logs, "notice");
      limit.id = "threadLimit";
      thread.prepend(limit);
    }
    while (thread.childElementCount > 401) thread.firstElementChild.nextElementSibling.remove();
  }
  if (events.childElementCount > 100) {
    setText("traceRange", "이 창에는 최근 작업 100개만 표시해요. " + logs);
    range.hidden = false;
    while (events.childElementCount > 100) {
      const old = events.lastElementChild;
      thread.querySelectorAll('[data-turn="' + old.id.slice(5) + '"]').forEach(link => link.remove());
      old.remove();
    }
  }
  // 앞의 말풍선이나 활동 링크가 사라져도 읽던 대화를 같은 높이에 둔다.
  if (previous?.isConnected) thread.scrollTop += previous.getBoundingClientRect().top - top;
  else if (previous) thread.scrollTop = 0;
  if (pane && !focus.isConnected) pane.focus({ preventScroll: true });
}
function appendEvent(e) {
  const { kind, value: content, time } = e;
  const thread = $("thread");
  if (kind === "user" || kind === "baby") {
    const msg = node("div", null, "msg " + kind),
      by = node("div", null, "by");
    if (kind === "baby") {
      const img = node("img");
      img.src = "/logo.svg";
      img.alt = "";
      by.append(img);
    }
    const stamp = node("time", e.end_time ? time.slice(11) + " ~ " + e.end_time.slice(11) : time.slice(11, 16));
    stamp.title = activityTime(time, e.end_time);
    const channel = { app: "직접 입력", room: "같은 기기", direct: "기기 간 연결" }[e.channel];
    const name = kind === "baby" ? "Baby" : e.speaker || "나";
    by.append(node("span", channel ? name + " · " + channel : name), stamp);
    msg.append(by, node("div", content, "bubble"));
    if (kind === "user") {
      labelTurn = e.turn;
      turnLabel = e.speaker ? e.speaker + " · " + content : content;
    } else {
      const group = $("turn-" + e.turn);
      if (group) {
        const steps = group.querySelectorAll(".inference");
        const step = steps[steps.length - 1];
        if (step) step.append(readButton(`추론 ${step.dataset.index} · Baby가 한 말`, content, "Baby가 한 말 보기"));
        msg.append(traceLink(e.turn, step));
      }
    }
    thread.append(msg);
  } else if (kind === "quiet") {
    const message = node("div", content, "notice");
    if ($("turn-" + e.turn)) message.append(traceLink(e.turn));
    thread.append(message);
  } else if (kind === "stopped") {
    const text = content.detail || interruptions[content.interruption] || reasons[content.reason];
    const message = node("div", text || "작업을 마치지 못했어요.", "notice");
    for (let i = 0; i < content.tools.length;) {
      const tool = content.tools[i];
      let end = i + 1;
      while (end < content.tools.length && content.tools[end].name === tool.name && content.tools[end].status === tool.status) end++;
      message.append(node("div", toolLabel(tool) + (end - i > 1 ? ` ${end - i}회` : "")));
      i = end;
    }
    if (content.tools.some((tool) => tool.status === "unknown")) {
      message.append(node("div", "다시 시도하기 전에 변경 내용이 저장됐는지 확인해 주세요."));
    }
    if ($("turn-" + e.turn)) message.append(traceLink(e.turn));
    thread.append(message);
  } else if (kind === "wake") {
    const b = content.body, manual = content.source === "manual";
    const message = node("div", manual ? "직접 깨웠어요." : "스스로 깨어났어요.", "notice");
    message.append(readButton("기상 당시 몸 상태", {
      ...sleepDetails(content, b),
      ...(manual ? {} : {
        "기상 판정": "피로에서 각성 장벽을 뺀 값이 수면 압력이에요. 최근 변화를 반영한 수면 압력이 0보다 작아져서 깼어요. 각성이 높으면 피로가 남아도 깰 수 있어요.",
        "각성 장벽": b.arousal_barrier,
        "판정에 쓴 수면 압력(최근 변화 반영)": content.pressure_before_waking.toPrecision(3),
      }),
    }, "기상 당시 몸 상태 보기"));
    thread.append(message);
  } else if (kind === "settings_changed") {
    thread.append(node("div", "실험 설정 변경 · " + changeText(content), "notice"));
  } else if (["notice", "history_label", "error"].includes(kind)) {
    thread.append(node("div", content, kind));
  } else {
    addTrace(e);
  }
  since = e.id;
}
