"use strict";
let turnLabel = "",
  labelTurn = 0;
function renderState(s) {
  const b = s.body_state || {};
  $("stamp").textContent = s.time ? s.time + " 갱신" : "";
  $("noState").hidden = !!s.body_state;
  $("stateBody").hidden = !s.body_state;
  $("sleep").textContent = b.asleep ? (b.sleep_source === "manual" ? "직접 재움" : "잠든 중") : "깨어 있음";
  $("sleepBtn").textContent = b.asleep ? "깨우기" : "재우기";
  $("eyes").textContent = s.eyes_enabled ? (b.asleep ? "켬 · 잠든 동안 중지" : "켜짐") : "꺼짐";
  $("eyesBtn").setAttribute("aria-label", s.eyes_enabled ? "화면 관찰 끄기" : "화면 관찰 켜기");
  $("eyesBtn").textContent = s.eyes_enabled ? "끄기" : "켜기";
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
  const activity = { rest: "휴식", user: "사용자 입력", thought: "자율 사고", digest: "기억 정리", cold_review: "장기기억 재정리" };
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
    "다음 사용자 입력에 대한 정서 예측": s.previous_expected_emotions,
  });
  const skipped = s.last_visual_summary === "[Fact teaching event. Screen observation skipped.]";
  $("screenNote").hidden = !s.last_visual_summary || skipped;
  fill(
    "screen",
    skipped
      ? "사실 수첩에 적을 때는 화면을 보지 않았어요."
      : s.last_visual_summary || "저장된 요약이 없어요.",
  );
  fill("thought", {
    나: s.last_user_message,
    ...(s.last_response || !s.last_notice ? { Baby: s.last_response } : {}),
    ...(s.last_notice ? { "처리 안내": s.last_notice } : {}),
    속생각: s.last_inner_monologue,
  });
  fill("dream", s.last_inner_event);
  fill("experience", s.last_experience);
}
const toolNames = {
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
  return (toolNames[tool.name] || tool.name) + " · " + (outcomes[tool.status] || tool.status);
}
function toolDetails({name, args, result}) {
  if (name === "calculate_math" && args?.expression != null && Object.keys(args).length === 1)
    return { 계산식: args.expression, 결과: result };
  return { ...(args != null ? { 입력: args } : {}), 결과: result };
}
function lookupLabel(lookup) {
  return "기억 추가 조회 · " + (lookupStates[lookup.status] || lookup.status);
}
const origins = {
  user: "대화",
  dream: "꿈",
  recall: "회상",
  thought: "혼자 생각하기",
  observation: "화면 관찰",
};
const interruptions = {
  input: "새 입력을 받아 다음 판단으로 넘어갔어요.",
  command: "명령을 받아 작업을 멈췄어요.",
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
  error: "모델의 응답을 받지 못했어요. Ollama가 실행 중인지, 설정한 모델이 설치돼 있는지 확인해 주세요.",
  invalid: "모델의 응답을 읽지 못했어요.",
  truncated: "모델의 응답이 중간에 끊겼어요.",
};
const limits = {
  rest: "더 생각할 여력이 부족해 이번 추론에서 마치도록 요청했어요.",
  budget: "호출 횟수나 토큰 한도 때문에 이번 추론에서 마치도록 요청했어요.",
  after_tool: "앞선 도구 요청을 처리한 뒤 이번 추론에서 마치도록 요청했어요.",
};
function traceLink(turn) {
  const link = node("button", "활동 보기 ›", "link");
  link.onclick = () => jumpToTrace(turn);
  link.dataset.turn = turn;
  return link;
}
// 같은 작업의 모든 추론에 보낸 대화는 첫 추론에서 한 번만 받는다.
const recentByTurn = new WeakMap();
function addTrace(e) {
  const events = $("events");
  let group = $("turn-" + e.turn);
  if (!group) {
    group = node("section");
    group.id = "turn-" + e.turn;
    const subject = labelTurn === e.turn ? turnLabel : "활동 기록";
    const stamp = e.time.slice(11) + (e.turn ? " · 작업 " + e.turn : "");
    group.append(node("div", stamp + " · " + subject, "turn"));
    events.prepend(group);
  }
  $("traceHint").hidden = true;
  const titles = {
    screen: "화면 요약",
    retrieval_error: "기억을 읽지 못했어요",
    cold_review_done: "장기기억 재정리",
  };
  let title = titles[e.kind] || e.kind,
    content = e.value;
  if (e.kind === "digest_result") {
    const { scanned, candidates, deleted, source_ids: ids, archive_excerpt, id, failed } = e.value;
    const action = failed ? "정리 중 오류" : e.value.resumed ? "중단된 보관 마무리"
      : ids?.length > 1 ? `${ids.length}건을 1건으로 요약`
      : ids?.length ? "1건을 그대로 보관" : "새로 보관한 기억 없음";
    title = "기억 정리 · " + action + (deleted ? ` · ${deleted}건 삭제` : "");
    content = { "살핀 기억": scanned, "보관 후보": candidates };
    if (id) {
      content["장기기억 발췌"] = archive_excerpt;
      content["기억 ID"] = id;
      if (ids.length > 1) content["원본 ID"] = ids;
    }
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
    if (e.value.storage?.length) title += " · " + [...new Set(e.value.storage.map(storageLabel))].join(" · ");
    const ids = e.value.source_ids?.map((id, i) => e.value.storage?.[i] ? storageLabel(e.value.storage[i]) + " · " + id : id);
    content = { 검색어: e.value.query, "출처 ID": ids, 상세: e.value.message, "걸린 시간(초)": e.value.elapsed_seconds };
    if (e.value.current_interpretation) content["보관 기록과 함께 보낸 현재 해석"] = e.value.current_interpretation;
  } else if (e.kind === "seed") {
    title = e.value.origin === "dream" ? "꿈의 단서" : "생각의 단서";
    content = { "떠올린 기억": e.value.excerpt, "기억 ID": e.value.source_ids, "앞선 생각": e.value.cue };
  } else if (e.kind === "previous_tool" || e.kind === "tool") {
    title = (e.kind === "previous_tool" ? "이전 작업에서 넘겨받은 결과 · " : "") + toolLabel(e.value);
    content = toolDetails(e.value);
    if (e.value.draft) content = { "도구 결과를 받기 전의 답변 초안": e.value.draft, ...content };
  } else if (e.kind === "inference") {
    if (e.value.initial_context) recentByTurn.set(group, e.value.initial_context.recent);
    group.append(inferenceStep(e.value, recentByTurn.get(group)));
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
  group.append(isLong(content) ? readButton(title, content, title) : details(title, content));
}
const axes = ["JOY", "SAD", "ANG"];
const score = n => String(Number(n.toPrecision(4)));
const stateScore = n => Number.isFinite(n) ? score(n) : "기록 없음";
function recordTime(stamp) {
  return String(stamp || "").replace(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_\d+)?$/, "$1-$2-$3 $4:$5:$6");
}
function coldReview(record) {
  const outcomes = {
    changed: "회상 표현을 바꿨어요. 원래 장기기억은 그대로예요.",
    unchanged: "지금의 회상 표현을 유지했어요.",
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
    panel.append(node("b", "현재 회상 표현", "caption"), node("div", review, "excerpt"));
  }
  if (evidence_id) {
    panel.append(node("b", "이번에 함께 읽은 경험", "caption"));
    if (record.evidence_time) panel.append(node("small", recordTime(record.evidence_time)));
    panel.append(node("div", record.evidence_summary || record.evidence_excerpt || "내용이 기록되지 않았어요.", "excerpt"));
  }
  const text = {
    "보관 원문": { "기록 시각": recordTime(record.original_time), "내용": record.original_text },
    ...(status === "changed" ? { "이전 회상": previous || "보관 원문 사용" } : {}),
    "현재 회상": review || "보관 원문 사용",
    ...(evidence_id ? { "이번에 함께 읽은 경험": {
      "기록 시각": recordTime(record.evidence_time), "실제 입력 발췌": record.evidence_excerpt,
    } } : {}),
    ...(review_evidence_id && review_evidence_id !== evidence_id ? {
      "현재 해석을 만든 과거 근거": record.review_evidence_excerpt || "발췌 기록 없음",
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
  observation: ["화면을 봤을 때", "보기 전 예측", "화면을 본 뒤 반응"],
  recall: ["기억이 떠올랐을 때", "떠올리기 직전 정서", "기억에서 구한 반응"],
  thought: ["생각했을 때", "생각 직전 정서", "속생각에서 구한 반응"],
};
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
    const type = source.id?.startsWith("seed_") ? "처음부터 있던 기억" : "경험으로 쌓인 기억";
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
function memoryDetails(memories) {
  const list = node("div");
  memories.forEach((memory, i) => {
    const item = node("article", null, "record");
    const mode = indexModes.get(memory.embedding_mode);
    const pieces = Number.isInteger(memory.embedding_chunks) ? ` · 입력 ${memory.embedding_chunks}개` : "";
    item.append(node("strong", (i + 1) + ". " + storageLabel(memory.storage)), value({
      ...(memory.memory_id ? { "기억 ID": memory.memory_id } : {}),
      ...(["hot", "cold"].includes(memory.storage) ? { "검색 벡터를 만든 방식": (mode || "기록 없음") + pieces } : {}),
      "모델에 보낸 내용": memory.text,
      ...(memory.original_text ? { "요청용으로 가공하기 전": memory.original_text } : {}),
    }));
    list.append(item);
  });
  return list;
}
function stepDetails({thought, spoken, dream_response, tool_result: tool, lookup}) {
  return {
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
function inferenceStep(step, recent) {
  const el = node("details", null, "inference");
  el.dataset.index = step.index;
  const heading = node("span", null, "stepHeading");
  const tags = [`추론 ${step.index}`];
  if (step.status !== "ok") {
    el.classList.add("failedStep");
    tags.push(step.status === "time_limit" ? "작업 시간 초과" :
      step.status === "timeout" ? "응답 대기 시간 초과" : "응답 오류");
  } else if (step.continue_thinking) tags.push("추가 추론 요청");
  if (step.seconds != null) tags.push(step.seconds + "초");
  heading.append(node("span", tags.join(" · ")));
  if (step.omitted_recent?.length)
    heading.append(node("small", "최근 대화 " + step.omitted_recent.join(", ") + "번 제외 · 첫 질문까지"));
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
  const limit = limits[step.finish_only_reason];
  const times = [["입력 처리", step.prompt_ns], ["생성", step.generation_ns]]
    .filter(([, ns]) => Number.isFinite(ns)).map(([label, ns]) => label + " " + score(ns / 1e6) + "ms");
  el.append(value({
    ...(step.input_time ? { "입력 시각": step.input_time } : {}),
    ...(step.model ? { "요청한 추론 모델": step.model } : {}),
    ...(step.chat_presence ? {
      "추론에 보낸 대화창 상태": step.chat_presence === "typing" ? "대화창 활성 · 최근 입력 있음" : "대화창 활성",
    } : {}),
    ...(limit ? { "선택 제한": limit } : {}),
    ...(Number.isFinite(step.contact_preference) ? {
      "교류 선호도(기질)": settingText("CONTACT_PREFERENCE", step.contact_preference)
        + (step.contact_preference_in_prompt ? " · 추론에 전달" : " · 추론에서 가림"),
    } : {}),
    ...(step.status === "ok" ? { "모델이 보고한 부담": burdenScore(step.burden) } : {}),
    "토큰": `입력 ${step.prompt_tokens ?? "기록 없음"} · 생성 ${step.generated_tokens ?? "기록 없음"}`
      + (Number.isInteger(step.cached_tokens) ? ` · 입력 재사용 ${step.cached_tokens}` : ""),
    ...(times.length ? { "모델 처리 시간": times.join(" · ") } : {}),
  }));
  if (step.recent_count > 0) {
    el.append(recent
      ? readButton(`추론 ${step.index}에 보낸 최근 대화 ${step.recent_count}건`, recent, "최근 대화 보기")
      : node("small", "첫 추론 기록이 없어 당시 보낸 최근 대화를 표시할 수 없어요."));
  }
  if (earlier?.length) {
    el.append(readButton(`추론 ${step.index}에 보낸 이전 활동`, () => activityDetails(earlier), "이전 활동 보기"));
  }
  if (step.recent_steps?.length) {
    const title = `추론 ${step.index}에 보낸 앞선 단계`;
    el.append(readButton(title, () => Object.fromEntries(step.recent_steps.map(item => {
      const label = [activityTime(item.time, item.end_time), stepLabel(item)].filter(Boolean).join(" · ");
      return item.spoken || item.dream_response || item.tool_result || item.lookup
        ? [label, stepDetails(item)] : [label + " · 더 생각하기", item.thought];
    })), "앞선 단계 보기"));
  }
  if (step.memories.length) {
    el.append(readButton("추론 " + step.index + " · 사건 기억·일기·메모", () => memoryDetails(step.memories), `사건 기억·일기·메모 ${step.memories.length}건 보기`));
  } else if (step.initial_context && step.status === "ok") {
    el.append(node("small", "이번 추론에 포함된 사건 기억·일기·메모 0건"));
  }
  const input = step.initial_context;
  if (input) {
    const title = "시작할 때 보낸 수첩과 단서";
    const context = {
      "사실 수첩": input.facts,
      "앞선 생각이나 단서": input.cue,
      "직전 판단과 도구 결과": input.experience,
    };
    el.append(isLong(context) ? readButton(title, context, title) : details(title, context));
  }
  return el;
}
function jumpToTrace(turn, latest = false) {
  document.querySelector('[data-view="trace"]').click();
  if (matchMedia("(max-width: 800px)").matches && !document.body.classList.contains("inspecting"))
    $("inspect").click();
  const group = $("turn-" + turn);
  if (latest) {
    const last = group?.lastElementChild;
    const target = last?.matches("button") ? last : last?.querySelector("summary");
    if (target) {
      target.focus({ preventScroll: true });
      target.scrollIntoView({ block: "nearest" });
    } else {
      $("trace").scrollTop = 0;
      $("trace").focus({ preventScroll: true });
    }
    return;
  }
  if (!group) return;
  const failed = group.querySelector(".failedStep");
  if (failed) failed.open = true;
  (failed || group).querySelector("summary, button")?.focus({ preventScroll: true });
  (failed || group).scrollIntoView({ block: "start" });
}
function appendEvent(e) {
  const { kind, value: content, time } = e;
  const thread = $("thread"),
    events = $("events");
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
    by.append(node("span", kind === "baby" ? "Baby" : "나"), stamp);
    msg.append(by, node("div", content, "bubble"));
    if (kind === "user") {
      labelTurn = e.turn;
      turnLabel = content.length > 70 ? content.slice(0, 70) + "…" : content;
    } else if ($("turn-" + e.turn)) {
      msg.append(traceLink(e.turn));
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
  } else if (kind === "settings_changed") {
    thread.append(node("div", "실험 설정 변경 · " + changeText(content), "notice"));
  } else if (["notice", "history_label", "error"].includes(kind)) {
    thread.append(node("div", content, kind));
  } else {
    addTrace(e);
  }
  while (thread.childElementCount > 400) thread.firstElementChild.remove();
  while (events.childElementCount > 100) {
    const old = events.lastElementChild;
    thread.querySelectorAll('[data-turn="' + old.id.slice(5) + '"]').forEach(link => link.remove());
    old.remove();
  }
  since = e.id;
}
