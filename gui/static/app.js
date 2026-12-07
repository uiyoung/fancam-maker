"use strict";

// ---------------------------------------------------------------------------
// 상태
// ---------------------------------------------------------------------------

const state = {
  session: null,
  project: null,
  plan: null,
  job: null,
  jobPollTimer: null,
  trackAgainAfterJob: false,
  pendingHideStart: null,
  results: [],
  drawnFrame: -1,
  needsRedraw: true,
  timelineBase: null,
  drag: null,
  isScrubbing: false,
  isPicking: false,
  showPicker: false,
};

const elements = Object.fromEntries(
  [
    "file-name",
    "open-other-button",
    "job",
    "job-label",
    "job-detail",
    "job-progress",
    "cancel-button",
    "empty-state",
    "choose-file-button",
    "path-form",
    "path-input",
    "video-list",
    "workspace",
    "viewer",
    "video",
    "overlay",
    "viewer-hint",
    "play-button",
    "time-display",
    "range-start-button",
    "range-end-button",
    "hide-button",
    "timeline",
    "preview",
    "preview-empty",
    "track-button",
    "render-button",
    "status-line",
    "problems-panel",
    "problems-count",
    "problems-list",
    "anchors-count",
    "anchors-list",
    "hides-count",
    "hides-list",
    "setting-aspect",
    "setting-zoom",
    "zoom-value",
    "setting-smooth",
    "smooth-value",
    "setting-tracker",
    "setting-imgsz",
    "setting-output-height",
    "results",
    "results-list",
    "toast",
  ].map((id) => [toCamelCase(id), document.getElementById(id)]),
);

const colors = {
  detected: "#f5c518",
  lost: "#ff4d4f",
  hidden: "#6b7280",
  untracked: "#3a3f47",
  outside: "#141518",
  anchor: "#3ddcff",
  jump: "#ff9f1a",
  crop: "#4ade80",
  playhead: "#ffffff",
};

const STATE_COLORS = {
  d: colors.detected,
  l: colors.lost,
  h: colors.hidden,
  n: colors.untracked,
  x: colors.outside,
};
// 한 픽셀에 여러 프레임이 겹치면 더 중요한 상태를 보여 준다.
const STATE_PRIORITY = { l: 5, h: 4, n: 3, d: 2, x: 1 };

// SAM 2 추적 속도 실측값 (M1, 영상 프레임/초). 예상 시간 안내용.
const TRACKING_SPEED_BY_IMGSZ = { 512: 10, 640: 5, 1024: 1 };
const YOLO_TRACKING_SPEED = 15;

function toCamelCase(id) {
  return id.replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
}

// ---------------------------------------------------------------------------
// 서버 요청
// ---------------------------------------------------------------------------

async function requestJson(method, url, body) {
  const response = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? "요청 형식이 잘못됐어요." : data.detail;
    throw new Error(detail || `요청에 실패했어요 (${response.status})`);
  }
  return data;
}

let toastTimer = null;

function showToast(message, { isError = false, duration = 3500 } = {}) {
  elements.toast.textContent = message;
  elements.toast.classList.toggle("error", isError);
  elements.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    elements.toast.hidden = true;
  }, duration);
}

function showError(error) {
  showToast(error.message || String(error), { isError: true, duration: 6000 });
}

// ---------------------------------------------------------------------------
// 시간과 프레임
// ---------------------------------------------------------------------------

function clampFrame(frame) {
  return Math.max(0, Math.min(state.session.frameCount - 1, frame));
}

function currentFrame() {
  if (!state.session) return 0;
  return clampFrame(Math.floor(elements.video.currentTime * state.session.fps + 1e-4));
}

function seekToFrame(frame) {
  // 프레임 한가운데 시간으로 옮겨야 브라우저가 정확히 그 프레임을 보여 준다.
  elements.video.currentTime = (clampFrame(frame) + 0.5) / state.session.fps;
  state.needsRedraw = true;
}

function waitForSeek() {
  const video = elements.video;
  if (!video.seeking) return Promise.resolve();
  return new Promise((resolve) => video.addEventListener("seeked", resolve, { once: true }));
}

function frameToSeconds(frame) {
  return frame / state.session.fps;
}

function formatClock(seconds) {
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds - minutes * 60;
  if (minutes === 0) return `${remainder.toFixed(1)}s`;
  return `${minutes}:${remainder.toFixed(1).padStart(4, "0")}`;
}

function formatFrameTime(frame) {
  return formatClock(frameToSeconds(frame));
}

function formatDuration(seconds) {
  if (seconds < 60) return `${Math.ceil(seconds)}초`;
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.round(seconds % 60);
  return remainder ? `${minutes}분 ${remainder}초` : `${minutes}분`;
}

// ---------------------------------------------------------------------------
// 영상 열기
// ---------------------------------------------------------------------------

async function loadRecentVideos() {
  const { recent } = await requestJson("GET", "/api/recent");
  const list = elements.videoList;
  list.replaceChildren();
  if (recent.length === 0) return;

  const heading = document.createElement("h2");
  heading.textContent = "최근 연 영상";
  list.append(heading);
  for (const path of recent) {
    const button = document.createElement("button");
    button.textContent = path.split("/").pop();
    button.title = path;
    button.addEventListener("click", () => openVideo(path));
    list.append(button);
  }
}

async function openVideo(path) {
  if (!path) return;
  try {
    const job = await requestJson("POST", "/api/open", { path });
    handleJobStarted(job);
  } catch (error) {
    showError(error);
  }
}

async function loadSession() {
  const { session } = await requestJson("GET", "/api/session");
  state.session = session;
  if (!session) {
    showPicker(true);
    return;
  }
  state.project = session.project;
  state.pendingHideStart = null;
  elements.fileName.textContent = session.name;
  elements.fileName.title = session.sourcePath;

  const video = elements.video;
  if (video.dataset.workId !== session.workId) {
    video.dataset.workId = session.workId;
    video.src = session.mediaUrl;
    video.addEventListener("loadeddata", () => seekToFrame(0), { once: true });
  }
  applySettingsToInputs();
  showPicker(false);
  await refreshPlan();
}

function showPicker(isVisible) {
  state.showPicker = isVisible;
  elements.emptyState.hidden = !isVisible;
  elements.workspace.hidden = isVisible;
  elements.openOtherButton.hidden = isVisible || !state.session;
  if (isVisible) {
    elements.video.pause();
    loadRecentVideos().catch(showError);
  } else {
    state.needsRedraw = true;
  }
}

// ---------------------------------------------------------------------------
// 프로젝트 (지정 시점, 숨김 구간, 작업 구간, 설정)
// ---------------------------------------------------------------------------

async function refreshPlan() {
  state.plan = await requestJson("GET", "/api/plan");
  onPlanChanged();
}

let saveSequence = 0;

async function saveProject() {
  const sequence = ++saveSequence;
  const response = await requestJson("PUT", "/api/project", state.project);
  // 연달아 저장하면 마지막 응답만 반영한다.
  if (sequence !== saveSequence) return;
  state.project = response.project;
  state.plan = response.plan;
  onPlanChanged();
}

let settingsSaveTimer = null;

function saveProjectSoon() {
  clearTimeout(settingsSaveTimer);
  settingsSaveTimer = setTimeout(() => saveProject().catch(showError), 250);
}

function onPlanChanged() {
  state.timelineBase = null;
  state.needsRedraw = true;
  renderLists();
  renderStatus();
}

async function addAnchor(frame, box) {
  const otherAnchors = state.project.anchors.filter((anchor) => anchor.frame !== frame);
  state.project.anchors = [...otherAnchors, { frame, box }];
  await saveProject();
  const isFirstAnchor = state.project.anchors.length === 1;
  showToast(
    isFirstAnchor
      ? "이 사람을 따라갈게요. 추적을 시작합니다."
      : `${formatFrameTime(frame)}부터 이 사람으로 다시 추적해요.`,
  );
  startTrackingIfNeeded();
}

async function removeAnchor(frame) {
  state.project.anchors = state.project.anchors.filter((anchor) => anchor.frame !== frame);
  await saveProject();
}

async function removeHide(index) {
  state.project.hides = state.project.hides.filter((_, hideIndex) => hideIndex !== index);
  await saveProject();
}

async function toggleHideMark() {
  const frame = currentFrame();
  if (state.pendingHideStart === null) {
    state.pendingHideStart = frame;
    showToast(
      `숨김 시작: ${formatFrameTime(frame)}. 대상이 다시 들어오는 시점에서 한 번 더 누르세요.`,
    );
  } else {
    const start = Math.min(state.pendingHideStart, frame);
    const end = Math.max(state.pendingHideStart, frame);
    state.pendingHideStart = null;
    state.project.hides = [...state.project.hides, { start, end }];
    await saveProject();
    showToast(`${formatFrameTime(start)} ~ ${formatFrameTime(end)} 구간을 숨겼어요.`);
  }
  renderHideButton();
  state.needsRedraw = true;
}

async function setRangeStart() {
  const frame = currentFrame();
  const range = state.project.range;
  state.project.range = {
    start: frame,
    end: range.end > frame ? range.end : state.session.frameCount,
  };
  await saveProject();
  showToast(`작업 구간 시작을 ${formatFrameTime(frame)}로 정했어요.`);
}

async function setRangeEnd() {
  const frame = currentFrame();
  const range = state.project.range;
  state.project.range = { start: range.start < frame ? range.start : 0, end: frame + 1 };
  await saveProject();
  showToast(`작업 구간 끝을 ${formatFrameTime(frame)}로 정했어요.`);
}

function applySettingsToInputs() {
  const settings = state.project.settings;
  elements.settingAspect.value = settings.aspect;
  elements.settingZoom.value = settings.zoom;
  elements.settingSmooth.value = settings.smooth;
  elements.settingTracker.value = settings.tracker;
  elements.settingImgsz.value = String(settings.samImgsz);
  elements.settingOutputHeight.value = settings.outputHeight ? String(settings.outputHeight) : "";
  renderSettingValues();
}

function renderSettingValues() {
  const settings = state.project.settings;
  elements.zoomValue.textContent = `× ${Number(settings.zoom).toFixed(2)}`;
  elements.smoothValue.textContent = `${Number(settings.smooth).toFixed(2)}초`;
  elements.settingImgsz.disabled = settings.tracker !== "sam2";
}

function bindSettingInput(input, key, parseValue, { isSlider = false } = {}) {
  input.addEventListener(isSlider ? "input" : "change", () => {
    state.project.settings[key] = parseValue(input.value);
    renderSettingValues();
    if (isSlider) {
      saveProjectSoon();
    } else {
      saveProject().catch(showError);
    }
  });
}

// ---------------------------------------------------------------------------
// 추적과 렌더링 작업
// ---------------------------------------------------------------------------

function isJobRunning() {
  return state.job?.status === "running";
}

async function startTracking() {
  try {
    const job = await requestJson("POST", "/api/track");
    handleJobStarted(job);
  } catch (error) {
    showError(error);
  }
}

function startTrackingIfNeeded() {
  if (!state.plan?.needsTracking) return;
  if (isJobRunning()) {
    state.trackAgainAfterJob = true;
    return;
  }
  startTracking();
}

async function startRender() {
  try {
    const job = await requestJson("POST", "/api/render", {});
    handleJobStarted(job);
  } catch (error) {
    showError(error);
  }
}

function handleJobStarted(job) {
  state.job = job;
  renderJob();
  renderStatus();
  clearInterval(state.jobPollTimer);
  state.jobPollTimer = setInterval(pollJob, 500);
}

async function pollJob() {
  const { job } = await requestJson("GET", "/api/job").catch(() => ({ job: state.job }));
  const previousStatus = state.job?.status;
  state.job = job;
  renderJob();
  if (job?.status === "running") return;

  clearInterval(state.jobPollTimer);
  if (previousStatus === "running" && job) {
    await onJobFinished(job);
  }
  renderStatus();
}

async function onJobFinished(job) {
  if (job.status === "error") {
    showToast(job.message, { isError: true, duration: 8000 });
  } else if (job.status === "cancelled") {
    showToast("작업을 취소했어요.");
  }

  if (job.kind === "open") {
    if (job.status === "done") {
      await loadSession();
    }
    return;
  }
  await refreshPlan();

  if (job.kind === "track" && job.status === "done") {
    const problemCount = countProblems();
    showToast(
      problemCount
        ? `추적이 끝났어요. 확인이 필요한 시점이 ${problemCount}곳 있어요.`
        : "추적이 끝났어요. 미리보기를 확인해 보세요.",
    );
  }
  if (job.kind === "render" && job.status === "done") {
    state.results.unshift(job.result);
    renderResults();
    showToast(`직캠을 만들었어요: ${job.result.name}`, { duration: 6000 });
  }
  if (state.trackAgainAfterJob) {
    state.trackAgainAfterJob = false;
    if (job.status === "done") {
      startTrackingIfNeeded();
    }
  }
}

async function cancelJob() {
  state.trackAgainAfterJob = false;
  await requestJson("POST", "/api/cancel").catch(showError);
}

function renderJob() {
  const job = state.job;
  const isRunning = job?.status === "running";
  elements.job.hidden = !isRunning;
  if (!isRunning) return;
  elements.jobLabel.textContent = job.label;
  const remaining =
    job.remainingSeconds != null ? ` · 남은 시간 약 ${formatDuration(job.remainingSeconds)}` : "";
  elements.jobDetail.textContent = `${job.message || "준비 중"} · ${Math.round(job.progress * 100)}%${remaining}`;
  elements.jobProgress.style.width = `${job.progress * 100}%`;
}

// ---------------------------------------------------------------------------
// 오른쪽 패널 목록과 상태 문구
// ---------------------------------------------------------------------------

function countProblems() {
  const problems = state.plan?.problems;
  if (!problems) return 0;
  return problems.lost.length + problems.jumps.length;
}

function makeListItem({ dotColor, text, title, actions }) {
  const item = document.createElement("li");
  if (dotColor) {
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = dotColor;
    item.append(dot);
  }
  const label = document.createElement("span");
  label.className = "grow";
  label.textContent = text;
  if (title) {
    label.title = title;
  }
  item.append(label);
  for (const action of actions) {
    const button = document.createElement("button");
    button.className = `link-button${action.isDanger ? " danger" : ""}`;
    button.textContent = action.label;
    button.addEventListener("click", action.onClick);
    item.append(button);
  }
  return item;
}

function makeEmptyItem(text) {
  const item = document.createElement("li");
  item.className = "empty-item";
  item.textContent = text;
  return item;
}

function renderLists() {
  const { anchors, hides } = state.project;

  elements.anchorsCount.textContent = anchors.length ? `(${anchors.length})` : "";
  elements.anchorsList.replaceChildren(
    ...(anchors.length
      ? anchors.map((anchor, index) =>
          makeListItem({
            dotColor: colors.anchor,
            text: `${formatFrameTime(anchor.frame)}${index === 0 ? " · 처음 지정" : " · 다시 지정"}`,
            actions: [
              { label: "이동", onClick: () => seekToFrame(anchor.frame) },
              {
                label: "삭제",
                isDanger: true,
                onClick: () => removeAnchor(anchor.frame).catch(showError),
              },
            ],
          }),
        )
      : [makeEmptyItem("아직 없어요. 영상에서 대상을 클릭하세요.")]),
  );

  elements.hidesCount.textContent = hides.length ? `(${hides.length})` : "";
  elements.hidesList.replaceChildren(
    ...(hides.length
      ? hides.map((hide, index) =>
          makeListItem({
            dotColor: colors.hidden,
            text: `${formatFrameTime(hide.start)} ~ ${formatFrameTime(hide.end)}`,
            actions: [
              { label: "이동", onClick: () => seekToFrame(hide.start) },
              { label: "삭제", isDanger: true, onClick: () => removeHide(index).catch(showError) },
            ],
          }),
        )
      : [makeEmptyItem("없음. [H]를 눌러 시작과 끝을 표시하세요.")]),
  );

  const problems = state.plan?.problems ?? { lost: [], jumps: [] };
  const problemItems = [
    ...problems.lost.map(([start, end]) => ({
      frame: start,
      item: makeListItem({
        dotColor: colors.lost,
        text: `${formatFrameTime(start)} ~ ${formatFrameTime(end)} 놓침`,
        title: "대상이 가려졌거나 화면 밖으로 나갔을 수 있어요.",
        actions: [{ label: "이동", onClick: () => seekToFrame(start) }],
      }),
    })),
    ...problems.jumps.map((frame) => ({
      frame,
      item: makeListItem({
        dotColor: colors.jump,
        text: `${formatFrameTime(frame)} 박스가 갑자기 튐`,
        title: "다른 사람으로 넘어갔을 수 있어요.",
        actions: [{ label: "이동", onClick: () => seekToFrame(Math.max(0, frame - 5)) }],
      }),
    })),
  ].sort((first, second) => first.frame - second.frame);
  elements.problemsCount.textContent = problemItems.length ? `(${problemItems.length})` : "";
  elements.problemsList.replaceChildren(
    ...(problemItems.length
      ? problemItems.map(({ item }) => item)
      : [makeEmptyItem(state.plan?.boxes ? "없어요." : "추적하면 여기에 표시돼요.")]),
  );
}

function renderResults() {
  elements.results.hidden = state.results.length === 0;
  elements.resultsList.replaceChildren(
    ...state.results.map((result) =>
      makeListItem({
        dotColor: colors.crop,
        text: result.name,
        title: result.path,
        actions: [
          { label: "보기", onClick: () => window.open(result.url, "_blank") },
          {
            label: "Finder",
            onClick: () => requestJson("POST", "/api/reveal", { path: result.path }).catch(showError),
          },
        ],
      }),
    ),
  );
}

function estimateTrackingSeconds(frameCount) {
  const settings = state.project.settings;
  const speed =
    settings.tracker === "sam2"
      ? TRACKING_SPEED_BY_IMGSZ[settings.samImgsz] ?? 5
      : YOLO_TRACKING_SPEED;
  return frameCount / speed;
}

function renderStatus() {
  const plan = state.plan;
  const hasAnchors = state.project?.anchors.length > 0;
  const running = isJobRunning();
  const status = elements.statusLine;
  status.classList.remove("warning");

  elements.trackButton.disabled = running || !hasAnchors || !plan?.needsTracking;
  elements.renderButton.disabled = running || !plan?.windows || plan?.needsTracking;
  elements.trackButton.textContent = hasAnchors && !plan?.needsTracking ? "추적 완료" : "추적하기";
  elements.previewEmpty.hidden = Boolean(plan?.windows);
  elements.viewerHint.hidden = hasAnchors;

  if (!hasAnchors) {
    status.textContent = "영상에서 따라갈 사람을 클릭하세요.";
  } else if (plan?.needsTracking) {
    const seconds = frameToSeconds(plan.untrackedFrames);
    const estimate = formatDuration(estimateTrackingSeconds(plan.untrackedFrames));
    status.textContent = `추적할 분량 ${formatDuration(seconds)} (예상 약 ${estimate})`;
  } else if (countProblems() > 0) {
    status.textContent = `확인이 필요한 시점 ${countProblems()}곳. 아래 목록에서 확인하세요.`;
    status.classList.add("warning");
  } else {
    status.textContent = "추적 완료. 미리보기를 보고 직캠을 만드세요.";
  }
}

function renderHideButton() {
  const isMarking = state.pendingHideStart !== null;
  elements.hideButton.textContent = isMarking ? "숨김 끝 [H]" : "숨김 시작 [H]";
  elements.hideButton.classList.toggle("active", isMarking);
}

// ---------------------------------------------------------------------------
// 그리기: 영상 위 박스, 직캠 미리보기, 타임라인
// ---------------------------------------------------------------------------

function resizeCanvasToElement(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio);
  const height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    return true;
  }
  return false;
}

// 영상이 viewer 안에서 실제로 그려지는 영역 (object-fit: contain)
function videoContentRect() {
  const canvas = elements.overlay;
  const videoAspect = state.session.width / state.session.height;
  const canvasAspect = canvas.width / canvas.height;
  let width = canvas.width;
  let height = canvas.height;
  if (canvasAspect > videoAspect) {
    width = height * videoAspect;
  } else {
    height = width / videoAspect;
  }
  return {
    left: (canvas.width - width) / 2,
    top: (canvas.height - height) / 2,
    scale: width / state.session.width,
  };
}

function frameState(frame) {
  return state.plan?.states?.[frame] ?? "n";
}

function drawOverlay(frame) {
  const canvas = elements.overlay;
  resizeCanvasToElement(canvas);
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  const rect = videoContentRect();
  const ratio = window.devicePixelRatio || 1;
  const toCanvas = (box) => [
    rect.left + box[0] * rect.scale,
    rect.top + box[1] * rect.scale,
    (box[2] - box[0]) * rect.scale,
    (box[3] - box[1]) * rect.scale,
  ];

  const plan = state.plan;
  const currentState = frameState(frame);
  if (currentState === "x") {
    context.fillStyle = "rgba(0, 0, 0, 0.55)";
    context.fillRect(0, 0, canvas.width, canvas.height);
    drawLabel(context, "작업 구간 밖이에요", canvas.width / 2, canvas.height / 2, "#ffffff", true);
  }

  if (plan?.windows && currentState !== "x") {
    const [left, top] = plan.windows[frame];
    context.strokeStyle = colors.crop;
    context.lineWidth = 2 * ratio;
    context.strokeRect(
      ...toCanvas([left, top, left + plan.crop.width, top + plan.crop.height]),
    );
  }

  if (plan?.boxes && currentState !== "x" && currentState !== "n") {
    const isDetected = currentState === "d";
    context.strokeStyle = isDetected ? colors.detected : colors.lost;
    context.lineWidth = 3 * ratio;
    context.setLineDash(isDetected ? [] : [8 * ratio, 6 * ratio]);
    context.strokeRect(...toCanvas(plan.boxes[frame]));
    context.setLineDash([]);
  }

  const anchor = state.project.anchors.find((item) => item.frame === frame);
  if (anchor) {
    const [x, y, width, height] = toCanvas(anchor.box);
    context.strokeStyle = colors.anchor;
    context.lineWidth = 4 * ratio;
    context.strokeRect(x, y, width, height);
    drawLabel(context, "지정", x, y - 6 * ratio, colors.anchor);
  }

  if (state.drag?.isDragging) {
    const { start, end } = state.drag;
    context.strokeStyle = colors.anchor;
    context.lineWidth = 2 * ratio;
    context.setLineDash([6 * ratio, 4 * ratio]);
    context.strokeRect(
      ...toCanvas([
        Math.min(start.x, end.x),
        Math.min(start.y, end.y),
        Math.max(start.x, end.x),
        Math.max(start.y, end.y),
      ]),
    );
    context.setLineDash([]);
  }

  if (state.pendingHideStart !== null) {
    drawLabel(
      context,
      `숨김 표시 중: ${formatFrameTime(state.pendingHideStart)}부터`,
      16 * ratio,
      30 * ratio,
      colors.jump,
    );
  }
}

function drawLabel(context, text, x, y, color, isCentered = false) {
  const ratio = window.devicePixelRatio || 1;
  context.font = `600 ${13 * ratio}px -apple-system, sans-serif`;
  const width = context.measureText(text).width + 12 * ratio;
  const height = 20 * ratio;
  const left = isCentered ? x - width / 2 : x;
  context.fillStyle = "rgba(0, 0, 0, 0.75)";
  context.fillRect(left, y - height + 4 * ratio, width, height);
  context.fillStyle = color;
  context.fillText(text, left + 6 * ratio, y - 2 * ratio);
}

function drawPreview(frame) {
  const plan = state.plan;
  const canvas = elements.preview;
  if (!plan?.windows || frameState(frame) === "x") {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  const wrap = canvas.parentElement;
  const ratio = window.devicePixelRatio || 1;
  const cropAspect = plan.crop.width / plan.crop.height;
  let width = wrap.clientWidth;
  let height = width / cropAspect;
  if (height > wrap.clientHeight) {
    height = wrap.clientHeight;
    width = height * cropAspect;
  }
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
  }
  const [left, top] = plan.windows[frame];
  const context = canvas.getContext("2d");
  context.drawImage(
    elements.video,
    left,
    top,
    plan.crop.width,
    plan.crop.height,
    0,
    0,
    canvas.width,
    canvas.height,
  );
}

const TIMELINE = { markerTop: 2, markerHeight: 12, trackTop: 16, trackHeight: 26 };

function frameToTimelineX(frame, width) {
  return (frame / state.session.frameCount) * width;
}

function buildTimelineBase(width, height) {
  const ratio = window.devicePixelRatio || 1;
  const base = document.createElement("canvas");
  base.width = width;
  base.height = height;
  const context = base.getContext("2d");
  const states = state.plan?.states ?? "";
  const frameCount = state.session.frameCount;
  const trackTop = TIMELINE.trackTop * ratio;
  const trackHeight = TIMELINE.trackHeight * ratio;

  for (let x = 0; x < width; x += 1) {
    const firstFrame = Math.floor((x / width) * frameCount);
    const lastFrame = Math.max(firstFrame + 1, Math.floor(((x + 1) / width) * frameCount));
    let bestState = "x";
    for (let frame = firstFrame; frame < lastFrame && frame < states.length; frame += 1) {
      const frameStateChar = states[frame];
      if (STATE_PRIORITY[frameStateChar] > STATE_PRIORITY[bestState]) {
        bestState = frameStateChar;
      }
    }
    context.fillStyle = STATE_COLORS[bestState];
    context.fillRect(x, trackTop, 1, trackHeight);
  }

  for (const jumpFrame of state.plan?.problems?.jumps ?? []) {
    const x = frameToTimelineX(jumpFrame, width);
    context.fillStyle = colors.jump;
    context.fillRect(x - ratio, TIMELINE.markerTop * ratio, 3 * ratio, TIMELINE.markerHeight * ratio);
  }
  for (const anchor of state.project.anchors) {
    const x = frameToTimelineX(anchor.frame, width);
    context.fillStyle = colors.anchor;
    context.beginPath();
    context.moveTo(x - 6 * ratio, TIMELINE.markerTop * ratio);
    context.lineTo(x + 6 * ratio, TIMELINE.markerTop * ratio);
    context.lineTo(x, (TIMELINE.markerTop + TIMELINE.markerHeight) * ratio);
    context.closePath();
    context.fill();
    context.fillRect(x - ratio / 2, trackTop, ratio, trackHeight);
  }
  const { start, end } = state.project.range;
  context.fillStyle = "#ffffff";
  for (const boundary of [start, end]) {
    if (boundary > 0 && boundary < frameCount) {
      context.fillRect(frameToTimelineX(boundary, width) - ratio, trackTop - 3 * ratio, 2 * ratio, trackHeight + 6 * ratio);
    }
  }
  return base;
}

function drawTimeline(frame) {
  const canvas = elements.timeline;
  const wasResized = resizeCanvasToElement(canvas);
  if (wasResized || !state.timelineBase) {
    state.timelineBase = buildTimelineBase(canvas.width, canvas.height);
  }
  const ratio = window.devicePixelRatio || 1;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(state.timelineBase, 0, 0);

  if (state.pendingHideStart !== null) {
    const startX = frameToTimelineX(Math.min(state.pendingHideStart, frame), canvas.width);
    const endX = frameToTimelineX(Math.max(state.pendingHideStart, frame), canvas.width);
    context.fillStyle = "rgba(255, 159, 26, 0.45)";
    context.fillRect(startX, TIMELINE.trackTop * ratio, Math.max(2, endX - startX), TIMELINE.trackHeight * ratio);
  }

  const x = frameToTimelineX(frame + 0.5, canvas.width);
  context.fillStyle = colors.playhead;
  context.fillRect(x - ratio, 0, 2 * ratio, canvas.height);
}

function updateTimeDisplay(frame) {
  const duration = frameToSeconds(state.session.frameCount);
  elements.timeDisplay.textContent = `${formatClock(frameToSeconds(frame))} / ${formatClock(duration)} · ${frame}프레임`;
}

function drawLoop() {
  if (state.session && !state.showPicker) {
    const frame = currentFrame();
    const isPlaying = !elements.video.paused;
    if (frame !== state.drawnFrame || state.needsRedraw || isPlaying) {
      drawOverlay(frame);
      drawPreview(frame);
      drawTimeline(frame);
      updateTimeDisplay(frame);
      state.drawnFrame = frame;
      state.needsRedraw = false;
    }
  }
  requestAnimationFrame(drawLoop);
}

// ---------------------------------------------------------------------------
// 화면 조작: 대상 클릭/드래그, 타임라인, 키보드
// ---------------------------------------------------------------------------

function overlayPointToVideo(event) {
  const ratio = window.devicePixelRatio || 1;
  const bounds = elements.overlay.getBoundingClientRect();
  const rect = videoContentRect();
  return {
    x: ((event.clientX - bounds.left) * ratio - rect.left) / rect.scale,
    y: ((event.clientY - bounds.top) * ratio - rect.top) / rect.scale,
  };
}

function isInsideVideo(point) {
  return (
    point.x >= 0 && point.y >= 0 && point.x <= state.session.width && point.y <= state.session.height
  );
}

function captureCurrentFrame() {
  const canvas = document.createElement("canvas");
  canvas.width = state.session.width;
  canvas.height = state.session.height;
  canvas.getContext("2d").drawImage(elements.video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.92);
}

async function pausedOnExactFrame() {
  const video = elements.video;
  video.pause();
  const frame = currentFrame();
  seekToFrame(frame);
  await waitForSeek();
  return frame;
}

async function pickPersonAt(point) {
  if (state.isPicking) return;
  state.isPicking = true;
  elements.viewer.classList.add("busy");
  try {
    const frame = await pausedOnExactFrame();
    showToast("사람을 찾는 중…", { duration: 10000 });
    const { box } = await requestJson("POST", "/api/pick", {
      image: captureCurrentFrame(),
      x: point.x,
      y: point.y,
    });
    await addAnchor(frame, box);
  } catch (error) {
    showError(error);
  } finally {
    state.isPicking = false;
    elements.viewer.classList.remove("busy");
  }
}

async function useDrawnBox(start, end) {
  const clampX = (value) => Math.max(0, Math.min(state.session.width, value));
  const clampY = (value) => Math.max(0, Math.min(state.session.height, value));
  const box = [
    clampX(Math.min(start.x, end.x)),
    clampY(Math.min(start.y, end.y)),
    clampX(Math.max(start.x, end.x)),
    clampY(Math.max(start.y, end.y)),
  ];
  if (box[2] - box[0] < 10 || box[3] - box[1] < 10) return;
  try {
    const frame = await pausedOnExactFrame();
    await addAnchor(frame, box);
  } catch (error) {
    showError(error);
  }
}

function bindViewerEvents() {
  const overlay = elements.overlay;

  overlay.addEventListener("pointerdown", (event) => {
    if (!state.session || event.button !== 0) return;
    const point = overlayPointToVideo(event);
    if (!isInsideVideo(point)) return;
    elements.video.pause();
    overlay.setPointerCapture(event.pointerId);
    state.drag = { start: point, end: point, isDragging: false };
  });

  overlay.addEventListener("pointermove", (event) => {
    if (!state.drag) return;
    state.drag.end = overlayPointToVideo(event);
    const distance = Math.hypot(
      state.drag.end.x - state.drag.start.x,
      state.drag.end.y - state.drag.start.y,
    );
    const ratio = window.devicePixelRatio || 1;
    if (distance * videoContentRect().scale > 8 * ratio) {
      state.drag.isDragging = true;
    }
    state.needsRedraw = true;
  });

  overlay.addEventListener("pointerup", (event) => {
    if (!state.drag) return;
    const drag = state.drag;
    state.drag = null;
    state.needsRedraw = true;
    overlay.releasePointerCapture(event.pointerId);
    if (drag.isDragging) {
      useDrawnBox(drag.start, drag.end);
    } else {
      pickPersonAt(drag.start);
    }
  });
}

function bindTimelineEvents() {
  const timeline = elements.timeline;
  const seekFromEvent = (event) => {
    const bounds = timeline.getBoundingClientRect();
    const fraction = (event.clientX - bounds.left) / bounds.width;
    seekToFrame(Math.floor(fraction * state.session.frameCount));
  };

  timeline.addEventListener("pointerdown", (event) => {
    if (!state.session) return;
    elements.video.pause();
    state.isScrubbing = true;
    timeline.setPointerCapture(event.pointerId);
    seekFromEvent(event);
  });
  timeline.addEventListener("pointermove", (event) => {
    if (state.isScrubbing) {
      seekFromEvent(event);
    }
  });
  timeline.addEventListener("pointerup", (event) => {
    state.isScrubbing = false;
    timeline.releasePointerCapture(event.pointerId);
  });
}

function stepFrames(step) {
  if (!state.session) return;
  elements.video.pause();
  const frameStep = step.endsWith("s") ? parseInt(step, 10) * state.session.fps : parseInt(step, 10);
  seekToFrame(currentFrame() + frameStep);
}

function togglePlay() {
  const video = elements.video;
  if (video.paused) {
    video.play();
  } else {
    video.pause();
  }
}

function bindKeyboard() {
  document.addEventListener("keydown", (event) => {
    if (!state.session || state.showPicker) return;
    if (event.target.matches("input, select, textarea")) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;

    const key = event.key.toLowerCase();
    if (event.key === " ") {
      togglePlay();
    } else if (event.key === "ArrowLeft") {
      stepFrames(event.shiftKey ? "-1s" : "-1f");
    } else if (event.key === "ArrowRight") {
      stepFrames(event.shiftKey ? "1s" : "1f");
    } else if (key === "i") {
      setRangeStart().catch(showError);
    } else if (key === "o") {
      setRangeEnd().catch(showError);
    } else if (key === "h") {
      toggleHideMark().catch(showError);
    } else if (event.key === "Escape" && state.pendingHideStart !== null) {
      state.pendingHideStart = null;
      renderHideButton();
      state.needsRedraw = true;
    } else {
      return;
    }
    event.preventDefault();
  });
}

function bindControls() {
  elements.chooseFileButton.addEventListener("click", async () => {
    try {
      const { path } = await requestJson("POST", "/api/choose-file");
      await openVideo(path);
    } catch (error) {
      showError(error);
    }
  });
  elements.pathForm.addEventListener("submit", (event) => {
    event.preventDefault();
    openVideo(elements.pathInput.value.trim().replace(/^['"]|['"]$/g, ""));
  });
  elements.openOtherButton.addEventListener("click", () => showPicker(true));
  elements.cancelButton.addEventListener("click", cancelJob);
  elements.playButton.addEventListener("click", togglePlay);
  for (const button of document.querySelectorAll("[data-step]")) {
    button.addEventListener("click", () => stepFrames(button.dataset.step));
  }
  elements.rangeStartButton.addEventListener("click", () => setRangeStart().catch(showError));
  elements.rangeEndButton.addEventListener("click", () => setRangeEnd().catch(showError));
  elements.hideButton.addEventListener("click", () => toggleHideMark().catch(showError));
  elements.trackButton.addEventListener("click", startTracking);
  elements.renderButton.addEventListener("click", startRender);

  const video = elements.video;
  video.addEventListener("play", () => {
    elements.playButton.textContent = "❚❚";
  });
  video.addEventListener("pause", () => {
    elements.playButton.textContent = "▶︎";
  });
  video.addEventListener("seeked", () => {
    state.needsRedraw = true;
  });
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const onVideoFrame = () => {
      state.needsRedraw = true;
      video.requestVideoFrameCallback(onVideoFrame);
    };
    video.requestVideoFrameCallback(onVideoFrame);
  }
  window.addEventListener("resize", () => {
    state.timelineBase = null;
    state.needsRedraw = true;
  });

  bindSettingInput(elements.settingAspect, "aspect", String);
  bindSettingInput(elements.settingZoom, "zoom", Number, { isSlider: true });
  bindSettingInput(elements.settingSmooth, "smooth", Number, { isSlider: true });
  bindSettingInput(elements.settingTracker, "tracker", String);
  bindSettingInput(elements.settingImgsz, "samImgsz", Number);
  bindSettingInput(elements.settingOutputHeight, "outputHeight", (value) =>
    value ? Number(value) : null,
  );
}

// ---------------------------------------------------------------------------
// 시작
// ---------------------------------------------------------------------------

async function initialize() {
  bindControls();
  bindViewerEvents();
  bindTimelineEvents();
  bindKeyboard();
  requestAnimationFrame(drawLoop);

  try {
    const { job } = await requestJson("GET", "/api/job");
    if (job?.status === "running") {
      handleJobStarted(job);
    }
    await loadSession();
  } catch (error) {
    showError(error);
  }
}

initialize();
