"use strict";

const STATUS_LABELS = {
  idle: "空闲",
  busy: "占用",
  residual: "残留",
  unknown: "未知",
  offline: "离线",
  error: "异常",
  online: "在线",
  degraded: "部分异常",
  running: "运行中",
  queued: "排队中",
  finished: "已完成",
  failed: "失败",
  cancelled: "已取消",
  cancel_requested: "取消中",
};
const PRIORITY_LABELS = { urgent: "紧急", high: "高", normal: "普通", low: "低" };

const COLLECTION_ERROR_LABELS = {
  telemetry_stale: "GPU 采样延迟",
  telemetry_unavailable: "GPU 遥测不可用",
  gpu_query_timeout: "GPU 查询超时",
  gpu_query_failed: "GPU 查询失败",
  gpu_device_unavailable: "GPU 设备不可用",
  gpu_cuda_unavailable: "CUDA 初始化失败",
  collection_failed: "遥测采集失败",
  connection_failed: "SSH 连接失败",
  collection_timeout: "遥测采集超时",
  collection_error: "遥测采集异常",
};

function serverProblem(server) {
  const delayed = server.error_code === "telemetry_stale";
  const lastGood = server.last_seen
    ? `，显示上次成功数据（${formatDate(server.last_seen)}）`
    : "，暂无可用的成功采样";
  if (delayed) {
    return {
      tone: "warning",
      inline: `GPU 采样延迟：正在等待新的采样结果${lastGood}`,
      overview: `${server.label} GPU 采样延迟${lastGood}`,
    };
  }
  if (server.error) {
    const label = COLLECTION_ERROR_LABELS[server.error_code] || "服务器异常";
    const cached = server.stale && server.last_seen
      ? `；显示上次成功数据（${formatDate(server.last_seen)}）`
      : "";
    return {
      tone: "error",
      inline: `${label}：${server.error}${cached}`,
      overview: `${server.label} ${label}：${server.error}${cached}`,
    };
  }
  if (server.status === "offline") {
    const lastSeen = server.last_seen
      ? `，最后连接 ${formatDate(server.last_seen)}`
      : "，暂无成功连接记录";
    return {
      tone: "error",
      inline: `服务器离线${lastSeen}`,
      overview: `${server.label} 已离线${lastSeen}`,
    };
  }
  const cardProblems = server.gpus
    .filter((gpu) => gpu.error || gpu.error_code)
    .map((gpu) => {
      const delayed = gpu.error_code === "telemetry_stale";
      const state = delayed ? "延迟" : "异常";
      const label = `GPU ${gpu.index} ${state}`;
      return { label, detail: gpu.error ? `${label}：${gpu.error}` : label, delayed };
    });
  if (cardProblems.length) {
    return {
      tone: cardProblems.every((problem) => problem.delayed) ? "warning" : "error",
      inline: cardProblems.map((problem) => problem.detail).join("；"),
      overview: `${server.label} ${cardProblems.map((problem) => problem.label).join("；")}`,
    };
  }
  if (server.status === "degraded") {
    return {
      tone: "error",
      inline: "服务器状态异常：部分 GPU 遥测不可用",
      overview: `${server.label} 状态异常，部分 GPU 遥测不可用`,
    };
  }
  return null;
}

const CANCELLABLE_STATES = new Set(["queued", "leased", "starting", "running"]);
const DETAIL_POLLING_STATES = new Set([
  "queued",
  "leased",
  "starting",
  "running",
  "cancel_requested",
]);
const HISTORY_PAGE_SIZE = 50;
// Below this width the job panel sits under the list; styles.css uses the same value.
const STACKED_LAYOUT = "(max-width: 1200px)";
const NEXT_ACTION_LABELS = {
  wait: "继续等待",
  adjust_schedule: "调整调度设置",
  resubmit: "修正后重新提交",
  start_worker: "启动 Worker",
  free_disk_space: "先释放磁盘空间",
  check_output_directory: "检查输出目录、挂载和写入权限",
  adjust_resources: "调整资源请求",
  inspect_gpu_status: "检查 GPU 状态",
  inspect_logs: "查看作业日志",
  read_result: "读取并检查作业结果",
  verify_result: "核对结果位置、内容和修改时间",
  review_gpu_memory: "核对显存占用与训练配置",
  check_disk_space: "检查可用磁盘空间",
  check_quota: "检查存储配额",
  check_file_paths: "核对文件和目录路径",
  check_permissions: "检查访问权限",
  check_environment: "检查运行环境和依赖",
  retry: "重试",
};
const FAILURE_LABELS = {
  python_exception: "Python 异常",
  cuda_out_of_memory: "CUDA 显存不足",
  disk_full: "磁盘已满",
  quota_exceeded: "存储配额用尽",
  file_not_found: "找不到文件或路径",
  permission_denied: "权限不足",
  module_not_found: "缺少 Python 模块",
  launch_failed: "启动失败",
  supervisor_lost: "监督进程退出，未收到执行结果",
};
const QUEUE_REASONS = {
  not_before: "未到计划时间",
  deadline: "超过截止时间限制",
  host_mismatch: "服务器不匹配",
  insufficient_output_space: "输出盘空间不足",
  output_disk_unavailable: "输出目录不可用",
  awaiting_confirmation: "等待采样确认",
  gpu_occupied: "GPUOps 作业占用",
  external_process: "外部进程占用",
  gpu_not_idle: "GPU 未空闲",
  insufficient_free_memory: "可用显存不足",
  insufficient_total_memory: "显存总量不足",
  insufficient_gpu_count: "GPU 数量不足",
  gpu_job_limit_reached: "共享作业数达上限",
  cuda_unavailable: "CUDA 未就绪",
  lease_conflict: "分配冲突",
  gpu_status_unavailable: "缺少有效 GPU 采样",
  gpu_not_found: "未检测到指定 GPU",
};

const state = {
  selectedJobId: null,
  selectedJobServer: null,
  selectedFrom: null,
  running: null,
  runningOpen: true,
  runningExpanded: false,
  renderKeys: {},
  selectedJobAutoRefresh: false,
  polls: {},
  snapshot: null,
  processEtas: new Map(),
  detailRequestId: 0,
  pendingDetailJobId: null,
  cancellingJobIds: new Set(),
  cancellationErrors: new Map(),
  queueMode: "active",
  activeQueue: null,
  historyPage: null,
  historyPages: new Map(),
  historyProject: "",
  historyCursor: null,
  historyPreviousCursors: [],
  historyRequestId: 0,
  historyLoading: false,
  recap: null,
  recapSince: "24h",
  recapShown: null,
  recapCache: new Map(),
  recapPending: new Map(),
  recapRequestId: 0,
  recapBatches: new Map(),
  recapExpanded: new Set(),
  recapMethodOpen: false,
  view: "overview",
  scroll: {},
};

const byId = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function setConnection(status, label) {
  const container = byId("connection-state");
  container.dataset.status = status;
  byId("connection-label").textContent = label;
}

const DATE_TIME = new Intl.DateTimeFormat("zh-CN", {
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});

function formatDate(value) {
  if (!value) return "-";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : DATE_TIME.format(date);
}

function formatMinute(value) {
  const text = formatDate(value);
  return /\d:\d\d:\d\d$/.test(text) ? text.slice(0, -3) : text;
}

// Sampling times are nearly always from today; the date appears only when it is not.
function formatClock(value) {
  const text = formatDate(value);
  const [today] = formatDate(Date.now()).split(" ");
  return text.startsWith(`${today} `) ? text.slice(today.length + 1) : text;
}

const HOURS = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

function formatHours(value) {
  return HOURS.format(value || 0);
}

function formatDuration(totalSeconds) {
  if (!Number.isFinite(totalSeconds)) return "-";
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (days) return `${days}天 ${hours}小时`;
  if (hours) return `${hours}小时 ${minutes}分`;
  return `${minutes}分`;
}

function formatMemory(used, total) {
  const usedGiB = Number.isFinite(used) ? (used / 1024).toFixed(1) : "-";
  const totalGiB = Number.isFinite(total) ? (total / 1024).toFixed(0) : "-";
  return `${usedGiB} / ${totalGiB} GB`;
}

function formatMiB(value) {
  return Number.isFinite(value) ? `${value.toLocaleString("en-US")} MiB` : "? MiB";
}

function placementMode(item) {
  if (item.exclusive === undefined) return null;
  return item.exclusive
    ? `独占${item.memory_mib ? ` · 每卡 ${formatMiB(item.memory_mib)}` : ""}`
    : `共享 · 每卡 ${formatMiB(item.memory_mib)}`;
}

// Polling returns mostly unchanged data. Skipping identical renders keeps hover
// tooltips, text selection, keyboard focus and log scrolling intact.
function changed(area, value) {
  const key = JSON.stringify(value);
  if (state.renderKeys[area] === key) return false;
  state.renderKeys[area] = key;
  return true;
}

function forget(area) {
  delete state.renderKeys[area];
}

// A redraw replaces the focused control; hand focus to its successor.
function replaceKeepingFocus(container, nodes) {
  const active = document.activeElement;
  const key = active?.dataset?.focusKey;
  const inside = key && container.contains(active);
  container.replaceChildren(...nodes);
  if (!inside) return;
  focusByKey(container, key);
}

function focusByKey(container, key) {
  Array.from(container.querySelectorAll("[data-focus-key]"))
    .find((node) => node.dataset.focusKey === key)?.focus({ preventScroll: true });
}

// "outdated" also dims what is on screen, because it answers an earlier question.
function setBusy(node, busy, outdated = false) {
  node.setAttribute("aria-busy", String(busy));
  node.classList.toggle("is-outdated", busy && outdated);
}

function statusPill(status) {
  return element("span", `status-pill status-${status}`, STATUS_LABELS[status] || status);
}

function valueCell(label, value, className) {
  const empty = value === undefined || value === null || value === "-";
  const cell = element("td", `${className || ""}${empty ? " empty-value" : ""}`.trim());
  cell.dataset.label = label;
  if (value instanceof Node) cell.appendChild(value);
  else cell.textContent = value ?? "-";
  return cell;
}

function meterTrack(ratio) {
  const track = element("span", "meter-track");
  const fill = element("span", "meter-fill");
  fill.style.width = `${Math.round(Math.min(1, Math.max(0, ratio)) * 100)}%`;
  track.appendChild(fill);
  return track;
}

// Text over a thin bar; without a usable ratio only the text is shown.
function meter(text, ratio, { warnAt = Infinity } = {}) {
  if (!Number.isFinite(ratio)) return text;
  const wrap = element("div", `meter${ratio >= warnAt ? " is-high" : ""}`);
  wrap.appendChild(element("span", "meter-value", text));
  wrap.appendChild(meterTrack(ratio));
  return wrap;
}

function renderSummary(summary) {
  ["idle", "busy", "residual", "unknown", "offline", "total"].forEach((key) => {
    const node = byId(`summary-${key}`);
    node.textContent = summary?.[key] ?? "-";
    node.dataset.zero = String(!summary?.[key]);
  });
}

function memoryRatio(gpu) {
  return Number.isFinite(gpu.memory_used_mib) && gpu.memory_total_mib > 0
    ? gpu.memory_used_mib / gpu.memory_total_mib : NaN;
}

// The whole fleet at a glance: one cell per card, leading to its row below.
function renderFleetServer(server) {
  const button = element("button", "fleet-server");
  button.type = "button";
  button.dataset.focusKey = `fleet:${server.id}`;
  button.appendChild(element("span", "fleet-name", server.label));
  const cells = element("span", "fleet-cells");
  const counts = new Map();
  server.gpus.forEach((gpu) => {
    const label = STATUS_LABELS[gpu.status] || gpu.status;
    counts.set(label, (counts.get(label) || 0) + 1);
    const reserved = gpu.capacity?.jobs?.length || (gpu.hold && gpu.hold.status !== "failed");
    const cell = element("span", `fleet-cell gpu-${gpu.status}${reserved ? " is-reserved" : ""}`);
    cell.dataset.gpu = gpu.index;
    cell.title = [
      `GPU ${gpu.index}`,
      label + (gpu.status === "idle" && reserved ? "，已有预留" : ""),
      Number.isFinite(memoryRatio(gpu)) && formatMemory(gpu.memory_used_mib, gpu.memory_total_mib),
      Number.isFinite(gpu.utilization_percent) && `利用率 ${gpu.utilization_percent}%`,
    ].filter(Boolean).join(" · ");
    if (gpu.status !== "idle" && Number.isFinite(memoryRatio(gpu))) {
      const fill = element("span", "fleet-fill");
      fill.style.height = `${Math.round(Math.min(1, memoryRatio(gpu)) * 100)}%`;
      cell.appendChild(fill);
    }
    cells.appendChild(cell);
  });
  button.appendChild(cells);
  button.setAttribute("aria-label", `跳到 ${server.label}，${
    Array.from(counts, ([label, count]) => `${label} ${count}`).join("，") || "暂无 GPU 数据"}`);
  button.addEventListener("click", (event) => {
    showGpu(server.id, event.target?.closest?.(".fleet-cell")?.dataset.gpu);
  });
  return button;
}

// Without a card index, or once that card is gone, this leads to its server.
function showGpu(serverId, index) {
  const section = Array.from(byId("server-list").children)
    .find((child) => child.dataset.serverId === serverId);
  const row = index !== undefined && section?.querySelector(`[data-gpu="${index}"]`);
  if (row) {
    document.querySelectorAll(".gpu-row.is-target")
      .forEach((other) => other.classList.remove("is-target"));
    row.classList.add("is-target");
    row.focus({ preventScroll: true });
  }
  (row || section)?.scrollIntoView({ block: row ? "center" : "start" });
}

function renderProcesses(gpu) {
  const error = gpu.error
    ? `${COLLECTION_ERROR_LABELS[gpu.error_code] || "GPU 异常"}：${gpu.error}`
    : null;
  if (!gpu.processes?.length) {
    return {
      user: "-",
      pid: "-",
      command: error || "-",
      elapsed: "-",
      eta: "-",
    };
  }
  return {
    user: processStack(gpu.processes, (process) => process.user || "unknown"),
    pid: processStack(gpu.processes, (process) => (Number.isFinite(process.gpu_memory_mib)
      ? `${process.pid ?? "-"} · ${(process.gpu_memory_mib / 1024).toFixed(1)}G`
      : process.pid ?? "-")),
    command: error || processStack(
      gpu.processes,
      (process) => process.command || "unknown",
      (process) => process.command || "unknown",
    ),
    elapsed: processStack(gpu.processes, (process) => formatDuration(process.elapsed_seconds)),
    eta: processStack(gpu.processes, formatProcessEta, processEtaDetails),
  };
}

function formatProcessEta(process) {
  const eta = process.eta;
  if (!eta?.end_at || new Date(eta.end_at).getTime() <= Date.now()) {
    const progress = structuredProgress(eta);
    return progress && progress.current === progress.total ? "阶段已完成" : "-";
  }
  const prefix = eta.source_kind === "submitted" ? "提交时估计 "
    : eta.scope === "phase" ? "阶段约 " : "约 ";
  return prefix + formatDate(eta.end_at).slice(0, -3);
}

function structuredProgress(eta) {
  const progress = eta?.progress;
  if (eta?.format !== "gpuops_progress" || !progress
      || typeof progress.phase !== "string" || !progress.phase
      || !Number.isInteger(progress.current) || progress.current < 0
      || (progress.total !== null && (!Number.isInteger(progress.total)
        || progress.total <= 0 || progress.current > progress.total))) {
    return null;
  }
  return progress;
}

function formatStructuredProgress(eta) {
  const progress = structuredProgress(eta);
  if (!progress) return null;
  if (progress.total === null) return `${progress.phase} · ${progress.current}/总量未知`;
  const detail = progress.current === progress.total
    ? "阶段已完成" : `${Math.floor((progress.current / progress.total) * 100)}%`;
  return `${progress.phase} · ${progress.current}/${progress.total}（${detail}）`;
}

function processEtaDetails(process) {
  const eta = process.eta;
  return [
    eta?.basis,
    eta?.reason,
    eta?.source && `日志：${eta.source}`,
    eta?.observed_at && `进度更新：${formatDate(eta.observed_at)}`,
    eta?.sampled_at && `日志采样：${formatDate(eta.sampled_at)}`,
  ].filter(Boolean).join("\n") || "未找到足够的日志进度";
}

function processStack(processes, valueFor, titleFor) {
  const stack = element("div", "process-stack");
  processes.forEach((process) => {
    const line = element("span", "process-line", valueFor(process));
    if (titleFor) line.title = titleFor(process);
    stack.appendChild(line);
  });
  return stack;
}

const HOLD_STATES = {
  armed: ["已设置", "取消设置"],
  pending: ["申请中", "取消占卡"],
  holding: ["占卡中", "提前释放"],
  releasing: ["释放中"],
  failed: ["占卡失败", "清除"],
};

function renderHold(server, gpu, stack) {
  const { hold } = gpu;
  const [label, release] = HOLD_STATES[hold?.status] || [];
  const current = server && !server.stale && server.status !== "offline" && !server.error;
  const line = element("div", "hold-line");
  if (hold) {
    const size = hold.memory_mib < 1024
      ? `${hold.memory_mib}M` : `${Number((hold.memory_mib / 1024).toFixed(2))}G`;
    const badge = element("span", "hold-state", `${label || "占卡状态未知"} · ${size}`);
    badge.title = `${formatMiB(hold.memory_mib)} · ${hold.minutes} 分钟`;
    line.appendChild(badge);
    stack.appendChild(line);
    if (hold.expires_at) {
      stack.appendChild(element("small", "hold-expiry", `${formatDate(hold.expires_at)} 到期`));
    } else if (hold.status === "armed") {
      stack.appendChild(element("small", "hold-expiry", `结束后占卡 ${hold.minutes} 分钟`));
    }
    if (hold.message) {
      stack.appendChild(element("small", "hold-message", hold.message));
    }
  }
  if (!current) return;
  let action = release;
  if (!hold && gpu.uuid && !gpu.error && !gpu.error_code && gpu.memory_total_mib > 0
      && !["unknown", "offline"].includes(gpu.status)) {
    if (gpu.hold_allowed === "now" && gpu.status === "idle") action = "占卡";
    if (gpu.hold_allowed === "after" && gpu.after_run_id) action = "结束后占卡";
  }
  if (!action) return;
  const button = element("button", "hold-button", action);
  button.type = "button";
  button.dataset.focusKey = `hold:${server.id}:${gpu.index}`;
  button.setAttribute("aria-label", `${server.label} GPU ${gpu.index} ${action}`);
  button.addEventListener("click", () => openHoldDialog(server, gpu, action));
  line.appendChild(button);
  if (!hold) stack.appendChild(line);
}

function openHoldDialog(server, gpu, action) {
  const dialog = byId("hold-dialog");
  const fields = byId("hold-fields");
  const memory = byId("hold-memory");
  const minutes = byId("hold-minutes");
  const error = byId("hold-error");
  const submit = byId("hold-submit");
  const back = byId("hold-back");
  const { hold, after_run_id: after } = gpu;
  const limit = gpu.memory_total_mib - (after ? 0 : gpu.memory_used_mib);
  byId("hold-target").textContent = `${server.label} · GPU ${gpu.index}`;
  byId("hold-title").textContent = hold ? action : "临时占卡";
  fields.hidden = fields.disabled = Boolean(hold);
  error.textContent = "";
  if (hold) {
    byId("hold-description").textContent = {
      armed: "撤销作业结束后的占卡设置，当前训练会继续运行。",
      pending: "取消这次显存申请。",
      holding: `立即释放该卡的 ${formatMiB(hold.memory_mib)} 临时显存占用。`,
      failed: "清除本次占卡失败提示。",
    }[hold.status];
  } else {
    byId("hold-description").textContent = after
      ? `作业 ${after} 结束且此卡空闲后再申请显存，等待期间不计时。`
      : "立即在这张空闲卡上申请显存。";
    const previous = after && gpu.capacity?.jobs?.find((job) => job.run_id === after);
    memory.max = String(limit / 1024);
    memory.value = previous?.memory_mib ? String(previous.memory_mib / 1024) : "";
    minutes.value = "30";
    memory.oninput = () => {
      const mib = Math.ceil(Number(memory.value) * 1024);
      const request = mib > 0 ? `申请 ${formatMiB(mib)} · ` : "";
      byId("hold-size").textContent = request + (after ? "总显存 " : "当前空闲 ") + formatMiB(limit);
    };
    memory.oninput();
  }
  const confirmText = hold ? `确认${action}` : after ? "确认设置" : "确认占卡";
  submit.textContent = confirmText;
  back.onclick = () => dialog.close();
  dialog.oncancel = (event) => { if (submit.disabled) event.preventDefault(); };
  byId("hold-form").onsubmit = async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    const target = { server_id: server.id, gpu_index: gpu.index };
    const request = hold ? { ...target, hold_id: hold.id } : {
      ...target, gpu_uuid: gpu.uuid, memory_mib: Math.ceil(Number(memory.value) * 1024),
      minutes: Number(minutes.value), after_run_id: after || undefined,
    };
    error.textContent = "";
    fields.disabled = submit.disabled = back.disabled = true;
    submit.textContent = "提交中…";
    try {
      await submitHold(request, gpu.uuid);
      dialog.close();
    } catch (failure) {
      error.textContent = `请求未确认，请检查此卡的最新状态。${failure.message}`;
    } finally {
      fields.disabled = Boolean(hold);
      submit.disabled = back.disabled = false;
      submit.textContent = confirmText;
    }
  };
  dialog.showModal();
}

async function submitHold(request, uuid) {
  const response = await fetch(`/api/v1/gpu-holds${request.hold_id ? "/release" : ""}`, {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(typeof payload.detail === "string" ? payload.detail : `HTTP ${response.status}`);
  }
  // A poll may have rebuilt the table or still be carrying a pre-request snapshot.
  if (state.polls.snapshot?.pending) state.polls.snapshot.superseded = true;
  const latest = state.snapshot.servers.find((item) => item.id === request.server_id)
    ?.gpus.find((card) => card.index === request.gpu_index && card.uuid === uuid);
  if (latest) {
    latest.hold = payload.hold;
    delete latest.hold_allowed;
    renderGpuServers(state.snapshot);
  }
}

function renderCapacity(gpu, server) {
  const { capacity, status } = gpu;
  const jobs = capacity?.jobs || [];
  const stack = element("div", "process-stack");
  // Compact GiB so the card fits the screen; the tooltip keeps the exact MiB.
  const gb = (mib) => (Number.isFinite(mib) ? `${(mib / 1024).toFixed(1)}G` : "?");
  jobs.forEach((job) => {
    const mode = job.exclusive ? "独占" : "共享";
    const label = status === "idle" ? `${mode}预留` : mode;
    const line = element("span", "process-line", `${label} ${gb(job.memory_mib)} · ${job.run_id}`);
    line.title = `${job.run_id}：${mode}，每卡预留 ${formatMiB(job.memory_mib)}`;
    stack.appendChild(line);
  });
  if (jobs.length && jobs.every((job) => !job.exclusive)) {
    const known = Number.isFinite(capacity.available_memory_mib);
    const summary = element(
      "span",
      "process-line capacity-summary",
      `${capacity.jobs.length}/${capacity.max_jobs_per_gpu ?? "?"} · 余 ${
        known ? gb(capacity.available_memory_mib) : "未知"}`,
    );
    summary.title = known
      ? `可再申请 ${formatMiB(capacity.available_memory_mib)}` : "可再申请显存未知";
    stack.appendChild(summary);
  }
  renderHold(server, gpu, stack);
  return stack.children.length ? stack : "-";
}

function renderGpuRow(gpu, server) {
  const row = element("tr", `gpu-row gpu-${gpu.status}`);
  row.dataset.gpu = gpu.index;
  // showGpu moves focus here, and a redraw must be able to put it back.
  row.tabIndex = -1;
  row.dataset.focusKey = `gpu:${server?.id}:${gpu.index}`;
  const process = renderProcesses(gpu);
  row.appendChild(valueCell("GPU", element("span", "gpu-tile", gpu.index), "gpu-index"));
  row.appendChild(valueCell("实测状态", statusPill(gpu.status), "status-cell"));
  const utilization = gpu.utilization_percent;
  row.appendChild(valueCell("利用率", Number.isFinite(utilization)
    ? meter(`${utilization}%`, utilization / 100) : "-", "numeric"));
  row.appendChild(valueCell("显存", meter(
    formatMemory(gpu.memory_used_mib, gpu.memory_total_mib),
    memoryRatio(gpu),
    { warnAt: 0.9 },
  ), "numeric memory-cell"));
  row.appendChild(valueCell("作业预留", renderCapacity(gpu, server), "capacity-cell"));
  const hot = Number.isFinite(gpu.temperature_c) && gpu.temperature_c >= 80;
  row.appendChild(valueCell("温度", Number.isFinite(gpu.temperature_c)
    ? `${gpu.temperature_c}°C` : "-", `numeric${hot ? " is-hot" : ""}`));
  row.appendChild(valueCell("用户", process.user));
  row.appendChild(valueCell("PID", process.pid, "numeric mono"));
  row.appendChild(valueCell("命令", process.command, "command-cell mono"));
  row.appendChild(valueCell("运行", process.elapsed, "duration-cell"));
  row.appendChild(valueCell("预计结束", process.eta, "eta-cell"));
  return row;
}

function gpuModels(gpus) {
  const counts = new Map();
  gpus.forEach(({ name }) => {
    if (!name || name === "Unknown") return;
    const model = name.replace(/NVIDIA |GeForce /g, "");
    counts.set(model, (counts.get(model) || 0) + 1);
  });
  return Array.from(counts, ([model, count]) => `${count} × ${model}`).join("，");
}

function renderServer(server) {
  const problem = serverProblem(server);
  const delayed = problem?.tone === "warning";
  const section = element(
    "section",
    `server-section${server.stale ? " is-stale" : ""}${delayed ? " is-delayed" : ""}`
      + `${problem && !server.stale ? " has-problem" : ""}`,
  );
  section.dataset.serverId = server.id;

  const heading = element("div", "server-heading");
  const name = element("div", "server-title-line");
  name.appendChild(element("h3", "", server.label));
  name.appendChild(statusPill(server.status));
  const models = gpuModels(server.gpus);
  if (models) name.appendChild(element("span", "server-model", models));
  heading.appendChild(name);
  const meta = element(
    "span",
    `server-meta${server.stale || delayed ? " stale-meta" : ""}`,
    delayed
      ? server.last_seen
        ? `采样延迟 · ${formatDate(server.last_seen)}`
        : "采样延迟"
      : server.stale
        ? `陈旧数据 · ${formatDate(server.last_seen)}`
      : formatClock(server.last_seen),
  );
  meta.title = "最近一次成功采集";
  heading.appendChild(meta);
  section.appendChild(heading);

  if (problem) {
    const warning = element(
      "div",
      `inline-warning${delayed ? " is-warning" : ""}`,
      problem.inline,
    );
    warning.setAttribute("role", "status");
    section.appendChild(warning);
  }

  const wrap = element("div", "table-scroll");
  const table = element("table", "data-table gpu-table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  ["GPU", "实测状态", "利用率", "显存", "作业预留", "温度", "用户", "PID", "命令", "运行", "预计结束"]
    .forEach((label) => headRow.appendChild(element("th", "", label)));
  headRow.children[4].title = "多卡作业在整项作业结束后统一释放预留。共享卡另显示作业数和剩余显存预算。";
  headRow.children[7].title = "进程 PID 与其显存占用";
  headRow.children[10].title = "根据可读日志粗估，约每 30 秒更新；后续任务可能继续占用 GPU。悬停时间查看依据";
  head.appendChild(headRow);
  table.appendChild(head);
  const body = document.createElement("tbody");
  server.gpus.forEach((gpu) => body.appendChild(renderGpuRow(gpu, server)));
  table.appendChild(body);
  wrap.appendChild(table);
  section.appendChild(wrap);
  return section;
}

function renderGpuServers(snapshot) {
  const servers = snapshot.servers.map((server) => ({
    ...server,
    gpus: server.gpus.map((gpu) => ({
      ...gpu,
      processes: gpu.processes.map((process) => {
        const cached = state.processEtas.get(`${server.id}:${process.pid}`);
        return !server.stale && !gpu.error && !gpu.error_code
          && cached && process.start_time_ticks != null
          && cached.start_time_ticks === process.start_time_ticks
          ? { ...process, eta: cached.eta } : process;
      }),
    })),
  }));
  if (!changed("servers", servers)) return;
  const list = byId("server-list");
  // Narrow windows scroll each GPU table sideways; keep each server's position.
  const scrollLeft = new Map(Array.from(list.children, (section) => [
    section.dataset?.serverId,
    Array.from(section.children || []).find((child) => child.className === "table-scroll")
      ?.scrollLeft,
  ]));
  const sections = servers.map(renderServer);
  replaceKeepingFocus(list, sections);
  sections.forEach((section) => {
    const left = scrollLeft.get(section.dataset.serverId);
    const wrap = Array.from(section.children).find((child) => child.className === "table-scroll");
    if (wrap && left) wrap.scrollLeft = left;
  });
  replaceKeepingFocus(byId("fleet-map"), servers.map(renderFleetServer));
}

function renderProcessEtas(payload) {
  state.processEtas = new Map(payload.servers.flatMap((server) =>
    server.processes.map((process) => [`${server.id}:${process.pid}`, process])));
  const etaUpdate = byId("eta-update");
  etaUpdate.textContent = `估时 ${formatClock(payload.updated_at)}`;
  etaUpdate.title = "日志估时检查时间；每条估时的日志采样时间见悬停说明";
  if (state.snapshot) renderGpuServers(state.snapshot);
}

const RUNNING_FIRST_ROWS = 12;
// Below this width each job is a block instead of a table row, so fewer fit before the servers.
const RUNNING_NARROW = "(max-width: 980px)";
const RUNNING_FIRST_BLOCKS = 6;
const RUNNING_OUTDATED_MS = 120_000;
const RECENT_FULL_SECONDS = 285;
const HEALTH_ALERTS = new Set(["possibly_stalled", "possibly_not_exiting", "waiting_for_space"]);
// Why a job has no compute value, in the space of one table cell.
const COMPUTE_MISSING = {
  pending: "等待采样",
  unavailable: "日志读不到",
  partial: "可见日志中没有",
  error: "采样失败",
};

function runningJobKey(server, runId) {
  return `running:job:${server}:${runId}`;
}

function formatRate(value) {
  if (value >= 100) return Math.round(value).toLocaleString("en-US");
  return value >= 1 ? value.toFixed(1) : String(Number(value.toPrecision(2)));
}

function formatMfu(value) {
  return Number.isFinite(value) ? `MFU ${value.toFixed(value < 100 ? 1 : 0)}%` : "暂无 MFU";
}

function formatAge(report, now) {
  const seconds = report.age_seconds ?? (now - Date.parse(report.observed_at)) / 1000;
  return Number.isFinite(seconds) ? `${formatDuration(seconds)}前上报` : "上报已过期";
}

function runningProgress(job, now) {
  const report = job.progress || structuredProgress(job.eta);
  if (!report) {
    return {
      text: job.status === "cancel_requested" ? "取消中"
        : job.status !== "running" ? "启动中"
          : job.report_status === "ok" ? "未上报"
            : COMPUTE_MISSING[job.report_status] || "未上报",
      empty: true,
    };
  }
  const { phase, current, total } = report;
  const done = total && current >= total;
  return {
    phase,
    percent: total ? `${Math.floor((current / total) * 100)}%` : "",
    ratio: total ? current / total : null,
    count: `${current} / ${total ?? "总量未知"}`,
    note: report.stale ? formatAge(report, now) : done ? "阶段已完成" : "",
    stale: Boolean(report.stale),
  };
}

function runningEta(job, now, outdated) {
  const { eta } = job;
  const submitted = eta?.source_kind === "submitted";
  const end = Date.parse(eta?.end_at);
  // An estimate from an old report or a lost server no longer describes the remaining time.
  if (job.status !== "running" || !Number.isFinite(end) || outdated
      || (job.progress?.stale && !submitted)) return { text: "-" };
  const at = formatMinute(formatClock(eta.end_at));
  if (end <= now) return { text: "已超预计", note: at };
  const remaining = (end - now) / 1000;
  return {
    text: remaining < 60 ? "不到 1 分" : formatDuration(remaining),
    note: `${submitted ? "提交时估计" : eta.scope === "phase" ? "阶段" : "约"} ${at}`,
    title: eta.basis || eta.reason || eta.observed_at ? processEtaDetails(job)
      : submitted ? "提交时填写的预计时长" : eta.scope === "phase" ? "仅估计当前阶段的剩余时间" : "日志估计",
  };
}

function runningCompute(job, now) {
  const { compute, recent } = job;
  if (!Number.isFinite(compute?.tflops_per_second)) {
    const text = compute?.issue ? computeIssue(compute)
      : job.status !== "running" ? "-"
        : COMPUTE_MISSING[job.report_status] || "未上报";
    return { average: { text: "-" }, recent: { text, empty: true } };
  }
  // The two reports can describe different phases, for example training and its evaluation.
  const phase = job.progress && job.progress.phase !== compute.phase ? compute.phase : "";
  const why = (value) => [
    compute.phase && `阶段 ${compute.phase}`,
    compute.observed_at && `上报于 ${formatDate(compute.observed_at)}`,
    compute.gpu_count > 1 && `${compute.gpu_count} 卡合计`,
    value.mfu_percent > 100 ? COMPUTE_ISSUES.above_peak : compute.issue && computeIssue(compute),
  ].filter(Boolean).join("\n");
  const cell = (value) => ({
    text: formatRate(value.tflops_per_second),
    note: formatMfu(value.mfu_percent) + (value.mfu_percent > 100 ? " 需核对" : ""),
    high: value.mfu_percent > 100,
    phase,
    title: why(value),
  });
  const average = cell(compute);
  if (compute.stale) {
    return {
      average: { ...average, note: formatAge(compute, now), stale: true },
      recent: { text: "-", note: "上报已过期" },
    };
  }
  if (!Number.isFinite(recent?.tflops_per_second)) {
    return { average, recent: { text: "-", note: "近期上报不足", title: "需要同一段内至少 2 分钟的连续上报" } };
  }
  return {
    average,
    recent: {
      ...cell(recent),
      window: recent.seconds < RECENT_FULL_SECONDS
        ? `近 ${Math.max(1, Math.floor(recent.seconds / 60))} 分钟` : "",
      trend: recent.trend || [],
      drop: recent.drop_percent > 0 ? Math.round(recent.drop_percent) : 0,
    },
  };
}

// Everything shown for one job, so an unchanged poll leaves the row alone.
function runningRow(job, server, now) {
  const lost = !server.online;
  const late = now - Date.parse(server.sampled_at) > RUNNING_OUTDATED_MS;
  const failed = job.report_status === "error";
  const outdated = lost || late || failed;
  const compute = runningCompute(job, now);
  const alert = !outdated && HEALTH_ALERTS.has(job.health?.status) ? job.health.status : "";
  const stale = Boolean(job.progress?.stale || job.compute?.stale);
  // One failed job does not hold back its host's sample time, so it uses its own last report.
  const seen = failed && !lost
    ? [job.progress?.observed_at, job.compute?.observed_at].filter(Boolean)
      .sort((a, b) => Date.parse(b) - Date.parse(a))[0]
    : server.sampled_at;
  const cutoff = seen ? `数据截至 ${formatMinute(formatClock(seen))}` : "暂无数据";
  let tag = null;
  const unavailable = server.error_kind === "worker" ? "作业读取失败" : "离线";
  if (lost) tag = { tone: "error", text: `${unavailable} · ${cutoff}` };
  else if (failed) tag = { tone: "warning", text: `采样失败 · ${cutoff}` };
  else if (late) tag = { tone: "warning", text: cutoff };
  else if (alert) tag = { tone: "warning", text: HEALTH_LABELS[alert] };
  const progress = runningProgress(job, now);
  if (outdated) {
    // The tag already tells how old these values are.
    if (progress.stale) progress.note = "";
    if (compute.average.stale) {
      Object.assign(compute.average, { note: formatMfu(job.compute.mfu_percent), stale: false });
    }
    compute.recent = { ...compute.recent, drop: 0 };
    if (compute.recent.text === "-" && compute.recent.note) compute.recent.note = "暂时无法更新";
  }
  return {
    server: server.id,
    id: job.run_id,
    name: job.name,
    project: job.project,
    status: job.status,
    gpus: job.gpus,
    shared: job.exclusive === false,
    lost,
    outdated,
    tag: tag && { ...tag, title: server.error || job.health?.message || "" },
    progress,
    eta: runningEta(job, now, lost || late),
    ...compute,
    rank: alert ? 0 : compute.recent.drop ? 1 : outdated || stale ? 2 : 3,
    reported: !outdated && job.report_status === "ok" && !job.compute?.stale
      && Number.isFinite(job.compute?.tflops_per_second),
  };
}

function runningModel(payload) {
  const now = Date.parse(payload.updated_at) || Date.now();
  const rows = payload.servers.flatMap((server) =>
    server.jobs.map((job) => runningRow(job, server, now)));
  // Sorting is stable: within a level, jobs keep their server order.
  rows.sort((a, b) => a.rank - b.rank);
  const cards = new Set(payload.servers.filter((server) => server.online)
    .flatMap((server) => server.jobs.flatMap((job) => job.gpus
      .map((index) => `${server.id}:${job.gpu_uuids?.[index] || index}`))));
  const known = rows.filter((row) => !row.lost);
  const unavailable = payload.servers.filter((server) => !server.online && !server.loading && !server.jobs.length);
  return {
    rows,
    jobs: known.length,
    cards: cards.size,
    reported: known.filter((row) => row.reported).length,
    unknown: rows.length - known.length,
    loading: payload.servers.filter((server) => server.loading).map((server) => server.id),
    offline: unavailable.filter((server) => server.error_kind !== "worker").map((server) => server.id),
    workerErrors: unavailable.filter((server) => server.error_kind === "worker").map((server) => server.id),
    alerts: rows.filter((row) => row.rank < 2).length,
  };
}

function runningCell(label, className, nodes) {
  const cell = element("td", className);
  cell.setAttribute("role", "cell");
  cell.dataset.label = label;
  nodes.filter(Boolean).forEach((node) => cell.appendChild(node));
  return cell;
}

const SVG = "http://www.w3.org/2000/svg";

// The scale starts at zero, so a small wobble does not look like a collapse.
function sparkline(values, dropped) {
  const width = 72;
  const height = 24;
  const top = Math.max(...values) || 1;
  const points = values.map((value, index) => [
    (1 + (index / (values.length - 1)) * (width - 5)).toFixed(1),
    (height - 1 - (Math.max(0, value) / top) * (height - 5)).toFixed(1),
  ]);
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", `sparkline${dropped ? " is-down" : ""}`);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label",
    `吞吐趋势，从 ${formatRate(values[0])} 到 ${formatRate(values[values.length - 1])} TFLOP/s`);
  const shape = (tag, attributes) => {
    const node = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    svg.appendChild(node);
  };
  const line = points.map((point) => point.join(",")).join(" ");
  const [endX, endY] = points[points.length - 1];
  shape("polygon", { points: `${points[0][0]},${height} ${line} ${endX},${height}` });
  shape("polyline", { points: line });
  shape("circle", { cx: endX, cy: endY, r: "2" });
  return svg;
}

function rateCell(label, className, value) {
  const main = element("span", `rate-main${value.empty || value.text === "-" ? " is-missing" : ""}`);
  main.appendChild(element("span", "", value.text));
  if (value.drop) {
    const drop = element("span", "rate-drop", `↓ ${value.drop}%`);
    drop.title = `比紧邻的前一时段下降 ${value.drop}%`;
    drop.setAttribute("aria-label", drop.title);
    main.appendChild(drop);
  }
  const text = element("span", `rate-text${value.stale ? " is-stale" : ""}`);
  text.appendChild(main);
  if (value.phase) text.appendChild(element("small", "", value.phase));
  const note = [value.window, value.note].filter(Boolean).join(" · ");
  if (note) text.appendChild(element("small", value.high ? "is-high" : "", note));
  const pair = element("div", "rate");
  pair.appendChild(text);
  if (value.trend?.length > 1) pair.appendChild(sparkline(value.trend, value.drop));
  const cell = runningCell(label, className, [pair]);
  if (value.title) cell.title = value.title;
  if (value.empty) cell.classList.add(value.text === "-" ? "is-blank" : "is-empty");
  return cell;
}

function openRunningJob(row) {
  if (state.queueMode !== "active") setQueueMode("active");
  return selectJob(row.id, { server: row.server, reveal: true, from: "overview" });
}

function renderRunningRow(row) {
  const line = element("tr", `running-row${row.outdated ? " is-dim" : ""}${row.rank < 2 ? " needs-look" : ""}`);
  line.setAttribute("role", "row");

  const identity = element("div", "running-identity");
  const open = element("button", `running-name status-${row.status}`, row.name);
  open.type = "button";
  open.title = `${row.name}\n${row.id}`;
  open.dataset.focusKey = runningJobKey(row.server, row.id);
  open.addEventListener("click", () => openRunningJob(row));
  identity.appendChild(open);
  const about = element("span", "running-about");
  if (row.tag) {
    const tag = element("span", `running-tag is-${row.tag.tone}`, row.tag.text);
    if (row.tag.title) tag.title = row.tag.title;
    about.appendChild(tag);
  }
  about.appendChild(element("small", "", row.project));
  identity.appendChild(about);
  line.appendChild(runningCell("作业", "running-job", [identity]));

  const place = element("div", "running-cards");
  place.appendChild(element("span", "running-server", row.server));
  row.gpus.forEach((index) => {
    const card = element("button", "gpu-tile", index);
    card.type = "button";
    card.dataset.focusKey = `running:gpu:${row.server}:${row.id}:${index}`;
    card.title = `在下方查看 ${row.server} GPU ${index}`;
    card.setAttribute("aria-label", card.title);
    card.addEventListener("click", () => showGpu(row.server, index));
    place.appendChild(card);
  });
  if (row.shared) {
    const shared = element("span", "running-shared", "共享");
    shared.title = "允许与其他作业共用这些卡";
    place.appendChild(shared);
  }
  line.appendChild(runningCell("机器与卡", "running-place", [place]));

  const { progress } = row;
  if (progress.empty) {
    line.appendChild(runningCell("进度", "running-progress is-empty", [
      element("span", "is-missing", progress.text),
    ]));
  } else {
    const heading = element("span", "progress-head");
    const phase = element("span", "progress-phase", progress.phase);
    phase.title = progress.phase;
    heading.appendChild(phase);
    heading.appendChild(element("small", "", progress.count));
    heading.appendChild(element("strong", "", progress.percent));
    line.appendChild(runningCell("进度", `running-progress${progress.stale ? " is-stale" : ""}`, [
      heading,
      progress.ratio !== null && meterTrack(progress.ratio),
      progress.note && element("small", "progress-note", progress.note),
    ]));
  }

  const eta = runningCell("预计剩余", `running-eta${row.eta.text === "-" ? " is-empty" : ""}`, [
    element("span", "", row.eta.text),
    row.eta.note && element("small", "", row.eta.note),
  ]);
  if (row.eta.title) eta.title = row.eta.title;
  line.appendChild(eta);
  line.appendChild(rateCell("近 5 分钟 TFLOP/s", "running-recent", row.recent));
  line.appendChild(rateCell("阶段平均 TFLOP/s", "running-average", row.average));
  return line;
}

function renderRunning(payload) {
  state.running = payload;
  const model = runningModel(payload);
  const narrow = window.matchMedia(RUNNING_NARROW).matches;
  if (!changed("running", [model, state.runningOpen, state.runningExpanded, narrow])) return;

  const reading = model.loading.length === payload.servers.length && model.loading.length > 0;
  const counts = reading ? [] : [`${model.jobs} 个作业`];
  if (model.jobs) counts.push(`${model.cards} 张卡`, `${model.reported} 个有算力上报`);
  if (model.unknown) counts.push(`另有 ${model.unknown} 个状态未知`);
  if (model.loading.length && !reading) counts.push(`${model.loading.join("、")} 读取中`);
  if (model.offline.length) counts.push(`${model.offline.join("、")} 离线，作业未知`);
  if (model.workerErrors.length) counts.push(`${model.workerErrors.join("、")} 作业读取失败`);
  byId("running-counts").textContent = counts.join(" · ");
  const alerts = byId("running-alerts");
  alerts.textContent = model.alerts ? `${model.alerts} 个需要留意` : "";
  alerts.hidden = !model.alerts;

  const toggle = byId("running-toggle");
  toggle.setAttribute("aria-expanded", String(state.runningOpen));
  const body = byId("running-body");
  body.hidden = !state.runningOpen;
  if (!state.runningOpen) return;
  if (!model.rows.length) {
    body.replaceChildren(element("p", "running-none",
      model.loading.length ? "读取中…" : model.workerErrors.length ? "作业列表读取不完整"
        : model.offline.length ? "在线机器上没有正在运行的作业"
        : "没有正在运行的作业"));
    return;
  }

  const table = element("table", "data-table running-table");
  table.setAttribute("role", "table");
  table.setAttribute("aria-label", "正在运行的作业");
  const head = element("thead");
  head.setAttribute("role", "rowgroup");
  const headRow = element("tr");
  headRow.setAttribute("role", "row");
  [
    ["作业"], ["机器与卡"], ["进度"],
    ["预计剩余", "优先采用当前阶段的估计，不代表整个作业结束"],
    ["近 5 分钟", "TFLOP/s，多卡为合计。作业自己上报的计算量除以用时"],
    ["阶段平均", "TFLOP/s，从本阶段开始累计到最近一次上报的平均值"],
  ].forEach(([label, title], index) => {
    const cell = element("th", "", label);
    cell.setAttribute("role", "columnheader");
    if (title) cell.title = title;
    if (index > 3) cell.appendChild(element("small", "", "TFLOP/s"));
    headRow.appendChild(cell);
  });
  head.appendChild(headRow);
  table.appendChild(head);
  const rows = element("tbody");
  rows.setAttribute("role", "rowgroup");
  // Jobs that need a look come first and are never folded away.
  const first = Math.max(narrow ? RUNNING_FIRST_BLOCKS : RUNNING_FIRST_ROWS,
    model.rows.filter((row) => row.rank < 3).length);
  const shown = state.runningExpanded ? model.rows : model.rows.slice(0, first);
  shown.forEach((row) => rows.appendChild(renderRunningRow(row)));
  table.appendChild(rows);

  const nodes = [table];
  if (model.rows.length > first) {
    const more = element("button", "text-button running-more", state.runningExpanded
      ? "收起" : `展开其余 ${model.rows.length - first} 个`);
    more.type = "button";
    more.dataset.focusKey = "running:more";
    more.setAttribute("aria-expanded", String(state.runningExpanded));
    more.addEventListener("click", () => {
      state.runningExpanded = !state.runningExpanded;
      renderRunning(state.running);
      if (!state.runningExpanded) {
        body.querySelector(".running-more")?.scrollIntoView({ block: "nearest" });
      }
    });
    nodes.push(more);
  }
  if (shown.some((row) => row.shared && row.average.text !== "-")) {
    nodes.push(element("p", "running-footnote", "共享作业的 MFU 按整卡峰值计算，不能相加。"));
  }
  replaceKeepingFocus(body, nodes);
}

function toggleRunning() {
  state.runningOpen = !state.runningOpen;
  if (state.running) renderRunning(state.running);
}

function renderSnapshot(snapshot) {
  state.snapshot = snapshot;
  renderSummary(snapshot.summary);
  byId("snapshot-time").textContent = `采集 ${formatClock(snapshot.generated_at)}`;
  renderGpuServers(snapshot);
  const messages = snapshot.servers.length
    ? snapshot.servers.map(serverProblem).filter(Boolean)
    : [{ tone: "warning", overview: "尚未接入服务器。请先运行 gpuops server add SSH_ALIAS。" }];
  const errorArea = byId("overview-errors");
  errorArea.replaceChildren(...messages.map((message) => element(
    "div",
    message.tone === "warning" ? "warning-banner" : "error-banner",
    message.overview,
  )));
}

function queueRow(item, queueMode) {
  const row = element("tr", "queue-row");
  row.tabIndex = 0;
  row.dataset.jobId = item.id;
  row.dataset.server = item.server || "";
  row.setAttribute("role", "button");
  row.setAttribute("aria-label", `查看作业 ${item.name}`);
  if (state.selectedJobId === item.id) row.classList.add("is-selected");
  const visibleState = item.raw_state === "cancel_requested" ? "cancel_requested" : item.state;
  row.appendChild(valueCell("状态", statusPill(visibleState)));

  const jobCell = valueCell("作业", "", "queue-name-cell");
  jobCell.appendChild(element("strong", "", item.name));
  jobCell.title = `${item.name}\n${item.id}`;
  jobCell.appendChild(element("span", "subdued mono", item.id));
  row.appendChild(jobCell);

  const placement = item.gpus?.length
    ? `${item.server} / GPU ${item.gpus.join(", ")}`
    : `${item.server} / 待分配`;
  const placementCell = valueCell("服务器 / GPU", placement);
  const mode = placementMode(item);
  if (mode) placementCell.appendChild(element("span", "subdued placement-mode", mode));
  row.appendChild(placementCell);
  const priority = item.priority && element(
    "span", `priority-${item.priority}`, PRIORITY_LABELS[item.priority] || item.priority,
  );
  if (queueMode === "history") {
    row.appendChild(valueCell("项目", item.project, "history-project-cell"));
    row.appendChild(valueCell("优先级", priority));
    const finished = valueCell("完成", formatMinute(item.finished_at));
    finished.title = formatDate(item.finished_at);
    row.appendChild(finished);
  } else {
    row.appendChild(valueCell("优先级", priority));
    row.appendChild(valueCell("开始", item.estimated_start
      ? formatMinute(item.estimated_start) : "等待调度"));
    const eta = formatJobEta(item);
    const end = valueCell("预计结束", !item.estimated_start && eta === "等待调度" ? "-" : eta);
    const progress = structuredProgress(item.eta);
    if (progress?.total) end.appendChild(meterTrack(progress.current / progress.total));
    end.title = [
      processEtaDetails(item), progress && formatStructuredProgress(item.eta),
    ].filter(Boolean).join("\n");
    row.appendChild(end);
  }

  const select = () => selectJob(item.id, {
    autoRefresh: queueMode === "active",
    server: item.server,
    reveal: true,
  });
  row.addEventListener("click", select);
  row.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      select();
    }
  });
  return row;
}

function queueServerErrors(servers, mode) {
  return (servers || [])
    .filter((server) => !server.online)
    .map((server) => {
      const reason = `${server.id} Worker 不可用：${server.error || "未知错误"}`;
      if (mode === "history") {
        return `${reason}；当前历史记录不完整，恢复后请刷新再翻页`;
      }
      return reason;
    });
}

function renderQueueHead(mode) {
  const labels = mode === "history"
    ? ["状态", "作业", "服务器 / GPU", "项目", "优先级", "完成"]
    : ["状态", "作业", "服务器 / GPU", "优先级", "开始", "预计结束"];
  byId("queue-table").classList.toggle("is-history", mode === "history");
  byId("queue-head-row").replaceChildren(...labels.map((label) => element("th", "", label)));
}

function renderQueuePage(queue, mode) {
  const items = queue.items || [];
  renderQueueHead(mode);
  byId("queue-time").textContent = `更新 ${formatClock(queue.updated_at)}`;
  const errors = queueServerErrors(queue.servers, mode);
  byId("queue-errors").replaceChildren(
    ...errors.map((message) => element("div", "error-banner", message)),
  );
  const body = byId("queue-body");
  if (!changed("queue", [mode, state.historyProject, items])) return;
  const focusedJob = document.activeElement?.closest?.("#queue-body .queue-row")?.dataset.jobId;
  if (!items.length) {
    const row = document.createElement("tr");
    const emptyText = mode === "history"
      ? (state.historyProject ? "该项目暂无历史作业" : "暂无历史作业")
      : "暂无进行中的作业";
    const cell = valueCell("", emptyText, "empty-state");
    cell.colSpan = 6;
    row.appendChild(cell);
    body.replaceChildren(row);
    return;
  }
  const rows = items.map((item) => queueRow(item, mode));
  body.replaceChildren(...rows);
  // A plain focus() scrolls the row into view and would yank the page back up
  // on every poll while the reader is further down.
  rows.find((row) => row.dataset.jobId === focusedJob)?.focus({ preventScroll: true });
}

function renderQueue(queue) {
  state.activeQueue = queue;
  byId("queue-count").textContent = (queue.items || []).length;
  if (state.queueMode === "active") renderQueuePage(queue, "active");
}

function clearJobSelection() {
  state.selectedJobId = null;
  state.selectedJobServer = null;
  state.selectedFrom = null;
  state.selectedJobAutoRefresh = false;
  forget("job");
  state.detailRequestId += 1;
  state.pendingDetailJobId = null;
  byId("job-detail").replaceChildren(
    element("div", "empty-state", "选择作业查看详情"),
  );
}

function historyUrl(project, cursor) {
  let url = `/api/v1/history?limit=${HISTORY_PAGE_SIZE}`;
  if (project) url += `&project=${encodeURIComponent(project)}`;
  if (cursor) url += `&cursor=${encodeURIComponent(cursor)}`;
  return url;
}

function renderHistoryProjectOptions(projects) {
  const select = byId("history-project");
  const values = [...new Set(projects || [])];
  if (state.historyProject && !values.includes(state.historyProject)) {
    values.unshift(state.historyProject);
  }
  const all = element("option", "", "全部项目");
  all.value = "";
  const options = values.map((project) => {
    const option = element("option", "", project);
    option.value = project;
    return option;
  });
  select.replaceChildren(all, ...options);
  select.value = state.historyProject;
}

function updateHistoryControls() {
  const history = state.historyPage;
  byId("history-previous").disabled = state.historyLoading
    || state.historyPreviousCursors.length === 0;
  byId("history-next").disabled = state.historyLoading || !history?.next_cursor;
  byId("history-project").disabled = state.historyLoading;
  byId("history-page-label").textContent = `第 ${state.historyPreviousCursors.length + 1} 页`;
}

// Without a page to keep on screen, or when it belongs to another project, say so instead.
function renderHistoryLoading(previousPage) {
  setBusy(byId("queue-region"), true, true);
  if (previousPage) {
    renderQueuePage(previousPage, "history");
    return;
  }
  forget("queue");
  renderQueueHead("history");
  byId("queue-time").textContent = "";
  byId("queue-errors").replaceChildren();
  const row = document.createElement("tr");
  const cell = valueCell("", "正在读取历史记录…", "loading-row");
  cell.colSpan = 6;
  row.appendChild(cell);
  byId("queue-body").replaceChildren(row);
}

function showHistoryPage(history, cursor, previousCursors) {
  state.historyPage = history;
  state.historyCursor = cursor;
  state.historyPreviousCursors = previousCursors;
  renderHistoryProjectOptions(history.projects);
  renderQueuePage(history, "history");
}

// Pages seen since history was opened, or last refreshed, are reused while turning
// pages. A page missing any server is never kept.
async function loadHistory({
  cursor = null,
  previousCursors = [],
  resetSelection = true,
  preservePageOnError = true,
  reuse = false,
} = {}) {
  const requestId = ++state.historyRequestId;
  if (!reuse) state.historyPages.clear();
  if (resetSelection) clearJobSelection();
  const seen = state.historyPages.get(cursor);
  if (seen) {
    showHistoryPage(seen, cursor, previousCursors);
    updateHistoryControls();
    return;
  }
  const previousPage = preservePageOnError ? state.historyPage : null;
  state.historyLoading = true;
  renderHistoryLoading(previousPage);
  updateHistoryControls();
  try {
    const history = await fetchJson(historyUrl(state.historyProject, cursor));
    if (requestId !== state.historyRequestId || state.queueMode !== "history") return;
    if ((history.servers || []).every((server) => server.online)) {
      state.historyPages.set(cursor, history);
    }
    showHistoryPage(history, cursor, previousCursors);
  } catch (error) {
    if (requestId !== state.historyRequestId || state.queueMode !== "history") return;
    if (!previousPage) {
      state.historyPage = null;
      state.historyCursor = null;
      state.historyPreviousCursors = [];
      forget("queue");
      const row = document.createElement("tr");
      const cell = valueCell("", "历史记录暂时不可用", "empty-state");
      cell.colSpan = 6;
      row.appendChild(cell);
      byId("queue-body").replaceChildren(row);
    }
    byId("queue-errors").replaceChildren(
      element("div", "error-banner", `无法读取历史记录：${error.message}`),
    );
  } finally {
    if (requestId === state.historyRequestId) {
      state.historyLoading = false;
      setBusy(byId("queue-region"), false);
      updateHistoryControls();
    }
  }
}

async function setQueueMode(mode) {
  if (mode !== "active" && mode !== "history") return;
  if (state.queueMode !== mode) clearJobSelection();
  state.queueMode = mode;
  document.querySelectorAll(".queue-mode-button").forEach((button) => {
    const selected = button.dataset.queueMode === mode;
    button.classList.toggle("is-active", selected);
    button.setAttribute("aria-selected", String(selected));
  });
  byId("history-controls").hidden = mode !== "history";
  if (mode === "history") {
    state.historyProject = byId("history-project").value || "";
    await loadHistory();
  } else {
    state.historyRequestId += 1;
    state.historyLoading = false;
    setBusy(byId("queue-region"), false);
    if (state.activeQueue) renderQueuePage(state.activeQueue, "active");
  }
}

async function changeHistoryProject() {
  state.historyProject = byId("history-project").value || "";
  await loadHistory({ preservePageOnError: false });
}

async function showNextHistoryPage() {
  const nextCursor = state.historyPage?.next_cursor;
  if (!nextCursor || state.historyLoading) return;
  await loadHistory({
    cursor: nextCursor,
    previousCursors: [...state.historyPreviousCursors, state.historyCursor],
    reuse: true,
  });
}

async function showPreviousHistoryPage() {
  if (!state.historyPreviousCursors.length || state.historyLoading) return;
  const previousCursors = state.historyPreviousCursors.slice(0, -1);
  await loadHistory({
    cursor: state.historyPreviousCursors[state.historyPreviousCursors.length - 1],
    previousCursors,
    reuse: true,
  });
}

function detailLine(label, value, className) {
  const wrapper = element("div", "detail-line");
  wrapper.appendChild(element("dt", "", label));
  wrapper.appendChild(element("dd", className || "", value ?? "-"));
  return wrapper;
}

function formatJobEta(job) {
  if (["queued", "leased", "starting"].includes(job.raw_state)) return "等待调度";
  if (job.raw_state === "cancel_requested") return "取消中";
  return job.eta ? formatProcessEta(job) : formatMinute(job.estimated_end);
}

const HEALTH_LABELS = {
  active: "有活动",
  waiting_for_space: "等待保存空间",
  possibly_stalled: "可能停滞",
  possibly_not_exiting: "可能未退出",
  unknown: "无法判断",
};
const RESULT_LABELS = {
  pending: "等待产出",
  updated: "结果已更新",
  missing: "结果缺失",
  stale: "仅找到旧结果",
  changed_after_finish: "结束后文件有改动",
  not_run: "未启动",
  unavailable: "无法检查结果",
};

const WORKLOADS = { training: "训练", evaluation: "评测", inference: "推理", other: "其他", unlabeled: "未标记" };
const RECAP_STATUS = {
  running: "运行中", starting: "启动中", leased: "已分配", queued: "排队中",
  cancel_requested: "取消中", succeeded: "成功", failed: "失败", cancelled: "已取消",
};
const ISSUE_LABELS = {
  failed: "失败",
  console_incomplete: "日志不完整",
  unobserved: "详情不可用",
  result_path_reused: "多次使用同一路径",
};
const RECAP_PERIODS = { "6h": "近 6 小时", "24h": "近 24 小时", "7d": "近 7 天", "30d": "近 30 天", all: "全部时间" };
const REPORT_LABELS = {
  reported: "已计入", incomplete: "可能不完整", none: "未上报", not_saved: "无可用汇总", implausible: "数值异常",
};

function computeMetric(compute) {
  if (!compute) return null;
  const { flops, coverage_percent: coverage, jobs } = compute;
  const missing = ["none", "not_saved", "implausible"].filter((key) => jobs[key]);
  const warning = Boolean(jobs.incomplete || jobs.implausible);
  const notes = [];
  let value = "—";
  if (Number.isFinite(flops)) {
    value = formatFlops(flops);
    if (Number.isFinite(coverage)) notes.push(`覆盖已结束作业卡时 ${coverage}%`);
    if (jobs.incomplete) notes.push(`${jobs.incomplete} 项可能不完整`);
    if (jobs.implausible) notes.push(`排除 ${jobs.implausible} 项异常`);
  } else if (jobs.reported || jobs.incomplete) {
    value = "数值超出范围";
  } else if (missing.length === 1) {
    value = REPORT_LABELS[missing[0]];
    notes.push(`${jobs[missing[0]]} 项未计入`);
  } else if (missing.length) {
    value = "无可用上报";
    missing.forEach((key) => notes.push(`${REPORT_LABELS[key]} ${jobs[key]}`));
  } else {
    notes.push(compute.running_excluded ? `${compute.running_excluded} 项尚未结算` : "暂无已结算作业");
  }
  return { value, note: notes.join(" · "), warning };
}

// Build rows when a batch opens, a page at a time.
const RECAP_OPEN_ROWS = 40;
const RECAP_FIRST_ROWS = 10;
const RECAP_MORE_ROWS = 50;
const RECAP_BATCHES = 8;
const RECAP_NOTES = 3;
const RECAP_FRESH_MS = 60_000;

function issueLabel(issue) {
  return ISSUE_LABELS[issue] || HEALTH_LABELS[issue] || RESULT_LABELS[issue.replace("result_", "")] || issue;
}

function recapJob(job) {
  const row = element("button", "recap-job");
  row.type = "button";
  row.dataset.focusKey = `job:${job.server_id}:${job.run_id}`;
  const health = job.observation?.health;
  const result = job.observation?.result;
  const path = result?.path || job.result_path;
  const pill = statusPill(job.status);
  pill.textContent = RECAP_STATUS[job.status] || "未知";
  row.appendChild(pill);

  const identity = element("span", "recap-identity");
  identity.appendChild(element("strong", "", [job.name, job.variant, job.seed && `seed ${job.seed}`].filter(Boolean).join(" · ")));
  const about = [WORKLOADS[job.workload], job.purpose, job.code_revision && `版本 ${job.code_revision}`];
  if (Number.isFinite(job.compute?.flops)) about.unshift(formatFlops(job.compute.flops));
  if (about.some(Boolean)) identity.appendChild(element("small", "", about.filter(Boolean).join(" · ")));
  row.appendChild(identity);

  const flags = [];
  if (health) flags.push(HEALTH_LABELS[health.status] || "无法判断");
  if (result) flags.push(RESULT_LABELS[result.status] || "结果未知");
  if (job.observation?.health_history?.length) flags.push("曾疑似异常");
  if (job.result_path_reused) flags.push("多次使用同一路径");
  if (job.console_incomplete) flags.push("日志不完整");
  if (job.observation_error) flags.push("详情不可用");
  if (job.compute?.status === "incomplete") flags.push("计算量可能不完整");
  if (job.compute?.status === "implausible") flags.push("计算量异常，未计入");
  if (job.supervisor_exited_at) flags.push("进程已退出，等待队列确认");
  const resultIssue = job.issues.some((issue) => issue.startsWith("result_"));
  const evidence = [
    job.status === "failed" && job.exit_code != null && `退出码 ${job.exit_code}`,
    health?.message,
    job.cancel_reason && `取消原因 · ${job.cancel_reason}`,
    resultIssue && path,
  ].filter(Boolean).join(" · ");
  const signals = element("span", `recap-signals${job.issues.length ? " recap-caution" : ""}`);
  if (flags.length) signals.appendChild(element("span", "", flags.join(" · ")));
  if (evidence) signals.appendChild(element("small", "", evidence));
  row.appendChild(signals);

  row.appendChild(element("span", "recap-server", job.server_id));
  row.appendChild(element("span", "recap-finished", job.finished_at ? formatMinute(job.finished_at) : ""));
  row.appendChild(element("span", "recap-hours", `${formatHours(job.gpu_seconds / 3600)} 卡时`));
  row.title = [job.run_id, job.server_id, evidence, path].filter(Boolean).join("\n");
  row.addEventListener("click", () => openRecapJob(job));
  return row;
}

function openRecapJob(job) {
  selectJob(job.run_id, {
    autoRefresh: !job.finished_at && job.status !== "failed",
    server: job.server_id,
    reveal: true,
    from: "recap",
  });
}

function usageRank(tag, label, value, ratio, className = "") {
  const row = element(tag, `usage-rank ${className}`.trim());
  row.appendChild(element("span", "", label));
  row.appendChild(element("strong", "", formatHours(value)));
  row.appendChild(meterTrack(ratio || 0));
  return row;
}

// Round the axis up to a value whose half is also easy to read.
function axisMax(value) {
  const unit = 10 ** Math.floor(Math.log10(value));
  return ([1, 1.2, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10].find((step) => step * unit >= value) ?? 20) * unit;
}

function trendFormatter(points) {
  const year = (time) => new Date(time).getFullYear();
  const crossYear = year(points[0].from) !== year(points.at(-1).to);
  return (value, dayOnly = false) => {
    const text = dayOnly ? formatDate(value).slice(0, 5) : formatMinute(value);
    return crossYear ? `${year(value)}/${text}` : text;
  };
}

function renderTrend(points, training) {
  const plot = element("div", "usage-plot");
  const max = axisMax(Math.max(...points.map((point) => point.card_hours)));
  const scale = element("div", "usage-scale");
  scale.setAttribute("aria-hidden", "true");
  [max, max / 2, 0].forEach((tick) => scale.appendChild(element("span", "", Number(tick.toPrecision(3)))));
  plot.appendChild(scale);

  const timeLabel = trendFormatter(points);
  const span = `${timeLabel(points[0].from)} – ${timeLabel(points.at(-1).to)}`;
  const readout = element("div", "usage-readout usage-caption", span);
  const bars = element("div", "usage-bars");
  bars.setAttribute("role", "group");
  bars.setAttribute("aria-label", "各时段去重卡时，用左右方向键查看");
  const bins = points.map((point, index) => {
    const bin = element("div", "usage-bin");
    const split = point.training_card_hours > 0 && point.training_card_hours < point.card_hours;
    const bar = element("span", `usage-bar${split ? " is-split" : ""}`);
    bar.style.height = `${100 * point.card_hours / max}%`;
    if (point.card_hours > 0) bar.style.minHeight = "2px";
    const train = element("span", "usage-training");
    train.style.height = `${point.card_hours ? 100 * point.training_card_hours / point.card_hours : 0}%`;
    bar.appendChild(train);
    bin.appendChild(bar);
    const text = `${timeLabel(point.from)} – ${timeLabel(point.to)} · 合计 ${formatHours(point.card_hours)} 卡时`
      + (training ? ` · 训练 ${formatHours(point.training_card_hours)}` : "");
    bin.setAttribute("role", "img");
    bin.setAttribute("aria-label", text);
    // One tab stop for the chart; arrow keys move between periods.
    bin.tabIndex = index === points.length - 1 ? 0 : -1;
    const show = () => { readout.textContent = text; readout.className = "usage-readout is-point"; };
    const reset = () => { readout.textContent = span; readout.className = "usage-readout usage-caption"; };
    bin.addEventListener("mouseenter", show);
    bin.addEventListener("mouseleave", reset);
    bin.addEventListener("blur", reset);
    bin.addEventListener("focus", () => {
      bins.forEach((other) => { other.tabIndex = other === bin ? 0 : -1; });
      show();
    });
    bin.addEventListener("keydown", (event) => {
      const target = {
        ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: points.length - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      bins[target]?.focus();
    });
    bars.appendChild(bin);
    return bin;
  });
  plot.appendChild(bars);

  const middle = points[Math.floor(points.length / 2)];
  const daily = new Date(middle.to) - new Date(middle.from) > 3_600_000;
  const axis = element("div", "usage-axis");
  axis.setAttribute("aria-hidden", "true");
  const ticks = points.length > 2 ? [points[0].from, middle.from, points.at(-1).to] : [points[0].from, points.at(-1).to];
  ticks.forEach((time) => axis.appendChild(element("span", "", daily ? timeLabel(time, true) : formatMinute(time))));
  plot.appendChild(axis);
  return [readout, plot];
}

function computeBreakdown(compute) {
  const group = element("div", "usage-compute");
  const add = (label, items) => {
    if (!items.length) return;
    const line = element("div");
    line.appendChild(element("strong", "", label));
    for (const text of items) line.appendChild(element("span", "", text));
    group.appendChild(line);
  };
  const values = (labels, by) => Object.keys(labels)
    .filter((key) => Number.isFinite(by?.[key]))
    .map((key) => `${labels[key]} ${formatFlops(by[key])}`);
  add("按作业类别", values(WORKLOADS, compute.by_workload));
  add("按结束状态", values(RECAP_STATUS, compute.by_status));
  add("上报情况", Object.keys(REPORT_LABELS).filter((key) => compute.jobs[key])
    .map((key) => `${REPORT_LABELS[key]} ${compute.jobs[key]} 项`));
  const limits = [];
  if (compute.started_before_window) limits.push(`${compute.started_before_window} 项在时段前启动`);
  if (compute.running_excluded) limits.push(`${compute.running_excluded} 项仍在运行，暂未计入`);
  add("时间范围", limits);
  group.appendChild(element("p", "", "计算量按作业结束时间归属，累计各阶段上报的全卡 FLOPs。失败、取消、重试和上报可能不完整的作业也计入，数值异常的作业单独列出。"));
  group.appendChild(element("p", "", "覆盖率按已启动且在此时段结束的作业计算，用计入计算量的作业全程卡时除以全部这类作业的全程卡时。覆盖率为 100% 时仍可能缺少部分阶段。"));
  return group;
}

function renderUsageMethod(points, training, compute) {
  const method = element("details", "usage-method");
  method.appendChild(element("summary", "", "数据与统计口径"));
  const body = element("div");
  method.appendChild(body);
  const fill = () => {
    if (body.children.length) return;
    if (compute) body.appendChild(computeBreakdown(compute));
    body.appendChild(element("p", "", "作业卡时按任务分别累计。总量、各类别和各项目分别去重，不能相加。首尾时段只计窗口内的时间。类别横条以总去重卡时为满格，失败横条以失败作业卡时为满格。"));
    if (!points.length) return;
    const wrap = element("div", "usage-table");
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", "各时段去重卡时");
    const table = element("table");
    const head = element("thead");
    const rows = element("tbody");
    const addRow = (parent, tag, values) => {
      const row = element("tr");
      values.forEach((value) => row.appendChild(element(tag, "", value)));
      parent.appendChild(row);
    };
    addRow(head, "th", ["时段开始", "去重卡时", ...(training ? ["训练"] : [])]);
    const timeLabel = trendFormatter(points);
    points.forEach((point) => addRow(rows, "td", [
      timeLabel(point.from), formatHours(point.card_hours),
      ...(training ? [formatHours(point.training_card_hours)] : []),
    ]));
    table.appendChild(head);
    table.appendChild(rows);
    wrap.appendChild(table);
    body.appendChild(wrap);
  };
  method.addEventListener("toggle", () => {
    state.recapMethodOpen = method.open;
    if (method.open) fill();
  });
  method.open = state.recapMethodOpen;
  if (method.open) fill();
  return method;
}

function renderUsage(totals, trend, failures) {
  const block = element("section", "card recap-usage");
  const groups = totals.by_workload || {};
  const training = groups.training;
  const coverage = totals.labeled_percent;
  const total = coverage == null ? "—" : training?.job_gpu_hours > 0 ? formatHours(training.card_hours) :
    groups.unlabeled?.job_gpu_hours > 0 || coverage < 100 ? "未见标记" : "0.00";

  const chart = element("div", "usage-chart");
  const heading = element("div", "usage-heading");
  heading.appendChild(element("strong", "", `训练去重卡时  ${total}`));
  const points = trend || [];
  const drawn = points.some((point) => point.card_hours > 0);
  if (drawn && training) {
    const legend = element("span", "usage-legend");
    legend.appendChild(element("span", "is-main", "训练"));
    legend.appendChild(element("span", "", "其余"));
    heading.appendChild(legend);
  }
  chart.appendChild(heading);
  if (drawn) renderTrend(points, training).forEach((node) => chart.appendChild(node));
  else chart.appendChild(element("div", "usage-caption", "该时段没有卡时"));
  block.appendChild(chart);

  const categories = Object.keys(WORKLOADS).filter((key) => groups[key]);
  if (categories.length) {
    const breakdown = element("div", "usage-breakdown");
    const title = element("div", "usage-heading");
    title.appendChild(element("strong", "", "各类别去重卡时"));
    if (coverage != null) title.appendChild(element("span", "", `已标记 ${coverage}%`));
    breakdown.appendChild(title);
    const list = element("div", "usage-list");
    categories.forEach((key) => list.appendChild(usageRank(
      "div", WORKLOADS[key], groups[key].card_hours, groups[key].card_hours / totals.card_hours,
      key === "training" ? "is-main" : "",
    )));
    breakdown.appendChild(list);
    block.appendChild(breakdown);
  }

  const losses = element("div", "usage-losses");
  const failed = totals.gpu_hours_by_status?.failed || 0;
  const title = element("div", "usage-heading");
  title.appendChild(element("strong", "", `失败作业卡时  ${formatHours(failed)}`));
  if (failures?.length) title.appendChild(element("span", "", `消耗最高 ${failures.length} 项`));
  losses.appendChild(title);
  if (failures?.length) {
    const list = element("div", "usage-list");
    for (const job of failures) {
      const share = job.job_gpu_hours / failed;
      const link = usageRank("button", `${job.project} · ${job.run_id}`, job.job_gpu_hours, share, "usage-link");
      link.type = "button";
      link.title = `${job.run_id}\n${job.server_id} · 占失败作业卡时 ${Math.round(100 * share)}%`;
      link.addEventListener("click", () => openRecapJob({ ...job, status: "failed" }));
      list.appendChild(link);
    }
    losses.appendChild(list);
  } else {
    losses.appendChild(element("div", "usage-caption", "该时段没有消耗卡时的失败作业"));
  }
  block.appendChild(losses);
  block.appendChild(renderUsageMethod(points, training, totals.compute));
  return block;
}

function recapNote(note, project) {
  const line = element("div", `recap-note${note.needs_user ? " recap-decision" : ""}`);
  line.appendChild(element("strong", "", note.needs_user ? "待你决定" : "结论"));
  line.appendChild(element("span", "", note.summary));
  line.appendChild(element("small", "", [project, note.id, note.at && formatMinute(note.at)].filter(Boolean).join(" · ")));
  return line;
}

// The newest few, then a button for the rest.
function recapNotes(notes, className, key) {
  const list = element("div", className);
  const add = (entries) => entries.forEach(([note, project]) => list.appendChild(recapNote(note, project)));
  const limit = state.recapExpanded.has(key) ? notes.length : RECAP_NOTES;
  add(notes.slice(0, limit));
  if (notes.length > limit) {
    const more = element("button", "text-button recap-more is-outer", `再显示 ${notes.length - limit} 条`);
    more.type = "button";
    more.addEventListener("click", () => {
      state.recapExpanded.add(key);
      more.remove();
      add(notes.slice(limit));
    });
    list.appendChild(more);
  }
  return list;
}

function countIssues(projects) {
  const counts = new Map();
  projects.forEach((project) => project.jobs.forEach((job) => job.issues.forEach((issue) => {
    const label = issueLabel(issue);
    counts.set(label, (counts.get(label) || 0) + 1);
  })));
  return Array.from(counts).sort((a, b) => b[1] - a[1]);
}

function renderRecapOverview(data, project) {
  const overview = byId("recap-overview");
  const scope = project || data;
  const totals = project || data.totals;
  const projects = project ? [project] : data.projects;
  const decisions = projects.flatMap((item) =>
    item.notes.filter((note) => note.needs_user).map((note) => [note, item.project]));
  const waiting = projects.reduce((count, item) => count + item.needs_user, 0);
  const statuses = Object.keys(RECAP_STATUS).filter((key) => totals.counts?.[key])
    .map((key) => `${RECAP_STATUS[key]}\u00a0${totals.counts[key]}`);
  const issues = countIssues(projects).slice(0, 2).map(([label, count]) => `${label}\u00a0${count}`);

  const compute = computeMetric(totals.compute);
  const metrics = element("div", `card recap-metrics${compute ? " has-compute" : ""}`);
  for (const [label, value, note, warning] of [
    ["作业数", totals.count, statuses.join(" · ")],
    ["去重后卡时", formatHours(totals.card_hours), `按作业累计 ${formatHours(totals.job_gpu_hours)}`],
    compute && ["已上报模型计算量", compute.value, compute.note, compute.warning],
    ["需查看", totals.issues ?? 0, issues.join(" · "), totals.issues > 0],
    ["待你决定", waiting, "", waiting > 0],
  ].filter(Boolean)) {
    const metric = element("div", `recap-metric${warning ? " is-warning" : ""}`);
    metric.appendChild(element("span", "", label));
    metric.appendChild(element("strong", "", value));
    if (note) metric.appendChild(element("small", "", note));
    metrics.appendChild(metric);
  }
  const parts = [metrics];
  if (data.partial) {
    const hosts = [...new Set(data.errors.map((error) => error.server_id))].join("、");
    const message = [hosts && `${hosts} 的数据不完整`, data.invalid_local_records && `${data.invalid_local_records} 条本地记录不可读`];
    const area = element("div", "message-area");
    area.appendChild(element("div", "warning-banner", message.filter(Boolean).join("，") || "仅显示部分数据"));
    parts.unshift(area);
  }
  if (decisions.length) parts.push(recapNotes(decisions, "card recap-notes recap-decisions", "decisions"));
  if (totals.count) parts.push(renderUsage(totals, scope.trend, scope.top_failures));
  overview.replaceChildren(...parts);
}

// A batch builds no rows until it is opened, and drops them again when it closes.
function recapBatch(project, id, jobs, openByDefault) {
  const key = `${project}\n${id}`;
  const saved = state.recapBatches.get(key) || {};
  const section = element("details", "recap-batch");
  const summary = element("summary");
  summary.dataset.focusKey = `batch:${key}`;
  summary.appendChild(element("span", "recap-batch-name", id || "独立作业"));
  summary.appendChild(element("span", "recap-batch-count", `${jobs.length} 项`));
  const issues = jobs.filter((job) => job.issues.length).length;
  if (issues) summary.appendChild(element("span", "recap-batch-issues", `${issues} 项需查看`));
  section.appendChild(summary);
  const list = element("div", "recap-rows");
  section.appendChild(list);

  let shown = 0;
  const show = (count) => {
    const rows = jobs.slice(shown, count).map(recapJob);
    list.querySelector(".recap-more")?.remove();
    rows.forEach((row) => list.appendChild(row));
    shown += rows.length;
    const rest = jobs.length - shown;
    if (rest > 0) {
      const more = element("button", "text-button recap-more", `再显示 ${Math.min(rest, RECAP_MORE_ROWS)} 项，剩余 ${rest} 项`);
      more.type = "button";
      more.addEventListener("click", () => {
        const next = shown;
        show(shown + RECAP_MORE_ROWS);
        state.recapBatches.set(key, { open: true, shown });
        list.children[next].focus({ preventScroll: true });
      });
      list.appendChild(more);
    }
  };
  const sync = () => {
    if (section.open && !shown) show(saved.shown || RECAP_FIRST_ROWS);
    if (!section.open && shown) { list.replaceChildren(); shown = 0; }
  };
  // Only a click is the reader's choice; opening by default also fires toggle.
  summary.addEventListener("click", () => state.recapBatches.set(key, { open: !section.open }));
  section.addEventListener("toggle", sync);
  section.open = saved.open ?? openByDefault;
  sync();
  return { section, rows: shown };
}

function recapFilter() {
  const words = (byId("recap-search").value || "").toLowerCase().split(/\s+/).filter(Boolean);
  const issuesOnly = Boolean(byId("recap-issues").checked);
  if (!words.length && !issuesOnly) return null;
  return (job) => {
    if (issuesOnly && !job.issues.length) return false;
    const text = [
      job.name, job.run_id, job.project, job.batch_id, job.purpose, job.variant,
      job.code_revision, job.server_id, WORKLOADS[job.workload], RECAP_STATUS[job.status],
    ].filter(Boolean).join("\n").toLowerCase();
    return words.every((word) => text.includes(word));
  };
}

function recapStats(project) {
  const stats = element("div", "recap-stats");
  const training = project.by_workload?.training;
  const compute = computeMetric(project.compute);
  for (const [value, label, warning] of [
    [project.count, "个作业"],
    compute && [compute.value, ["模型计算量", compute.note].filter(Boolean).join(" · "), compute.warning],
    [formatHours(project.card_hours), "去重卡时"],
    [formatHours(project.job_gpu_hours), "作业卡时"],
    training && [formatHours(training.card_hours), "训练去重卡时"],
    project.wait_hours >= 1 / 60 && [formatDuration(project.wait_hours * 3600), "累计等待"],
    project.issues > 0 && [project.issues, "项需查看", true],
  ].filter(Boolean)) {
    const stat = element("span", warning ? "recap-caution" : "");
    stat.appendChild(element("strong", "", value));
    stat.appendChild(document.createTextNode(` ${label}`));
    stats.appendChild(stat);
  }
  return stats;
}

function recapProject(project, jobs, notes, budget, filtering) {
  const card = element("article", "card recap-card");
  const head = element("div", "recap-heading");
  head.appendChild(element("h3", "", project.project));
  head.appendChild(recapStats(project));
  card.appendChild(head);
  if (notes.length) {
    card.appendChild(recapNotes(notes.map((note) => [note]), "recap-notes", `notes:${project.project}`));
  }
  const batches = new Map();
  for (const job of jobs) {
    const id = job.batch_id || "";
    if (!batches.has(id)) batches.set(id, []);
    batches.get(id).push(job);
  }
  const entries = [...batches];
  const add = (group) => group.forEach(([id, members]) => {
    const wanted = filtering || members.length <= 5 || members.some((job) => job.issues.length);
    const batch = recapBatch(project.project, id, members, wanted && budget.rows > 0);
    budget.rows -= batch.rows;
    card.appendChild(batch.section);
  });
  const key = `batches:${project.project}`;
  const limit = state.recapExpanded.has(key) ? entries.length : RECAP_BATCHES;
  add(entries.slice(0, limit));
  if (entries.length > limit) {
    const more = element("button", "text-button recap-more is-outer", `再显示 ${entries.length - limit} 个批次`);
    more.type = "button";
    more.addEventListener("click", () => {
      state.recapExpanded.add(key);
      more.remove();
      add(entries.slice(limit));
      card.children[card.children.length - (entries.length - limit)].children[0].focus({ preventScroll: true });
    });
    card.appendChild(more);
  }
  return card;
}

function renderRecapJobs() {
  const selected = byId("recap-project").value;
  const matches = recapFilter();
  const budget = { rows: RECAP_OPEN_ROWS };
  const cards = [];
  let found = 0;
  let any = false;
  for (const project of state.recap?.projects || []) {
    if (selected && selected !== project.project) continue;
    any ||= project.jobs.length > 0;
    const jobs = matches ? project.jobs.filter(matches) : project.jobs;
    const notes = matches ? [] : project.notes.filter((note) => !note.needs_user);
    found += jobs.length;
    if (jobs.length || notes.length) cards.push(recapProject(project, jobs, notes, budget, Boolean(matches)));
  }
  if (!cards.length) {
    cards.push(element("div", "card empty-state", any ? "没有符合条件的作业" : "该时段暂无作业"));
  }
  byId("recap-filters").hidden = !any;
  byId("recap-matches").textContent = matches ? `找到 ${found} 项` : "";
  replaceKeepingFocus(byId("recap-projects"), cards);
}

function renderRecapProjects() {
  if (!state.recap) return;
  const selected = byId("recap-project").value;
  renderRecapOverview(state.recap, state.recap.projects.find((item) => item.project === selected));
  renderRecapJobs();
}

function showRecap(data, since) {
  const projects = byId("recap-project");
  const selected = projects.value;
  state.recap = data;
  state.recapShown = since;
  byId("recap-error").replaceChildren();
  const all = element("option", "", "全部项目");
  all.value = "";
  projects.replaceChildren(all, ...data.projects.map((project) => {
    const option = element("option", "", project.project);
    option.value = project.project;
    return option;
  }));
  projects.value = data.projects.some((item) => item.project === selected) ? selected : "";
  renderRecapProjects();
}

// Switching back and forth joins a read already under way instead of starting another.
function fetchRecap(since) {
  if (state.recapPending.has(since)) return state.recapPending.get(since);
  const request = fetchJson(`/api/v1/recap?since=${encodeURIComponent(since)}`).then((data) => {
    if (data.partial) state.recapCache.delete(since);
    else state.recapCache.set(since, { data, at: Date.now() });
    return data;
  }).finally(() => state.recapPending.delete(since));
  state.recapPending.set(since, request);
  return request;
}

async function loadRecap({ force = false } = {}) {
  const since = state.recapSince;
  const id = ++state.recapRequestId;
  const content = byId("recap-content");
  const time = byId("recap-time");
  const cached = state.recapCache.get(since);
  const settle = () => {
    setBusy(content, false);
    byId("recap-project").disabled = !state.recap;
    const start = state.recap?.totals.count && since === "all"
      ? `可查记录自 ${new Date(state.recap.from).toLocaleDateString("zh-CN")} · ` : "";
    time.textContent = state.recap ? `${start}截至 ${formatMinute(state.recap.to)}` : "";
  };
  if (cached && state.recap !== cached.data) showRecap(cached.data, since);
  if (cached && !force && Date.now() - cached.at < RECAP_FRESH_MS) {
    settle();
    return;
  }
  // An earlier answer stays readable while a slow fleet is paged through.
  const outdated = state.recapShown !== since;
  setBusy(content, true, outdated);
  byId("recap-project").disabled = outdated;
  time.textContent = `正在读取${RECAP_PERIODS[since] || ""}的记录…`;
  if (!state.recap) {
    byId("recap-overview").replaceChildren(element("div", "card loading-row", "正在读取队列和历史记录…"));
  }
  try {
    const data = await fetchRecap(since);
    if (id !== state.recapRequestId) return;
    showRecap(data, since);
  } catch (error) {
    if (id !== state.recapRequestId) return;
    byId("recap-error").replaceChildren(element("div", "error-banner", `项目回顾读取失败 · ${error.message}`));
    if (outdated) {
      state.recap = null;
      state.recapShown = null;
      byId("recap-overview").replaceChildren();
      byId("recap-projects").replaceChildren();
      byId("recap-filters").hidden = true;
    }
  } finally {
    if (id === state.recapRequestId) settle();
  }
}

function describeQueueWait(wait) {
  const duration = (s) => s < 60 ? `${Math.round(s)} 秒` : formatDuration(s);
  const lines = [`共 ${duration(wait.wait_seconds)}`];
  if (wait.as_of) lines.push(`统计至 ${formatDate(wait.as_of)}`);
  for (const [reason, seconds] of Object.entries(wait.blocker_seconds)) {
    const label = reason.split("+").map(code => QUEUE_REASONS[code] || code).join("、");
    lines.push(`${label} · ${duration(seconds)}`);
  }
  if (wait.unobserved_seconds) lines.push(`未观测 · ${duration(wait.unobserved_seconds)}`);
  return lines.join("\n");
}

const COMPUTE_ISSUES = {
  invalid_record: "上报记录无效",
  no_work_reported: "尚无可计算的工作量",
  gpu_unknown: "分配卡型号未知",
  peak_unknown: "该型号或精度暂无理论峰值",
  unknown_precision: "未识别上报的精度",
  unknown_model: "该显卡型号暂无理论峰值",
  above_peak: "高于理论峰值，请核对 FLOPs 口径、精度和计时",
};
const COMPUTE_REJECTIONS = {
  bad_json: "JSON 格式错误",
  missing_fields: "缺少必填字段",
  extra_fields: "有多余字段",
  invalid_phase: "阶段名称无效",
  invalid_precision: "精度字段无效",
  invalid_number: "数值无效",
  invalid_timestamp: "时间戳无效",
  negative_value: "计算量或计时为负数",
  before_start: "上报时间早于作业启动",
  future_record: "上报时间晚于查询或作业结束",
  elapsed_exceeds_job_age: "累计计时超过作业运行时间",
  invalid_rate: "无法计算吞吐",
};

function formatFlops(value) {
  const units = ["", "k", "M", "G", "T", "P", "E", "Z", "Y"];
  let index = 0;
  // Select the unit after rounding, so 999.99 PFLOPs displays as 1 EFLOPs.
  value = Number(value.toPrecision(4));
  while (value >= 1000 && index < units.length - 1) {
    value /= 1000;
    index++;
  }
  return `${Number(value.toPrecision(4))} ${units[index]}FLOPs`;
}

function computePhaseParts(report) {
  const parts = [report.phase, report.precision];
  if (report.segments) parts.push(`${report.segments} 段`);
  const seconds = report.elapsed_seconds;
  parts.push(seconds < 60 ? `${seconds} 秒` : formatDuration(seconds));
  if (report.flops != null) parts.push(`累计 ${formatFlops(report.flops)}`);
  return parts;
}

function computeIssue(report) {
  return COMPUTE_ISSUES[report.issue_detail] || COMPUTE_ISSUES[report.issue] || report.issue;
}

function computeLines(compute) {
  if (!compute) return [["算力上报", "未上报"]];
  const lines = [];
  const notes = [];
  if (compute.possibly_incomplete) notes.push("算力记录可能不完整");
  const reason = COMPUTE_REJECTIONS[compute.last_rejection || compute.issue_detail];
  if (compute.rejected_records) {
    const detail = reason ? `（最近一条${reason}）` : "";
    notes.push(`已忽略 ${compute.rejected_records} 条无效上报${detail}`);
  } else if (reason) notes.push(reason);
  if (notes.length) lines.push(["上报提示", notes.join(" · ")]);
  if (!compute.phase) return [["算力上报", computeIssue(compute) || "未上报"], ...lines];

  const phases = compute.phases || [];
  const multiple = phases.length > 1 || phases[0]?.segments > 1;
  const latest = computePhaseParts(compute);
  if (multiple) latest.unshift("最近一段");
  latest.push(formatDate(compute.observed_at));
  lines.push(["算力上报", latest.join(" · ")]);
  if (compute.tflops_per_second != null) {
    const average = compute.gpu_count > 1 ? ` · ${compute.gpu_count} 卡平均 ${compute.tflops_per_second_per_gpu} TFLOP/s` : "";
    lines.push(["阶段平均吞吐", `${compute.tflops_per_second} TFLOP/s` + average]);
  }
  const parts = [];
  if (compute.mfu_percent != null) {
    parts.push(`${compute.mfu_percent}%`, `稠密峰值合计 ${compute.peak_tflops} TFLOP/s`);
  }
  if (compute.allows_sharing) parts.push("允许共享，按整卡峰值计算");
  if (compute.gpu_models?.length) parts.push(compute.gpu_models.join("、"));
  if (compute.issue) parts.push(computeIssue(compute));
  lines.push(["MFU", parts.join(" · "), "wrap-anywhere"]);
  if (multiple) {
    const summaries = phases.map(phase => {
      const values = computePhaseParts(phase);
      if (phase.tflops_per_second != null) values.push(`${phase.tflops_per_second} TFLOP/s`);
      if (phase.mfu_percent != null) values.push(`MFU ${phase.mfu_percent}%`);
      if (phase.issue) values.push(computeIssue(phase));
      return values.join(" · ");
    });
    lines.push(["分阶段汇总", summaries.join("\n"), "wrap-anywhere"]);
  }
  return lines;
}

function jobDetailLines(job) {
  const lines = [
    ["项目", job.project],
    ["服务器", job.server],
    ["GPU", job.gpus?.length ? job.gpus.join(", ") : "待分配"],
  ];
  if (job.batch_id) lines.push(["批次", job.batch_id, "mono wrap-anywhere"]);
  if (job.purpose) lines.push(["实验目的", job.purpose, "wrap-anywhere"]);
  if (job.variant) lines.push(["实验条件", job.variant]);
  if (job.code_revision) lines.push(["代码版本（提交时填写）", job.code_revision, "mono wrap-anywhere"]);
  if (job.seed) lines.push(["随机种子", job.seed]);
  if (job.workload) lines.push(["作业类别", WORKLOADS[job.workload]]);
  if (job.state !== "queued") {
    if (job.detail_error) lines.push(["算力上报", "作业说明读取失败，无法判断"]);
    else if (job.explanation?.details?.report_status === "partial") lines.push(["算力上报", "日志不完整，可见部分没有算力记录"]);
    else if (job.explanation?.details?.report_status === "unavailable") lines.push(["算力上报", "日志不可用，无法判断"]);
    else lines.push(...computeLines(job.explanation?.details?.compute));
  }
  const {queue_wait: wait, progress: report, failure, memory_peaks: peaks} = job.explanation?.details || {};
  if (failure) {
    const label = FAILURE_LABELS[failure.category];
    lines.push(["失败线索", label ? `${label} · ${failure.evidence}` : "证据不足，请查看日志"]);
  }
  if (peaks?.length) {
    const observations = peaks.map(card => {
      const usage = card.observed_peak_mib == null ? "无有效样本"
        : `${formatMiB(card.observed_peak_mib)} · ${card.samples} 次采样`;
      return `GPU ${card.gpu_index} · ${usage} · 最长采样间隔 ${card.max_gap_seconds} 秒`;
    });
    lines.push(["逐卡显存峰值（观测下界）", observations.join("\n") + "\n短时峰值可能漏采", "wrap-anywhere"]);
  }
  if (wait) lines.push(["排队记录", describeQueueWait(wait), "wrap-anywhere"]);
  const { health, result, health_history: history } = job.explanation?.details?.observation || {};
  if (health) {
    lines.push(["运行观察", HEALTH_LABELS[health.status] || "无法判断"]);
    if (health.message) lines.push(["判断依据", health.message, "wrap-anywhere"]);
    if (health.last_activity_at) lines.push(["上次活动", formatDate(health.last_activity_at)]);
  }
  if (history?.length) {
    const transitions = history.map(entry =>
      `${formatDate(entry.observed_at)} · ${HEALTH_LABELS[entry.status] || "无法判断"}\n${entry.message}`);
    lines.push(["疑似异常记录", transitions.join("\n"), "wrap-anywhere"]);
  }
  if (result) {
    lines.push(["结果检查", RESULT_LABELS[result.status] || "结果未知"]);
    if (result.modified_at) lines.push(["结果修改时间", formatDate(result.modified_at)]);
    if (result.message) lines.push(["检查说明", result.message, "wrap-anywhere"]);
  }
  if (result?.path || job.result_path) lines.push(["结果位置", result?.path || job.result_path, "mono wrap-anywhere"]);
  const mode = placementMode(job);
  if (mode) lines.push(["调度方式", mode]);
  const peers = (job.explanation?.details?.gpus || [])
    .map((card) => ({
      index: card.allocated_index,
      others: (card.jobs || []).filter((peer) => peer.run_id !== job.id),
    }))
    .filter((card) => card.others.length)
    .map((card) => `GPU ${card.index}：${card.others.map((peer) => `${peer.run_id}（${
      peer.exclusive ? "独占" : "共享"} ${formatMiB(peer.memory_mib)}）`).join("、")}`);
  if (peers.length) lines.push(["同卡作业", peers.join("\n"), "wrap-anywhere"]);
  lines.push(["工作目录", job.working_directory, "mono wrap-anywhere"]);
  lines.push(["命令", job.command, "mono wrap-anywhere"]);
  lines.push(job.finished_at
    ? ["完成时间", formatDate(job.finished_at)]
    : [job.eta?.scope === "phase" ? "阶段预计结束" : "预计结束", formatJobEta(job)]);
  const progress = formatStructuredProgress({format: "gpuops_progress", progress: report})
    || (!job.finished_at && formatStructuredProgress(job.eta));
  if (progress) {
    const stale = report?.stale ? " · 超过 10 分钟未更新" : "";
    lines.push([job.finished_at ? "最后进度" : "阶段进度", progress + stale]);
  }
  if (!job.finished_at && job.eta) {
    const source = {
      submitted: "提交时长",
      logs: job.eta.format === "gpuops_progress" ? "GPUOps 结构化日志" : "日志进度",
    }[job.eta.source_kind];
    if (source) lines.push(["估计来源", source]);
    lines.push(["估计依据", processEtaDetails(job), "wrap-anywhere"]);
  }
  if (job.explanation?.message) {
    lines.push([job.explanation.waiting ? "等待原因" : "状态说明", job.explanation.message]);
  }
  const output = job.explanation?.details?.output_disk;
  if (output) {
    const free = output.free_bytes == null
      ? "容量未知"
      : `可用 ${Math.floor(output.free_bytes / (1024 * 1024))} MiB`;
    lines.push(["输出磁盘", `${output.directory} · ${free} · 合计需要 ${output.required_mib} MiB`, "wrap-anywhere"]);
  }
  if (job.explanation?.next_action) {
    lines.push([
      "建议操作",
      NEXT_ACTION_LABELS[job.explanation.next_action] || job.explanation.next_action,
    ]);
  }
  if (job.failure_reason && !job.explanation?.details?.failure_reason) {
    lines.push(["失败原因", job.failure_reason]);
  }
  if (job.cancel_requested_at) lines.push(["请求取消", formatDate(job.cancel_requested_at)]);
  if (job.cancel_reason) lines.push(["取消原因", job.cancel_reason, "wrap-anywhere"]);
  if (job.console_incomplete) {
    lines.push(["控制台日志", "磁盘空间或配额不足，部分输出可能未保存"]);
  }
  return lines;
}

// What happened and why comes first, then the log, then the settings behind it.
const DETAIL_GROUPS = [
  ["实验", ["项目", "批次", "作业类别", "实验目的", "实验条件", "随机种子", "代码版本（提交时填写）"]],
  ["资源", ["服务器", "GPU", "调度方式", "同卡作业", "排队记录", "逐卡显存峰值（观测下界）",
    "算力上报", "阶段平均吞吐", "MFU", "分阶段汇总", "上报提示", "输出磁盘"]],
  ["结果", ["结果检查", "检查说明", "结果修改时间", "结果位置"]],
  ["命令", ["工作目录", "命令"]],
];
const DETAIL_FIRST = [
  "失败线索", "失败原因", "等待原因", "状态说明", "建议操作", "取消原因", "请求取消", "控制台日志",
  "运行观察", "判断依据", "上次活动", "阶段进度", "最后进度",
];

function detailGroup(title, lines) {
  const section = element("section", "detail-group");
  section.appendChild(element("h4", "", title));
  const definitions = element("dl", "job-definitions");
  lines.forEach(([label, value, className]) => {
    definitions.appendChild(detailLine(label, value, className));
  });
  section.appendChild(definitions);
  return section;
}

function detailGroups(lines) {
  const place = new Map(DETAIL_GROUPS.flatMap(([title, labels]) => labels.map((label) => [label, title])));
  const order = [...DETAIL_FIRST, ...DETAIL_GROUPS.flatMap(([, labels]) => labels)];
  const rank = (label) => (order.includes(label) ? order.indexOf(label) : DETAIL_FIRST.length - 0.5);
  const sorted = [...lines].sort((a, b) => rank(a[0]) - rank(b[0]));
  // A label without a group belongs to the current state, so nothing is dropped.
  const inGroup = (title) => sorted.filter(([label]) => place.get(label) === title);
  return {
    current: detailGroup("现状", inGroup(undefined)),
    settings: DETAIL_GROUPS.map(([title]) => [title, inGroup(title)])
      .filter(([, members]) => members.length)
      .map(([title, members]) => detailGroup(title, members)),
  };
}

function detailProgress(job) {
  const report = job.explanation?.details?.progress;
  const progress = structuredProgress({ format: "gpuops_progress", progress: report })
    || structuredProgress(job.eta);
  if (job.finished_at || !progress?.total) return null;
  const track = meterTrack(progress.current / progress.total);
  track.className = "meter-track job-progress";
  track.setAttribute("role", "progressbar");
  track.setAttribute("aria-label", "阶段进度");
  track.setAttribute("aria-valuemax", String(progress.total));
  track.setAttribute("aria-valuenow", String(progress.current));
  return track;
}

// On narrow screens the detail sits below the list, so it needs a way back.
function detailBack(job) {
  const back = element(
    "button", `text-button detail-back${state.selectedFrom ? " is-return" : ""}`,
    { recap: "‹ 返回项目回顾", overview: "‹ 返回总览" }[state.selectedFrom] || "‹ 返回列表",
  );
  back.type = "button";
  back.dataset.focusKey = "back";
  back.addEventListener("click", () => {
    if (state.selectedFrom) {
      setView(state.selectedFrom);
      focusByKey(byId(`view-${state.selectedFrom}`), state.selectedFrom === "overview"
        ? runningJobKey(state.selectedJobServer, job.id) : `job:${state.selectedJobServer}:${job.id}`);
      return;
    }
    const row = Array.from(byId("queue-body").children).find((item) => item.dataset.jobId === job.id);
    (row || byId("queue-region")).scrollIntoView({ block: "center" });
    row?.focus({ preventScroll: true });
  });
  return back;
}

function renderJob(job) {
  if (state.selectedJobId === job.id) {
    state.selectedJobAutoRefresh = DETAIL_POLLING_STATES.has(job.raw_state);
  }
  if (!CANCELLABLE_STATES.has(job.raw_state)) {
    state.cancellingJobIds.delete(job.id);
    state.cancellationErrors.delete(job.id);
  }
  // Compare only what is shown: Workers stamp each explanation with a new
  // observed_at, which must not redraw an otherwise unchanged panel.
  const status = job.raw_state === "cancel_requested" ? "cancel_requested" : job.state;
  const cancellable = CANCELLABLE_STATES.has(job.raw_state);
  const cancelling = state.cancellingJobIds.has(job.id);
  const lines = jobDetailLines(job);
  const logText = job.logs?.join("\n") || "暂无日志";
  const errors = [
    job.log_error && `无法读取日志：${job.log_error}`,
    job.detail_error && `无法刷新作业说明：${job.detail_error}`,
  ].filter(Boolean);
  const cancelError = state.cancellationErrors.get(job.id);
  if (!changed("job", [
    job.id, job.name, status, cancellable, cancelling, lines, logText, errors, cancelError,
    state.selectedFrom,
  ])) return;

  const detail = byId("job-detail");
  const previousLog = detail.querySelector(".log-output");
  // Follow new output only when the reader was already at the bottom.
  const followLog = !previousLog || previousLog.dataset.jobId !== job.id
    || previousLog.scrollHeight - previousLog.scrollTop - previousLog.clientHeight < 24;
  const previousScroll = previousLog?.scrollTop;
  const header = element("div", "job-detail-header");
  const titleBlock = document.createElement("div");
  titleBlock.appendChild(element("h3", "", job.name));
  titleBlock.appendChild(element("span", "subdued mono", job.id));
  header.appendChild(titleBlock);
  const actions = element("div", "job-actions");
  actions.appendChild(statusPill(status));
  if (cancellable) {
    const cancelButton = element("button", "danger-button", cancelling ? "正在取消..." : "取消");
    cancelButton.type = "button";
    cancelButton.dataset.focusKey = "cancel";
    cancelButton.disabled = cancelling;
    cancelButton.addEventListener("click", () => cancelJob(job, cancelButton));
    actions.appendChild(cancelButton);
  }
  header.appendChild(actions);

  const groups = detailGroups(lines);
  const progress = detailProgress(job);

  const logHeading = element("div", "log-heading");
  logHeading.appendChild(element("h4", "", "日志"));
  logHeading.appendChild(element("span", "subdued", `${job.logs?.length || 0} 行`));
  const log = element("pre", "log-output");
  log.dataset.jobId = job.id;
  log.textContent = logText;

  replaceKeepingFocus(detail, [
    detailBack(job), header, ...(progress ? [progress] : []),
    groups.current, logHeading, log, ...groups.settings,
  ]);
  log.scrollTop = followLog ? log.scrollHeight : previousScroll;
  if (cancelError) detail.prepend(element("div", "error-banner cancel-error", cancelError));
  errors.forEach((message) => detail.appendChild(element("div", "error-banner", message)));
}

async function cancelJob(job, button) {
  if (state.cancellingJobIds.has(job.id)) return;
  if (!window.confirm(`确认取消作业 ${job.name}？`)) return;
  state.cancellingJobIds.add(job.id);
  state.cancellationErrors.delete(job.id);
  byId("job-detail").querySelector(".cancel-error")?.remove();
  button.disabled = true;
  button.textContent = "正在取消...";
  let accepted = false;
  try {
    const response = await fetch(jobUrl(job.id, job.server, "/cancel"), {
      method: "POST",
      headers: { Accept: "application/json" },
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `HTTP ${response.status}`);
    }
    accepted = true;
    if (state.selectedJobId === job.id) {
      // Discard any detail response that started before cancellation was accepted.
      state.detailRequestId += 1;
      state.pendingDetailJobId = null;
    }
    await refresh({ forceDetails: true });
  } catch (error) {
    const errorText = `无法取消作业：${error.message}`;
    state.cancellationErrors.set(job.id, errorText);
    const message = element("div", "error-banner cancel-error", errorText);
    forget("job");
    if (state.selectedJobId === job.id) byId("job-detail").prepend(message);
  } finally {
    // An accepted request stays disabled until a detail response confirms the
    // state change, even if the overview refresh finishes first.
    if (!accepted) state.cancellingJobIds.delete(job.id);
    if (!accepted && state.selectedJobId === job.id) {
      const currentButton = byId("job-detail").querySelector(".danger-button");
      if (currentButton) {
        currentButton.disabled = false;
        currentButton.textContent = "取消";
      }
    }
  }
}

function jobUrl(jobId, server, suffix = "") {
  const path = `/api/v1/jobs/${encodeURIComponent(jobId)}${suffix}`;
  return server ? `${path}?server=${encodeURIComponent(server)}` : path;
}

async function selectJob(jobId, {
  autoRefresh = true, server = null, reveal = false, from = null,
} = {}) {
  if (state.view !== "queue") setView("queue");
  state.selectedJobId = jobId;
  state.selectedJobServer = server;
  state.selectedJobAutoRefresh = autoRefresh;
  state.selectedFrom = from;
  document.querySelectorAll(".queue-row").forEach((row) => {
    row.classList.toggle("is-selected", row.dataset.jobId === jobId);
  });
  // Beside the list the panel is already in view; below it, bring it up once it has content.
  const stacked = reveal && window.matchMedia(STACKED_LAYOUT).matches;
  await refreshSelectedJob({ showLoading: true });
  if (stacked && state.selectedJobId === jobId) byId("job-detail").scrollIntoView({ block: "start" });
}

async function refreshSelectedJob({ showLoading = false } = {}) {
  const jobId = state.selectedJobId;
  if (!jobId) return;
  if (!showLoading && state.pendingDetailJobId === jobId) return;
  const requestId = ++state.detailRequestId;
  state.pendingDetailJobId = jobId;
  const detail = byId("job-detail");
  if (showLoading) {
    forget("job");
    detail.replaceChildren(element("div", "loading-row", "正在读取作业详情…"));
  }
  try {
    const job = await fetchJson(jobUrl(jobId, state.selectedJobServer));
    if (state.selectedJobId === jobId && requestId === state.detailRequestId) renderJob(job);
  } catch (error) {
    if (state.selectedJobId === jobId && requestId === state.detailRequestId) {
      const warning = element("div", "error-banner detail-error", `无法读取作业详情：${error.message}`);
      forget("job");
      if (showLoading) detail.replaceChildren(warning);
      else {
        detail.querySelector(".detail-error")?.remove();
        detail.prepend(warning);
      }
    }
  } finally {
    if (requestId === state.detailRequestId) state.pendingDetailJobId = null;
  }
}

async function fetchJson(url) {
  const response = await fetch(url, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

function updateConnection() {
  const polls = Object.values(state.polls);
  const failed = polls.filter((poll) => poll.error);
  if (failed.length) {
    const offline = ["snapshot", "queue", "health"].every((key) => state.polls[key]?.error);
    setConnection(offline ? "offline" : "degraded", offline ? "连接失败" : "部分数据异常");
  } else if (state.polls.health?.unconfigured) {
    setConnection("degraded", "未接入服务器");
  } else if (polls.some((poll) => poll.degraded)) {
    setConnection("degraded", "部分数据异常");
  } else if (state.polls.snapshot?.succeeded && state.polls.queue?.succeeded
      && state.polls.health?.succeeded) {
    setConnection("online", "已连接");
  }
  byId("refresh-button").classList.toggle("is-spinning", polls.some((poll) => poll.pending));
}

async function refreshStream(key, url, render, errorId, label, { force = false } = {}) {
  const poll = state.polls[key] ||= { pending: false, succeeded: false };
  if (poll.pending) {
    // A forced read (manual refresh, cancellation) must not be dropped while an
    // older poll is in flight; run it as soon as that poll finishes.
    if (force) poll.rerun = () => refreshStream(key, url, render, errorId, label, { force });
    return;
  }
  poll.pending = true;
  updateConnection();
  try {
    const payload = await fetchJson(url);
    if (poll.superseded) return;
    render(payload);
    poll.succeeded = true;
    poll.error = null;
    poll.unconfigured = key === "health" && payload.reason === "no_servers_registered";
    poll.degraded = (key === "health" && payload.status !== "ok")
      || payload.servers?.some((server) => (server.online === false && !server.loading)
        || ["offline", "degraded"].includes(server.status));
    if (errorId) byId(errorId).replaceChildren();
    const lastRefresh = byId("last-refresh");
    lastRefresh.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    lastRefresh.title = "最近收到数据";
  } catch (error) {
    poll.error = error.message;
    const message = `${label}刷新失败：${error.message}；${poll.succeeded ? "保留上次数据，等待重试" : "等待重试"}`;
    if (errorId) byId(errorId).replaceChildren(element("div", "error-banner", message));
    if (key === "eta") byId("eta-update").textContent = message;
  } finally {
    poll.superseded = false;
    poll.pending = false;
    updateConnection();
  }
  const rerun = poll.rerun;
  poll.rerun = null;
  if (rerun) await rerun();
}

async function refresh({ manual = false, forceDetails = false } = {}) {
  if (state.view === "queue" && (manual || forceDetails || state.selectedJobAutoRefresh)) {
    refreshSelectedJob();
  }
  if (manual && state.view === "recap") loadRecap({ force: true });
  if (manual && state.view !== "recap" && state.queueMode === "history") {
    loadHistory({
      cursor: state.historyCursor,
      previousCursors: state.historyPreviousCursors,
      resetSelection: false,
    });
  }
  // Each stream renders as soon as it returns and has its own overlap guard.
  await Promise.all([
    refreshStream("snapshot", "/api/v1/snapshot", renderSnapshot, "snapshot-refresh-error", "GPU 数据"),
    refreshStream(
      "queue",
      manual || forceDetails ? "/api/v1/queue?fresh=true" : "/api/v1/queue",
      renderQueue,
      "queue-refresh-error",
      "当前队列",
      { force: manual || forceDetails },
    ),
    refreshStream("health", "/healthz", () => {}, null, "健康检查"),
    refreshStream("eta", "/api/v1/process-etas", renderProcessEtas, null, "日志估时"),
    state.view === "overview" && refreshRunning(),
  ]);
}

// Each host behind this read costs an SSH call, so only the open overview asks for it.
function refreshRunning() {
  return refreshStream(
    "running", "/api/v1/running", renderRunning, "running-refresh-error", "运行作业",
  );
}

function setView(viewName) {
  const previous = state.view;
  if (previous !== viewName) state.scroll[previous] = window.scrollY;
  state.view = viewName;
  document.querySelectorAll(".tab-button").forEach((button) => {
    const selected = button.dataset.view === viewName;
    button.classList.toggle("is-active", selected);
    button.setAttribute("aria-selected", String(selected));
  });
  document.querySelectorAll(".view").forEach((view) => {
    const selected = view.id === `view-${viewName}`;
    view.classList.toggle("is-active", selected);
    view.hidden = !selected;
  });
  if (viewName === "recap") loadRecap();
  if (previous === viewName) return;
  if (viewName === "overview") refreshRunning();
  else if (state.polls.running) Object.assign(state.polls.running, { error: null, degraded: false });
  // Coming back to history reads the current page again; its earlier pages may have moved.
  if (viewName === "queue" && state.queueMode === "history") {
    loadHistory({
      cursor: state.historyCursor,
      previousCursors: state.historyPreviousCursors,
      resetSelection: false,
    });
  }
  window.scrollTo(0, state.scroll[viewName] || 0);
}

document.querySelectorAll(".tab-button").forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});
document.querySelectorAll(".queue-mode-button").forEach((button) => {
  button.addEventListener("click", () => setQueueMode(button.dataset.queueMode));
});
byId("recap-since").addEventListener("change", (event) => {
  state.recapSince = event.target.value;
  loadRecap();
});
byId("recap-project").addEventListener("change", renderRecapProjects);
byId("recap-search").addEventListener("input", renderRecapJobs);
byId("recap-issues").addEventListener("change", renderRecapJobs);
byId("history-project").addEventListener("change", changeHistoryProject);
byId("history-previous").addEventListener("click", showPreviousHistoryPage);
byId("history-next").addEventListener("click", showNextHistoryPage);
byId("running-toggle").addEventListener("click", toggleRunning);
byId("refresh-button").addEventListener("click", () => refresh({ manual: true }));

const pollInterval = Number(document.body.dataset.pollInterval) || 5000;
// A hidden tab stops polling; showing it again refreshes at once.
function refreshIfVisible() {
  return document.hidden ? Promise.resolve() : refresh();
}
refreshIfVisible();
window.setInterval(refreshIfVisible, pollInterval);
document.addEventListener("visibilitychange", refreshIfVisible);
