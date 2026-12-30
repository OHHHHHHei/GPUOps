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
  historyProject: "",
  historyCursor: null,
  historyPreviousCursors: [],
  historyRequestId: 0,
  historyLoading: false,
  recapRequestId: 0,
  recap: null,
  view: "overview",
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

function formatDate(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date);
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

// Text over a thin bar; without a usable ratio only the text is shown.
function meter(text, ratio, { warnAt = Infinity } = {}) {
  if (!Number.isFinite(ratio)) return text;
  const wrap = element("div", `meter${ratio >= warnAt ? " is-high" : ""}`);
  wrap.appendChild(element("span", "meter-value", text));
  const track = element("span", "meter-track");
  const fill = element("span", "meter-fill");
  fill.style.width = `${Math.round(Math.min(1, Math.max(0, ratio)) * 100)}%`;
  track.appendChild(fill);
  wrap.appendChild(track);
  return wrap;
}

function renderSummary(summary) {
  ["idle", "busy", "residual", "unknown", "offline"].forEach((key) => {
    byId(`summary-${key}`).textContent = summary?.[key] ?? "-";
  });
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
  const process = renderProcesses(gpu);
  row.appendChild(valueCell("GPU", String(gpu.index), "gpu-index"));
  row.appendChild(valueCell("实测状态", statusPill(gpu.status)));
  const utilization = gpu.utilization_percent;
  row.appendChild(valueCell("利用率", Number.isFinite(utilization)
    ? meter(`${utilization}%`, utilization / 100) : "-", "numeric"));
  row.appendChild(valueCell("显存", meter(
    formatMemory(gpu.memory_used_mib, gpu.memory_total_mib),
    Number.isFinite(gpu.memory_used_mib) && gpu.memory_total_mib > 0
      ? gpu.memory_used_mib / gpu.memory_total_mib : NaN,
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
      : formatDate(server.last_seen),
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
  list.replaceChildren(...sections);
  sections.forEach((section) => {
    const left = scrollLeft.get(section.dataset.serverId);
    const wrap = Array.from(section.children).find((child) => child.className === "table-scroll");
    if (wrap && left) wrap.scrollLeft = left;
  });
}

function renderProcessEtas(payload) {
  state.processEtas = new Map(payload.servers.flatMap((server) =>
    server.processes.map((process) => [`${server.id}:${process.pid}`, process])));
  const etaUpdate = byId("eta-update");
  etaUpdate.textContent = `估时 ${formatDate(payload.updated_at)}`;
  etaUpdate.title = "日志估时检查时间；每条估时的日志采样时间见悬停说明";
  if (state.snapshot) renderGpuServers(state.snapshot);
}

function renderSnapshot(snapshot) {
  state.snapshot = snapshot;
  renderSummary(snapshot.summary);
  byId("snapshot-time").textContent = `采集 ${formatDate(snapshot.generated_at)}`;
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
  jobCell.appendChild(element("span", "subdued mono", item.id));
  row.appendChild(jobCell);

  const placement = item.gpus?.length
    ? `${item.server} / GPU ${item.gpus.join(", ")}`
    : `${item.server} / 待分配`;
  const placementCell = valueCell("服务器 / GPU", placement);
  const mode = placementMode(item);
  if (mode) placementCell.appendChild(element("span", "subdued placement-mode", mode));
  row.appendChild(placementCell);
  if (queueMode === "history") {
    row.appendChild(valueCell("项目", item.project, "history-project-cell"));
    row.appendChild(valueCell("优先级", item.priority));
    row.appendChild(valueCell("完成", formatDate(item.finished_at)));
  } else {
    row.appendChild(valueCell("优先级", item.priority));
    row.appendChild(valueCell("开始", item.estimated_start
      ? formatDate(item.estimated_start) : "等待调度"));
    const end = valueCell("预计结束", formatJobEta(item));
    const progress = item.eta?.source_kind === "submitted" && formatStructuredProgress(item.eta);
    end.title = [processEtaDetails(item), progress].filter(Boolean).join("\n");
    row.appendChild(end);
  }

  const select = () => selectJob(item.id, {
    autoRefresh: queueMode === "active",
    server: item.server,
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
  byId("queue-time").textContent = `更新 ${formatDate(queue.updated_at)}`;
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

function renderHistoryLoading() {
  forget("queue");
  renderQueueHead("history");
  byId("queue-time").textContent = "";
  byId("queue-errors").replaceChildren();
  const row = document.createElement("tr");
  const cell = valueCell("", "加载中…", "loading-row");
  cell.colSpan = 6;
  row.appendChild(cell);
  byId("queue-body").replaceChildren(row);
}

async function loadHistory({
  cursor = null,
  previousCursors = [],
  resetSelection = true,
  preservePageOnError = true,
} = {}) {
  const requestId = ++state.historyRequestId;
  const previousPage = preservePageOnError ? state.historyPage : null;
  state.historyLoading = true;
  if (resetSelection) clearJobSelection();
  renderHistoryLoading();
  updateHistoryControls();
  try {
    const history = await fetchJson(historyUrl(state.historyProject, cursor));
    if (requestId !== state.historyRequestId || state.queueMode !== "history") return;
    state.historyPage = history;
    state.historyCursor = cursor;
    state.historyPreviousCursors = previousCursors;
    renderHistoryProjectOptions(history.projects);
    renderQueuePage(history, "history");
  } catch (error) {
    if (requestId !== state.historyRequestId || state.queueMode !== "history") return;
    if (previousPage) renderQueuePage(previousPage, "history");
    else {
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
  });
}

async function showPreviousHistoryPage() {
  if (!state.historyPreviousCursors.length || state.historyLoading) return;
  const previousCursors = state.historyPreviousCursors.slice(0, -1);
  await loadHistory({
    cursor: state.historyPreviousCursors[state.historyPreviousCursors.length - 1],
    previousCursors,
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
  return job.eta ? formatProcessEta(job) : formatDate(job.estimated_end);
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

function recapJob(job) {
  const row = element("button", "recap-job");
  row.type = "button";
  const status = { succeeded: "已成功", starting: "启动中", leased: "已分配" }[job.status]
    || STATUS_LABELS[job.status] || "未知";
  const health = job.observation?.health;
  const result = job.observation?.result;
  const flags = [status];
  if (health) flags.push(HEALTH_LABELS[health.status] || "无法判断");
  if (result) flags.push(RESULT_LABELS[result.status] || "结果未知");
  if (job.observation?.health_history?.length) flags.push("曾疑似异常");
  if (job.result_path_reused) flags.push("多次使用同一路径");
  if (job.console_incomplete) flags.push("日志不完整");
  if (job.observation_error) flags.push("详情不可用");
  if (job.supervisor_exited_at) flags.push("进程已退出，等待队列确认");
  const identity = element("span", "recap-identity");
  identity.appendChild(element("strong", "", [job.name, job.variant, job.seed && `seed ${job.seed}`].filter(Boolean).join(" · ")));
  if (job.workload) identity.appendChild(element("span", "", WORKLOADS[job.workload]));
  if (job.purpose) identity.appendChild(element("span", "", job.purpose));
  if (job.code_revision) identity.appendChild(element("span", "mono wrap-anywhere", "版本 " + job.code_revision));
  if (result?.path || job.result_path) identity.appendChild(element("span", "mono", result?.path || job.result_path));
  row.appendChild(identity);
  const signals = element("span", job.issues.length ? "recap-caution" : "");
  signals.appendChild(element("span", "", flags.join(" · ")));
  if (health?.message) signals.appendChild(element("small", "", health.message));
  if (job.cancel_reason) signals.appendChild(element("small", "", `取消原因 · ${job.cancel_reason}`));
  row.appendChild(signals);
  row.appendChild(element("span", "recap-server", `${job.server_id} · ${(job.gpu_seconds / 3600).toFixed(2)} 卡时`));
  row.title = job.run_id;
  row.addEventListener("click", () => openRecapJob(job));
  return row;
}

const WORKLOADS = { training: "训练", evaluation: "评测", inference: "推理", other: "其他", unlabeled: "未标记" };

function openRecapJob(job) {
  setView("queue");
  selectJob(job.run_id, { autoRefresh: !job.finished_at && job.status !== "failed", server: job.server_id });
  byId("job-detail").scrollIntoView({ block: "nearest" });
}

function renderUsage(totals, trend, failures) {
  const block = element("div", "card recap-usage");
  const chart = element("div", "usage-chart");
  const groups = totals.by_workload || {};
  const training = groups.training;
  const coverage = totals.labeled_percent;
  const label = coverage == null ? "暂无卡时" : `已标记 ${coverage}% 的作业卡时`;
  const total = coverage == null ? "—" : training?.job_gpu_hours > 0 ? training.card_hours.toFixed(2) :
    groups.unlabeled?.job_gpu_hours > 0 || coverage < 100 ? "未见标记" : "0.00";
  const heading = element("div", "usage-heading");
  heading.appendChild(element("strong", "", "训练去重卡时  " + total));
  heading.appendChild(element("span", "", label));
  chart.appendChild(heading);
  const points = trend || [];
  const max = Math.max(...points.map(p => p.card_hours), 0);
  if (max > 0) {
    const bars = element("div", "usage-bars");
    const readout = element("div", "usage-caption");
    const period = `${formatDate(points[0].from).slice(0, 11)} – ${formatDate(points.at(-1).to).slice(0, 11)}`;
    const legend = `${period} · 各时段去重卡时${training ? "，深色为训练" : ""} · 最高 ${max.toFixed(2)}`;
    readout.textContent = legend;
    for (const point of points) {
      const segment = element("div", "usage-bin");
      const bar = element("span", "usage-bar");
      bar.style.height = (100 * point.card_hours / max) + "%";
      const train = element("span", "usage-training");
      train.style.height = (point.card_hours ? 100 * point.training_card_hours / point.card_hours : 0) + "%";
      bar.appendChild(train);
      segment.appendChild(bar);
      const tip = `${formatDate(point.from).slice(0, 11)} – ${formatDate(point.to).slice(0, 11)} · 合计 ${point.card_hours.toFixed(2)} 卡时`
        + (training ? ` · 训练 ${point.training_card_hours.toFixed(2)} 卡时` : "");
      segment.setAttribute("aria-label", tip);
      segment.tabIndex = 0;
      const show = () => { readout.textContent = tip; };
      const reset = () => { readout.textContent = legend; };
      segment.addEventListener("mouseenter", show);
      segment.addEventListener("focus", show);
      segment.addEventListener("mouseleave", reset);
      segment.addEventListener("blur", reset);
      bars.appendChild(segment);
    }
    chart.appendChild(bars);
    chart.appendChild(readout);
  }
  const labels = Object.keys(WORKLOADS).filter(key => groups[key])
    .map(key => `${WORKLOADS[key]} ${groups[key].card_hours.toFixed(2)}`);
  if (labels.length) chart.appendChild(element("span", "usage-category", labels.join("  ·  ") + " 卡时"));
  block.appendChild(chart);
  const list = element("div", "usage-losses");
  const failed = totals.gpu_hours_by_status?.failed || 0;
  list.appendChild(element("strong", "", `失败作业卡时  ${failed.toFixed(2)}`));
  if (failures?.length) {
    list.appendChild(element("span", "usage-caption", "消耗最高的失败作业 · 点击查看详情"));
    for (const job of failures) {
      const button = element("button", "usage-link");
      button.type = "button";
      button.title = job.server_id + " · " + job.run_id;
      button.appendChild(element("span", "", job.project + " · " + job.run_id));
      button.appendChild(element("strong", "", job.job_gpu_hours.toFixed(2)));
      button.addEventListener("click", () => openRecapJob({...job, status: "failed"}));
      list.appendChild(button);
    }
  } else {
    list.appendChild(element("span", "usage-caption", "该时段没有消耗卡时的失败作业"));
  }
  block.appendChild(list);
  return block;
}

function renderRecapOverview(data, project) {
  const overview = byId("recap-overview");
  const totals = project || data.totals;
  const decisions = project ? project.needs_user : data.projects.reduce((n, p) => n + p.needs_user, 0);
  const metrics = element("div", "recap-metrics");
  for (const [label, value] of [["作业数", totals.count], ["待你决定", decisions],
    ["需查看", totals.issues], ["去重后卡时", totals.card_hours.toFixed(2)]]) {
    const metric = element("div", "card recap-metric");
    metric.appendChild(element("span", "", label));
    metric.appendChild(element("strong", "", value));
    metrics.appendChild(metric);
  }
  overview.replaceChildren(metrics);
  if (data.partial) {
    const hosts = [...new Set(data.errors.map(error => error.server_id))].join("、");
    const message = [hosts && `${hosts} 的数据不完整`, data.invalid_local_records && `${data.invalid_local_records} 条本地记录不可读`];
    overview.appendChild(element("p", "recap-caution", message.filter(Boolean).join("，") || "仅显示部分数据"));
  }
  const scope = project || data;
  if (totals.count) overview.appendChild(renderUsage(totals, scope.trend, scope.top_failures));
  overview.appendChild(element("p", "", `截至 ${formatDate(data.to)} · 作业卡时按任务分别累计。总量、各类别和各项目分别去重，不能相加。首尾时段只计窗口内的时间。`));
}

function renderRecapProjects() {
  const container = byId("recap-projects");
  container.replaceChildren();
  const selected = byId("recap-project").value;
  if (state.recap) renderRecapOverview(state.recap, state.recap.projects.find(p => p.project === selected));
  for (const project of state.recap?.projects || []) {
    if (selected && selected !== project.project) continue;
    const card = element("article", "card recap-card");
    const head = element("div", "recap-heading");
    head.appendChild(element("h3", "", project.project));
    const stats = [`${project.count} 个作业`, `${project.job_gpu_hours.toFixed(2)} 作业卡时`, `去重后 ${project.card_hours.toFixed(2)} 卡时`,
      `累计等待 ${formatDuration(project.wait_hours * 3600)}`];
    if (project.by_workload?.training) stats.push(`训练去重 ${project.by_workload.training.card_hours.toFixed(2)} 卡时`);
    head.appendChild(element("span", "", stats.join(" · ")));
    card.appendChild(head);
    for (const note of project.notes) {
      const line = element("div", note.needs_user ? "recap-note recap-decision" : "recap-note");
      line.appendChild(element("strong", "", note.needs_user ? "待你决定" : "结论"));
      line.appendChild(element("span", "", note.summary));
      line.appendChild(element("small", "", [note.id, formatDate(note.at)].filter(Boolean).join(" · ")));
      card.appendChild(line);
    }
    const batches = new Map();
    for (const job of project.jobs) {
      const id = job.batch_id || "";
      if (!batches.has(id)) batches.set(id, []);
      batches.get(id).push(job);
    }
    for (const [id, jobs] of batches) {
      const section = element("details", "recap-batch");
      const issues = jobs.filter(job => job.issues.length).length;
      const summary = element("summary", "", `${id ? "批次 " + id : "独立作业"} · ${jobs.length} 项`);
      if (issues) summary.appendChild(element("strong", "recap-caution", ` · ${issues} 项需查看`));
      section.open = issues > 0 || jobs.length <= 5;
      section.appendChild(summary);
      for (const job of jobs) section.appendChild(recapJob(job));
      card.appendChild(section);
    }
    container.appendChild(card);
  }
  if (!container.children.length) container.appendChild(element("div", "empty-state", "该时段暂无可显示的作业"));
}

async function loadRecap() {
  const id = ++state.recapRequestId;
  const overview = byId("recap-overview");
  const projects = byId("recap-project");
  const since = byId("recap-since").value || "24h";
  projects.disabled = true;
  overview.replaceChildren(element("p", "", "正在读取队列和历史记录…"));
  byId("recap-projects").replaceChildren();
  try {
    const data = await fetchJson(`/api/v1/recap?since=${encodeURIComponent(since)}`);
    if (id !== state.recapRequestId) return;
    state.recap = data;
    const selected = projects.value;
    projects.replaceChildren(element("option", "", "全部项目"));
    projects.children[0].value = "";
    for (const project of data.projects) {
      const option = element("option", "", project.project);
      option.value = project.project;
      projects.appendChild(option);
    }
    projects.value = data.projects.some(p => p.project === selected) ? selected : "";
    renderRecapProjects();
  } catch (error) {
    if (id === state.recapRequestId) overview.replaceChildren(element("p", "recap-caution", `项目回顾读取失败 · ${error.message}`));
  } finally {
    if (id === state.recapRequestId) projects.disabled = false;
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

function computeLines(compute) {
  if (!compute) return [["算力上报", "未上报"]];
  const issues = {
    invalid_record: "上报记录无效",
    no_work_reported: "尚无可计算的工作量",
    gpu_unknown: "分配卡型号未知",
    peak_unknown: "该型号或精度暂无理论峰值",
    above_peak: "高于理论峰值，请核对 FLOPs 口径、精度和计时",
  };
  if (!compute.phase) return [["算力上报", issues[compute.issue] || "未上报"]];
  const elapsed = compute.elapsed_seconds < 60 ? `${compute.elapsed_seconds} 秒` : formatDuration(compute.elapsed_seconds);
  const lines = [["算力上报", `${compute.phase} · ${compute.precision} · ${elapsed} · ${formatDate(compute.observed_at)}`]];
  if (compute.tflops_per_second != null) {
    const average = compute.gpu_count > 1 ? ` · ${compute.gpu_count} 卡平均 ${compute.tflops_per_second_per_gpu} TFLOP/s` : "";
    lines.push(["阶段平均吞吐", `${compute.tflops_per_second} TFLOP/s` + average]);
  }
  const parts = [];
  if (compute.mfu_percent != null) {
    parts.push(`${compute.mfu_percent}%`, `稠密峰值合计 ${compute.peak_tflops} TFLOP/s`);
    if (compute.allows_sharing) parts.push("允许共享，按整卡峰值计算");
  }
  if (compute.gpu_models?.length) parts.push(compute.gpu_models.join("、"));
  if (compute.issue) parts.push(issues[compute.issue]);
  lines.push(["MFU", parts.join(" · "), "wrap-anywhere"]);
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
    cancelButton.disabled = cancelling;
    cancelButton.addEventListener("click", () => cancelJob(job, cancelButton));
    actions.appendChild(cancelButton);
  }
  header.appendChild(actions);

  const definitions = element("dl", "job-definitions");
  lines.forEach(([label, value, className]) => {
    definitions.appendChild(detailLine(label, value, className));
  });

  const logHeading = element("div", "log-heading");
  logHeading.appendChild(element("h4", "", "日志"));
  logHeading.appendChild(element("span", "subdued", `${job.logs?.length || 0} 行`));
  const log = element("pre", "log-output");
  log.dataset.jobId = job.id;
  log.textContent = logText;

  detail.replaceChildren(header, definitions, logHeading, log);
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

async function selectJob(jobId, { autoRefresh = true, server = null } = {}) {
  state.selectedJobId = jobId;
  state.selectedJobServer = server;
  state.selectedJobAutoRefresh = autoRefresh;
  document.querySelectorAll(".queue-row").forEach((row) => {
    row.classList.toggle("is-selected", row.dataset.jobId === jobId);
  });
  await refreshSelectedJob({ showLoading: true });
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
    detail.replaceChildren(element("div", "loading-row", "加载中…"));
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
      || payload.servers?.some((server) => server.online === false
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
  if (manual || forceDetails || state.selectedJobAutoRefresh) refreshSelectedJob();
  if (manual && state.view === "recap") loadRecap();
  if (manual && state.view !== "recap" && state.queueMode === "history") {
    loadHistory({
      cursor: state.historyCursor,
      previousCursors: state.historyPreviousCursors,
      resetSelection: false,
    });
  }
  // Each stream renders as soon as it returns and has its own overlap guard.
  await Promise.all([
    refreshStream("snapshot", "/api/v1/snapshot", renderSnapshot, "snapshot-refresh-error", "GPU"),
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
  ]);
}

function setView(viewName) {
  state.view = viewName;
  if (viewName === "recap") loadRecap();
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
}

document.querySelectorAll(".tab-button").forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});
document.querySelectorAll(".queue-mode-button").forEach((button) => {
  button.addEventListener("click", () => setQueueMode(button.dataset.queueMode));
});
byId("recap-since").addEventListener("change", loadRecap);
byId("recap-project").addEventListener("change", renderRecapProjects);
byId("history-project").addEventListener("change", changeHistoryProject);
byId("history-previous").addEventListener("click", showPreviousHistoryPage);
byId("history-next").addEventListener("click", showNextHistoryPage);
byId("refresh-button").addEventListener("click", () => refresh({ manual: true }));

const pollInterval = Number(document.body.dataset.pollInterval) || 5000;
// A hidden tab stops polling; showing it again refreshes at once.
function refreshIfVisible() {
  return document.hidden ? Promise.resolve() : refresh();
}
refreshIfVisible();
window.setInterval(refreshIfVisible, pollInterval);
document.addEventListener("visibilitychange", refreshIfVisible);
