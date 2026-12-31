const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = readFileSync(resolve(__dirname, "../src/gpuops/web/static/app.js"), "utf8");

class Element {
  constructor() {
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.classes = new Set();
    this.classList = {
      add: (name) => this.classes.add(name),
      remove: (name) => this.classes.delete(name),
      toggle: (name, on) => (on ? this.classes.add(name) : this.classes.delete(name)),
    };
  }
  appendChild(child) { child.parent = this; this.children.push(child); }
  replaceChildren(...children) {
    this.children.forEach((child) => { child.parent = null; });
    this.children = [];
    children.forEach((child) => this.appendChild(child));
  }
  prepend(child) { child.parent = this; this.children.unshift(child); }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this);
    this.parent = null;
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  contains(node) { return node === this || this.children.some((child) => child.contains(node)); }
  focus(options) { this.focusOptions = options ?? {}; this.onfocus?.(); }
  scrollIntoView(options) { this.scrolledIntoView = options; }
  addEventListener(type, listener) { this[`on${type}`] = listener; }
  showModal() { this.open = true; }
  close() { this.open = false; }
  matches(selector) {
    if (selector === "[data-focus-key]") return this.dataset.focusKey !== undefined;
    return Boolean(this.className?.split(" ").includes(selector.slice(1)));
  }
  querySelectorAll(selector) {
    return this.children.flatMap((child) => [
      ...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector),
    ]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
}

function job(id, content, extra = {}) {
  return { id, name: id, state: "running", raw_state: "running", logs: [content], ...extra };
}

function queueItem(id, extra = {}) {
  return {
    id,
    name: id,
    state: "finished",
    raw_state: "succeeded",
    server: "gpu01",
    gpus: [0],
    project: "project-a",
    priority: "normal",
    finished_at: "2026-09-20T12:00:00Z",
    ...extra,
  };
}

function response(payload) {
  return { ok: true, json: async () => payload };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function server(id, extra = {}) {
  return {
    id,
    label: id.toUpperCase(),
    status: "online",
    stale: false,
    last_seen: "2026-09-20T10:00:00Z",
    error: null,
    error_code: null,
    gpus: [],
    ...extra,
  };
}

function texts(node) {
  return [node.textContent || "", ...node.children.flatMap(texts)].join(" ");
}

async function dashboard() {
  const elements = new Map();
  const requests = [];
  const routes = new Map([
    ["/api/v1/snapshot", () => response({ summary: {}, servers: [] })],
    ["/api/v1/queue", () => response({ items: [], servers: [] })],
    ["/api/v1/process-etas", () => response({ updated_at: "now", servers: [] })],
    ["/api/v1/running", () => response({ updated_at: "2026-12-31T04:00:00Z", servers: [] })],
    ["/healthz", () => response({ status: "ok", servers: [] })],
  ]);
  let poll;
  const documentListeners = {};
  const scrolls = [];
  const media = { matches: false };
  const context = vm.createContext({
    Node: Element,
    document: {
      hidden: false,
      addEventListener(type, callback) { documentListeners[type] = callback; },
      body: { dataset: { pollInterval: "5000" } },
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, new Element());
        return elements.get(id);
      },
      createElement: () => new Element(),
      createElementNS: () => new Element(),
      createTextNode: (text) => Object.assign(new Element(), { textContent: text }),
      querySelectorAll: () => [],
    },
    window: {
      setInterval(callback) { poll = callback; },
      confirm: () => true,
      scrollY: 0,
      scrollTo: (_, top) => scrolls.push(top),
      matchMedia: () => media,
    },
    fetch: async (url, options) => {
      requests.push(url);
      // A manual refresh bypasses the queue cache but reads the same route.
      const route = url === "/api/v1/queue?fresh=true" && !routes.has(url) ? "/api/v1/queue" : url;
      assert.ok(routes.has(route), `unexpected request: ${url}`);
      return routes.get(route)(options);
    },
  });
  vm.runInContext(script, context, { filename: "app.js" });
  await new Promise(setImmediate);
  return {
    context,
    routes,
    requests,
    poll: () => poll(),
    setHidden(hidden) {
      context.document.hidden = hidden;
      return documentListeners.visibilitychange();
    },
    element: (id) => elements.get(id),
    scrolls,
    media,
    run: (code) => vm.runInContext(code, context),
    detail: () => elements.get("job-detail"),
    // Every label/value pair in the job panel, whichever group it is shown in.
    detailLines: () => elements.get("job-detail").querySelectorAll(".detail-line")
      .map((line) => ({
        label: line.children[0].textContent,
        value: line.children[1].textContent,
        valueNode: line.children[1],
      })),
    log: () => elements.get("job-detail").children.find((node) => node.className === "log-output"),
  };
}

test("a hidden tab stops polling and refreshes when shown again", async () => {
  const app = await dashboard();
  const before = app.requests.length;
  await app.setHidden(true);
  await app.poll();
  assert.equal(app.requests.length, before);
  await app.setHidden(false);
  assert.ok(app.requests.slice(before).includes("/api/v1/snapshot"));
});

test("an empty fleet explains setup and clears the warning after a server is added", async () => {
  const app = await dashboard();
  app.routes.set("/healthz", () => response({
    status: "degraded", reason: "no_servers_registered", servers: [],
  }));
  await app.poll();
  assert.match(texts(app.element("overview-errors")), /gpuops server add SSH_ALIAS/);
  assert.equal(app.element("connection-label").textContent, "未接入服务器");

  app.routes.set("/api/v1/snapshot", () => response({
    summary: {}, servers: [server("new")],
  }));
  app.routes.set("/healthz", () => response({
    status: "ok", servers: [{ id: "new", status: "online" }],
  }));
  await app.poll();
  assert.equal(app.element("overview-errors").children.length, 0);
  assert.equal(app.element("connection-label").textContent, "已连接");
});

test("GPU ETA shows a dated estimate and exposes its log evidence", async () => {
  const app = await dashboard();
  const process = { eta: {
    end_at: "2099-09-21T01:30:00+08:00", scope: "training",
    basis: "已完成 2/3 epoch", source: "/logs/train.log",
    observed_at: "2026-09-21T01:15:00+08:00", reason: "不包含后续任务",
  } };
  assert.match(app.context.formatProcessEta(process), /^约 /);
  const tooltip = app.context.processEtaDetails(process);
  assert.match(tooltip, /2\/3 epoch/);
  assert.match(tooltip, /日志：\/logs\/train.log/);
  assert.match(tooltip, /不包含后续任务/);
  process.eta.scope = "phase";
  assert.match(app.context.formatProcessEta(process), /^阶段约 /);
  process.eta.end_at = null;
  assert.equal(app.context.formatProcessEta(process), "-");
});

test("structured progress renders safely and reports phase completion without completing the job", async () => {
  const app = await dashboard();
  const phase = '<img src=x onerror="window.injected=true">';
  const current = job("run-a", "progress logs", { eta: {
    format: "gpuops_progress", source_kind: "logs", scope: "phase", end_at: null,
    progress: { phase, current: 30, total: 100 },
    basis: "structured record", reason: "not enough samples",
  } });
  app.routes.set("/api/v1/jobs/run-a", () => response(current));

  await app.context.selectJob("run-a");

  const lines = app.detailLines();
  const progress = lines.find((line) => line.label === "阶段进度");
  assert.equal(progress.value, `${phase} · 30/100（30%）`);
  assert.equal(progress.valueNode.children.length, 0);
  assert.ok(lines.some((line) => line.label === "估计来源"
    && line.value === "GPUOps 结构化日志"));
  assert.equal(app.context.window?.injected, undefined);

  current.eta.progress.current = 100;
  assert.equal(app.context.formatJobEta(current), "阶段已完成");
  assert.equal(current.state, "running");
  assert.equal(app.context.formatStructuredProgress({
    format: "gpuops_progress",
    progress: { phase: "train", current: 101, total: 100 },
  }), null);
});

test("polling refreshes the selected job's logs without selecting it again", async () => {
  const app = await dashboard();
  let reads = 0;
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", `epoch=${++reads}`)));
  await app.context.selectJob("run-a");
  assert.equal(app.log().textContent, "epoch=1");
  await app.poll();
  assert.equal(app.log().textContent, "epoch=2");
});

test("a delayed response cannot replace a different selected job", async () => {
  const app = await dashboard();
  const first = deferred();
  app.routes.set("/api/v1/jobs/run-a", () => first.promise);
  app.routes.set("/api/v1/jobs/run-b", () => response(job("run-b", "B logs")));
  const selectingA = app.context.selectJob("run-a");
  await app.context.selectJob("run-b");
  first.resolve(response(job("run-a", "A logs")));
  await selectingA;
  assert.equal(app.log().textContent, "B logs");
});

test("a delayed response cannot overwrite a newer selection of the same job", async () => {
  const app = await dashboard();
  const first = deferred();
  let reads = 0;
  app.routes.set("/api/v1/jobs/run-a", () => ++reads === 1
    ? first.promise : response(job("run-a", "new logs")));
  const selecting = app.context.selectJob("run-a");
  await app.context.selectJob("run-a");
  first.resolve(response(job("run-a", "old logs")));
  await selecting;
  assert.equal(app.log().textContent, "new logs");
});

test("slow job details neither block overview polling nor create overlapping detail polls", async () => {
  const app = await dashboard();
  const details = deferred();
  let detailReads = 0;
  let overviewReads = 0;
  app.routes.set("/api/v1/jobs/run-a", () => { detailReads += 1; return details.promise; });
  app.routes.set("/api/v1/snapshot", () => {
    overviewReads += 1;
    return response({ summary: {}, servers: [] });
  });
  const selecting = app.context.selectJob("run-a");
  await app.poll();
  await app.poll();
  assert.equal(overviewReads, 2);
  assert.equal(detailReads, 1);
  details.resolve(response(job("run-a", "logs")));
  await selecting;
});

test("a background detail error preserves the last visible logs", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "last known logs")));
  await app.context.selectJob("run-a");
  app.routes.set("/api/v1/jobs/run-a", () => { throw new Error("host unavailable"); });
  await app.poll();
  await app.poll();
  assert.equal(app.log().textContent, "last known logs");
  assert.equal(app.detail().children.filter((node) => node.textContent?.includes("host unavailable")).length, 1);
});

test("unknown GPU telemetry displays missing metrics without implying zero load", async () => {
  const app = await dashboard();
  const row = app.context.renderGpuRow({
    index: 0, status: "unknown", processes: [],
    utilization_percent: null, memory_used_mib: null, memory_total_mib: 24576,
    temperature_c: null,
  });
  assert.equal(row.children[1].children[0].textContent, "未知");
  assert.equal(row.children[2].textContent, "-");
  assert.equal(row.children[3].textContent, "- / 24 GB");
  assert.equal(row.children[4].textContent, "-");
  assert.equal(app.context.formatMemory(0, 24576), "0.0 / 24 GB");
});

test("a detail poll keeps cancellation disabled while the cancel request is pending", async () => {
  const app = await dashboard();
  const cancelling = deferred();
  let cancelRequests = 0;
  let detailReads = 0;
  let currentJob = job("run-a", "logs");
  app.routes.set("/api/v1/jobs/run-a", () => { detailReads += 1; return response(currentJob); });
  app.routes.set("/api/v1/jobs/run-a/cancel", (options) => {
    assert.equal(options.method, "POST");
    cancelRequests += 1;
    return cancelling.promise;
  });
  await app.context.selectJob("run-a");
  const pending = app.context.cancelJob(currentJob, app.detail().querySelector(".danger-button"));
  await app.poll();
  const replacementButton = app.detail().querySelector(".danger-button");
  assert.equal(replacementButton.textContent, "正在取消...");
  assert.equal(replacementButton.disabled, true);
  assert.equal(replacementButton.textContent, "正在取消...");
  await app.context.cancelJob(currentJob, replacementButton);
  assert.equal(cancelRequests, 1);
  currentJob = { ...currentJob, raw_state: "cancel_requested" };
  cancelling.resolve(response({ accepted: true }));
  await pending;
  await new Promise(setImmediate);
  assert.equal(app.detail().querySelector(".danger-button"), null);
  assert.equal(detailReads, 3);
});

test("a delayed error cannot replace another job's details", async () => {
  const app = await dashboard();
  const first = deferred();
  app.routes.set("/api/v1/jobs/run-a", () => first.promise);
  app.routes.set("/api/v1/jobs/run-b", () => response(job("run-b", "B logs")));
  const selectingA = app.context.selectJob("run-a");
  await app.context.selectJob("run-b");
  first.reject(new Error("host unavailable"));
  await selectingA;
  assert.equal(app.log().textContent, "B logs");
});

test("accepted cancellation stays disabled until slow job details confirm it", async () => {
  const app = await dashboard();
  const details = deferred();
  let cancelRequests = 0;
  const currentJob = job("run-a", "logs");
  app.routes.set("/api/v1/jobs/run-a", () => response(currentJob));
  app.routes.set("/api/v1/jobs/run-a/cancel", () => {
    cancelRequests += 1;
    return response({ accepted: true });
  });
  await app.context.selectJob("run-a");
  app.routes.set("/api/v1/jobs/run-a", () => details.promise);
  await app.context.cancelJob(currentJob, app.detail().querySelector(".danger-button"));
  const button = app.detail().querySelector(".danger-button");
  assert.equal(button.disabled, true);
  await app.context.cancelJob(currentJob, button);
  assert.equal(cancelRequests, 1);
  details.resolve(response({ ...currentJob, raw_state: "cancel_requested" }));
  await new Promise(setImmediate);
  assert.equal(app.detail().querySelector(".danger-button"), null);
});

test("late detail responses preserve cancellation failures and allow retry", async () => {
  const app = await dashboard();
  const details = deferred();
  const currentJob = job("run-a", "logs");
  app.routes.set("/api/v1/jobs/run-a", () => response(currentJob));
  app.routes.set("/api/v1/jobs/run-a/cancel", () => {
    throw new Error("cancel host unavailable");
  });
  await app.context.selectJob("run-a");
  app.routes.set("/api/v1/jobs/run-a", () => details.promise);
  await app.poll();
  await app.context.cancelJob(currentJob, app.detail().querySelector(".danger-button"));
  details.resolve(response(currentJob));
  await new Promise(setImmediate);
  assert.ok(app.detail().querySelector(".cancel-error").textContent.includes("cancel host unavailable"));
  assert.equal(app.detail().querySelector(".danger-button").disabled, false);
});

test("overview failure does not stop selected job polling, and log errors are visible", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "initial")));
  await app.context.selectJob("run-a");
  app.routes.set("/api/v1/snapshot", () => { throw new Error("monitor unavailable"); });
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "", {
    log_error: "SSH timeout",
  })));
  await app.poll();
  assert.ok(app.detail().children.some((node) => node.textContent?.includes("SSH timeout")));
});

test("job explanations, next actions, and failure reasons render as text", async () => {
  const app = await dashboard();
  const message = '<img src=x onerror="window.injected=true">';
  const nextAction = "<script>custom_action()</script>";
  const failureReason = "<b>process failed</b>";
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "logs", {
    explanation: { waiting: true, message, next_action: nextAction },
    failure_reason: failureReason,
  })));

  await app.context.selectJob("run-a");

  const values = app.detailLines().map((line) => line.valueNode);
  assert.ok(values.some((node) => node.textContent === message && node.children.length === 0));
  assert.ok(values.some((node) => node.textContent === nextAction && node.children.length === 0));
  assert.ok(values.some((node) => node.textContent === failureReason && node.children.length === 0));
  assert.equal(app.context.window?.injected, undefined);
});

test("known next actions are labelled and an explained failure is not repeated", async () => {
  const app = await dashboard();
  const failureReason = "process exited with status 2";
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "logs", {
    explanation: {
      waiting: false,
      message: `The job failed: ${failureReason}`,
      next_action: "inspect_logs",
      details: { failure_reason: failureReason },
    },
    failure_reason: failureReason,
  })));

  await app.context.selectJob("run-a");

  const lines = app.detailLines();
  assert.ok(lines.some((line) => line.label === "建议操作" && line.value === "查看作业日志"));
  assert.equal(lines.filter((line) => line.label === "失败原因").length, 0);
  assert.equal(lines.filter((line) => line.value.includes(failureReason)).length, 1);
  for (const [action, label] of [
    ["read_result", "读取并检查作业结果"],
    ["verify_result", "核对结果位置、内容和修改时间"],
  ]) {
    const result = job("result", "", { explanation: { next_action: action } });
    assert.equal(Object.fromEntries(app.context.jobDetailLines(result))["建议操作"], label);
  }
});

test("a low disk warning advises freeing space in the job detail", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "", {
    explanation: { waiting: true, message: "Low disk space", next_action: "free_disk_space" },
  })));
  await app.context.selectJob("run-a");
  assert.ok(app.detailLines().some((line) => line.value === "先释放磁盘空间"));
});

test("job detail distinguishes low output space from a missing directory", async () => {
  const app = await dashboard();
  function fields(free) {
    const output_disk = { directory: "/data/weights", free_bytes: free, required_mib: 16000 };
    const explanation = {
      next_action: free == null ? "check_output_directory" : "free_disk_space",
      details: { output_disk },
    };
    return Object.fromEntries(app.context.jobDetailLines(job("run-a", "", { explanation })));
  }
  assert.equal(fields(0)["输出磁盘"], "/data/weights · 可用 0 MiB · 合计需要 16000 MiB");
  assert.match(fields(null)["输出磁盘"], /容量未知/);
  assert.equal(fields(null)["建议操作"], "检查输出目录、挂载和写入权限");
});

test("job detail flags missing console output even when saved logs are readable", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "retained", {
    console_incomplete: true,
  })));
  await app.context.selectJob("run-a");
  assert.ok(app.detailLines().some((line) => line.value.includes("部分输出可能未保存")));
  assert.equal(app.detail().querySelector(".log-output").textContent, "retained");
});

test("history is loaded on demand and active polling does not replace it", async () => {
  const app = await dashboard();
  const historyUrl = "/api/v1/history?limit=50";
  app.routes.set(historyUrl, () => response({
    updated_at: "2026-09-20T12:00:00Z",
    mode: "history",
    items: [queueItem("historic-run")],
    servers: [],
    projects: ["project-a"],
    next_cursor: null,
  }));
  app.routes.set("/api/v1/queue", () => response({
    updated_at: "2026-09-20T12:01:00Z",
    items: [queueItem("active-run", { state: "queued", raw_state: "queued" })],
    servers: [],
  }));

  assert.equal(app.requests.filter((url) => url.startsWith("/api/v1/history")).length, 0);
  await app.context.setQueueMode("history");
  assert.equal(app.requests.filter((url) => url === historyUrl).length, 1);
  assert.equal(app.element("queue-body").children[0].dataset.jobId, "historic-run");

  await app.poll();

  assert.equal(app.requests.filter((url) => url === historyUrl).length, 1);
  assert.equal(app.element("queue-count").textContent, 1);
  assert.equal(app.element("queue-body").children[0].dataset.jobId, "historic-run");
});

test("history pagination and project filtering reset the page and selection", async () => {
  const app = await dashboard();
  const firstUrl = "/api/v1/history?limit=50";
  const nextUrl = "/api/v1/history?limit=50&cursor=page-2";
  const filteredUrl = "/api/v1/history?limit=50&project=project%20b";
  app.routes.set(firstUrl, () => response({
    updated_at: "2026-09-20T12:00:00Z",
    mode: "history",
    items: [queueItem("old-1")],
    servers: [],
    projects: ["project-a", "project b"],
    next_cursor: "page-2",
  }));
  app.routes.set(nextUrl, () => response({
    updated_at: "2026-09-20T11:00:00Z",
    mode: "history",
    items: [queueItem("old-2")],
    servers: [],
    projects: ["project-a", "project b"],
    next_cursor: null,
  }));
  app.routes.set(filteredUrl, () => response({
    updated_at: "2026-09-20T12:05:00Z",
    mode: "history",
    items: [queueItem("project-b-run", { project: "project b" })],
    servers: [],
    projects: ["project-a", "project b"],
    next_cursor: null,
  }));
  app.routes.set("/api/v1/jobs/old-2", () => response(job("old-2", "complete", {
    state: "finished",
    raw_state: "succeeded",
  })));

  await app.context.setQueueMode("history");
  await app.context.showNextHistoryPage();
  assert.equal(app.element("queue-body").children[0].dataset.jobId, "old-2");
  assert.equal(app.element("history-page-label").textContent, "第 2 页");

  await app.context.selectJob("old-2", { autoRefresh: false });
  app.element("history-project").value = "project b";
  await app.context.changeHistoryProject();

  assert.equal(app.element("queue-body").children[0].dataset.jobId, "project-b-run");
  assert.equal(app.element("history-page-label").textContent, "第 1 页");
  assert.equal(app.detail().children[0].className, "empty-state");
  assert.ok(app.requests.includes(filteredUrl));
});

test("a stale history response cannot overwrite a newer filter", async () => {
  const app = await dashboard();
  const unfiltered = deferred();
  const firstUrl = "/api/v1/history?limit=50";
  const filteredUrl = "/api/v1/history?limit=50&project=project-b";
  app.routes.set(firstUrl, () => unfiltered.promise);
  app.routes.set(filteredUrl, () => response({
    updated_at: "2026-09-20T12:05:00Z",
    mode: "history",
    items: [queueItem("new-filtered-run", { project: "project-b" })],
    servers: [],
    projects: ["project-b"],
    next_cursor: null,
  }));

  const loadingFirstPage = app.context.setQueueMode("history");
  app.element("history-project").value = "project-b";
  await app.context.changeHistoryProject();
  unfiltered.resolve(response({
    updated_at: "2026-09-20T11:00:00Z",
    mode: "history",
    items: [queueItem("stale-run")],
    servers: [],
    projects: ["project-b"],
    next_cursor: null,
  }));
  await loadingFirstPage;

  assert.equal(app.element("queue-body").children[0].dataset.jobId, "new-filtered-run");
});

test("history empty, offline, and error states remain explicit", async () => {
  const app = await dashboard();
  const historyUrl = "/api/v1/history?limit=50";
  app.routes.set(historyUrl, () => response({
    updated_at: "2026-09-20T12:00:00Z",
    mode: "history",
    items: [],
    servers: [{ id: "gpu02", online: false, error: "worker offline" }],
    projects: [],
    next_cursor: null,
  }));

  await app.context.setQueueMode("history");
  assert.equal(app.element("queue-body").children[0].children[0].textContent, "暂无历史作业");
  assert.ok(app.element("queue-errors").children[0].textContent.includes("worker offline"));
  assert.ok(app.element("queue-errors").children[0].textContent.includes("历史记录不完整"));

  app.routes.set(historyUrl, () => { throw new Error("history unavailable"); });
  await app.context.setQueueMode("history");
  assert.ok(app.element("queue-errors").children[0].textContent.includes("history unavailable"));
  assert.equal(app.element("queue-body").children[0].children[0].textContent, "暂无历史作业");
});

test("a failed project filter does not expose the previous project's page or cursor", async () => {
  const app = await dashboard();
  const historyUrl = "/api/v1/history?limit=50";
  const filteredUrl = "/api/v1/history?limit=50&project=project-b";
  app.routes.set(historyUrl, () => response({
    updated_at: "2026-09-20T12:00:00Z",
    mode: "history",
    items: [queueItem("project-a-run")],
    servers: [],
    projects: ["project-a", "project-b"],
    next_cursor: "project-a-next",
  }));
  app.routes.set(filteredUrl, () => { throw new Error("filter unavailable"); });

  await app.context.setQueueMode("history");
  app.element("history-project").value = "project-b";
  await app.context.changeHistoryProject();

  assert.equal(app.element("queue-body").children[0].dataset.jobId, undefined);
  assert.equal(app.element("queue-body").children[0].children[0].textContent, "历史记录暂时不可用");
  assert.equal(app.element("history-page-label").textContent, "第 1 页");
  assert.equal(app.element("history-previous").disabled, true);
  assert.equal(app.element("history-next").disabled, true);
});

test("terminal job details stop polling but remain available for manual refresh", async () => {
  const app = await dashboard();
  let reads = 0;
  app.routes.set("/api/v1/jobs/run-done", () => response(job("run-done", `read=${++reads}`, {
    state: "finished",
    raw_state: "succeeded",
    finished_at: "2026-09-20T12:00:00Z",
  })));

  await app.context.selectJob("run-done", { autoRefresh: false });
  assert.equal(app.log().textContent, "read=1");
  assert.ok(app.detailLines().some((line) => line.label === "完成时间"));
  assert.equal(app.detailLines().some((line) => line.label === "预计结束"), false);
  await app.poll();
  assert.equal(reads, 1);
  assert.equal(app.log().textContent, "read=1");

  await app.context.refresh({ manual: true });
  await new Promise(setImmediate);
  assert.equal(reads, 2);
  assert.equal(app.log().textContent, "read=2");
});

test("an active selection remains visible after completion and then stops polling", async () => {
  const app = await dashboard();
  let reads = 0;
  app.routes.set("/api/v1/jobs/run-a", () => {
    reads += 1;
    if (reads === 1) return response(job("run-a", "running logs"));
    return response(job("run-a", "final logs", { state: "finished", raw_state: "succeeded" }));
  });

  await app.context.selectJob("run-a");
  await app.poll();
  assert.equal(app.log().textContent, "final logs");
  await app.poll();
  assert.equal(reads, 2);
  assert.equal(app.log().textContent, "final logs");
});


for (const slowPath of ["/api/v1/queue", "/api/v1/process-etas", "/healthz"]) {
  test(`slow ${slowPath} does not delay GPU rendering or the next GPU poll`, async () => {
    const app = await dashboard();
    const slow = deferred();
    let slowReads = 0;
    let gpuReads = 0;
    app.routes.set(slowPath, () => { slowReads++; return slow.promise; });
    app.routes.set("/api/v1/snapshot", () => response({
      summary: { idle: ++gpuReads }, servers: [],
    }));
    const firstPoll = app.poll();
    await new Promise(setImmediate);
    assert.equal(app.element("summary-idle").textContent, 1);
    await app.poll();
    assert.equal(app.element("summary-idle").textContent, 2);
    assert.equal(slowReads, 1);
    slow.resolve(response({ items: [], servers: [], status: "ok" }));
    await firstPoll;
  });
}

test("GPU failure preserves its data while queue refreshes, then clears on recovery", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/snapshot", () => response({ summary: { idle: 4 }, servers: [] }));
  await app.poll();
  app.routes.set("/api/v1/snapshot", () => { throw new Error("monitor unavailable"); });
  app.routes.set("/api/v1/queue", () => response({ items: [queueItem("new")], servers: [] }));
  await app.poll();
  assert.equal(app.element("summary-idle").textContent, 4);
  assert.equal(app.element("queue-count").textContent, 1);
  assert.match(app.element("snapshot-refresh-error").children[0].textContent, /保留上次数据/);
  assert.equal(app.element("connection-label").textContent, "部分数据异常");
  app.routes.set("/api/v1/snapshot", () => response({ summary: { idle: 5 }, servers: [] }));
  await app.poll();
  assert.equal(app.element("snapshot-refresh-error").children.length, 0);
  assert.equal(app.element("summary-idle").textContent, 5);
  assert.equal(app.element("connection-label").textContent, "已连接");
});

test("queue and ETA failures do not erase the last queue or GPU data", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/queue", () => response({ items: [queueItem("kept")], servers: [] }));
  await app.poll();
  app.routes.set("/api/v1/queue", () => { throw new Error("queue unavailable"); });
  app.routes.set("/api/v1/process-etas", () => { throw new Error("logs unavailable"); });
  app.routes.set("/api/v1/snapshot", () => response({ summary: { idle: 3 }, servers: [] }));
  await app.poll();
  assert.equal(app.element("queue-body").children[0].dataset.jobId, "kept");
  assert.equal(app.element("summary-idle").textContent, 3);
  assert.match(app.element("queue-refresh-error").children[0].textContent, /queue unavailable/);
  assert.match(app.element("eta-update").textContent, /logs unavailable/);
});

test("late ETA response cannot attach to a reused PID", async () => {
  const app = await dashboard();
  const old = deferred();
  app.routes.set("/api/v1/process-etas", () => old.promise);
  const snapshot = { summary: {}, servers: [{ id: "test", gpus: [{
    index: 0, status: "busy", processes: [{ pid: 123, start_time_ticks: 999 }],
  }] }] };
  app.routes.set("/api/v1/snapshot", () => response(snapshot));
  const pending = app.poll();
  await new Promise(setImmediate);
  old.resolve(response({ servers: [{ id: "test", processes: [{
    pid: 123, start_time_ticks: 456,
    eta: { end_at: "2099-01-01T00:00:00Z", scope: "training" },
  }] }] }));
  await pending;
  function texts(node) { return [node.textContent || "", ...node.children.flatMap(texts)].join(" "); }
  assert.doesNotMatch(texts(app.element("server-list")), /约 /);
  snapshot.servers[0].gpus[0].processes[0].start_time_ticks = 456;
  await app.poll();
  assert.match(texts(app.element("server-list")), /约 /);
});

test("stale GPU telemetry keeps metrics but never attaches cached process ETAs", async () => {
  const app = await dashboard();
  app.context.renderProcessEtas({
    updated_at: "2026-09-20T10:01:00Z",
    servers: [{ id: "gpu01", processes: [{
      pid: 123,
      start_time_ticks: 456,
      eta: { end_at: "2099-01-01T00:00:00Z", scope: "training" },
    }] }],
  });
  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:00Z",
    summary: { idle: 0, busy: 0, residual: 0, unknown: 1, offline: 0 },
    servers: [{
      id: "gpu01",
      label: "GPU 01",
      status: "degraded",
      stale: true,
      last_seen: "2026-09-20T10:00:00Z",
      error: "collection exceeded 15 seconds",
      error_code: "collection_timeout",
      gpus: [{
        index: 0,
        status: "unknown",
        utilization_percent: 91,
        memory_used_mib: 18000,
        memory_total_mib: 24576,
        temperature_c: 70,
        processes: [{
          pid: 123,
          user: "researcher",
          command: "python train.py",
          elapsed_seconds: 600,
          start_time_ticks: 456,
          eta: { end_at: null },
        }],
      }],
    }],
  });

  const rendered = texts(app.element("server-list"));
  assert.match(rendered, /陈旧数据/);
  assert.match(rendered, /遥测采集超时/);
  assert.match(rendered, /91%/);
  assert.doesNotMatch(rendered, /约 /);
  assert.equal(app.element("summary-idle").textContent, 0);
});

test("per-GPU errors suppress ETAs and render concise partial-host warnings", async () => {
  const app = await dashboard();
  app.context.renderProcessEtas({
    updated_at: "2026-09-20T10:01:00Z",
    servers: [{ id: "gpu01", processes: [{
      pid: 123, start_time_ticks: 456,
      eta: { end_at: "2099-01-01T00:00:00Z", scope: "training" },
    }] }],
  });
  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:00Z",
    summary: { idle: 2, unknown: 2 },
    servers: [server("gpu01", {
      status: "degraded",
      gpus: [
        { index: 3, status: "unknown", error_code: "gpu_query_failed",
          error: "NVML query failed", processes: [{
            pid: 123, start_time_ticks: 456, user: "researcher", command: "python train.py",
            eta: { end_at: null },
          }] },
        { index: 4, status: "idle", processes: [] },
        { index: 5, status: "idle", processes: [] },
        { index: 6, status: "unknown", error_code: "telemetry_stale",
          error: "GPU sample is stale", processes: [] },
      ],
    })],
  });

  const rendered = texts(app.element("server-list"));
  assert.match(texts(app.element("overview-errors")), /GPU 3 异常.*GPU 6 延迟/);
  assert.match(rendered, /NVML query failed/);
  assert.match(rendered, /GPU sample is stale/);
  assert.doesNotMatch(rendered, /约 /);
  assert.doesNotMatch(app.element("server-list").children[0].className, /is-stale/);

  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:10Z", summary: { idle: 2 },
    servers: [server("gpu01", { gpus: [
      { index: 3, status: "idle", processes: [] },
      { index: 6, status: "idle", processes: [] },
    ] })],
  });
  assert.equal(app.element("overview-errors").children.length, 0);
  assert.doesNotMatch(texts(app.element("server-list")), /NVML query failed|GPU sample is stale/);
});

test("device and CUDA failures clear automatically after fresh recovery", async () => {
  const app = await dashboard();
  app.context.renderSnapshot({
    generated_at: "2026-09-28T10:02:00Z",
    summary: { idle: 1, unknown: 2 },
    servers: [server("gpu01", {
      status: "degraded",
      gpus: [
        { index: 4, status: "idle", processes: [] },
        { index: 3, status: "unknown", error_code: "gpu_device_unavailable",
          error: "PCI device is unavailable", processes: [] },
        { index: 6, status: "unknown", error_code: "gpu_cuda_unavailable",
          error: "cuInit failed", processes: [] },
      ],
    })],
  });

  assert.match(texts(app.element("overview-errors")), /GPU 3 异常.*GPU 6 异常/);
  assert.match(texts(app.element("server-list")), /GPU 设备不可用.*PCI device is unavailable/);
  assert.match(texts(app.element("server-list")), /CUDA 初始化失败.*cuInit failed/);
  assert.equal(app.element("summary-idle").textContent, 1);
  assert.equal(app.element("summary-unknown").textContent, 2);

  app.context.renderSnapshot({
    generated_at: "2026-09-28T10:03:00Z", summary: { idle: 3, unknown: 0 },
    servers: [server("gpu01", { gpus: [
      { index: 3, status: "idle", processes: [] },
      { index: 4, status: "idle", processes: [] },
      { index: 6, status: "idle", processes: [] },
    ] })],
  });
  assert.equal(app.element("overview-errors").children.length, 0);
  assert.doesNotMatch(texts(app.element("server-list")), /cuInit failed|PCI device is unavailable/);
  assert.equal(app.element("summary-idle").textContent, 3);
});

test("sampling delay is amber while timeout and connection failures remain red", async () => {
  const app = await dashboard();
  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:00Z",
    summary: {},
    servers: [
      server("healthy"),
      server("delayed", {
        status: "degraded", stale: true, error_code: "telemetry_stale",
        error: "Worker sample is stale",
      }),
      server("first-sample", {
        status: "degraded", last_seen: null, error_code: "telemetry_stale",
        error: "Worker sample is stale",
      }),
      server("timeout", {
        status: "degraded", stale: true, error_code: "collection_timeout",
        error: "collection exceeded 15 seconds",
      }),
      server("offline", {
        status: "offline", last_seen: null, error_code: "connection_failed",
        error: "ssh exited 255",
      }),
    ],
  });

  const banners = app.element("overview-errors").children;
  assert.equal(banners.length, 4);
  assert.equal(banners[0].className, "warning-banner");
  assert.match(banners[0].textContent, /GPU 采样延迟/);
  assert.match(banners[0].textContent, /上次成功数据/);
  assert.equal(banners[1].className, "warning-banner");
  assert.match(banners[1].textContent, /暂无可用的成功采样/);
  assert.equal(banners[2].className, "error-banner");
  assert.match(banners[2].textContent, /遥测采集超时.*collection exceeded 15 seconds/);
  assert.equal(banners[3].className, "error-banner");
  assert.match(banners[3].textContent, /SSH 连接失败.*ssh exited 255/);
  assert.doesNotMatch(texts(app.element("overview-errors")), /HEALTHY/);

  const sections = app.element("server-list").children;
  assert.match(sections[1].className, /is-delayed/);
  assert.match(sections[2].className, /is-delayed/);
  assert.doesNotMatch(sections[3].className, /is-delayed/);
  assert.match(texts(sections[2]), /暂无可用的成功采样/);
});

test("degraded hosts without cached data stay visible and fresh data clears warnings", async () => {
  const app = await dashboard();
  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:00Z",
    summary: {},
    servers: [server("gpu02", { status: "degraded", last_seen: null })],
  });
  assert.equal(app.element("overview-errors").children.length, 1);
  assert.match(texts(app.element("overview-errors")), /状态异常.*部分 GPU 遥测不可用/);

  app.context.renderSnapshot({
    generated_at: "2026-09-20T10:02:10Z",
    summary: {},
    servers: [server("gpu02")],
  });
  assert.equal(app.element("overview-errors").children.length, 0);
  assert.doesNotMatch(app.element("server-list").children[0].className, /is-delayed|has-problem/);
  assert.doesNotMatch(texts(app.element("server-list")), /采样延迟|状态异常/);
});

test("managed job ETA displays source, phase and waiting states consistently", async () => {
  const app = await dashboard();
  const current = job("run-a", "epoch=2/5", { eta: {
    source_kind: "logs", scope: "phase", end_at: "2099-01-01T00:00:00Z",
    basis: "200/1000 step", source: "/logs/run/console.log",
  } });
  app.routes.set("/api/v1/jobs/run-a", () => response(current));
  await app.context.selectJob("run-a");
  assert.ok(app.detailLines().some((line) => line.label === "阶段预计结束"));
  assert.ok(app.detailLines().some((line) => line.value === "日志进度"));
  assert.match(app.context.formatJobEta(current), /^阶段约 /);
  Object.assign(current.eta, {
    source_kind: "submitted", scope: "job", format: "gpuops_progress",
    progress: { phase: "validation", current: 12, total: 12 },
  });
  assert.match(app.context.formatJobEta(current), /^提交时估计 /);
  const fields = Object.fromEntries(app.context.jobDetailLines(current));
  assert.equal(fields["估计来源"], "提交时长");
  assert.match(fields["预计结束"], /^提交时估计 /);
  assert.equal(fields["阶段进度"], "validation · 12/12（阶段已完成）");
  const queueEta = app.context.queueRow(current, "active").children.at(-1);
  assert.equal(queueEta.textContent, fields["预计结束"]);
  assert.ok(queueEta.title.includes(fields["阶段进度"]));
  current.raw_state = "queued";
  assert.equal(app.context.formatJobEta(current), "等待调度");
  current.raw_state = "cancel_requested";
  assert.equal(app.context.formatJobEta(current), "取消中");
});

test("queue selections read and cancel the job on its own server", async () => {
  const app = await dashboard();
  const current = job("run-a", "line", { server: "gpu01" });
  app.routes.set("/api/v1/jobs/run-a?server=gpu01", () => response(current));
  app.routes.set("/api/v1/jobs/run-a/cancel?server=gpu01", () => response({ accepted: true }));

  await app.context.selectJob("run-a", { server: "gpu01" });
  await app.poll();
  await app.context.cancelJob(current, app.detail().querySelector(".danger-button"));

  assert.ok(app.requests.includes("/api/v1/jobs/run-a/cancel?server=gpu01"));
  assert.ok(app.requests.includes("/api/v1/queue?fresh=true"));
  assert.ok(!app.requests.includes("/api/v1/jobs/run-a"));
});

test("cards show managed jobs, their mode and the shared budget", async () => {
  const app = await dashboard();
  const capacity = {
    jobs: [
      { run_id: "qwen-a", exclusive: false, memory_mib: 11500 },
      { run_id: "qwen-b", exclusive: false, memory_mib: 11500 },
    ],
    max_jobs_per_gpu: 2,
    available_memory_mib: 1320,
  };
  const gpu = {
    index: 0, status: "busy", utilization_percent: 45, memory_used_mib: 20736,
    memory_total_mib: 24576, processes: [{ pid: 7, user: "me", command: "python infer.py",
      gpu_memory_mib: 10240, elapsed_seconds: 60 }], capacity,
  };
  app.routes.set("/api/v1/snapshot", () => response({
    summary: {}, servers: [server("xmu11", { gpus: [gpu] })],
  }));
  app.routes.set("/api/v1/queue", () => response({ servers: [], items: [
    queueItem("qwen-a", { state: "running", raw_state: "running", exclusive: false, memory_mib: 11500 }),
  ] }));
  await app.poll();

  const overview = texts(app.element("server-list"));
  assert.match(overview, /共享 11\.2G · qwen-a/);
  assert.match(overview, /2\/2 · 余 1\.3G/);
  assert.match(overview, /7 · 10\.0G/);
  assert.match(texts(app.element("queue-body")), /共享 · 每卡 11,500 MiB/);
});

test("an idle GPU shows its job reservation until the worker releases it", async () => {
  const app = await dashboard();
  const show = (jobs) => {
    app.context.renderSnapshot({
      summary: { idle: 1 },
      servers: [server("xmu11", { gpus: [
        { index: 4, status: "idle", processes: [], capacity: { jobs } },
      ] })],
    });
    return app.element("server-list").querySelector(".gpu-row");
  };

  const reserved = show([{ run_id: "precheck", exclusive: true, memory_mib: 22000 }]);
  assert.equal(reserved.querySelector(".status-idle").textContent, "空闲");
  assert.match(texts(reserved.querySelector(".capacity-cell")), /独占预留 21\.5G · precheck/);
  assert.equal(show([]).querySelector(".capacity-cell").textContent, "-");
});

function holdCard(overrides = {}) {
  return {
    index: 3, uuid: "GPU-a", status: "idle", processes: [],
    memory_total_mib: 24576, memory_used_mib: 512, ...overrides,
  };
}

test("idle GPU holds take GiB, survive polling and release only the confirmed reservation", async () => {
  const app = await dashboard();
  const snapshot = { summary: {}, servers: [server("s", { gpus: [holdCard({ hold_allowed: "now" })] })] };
  const list = () => app.element("server-list");
  const button = () => list().querySelector(".hold-button");
  const submit = () => app.element("hold-form").onsubmit({ preventDefault() {} });
  const oldRead = deferred();
  const creation = deferred();
  const sent = [];
  app.routes.set("/api/v1/snapshot", () => oldRead.promise);
  app.routes.set("/api/v1/gpu-holds", ({ body, method }) => {
    assert.equal(method, "POST");
    sent.push(JSON.parse(body));
    return creation.promise;
  });
  app.context.renderSnapshot(structuredClone(snapshot));
  assert.equal(button().textContent, "占卡");
  button().onclick();
  assert.equal(app.element("hold-dialog").open, true);
  assert.equal(app.element("hold-target").textContent, "S · GPU 3");
  assert.equal(app.element("hold-minutes").value, "30");
  assert.equal(app.element("hold-memory").max, "23.5");
  app.element("hold-memory").value = "12.1";
  app.element("hold-memory").oninput();
  assert.match(app.element("hold-size").textContent, /12,391 MiB/);
  const read = app.poll();
  const request = submit();
  await submit();
  assert.deepEqual(sent, [{
    server_id: "s", gpu_index: 3, gpu_uuid: "GPU-a", memory_mib: 12391, minutes: 30,
  }]);
  assert.equal(app.element("hold-submit").disabled, true);
  const hold = { id: "hold-a", status: "pending", memory_mib: 12391, minutes: 30 };
  creation.resolve(response({ hold }));
  await request;
  oldRead.resolve(response(snapshot));
  await read;
  assert.equal(app.element("hold-dialog").open, false);
  assert.match(texts(list()), /申请中/);
  assert.doesNotMatch(texts(list()), /占卡中/);
  app.routes.set("/api/v1/snapshot", () => response({
    summary: {}, servers: [server("s", { gpus: [holdCard({
      status: "busy", hold: { ...hold, status: "holding", expires_at: "2099-03-01T12:34:00Z" },
    })] })],
  }));
  await app.poll();
  assert.match(texts(list()), /占卡中.*提前释放.*到期/);
  button().onclick();
  assert.equal(app.element("hold-fields").disabled, true);
  app.routes.set("/api/v1/gpu-holds/release", ({ body }) => {
    assert.deepEqual(JSON.parse(body), { server_id: "s", gpu_index: 3, hold_id: "hold-a" });
    return response({ hold: null });
  });
  await submit();
  assert.equal(button(), null);
  assert.doesNotMatch(texts(list()), /占卡中/);
});

test("after-job holds refer to one managed run and surface a conflict without claiming success", async () => {
  const app = await dashboard();
  const card = holdCard({
    status: "busy", hold_allowed: "after", after_run_id: "train-a",
    capacity: { jobs: [{ run_id: "train-a", memory_mib: 16384, exclusive: true }] },
  });
  const show = (gpu, stale = false) => {
    app.context.renderSnapshot({ summary: {}, servers: [server("s", { gpus: [gpu], stale })] });
    return app.element("server-list").querySelector(".hold-button");
  };
  assert.equal(show(card, true), null);
  assert.equal(show(holdCard({ status: "busy" })), null);
  assert.equal(show(holdCard({ status: "unknown", hold_allowed: "now" })), null);
  assert.equal(show(card).textContent, "结束后占卡");
  show(card).onclick();
  assert.match(app.element("hold-description").textContent, /train-a/);
  assert.equal(app.element("hold-memory").value, "16");
  assert.equal(app.element("hold-memory").max, "24");
  app.element("hold-minutes").value = "5";
  app.routes.set("/api/v1/gpu-holds", ({ body }) => {
    assert.deepEqual(JSON.parse(body), {
      server_id: "s", gpu_index: 3, gpu_uuid: "GPU-a", after_run_id: "train-a",
      memory_mib: 16384, minutes: 5,
    });
    return { ok: false, status: 409, json: async () => ({ detail: "作业已结束" }) };
  });
  await app.element("hold-form").onsubmit({ preventDefault() {} });
  assert.equal(app.element("hold-dialog").open, true);
  assert.match(app.element("hold-error").textContent, /作业已结束/);
  app.element("hold-back").onclick();
  const hold = { id: "hold-a", status: "armed", memory_mib: 16384, minutes: 5 };
  assert.equal(show({ ...card, hold }).textContent, "取消设置");
  assert.equal(show({ ...card, hold: { ...hold, status: "releasing" } }), null);
  assert.equal(show({ ...card, hold: { ...hold, status: "failed", message: "显存不足" } }).textContent, "清除");
  assert.match(texts(app.element("server-list")), /占卡失败.*显存不足/);
});

test("job details list the other jobs sharing each card", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/jobs/qwen-a", () => response(job("qwen-a", "line", {
    exclusive: false,
    memory_mib: 11500,
    explanation: { waiting: false, message: "running", details: { gpus: [{
      allocated_index: 0,
      jobs: [
        { run_id: "qwen-a", exclusive: false, memory_mib: 11500 },
        { run_id: "qwen-b", exclusive: false, memory_mib: 11500 },
      ],
    }] } },
  })));

  await app.context.selectJob("qwen-a");

  const detail = texts(app.detail());
  assert.match(detail, /共享 · 每卡 11,500 MiB/);
  assert.match(detail, /GPU 0：qwen-b（共享 11,500 MiB）/);
  assert.doesNotMatch(detail, /GPU 0：qwen-a/);
});

test("unchanged polls keep the rendered rows and log position", async () => {
  const app = await dashboard();
  const items = [queueItem("run-a", { state: "running", raw_state: "running" })];
  app.routes.set("/api/v1/queue", () => response({ servers: [], items }));
  let logs = ["first"];
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", logs.join("\n"))));
  await app.poll();
  const row = app.element("queue-body").children[0];
  await app.context.selectJob("run-a");
  const log = app.log();
  Object.assign(log, { scrollHeight: 500, clientHeight: 100, scrollTop: 120 });

  await app.poll();
  assert.equal(app.element("queue-body").children[0], row);
  assert.equal(app.log(), log);

  logs = ["first", "second"];
  await app.poll();
  assert.notEqual(app.log(), log);
  assert.equal(app.log().scrollTop, 120);
});

test("a forced queue refresh waits for an in-flight poll instead of being dropped", async () => {
  const app = await dashboard();
  const slow = deferred();
  let calls = 0;
  app.routes.set("/api/v1/queue", () => {
    calls += 1;
    return calls === 1 ? slow.promise : response({ items: [], servers: [] });
  });
  const polling = app.poll();
  await new Promise(setImmediate);
  const manual = app.context.refresh({ manual: true });
  await manual;
  assert.ok(!app.requests.includes("/api/v1/queue?fresh=true"));

  slow.resolve(response({ items: [queueItem("stale")], servers: [] }));
  await polling;
  assert.ok(app.requests.includes("/api/v1/queue?fresh=true"));
  assert.equal(calls, 2);
});

test("job details are not redrawn when only the explanation timestamp changes", async () => {
  const app = await dashboard();
  let observedAt = "2026-09-20T10:00:00Z";
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "line", {
    explanation: { waiting: false, message: "running", observed_at: observedAt, details: {} },
  })));
  await app.context.selectJob("run-a");
  const log = app.log();

  observedAt = "2026-09-20T10:00:05Z";
  await app.poll();
  assert.equal(app.log(), log);
});

test("refreshing one server keeps the other GPU table's sideways scroll", async () => {
  const app = await dashboard();
  let lastSeen = "2026-09-20T10:00:00Z";
  app.routes.set("/api/v1/snapshot", () => response({
    summary: {},
    servers: [server("gpu01"), server("gpu02", { last_seen: lastSeen })],
  }));
  await app.poll();
  const scroller = (id) => app.element("server-list").children
    .find((section) => section.dataset.serverId === id)
    .children.find((child) => child.className === "table-scroll");
  scroller("gpu01").scrollLeft = 260;

  lastSeen = "2026-09-20T10:00:15Z";
  await app.poll();
  assert.equal(scroller("gpu01").scrollLeft, 260);
  assert.ok(!scroller("gpu02").scrollLeft);
});

test("a queue refresh keeps the focused row without scrolling the page", async () => {
  const app = await dashboard();
  const queue = (end) => ({
    items: ["run-a", "run-b"].map((id) => queueItem(id, {
      state: "running", raw_state: "running", estimated_end: end,
    })),
    servers: [],
  });
  app.context.renderQueue(queue("2026-09-20T12:00:00Z"));
  app.context.document.activeElement = { closest: () => ({ dataset: { jobId: "run-b" } }) };
  app.context.renderQueue(queue("2026-09-20T12:05:00Z"));

  const rows = app.element("queue-body").children;
  assert.equal(rows[0].focusOptions, undefined);
  assert.equal(JSON.stringify(rows[1].focusOptions), JSON.stringify({ preventScroll: true }));
});

test("the project recap is on demand and identifies results that changed later", async () => {
  const app = await dashboard();
  const path = "/api/v1/recap?since=24h";
  assert.equal(app.requests.includes(path), false);
  app.routes.set(path, () => response({
    partial: true, errors: [{server_id: "gpu02"}], to: "2026-12-26T09:00:00Z",
    totals: { count: 4, issues: 1, job_gpu_hours: 40, card_hours: 10 },
    projects: [{ project: "study", count: 4, needs_user: 1, job_gpu_hours: 40,
      card_hours: 10, wait_hours: 1, sharing_allowed_gpu_hours: 40,
      notes: [{ needs_user: true, summary: "Choose baseline", source: "batch", id: "test-batch" }],
      jobs: [{ run_id: "a", status: "succeeded", name: "Trial", batch_id: "test-batch", code_revision: "v4-test",
        server_id: "gpu01", issues: ["result_changed_after_finish"], gpu_seconds: 36000,
        observation: {result: { status: "changed_after_finish", path: "metrics.json" }} }]
    }]
  }));
  vm.runInContext("setView('recap')", app.context);
  await new Promise(setImmediate);
  assert.match(texts(app.element("recap-overview")), /去重后卡时 10.00/);
  assert.match(texts(app.element("recap-overview")), /gpu02 的数据不完整/);
  assert.match(texts(app.element("recap-overview")), /待你决定 Choose baseline study · test-batch/);
  const content = texts(app.element("recap-projects"));
  assert.doesNotMatch(content, /Choose baseline/);
  assert.match(content, /版本 v4-test/);
  assert.match(content, /结束后文件有改动/);
  assert.match(content, /40.00\s+作业卡时/);
  await app.poll();
  assert.equal(app.requests.filter(p => p === path).length, 1);
});

test("detail distinguishes past queue blockers and the last reported phase from job success", async () => {
  const app = await dashboard();
  const details = {
    queue_wait: { wait_seconds: 120, blocker_seconds: { "external_process+gpu_occupied": 110 }, unobserved_seconds: 10 },
    progress: { phase: "validation", current: 3, total: null },
    failure: { category: "disk_full", evidence: "ENOSPC" },
    memory_peaks: [
      { gpu_index: 0, observed_peak_mib: 2048, samples: 7, max_gap_seconds: 11 },
      { gpu_index: 1, observed_peak_mib: null, samples: 0, max_gap_seconds: 80 },
    ],
  };
  const fields = (finished_at) => Object.fromEntries(
    app.context.jobDetailLines(job("run-a", "", { finished_at, explanation: { details } }))
  );
  const ended = fields("2026-12-20T00:00:00Z");
  assert.equal(ended["最后进度"], "validation · 3/总量未知");
  assert.equal(ended["失败线索"], "磁盘已满 · ENOSPC");
  details.failure = { category: "python_exception", evidence: "TypeError" };
  assert.equal(fields("2026-12-20T00:00:00Z")["失败线索"], "Python 异常 · TypeError");
  assert.match(ended["逐卡显存峰值（观测下界）"], /2,048 MiB · 7 次采样 · 最长采样间隔 11 秒/);
  assert.match(ended["逐卡显存峰值（观测下界）"], /GPU 1 · 无有效样本/);
  assert.match(ended["排队记录"], /外部进程占用、GPUOps 作业占用/);
  assert.match(ended["排队记录"], /未观测 · 10 秒/);
  details.progress.stale = true;
  assert.match(fields(null)["阶段进度"], /超过 10 分钟未更新/);
});

test("health explains the evidence independently of lifecycle and result", async () => {
  const app = await dashboard();
  app.context.record = job("train", "", { batch_id: "round-a", purpose: "compare", seed: "12",
    explanation: {details: {observation: {
      health: {status: "possibly_not_exiting", message: "Waiting on a child."},
      result: {status: "updated", path: "/work/result.tsv"}
    }}}});
  const content = vm.runInContext("JSON.stringify(jobDetailLines(record))", app.context);
  for (const part of ["可能未退出", "Waiting on a child.", "结果已更新", "round-a", "/work/result.tsv"]) {
    assert.ok(content.includes(part));
  }
});

test("the detail retains health transitions after execution", async () => {
  const app = await dashboard();
  app.context.record = job("done", "", { state: "finished",
    explanation: {details: {observation: {health_history: [
      {status: "possibly_stalled", message: "Quiet", observed_at: "2026-12-26T08:44:00Z"},
      {status: "active", message: "Resumed", observed_at: "2026-12-26T09:10:00Z"},
    ]}}}});
  const lines = vm.runInContext("JSON.stringify(jobDetailLines(record))", app.context);
  assert.match(lines, /疑似异常记录.*可能停滞.*有活动/);
});

test("job detail distinguishes a cancellation request from a failure", async () => {
  const app = await dashboard();
  const fields = Object.fromEntries(app.context.jobDetailLines(job("stopped", "", {
    raw_state: "cancelled", cancel_requested_at: "2026-12-26T08:44:00Z",
    cancel_reason: "替换旧配置",
  })));
  assert.ok(fields["请求取消"]);
  assert.equal(fields["取消原因"], "替换旧配置");
  assert.equal(fields["失败原因"], undefined);
});

test("recap shows workload unions, filtered costs, a readable trend and failure links", async () => {
  const app = await dashboard();
  const from = "2026-12-29T06:00:00Z", to = "2026-12-29T07:00:00Z";
  const training = { card_hours: 5, job_gpu_hours: 9 };
  const project = { project: "study", count: 2, needs_user: 0, issues: 1, job_gpu_hours: 9,
    card_hours: 5, wait_hours: 0, gpu_hours_by_status: { failed: 4 },
    labeled_percent: 100, by_workload: { training }, notes: [], jobs: [],
    top_failures: [{ server_id: "gpu01", run_id: "run-a", project: "study", job_gpu_hours: 4 }],
    trend: [{from, to, card_hours: 5, training_card_hours: 5}] };
  app.routes.set("/api/v1/recap?since=24h", () => response({
    from, to, totals: { ...project, count: 5, labeled_percent: 0, by_workload: {unlabeled: {card_hours: 6}} },
    projects: [project],
  }));
  vm.runInContext("setView('recap')", app.context);
  await new Promise(setImmediate);
  const root = app.element("recap-overview");
  assert.match(texts(root), /未见标记/);
  app.element("recap-project").value = "study";
  app.element("recap-project").onchange();
  assert.match(texts(root), /训练去重卡时\s+5.00/);
  assert.match(texts(root), /已标记 100%/);
  assert.match(texts(root), /失败作业卡时\s+4.00/);
  assert.equal(root.querySelector(".usage-training").style.height, "100%");
  root.querySelector(".usage-bin").onfocus();
  assert.match(texts(root), /合计 5.00 卡时 · 训练 5.00/);
  assert.match(texts(root.querySelector(".usage-link")), /study · run-a 4.00/);
});

function recapJobs(count, extra = () => ({})) {
  return Array.from({ length: count }, (_, index) => ({
    run_id: `run-${index}`, name: `job-${index}`, status: "succeeded", server_id: "gpu01",
    finished_at: "2026-12-29T06:00:00Z", issues: [], gpu_seconds: 3600, ...extra(index),
  }));
}

function recapPayload(projects, extra = {}) {
  const items = projects.map(([project, jobs]) => ({
    project, count: jobs.length, needs_user: 0, issues: jobs.filter((job) => job.issues.length).length,
    job_gpu_hours: jobs.length, card_hours: jobs.length, wait_hours: 0, notes: [],
    jobs: jobs.map((job) => ({ ...job, project })),
  }));
  const count = items.reduce((total, item) => total + item.count, 0);
  return {
    from: "2026-12-29T07:00:00Z", to: "2026-12-30T07:00:00Z", partial: false, errors: [],
    totals: { count, issues: 0, card_hours: count, job_gpu_hours: count }, projects: items, ...extra,
  };
}

test("all-time recap follows project selection and explains reported FLOPs separately from hours", async () => {
  const app = await dashboard();
  const template = readFileSync(resolve(__dirname, "../src/gpuops/web/templates/index.html"), "utf8");
  assert.match(template, /name="recap-since" value="all"[^>]*><span>全部时间/);
  const data = recapPayload([
    ["study", recapJobs(2, (n) => ({ compute: n
      ? { status: "implausible" } : { status: "incomplete", flops: 118e15 } }))],
    ["baseline", recapJobs(4)],
  ]);
  data.from = "2024-12-29T16:00:00Z";
  data.trend = [{ from: data.from, to: data.to, card_hours: 6, training_card_hours: 3 }];
  data.totals.compute = {
    flops: 2.118e18, jobs: { reported: 1, incomplete: 1, none: 1, not_saved: 1, implausible: 1 },
    coverage_percent: 62.5, running_excluded: 1, started_before_window: 0,
    by_workload: { training: 2e18, evaluation: 118e15 },
    by_status: { succeeded: 118e15, failed: 2e18 },
  };
  data.projects[0].compute = {
    flops: 118e15, jobs: { incomplete: 1, implausible: 1 }, coverage_percent: 80,
    by_workload: { evaluation: 118e15 }, by_status: { succeeded: 118e15 },
  };
  const pending = deferred();
  app.routes.set("/api/v1/recap?since=all", () => pending.promise);
  app.element("recap-since").onchange({ target: { value: "all" } });
  assert.match(app.element("recap-time").textContent, /正在读取全部时间/);
  pending.resolve(response(data));
  await new Promise(setImmediate);
  assert.match(app.element("recap-time").textContent, /可查记录自 2024/);
  const overview = app.element("recap-overview");
  const projects = app.element("recap-projects");
  assert.match(texts(overview.querySelector(".usage-axis")), /2024\/.*2026\//);
  assert.match(texts(overview), /已上报模型计算量 2.118 EFLOPs 覆盖已结束作业卡时 62.5%/);
  assert.match(texts(overview), /1 项可能不完整 · 排除 1 项异常/);
  assert.match(texts(projects.querySelector(".recap-stats")), /118 PFLOPs.*80%.*可能不完整/);
  assert.match(texts(projects), /计算量异常，未计入/);
  const details = overview.querySelector(".usage-method");
  details.open = true;
  details.ontoggle();
  assert.match(texts(details), /按作业类别 训练 2 EFLOPs 评测 118 PFLOPs/);
  assert.match(texts(details), /按结束状态 成功 118 PFLOPs 失败 2 EFLOPs/);
  assert.match(texts(details), /未上报 1 项 无可用汇总 1 项 数值异常 1 项/);
  assert.match(texts(details), /1 项仍在运行，暂未计入/);
  app.element("recap-project").value = "study";
  app.element("recap-project").onchange();
  assert.match(texts(overview), /已上报模型计算量 118 PFLOPs 覆盖已结束作业卡时 80%/);
  assert.match(texts(overview), /按作业类别 评测 118 PFLOPs/);
  assert.doesNotMatch(texts(overview), /EFLOPs|FLOP\/s|仍在运行/);
  assert.equal(app.requests.filter((url) => url.includes("/recap?")).length, 1);
});

test("recap distinguishes unavailable compute from zero and identifies partial coverage", async () => {
  const app = await dashboard();
  const data = recapPayload([["study", recapJobs(2)]], { partial: true, errors: [{ server_id: "gpu02" }] });
  const draw = (compute) => {
    data.totals.compute = compute;
    app.context.renderRecapOverview(data);
    return texts(app.element("recap-overview"));
  };
  assert.doesNotMatch(draw(undefined), /已上报模型计算量/);
  for (const [jobs, expected] of [
    [{}, "暂无已结算作业"], [{ none: 1 }, "未上报"], [{ not_saved: 2 }, "无可用汇总"],
    [{ reported: 2 }, "数值超出范围"],
    [{ implausible: 1 }, "数值异常"], [{ none: 1, not_saved: 1 }, "无可用上报"],
  ]) {
    const text = draw({ jobs, flops: null, coverage_percent: 0 });
    assert.ok(text.includes(expected));
    assert.doesNotMatch(text, /0 FLOPs/);
  }
  assert.match(draw({ jobs: {}, running_excluded: 2, flops: null }), /2 项尚未结算/);
  const partial = draw({ jobs: { reported: 1 }, flops: 1e21, coverage_percent: 100, started_before_window: 1 });
  assert.match(partial, /gpu02 的数据不完整.*1 ZFLOPs/);
  const details = app.element("recap-overview").querySelector(".usage-method");
  details.open = true;
  details.ontoggle();
  assert.match(texts(details), /1 项在时段前启动/);
  assert.match(texts(details), /按作业结束时间归属/);
  assert.equal(app.context.formatFlops(1e12), "1 TFLOPs");
  assert.equal(app.context.formatFlops(999.99e15), "1 EFLOPs");
  assert.equal(app.context.formatFlops(512), "512 FLOPs");
});

function countNodes(node) {
  return 1 + node.children.reduce((total, child) => total + countNodes(child), 0);
}

test("a long recap builds rows only for open batches, a page at a time", async () => {
  const app = await dashboard();
  const jobs = recapJobs(1700, (index) => ({
    batch_id: `round-${index % 17}`, issues: index < 200 ? ["failed"] : [],
  }));
  app.routes.set("/api/v1/recap?since=24h", () => response(recapPayload([["study", jobs]])));
  app.run("setView('recap')");
  await new Promise(setImmediate);
  const root = app.element("recap-projects");
  const rows = () => root.querySelectorAll(".recap-job").length;
  const batches = () => root.querySelectorAll(".recap-batch");

  assert.equal(rows(), 40);
  assert.ok(countNodes(root) < 700, `${countNodes(root)} nodes`);
  assert.equal(batches().length, 8);
  root.querySelector(".is-outer").onclick();
  assert.equal(batches().length, 17);

  // Batches past the first four stay closed and empty until the reader opens them.
  const toggle = (batch) => {
    batch.children[0].onclick();
    batch.open = !batch.open;
    batch.ontoggle();
  };
  const last = () => batches().at(-1);
  assert.equal(last().querySelector(".recap-job"), null);
  toggle(last());
  assert.equal(last().querySelectorAll(".recap-job").length, 10);
  last().querySelector(".recap-more").onclick();
  assert.equal(last().querySelectorAll(".recap-job").length, 60);
  assert.match(last().querySelector(".recap-more").textContent, /再显示 40 项，剩余 40 项/);
  last().querySelector(".recap-more").onclick();
  assert.equal(last().querySelectorAll(".recap-job").length, 100);
  assert.equal(last().querySelector(".recap-more"), null);

  // The reader's choice survives a refresh, and closing a batch frees its rows.
  toggle(batches()[0]);
  assert.equal(batches()[0].querySelector(".recap-job"), null);
  app.context.refresh({ manual: true });
  await new Promise(setImmediate);
  assert.equal(last().querySelectorAll(".recap-job").length, 100);
  assert.equal(batches()[0].open, false);
});

test("the recap filter searches every job, including rows that were never built", async () => {
  const app = await dashboard();
  const jobs = recapJobs(900, (index) => ({
    batch_id: "round-1", purpose: index === 899 ? "Needle" : "", issues: index === 5 ? ["failed"] : [],
  }));
  app.routes.set("/api/v1/recap?since=24h", () => response(recapPayload([["study", jobs]])));
  app.run("setView('recap')");
  await new Promise(setImmediate);
  const root = app.element("recap-projects");
  const names = () => root.querySelectorAll(".recap-job").map((row) => row.title.split("\n")[0]);

  app.element("recap-search").value = " needle  STUDY ";
  app.element("recap-search").oninput();
  assert.deepEqual(names(), ["run-899"]);
  assert.equal(app.element("recap-matches").textContent, "找到 1 项");

  app.element("recap-search").value = "";
  app.element("recap-issues").checked = true;
  app.element("recap-issues").onchange();
  assert.deepEqual(names(), ["run-5"]);

  app.element("recap-search").value = "absent";
  app.element("recap-search").oninput();
  assert.match(texts(root), /没有符合条件的作业/);
});

test("switching recap periods reuses complete answers and never keeps a partial one", async () => {
  const app = await dashboard();
  const reads = (since) => app.requests.filter((url) => url === `/api/v1/recap?since=${since}`).length;
  const choose = async (value) => {
    app.element("recap-since").onchange({ target: { value } });
    await new Promise(setImmediate);
  };
  let partial = { partial: true, errors: [{ server_id: "gpu02" }] };
  const month = deferred();
  app.routes.set("/api/v1/recap?since=24h", () => response(recapPayload([["day", recapJobs(1)]])));
  app.routes.set("/api/v1/recap?since=7d", () => response(recapPayload([["week", recapJobs(2)]], partial)));
  app.routes.set("/api/v1/recap?since=30d", () => month.promise);
  app.run("setView('recap')");
  await new Promise(setImmediate);

  // While a month is read, the day stays readable and is marked as out of date.
  await choose("30d");
  assert.match(texts(app.element("recap-projects")), /day/);
  assert.ok(app.element("recap-content").classes.has("is-outdated"));
  assert.match(app.element("recap-time").textContent, /正在读取近 30 天/);
  await choose("24h");
  assert.equal(reads("24h"), 1);
  assert.equal(app.element("recap-content").attributes["aria-busy"], "false");
  await choose("30d");
  assert.equal(reads("30d"), 1);
  month.resolve(response(recapPayload([["month", recapJobs(3)]])));
  await new Promise(setImmediate);
  assert.match(texts(app.element("recap-projects")), /month/);

  await choose("7d");
  assert.match(texts(app.element("recap-overview")), /gpu02 的数据不完整/);
  await choose("24h");
  partial = {};
  await choose("7d");
  assert.equal(reads("7d"), 2);
  assert.doesNotMatch(texts(app.element("recap-overview")), /数据不完整/);
  await app.context.refresh({ manual: true });
  assert.equal(reads("7d"), 3);

  // A failed read must not leave another period's numbers on screen.
  app.routes.set("/api/v1/recap?since=6h", () => { throw new Error("host unavailable"); });
  await choose("6h");
  assert.match(texts(app.element("recap-error")), /host unavailable/);
  assert.equal(app.element("recap-projects").children.length, 0);
});

test("the usage chart is one tab stop and arrow keys read each period", async () => {
  const app = await dashboard();
  const trend = [1, 4, 2].map((hours, index) => ({
    from: `2026-12-29T0${index}:00:00Z`, to: `2026-12-29T0${index + 1}:00:00Z`,
    card_hours: hours, training_card_hours: hours / 2,
  }));
  app.context.totals = { card_hours: 7, labeled_percent: 50, by_workload: { training: { card_hours: 3.5, job_gpu_hours: 3.5 } } };
  app.context.trend = trend;
  const root = app.run("renderUsage(totals, trend, [])");
  const bins = root.querySelectorAll(".usage-bin");
  assert.deepEqual(bins.map((bin) => bin.tabIndex), [-1, -1, 0]);
  bins[2].onkeydown({ key: "ArrowLeft", preventDefault() {} });
  assert.deepEqual(bins.map((bin) => bin.tabIndex), [-1, 0, -1]);
  assert.match(root.querySelector(".usage-readout").textContent, /合计 4.00 卡时 · 训练 2.00/);
  bins[1].onblur();
  assert.doesNotMatch(root.querySelector(".usage-readout").textContent, /合计/);

  const method = root.querySelector(".usage-method");
  assert.equal(method.querySelector(".usage-table"), null);
  method.open = true;
  method.ontoggle();
  assert.match(texts(method), /不能相加/);
  assert.equal(method.querySelector(".usage-table").children[0].children[1].children.length, 3);
});

test("returning from a recap job restores the recap where the reader left it", async () => {
  const app = await dashboard();
  app.routes.set("/api/v1/recap?since=24h", () => response(recapPayload([["study", recapJobs(3)]])));
  app.routes.set("/api/v1/jobs/run-1?server=gpu01", () => response(job("run-1", "log")));
  app.run("setView('recap')");
  await new Promise(setImmediate);
  app.context.window.scrollY = 640;
  app.media.matches = true;
  app.element("recap-projects").querySelectorAll(".recap-job")[1].onclick();
  await new Promise(setImmediate);
  assert.equal(app.run("state.view"), "queue");
  assert.deepEqual({ ...app.detail().scrolledIntoView }, { block: "start" });
  const back = app.detail().querySelector(".detail-back");
  assert.match(back.textContent, /返回项目回顾/);
  back.onclick();
  assert.equal(app.run("state.view"), "recap");
  assert.equal(app.scrolls.at(-1), 640);
  assert.equal(app.requests.filter((url) => url.startsWith("/api/v1/recap")).length, 1);
});

test("turning back through history reuses complete pages from this visit only", async () => {
  const app = await dashboard();
  const url = (cursor, project) => "/api/v1/history?limit=50"
    + (project ? `&project=${project}` : "") + (cursor ? `&cursor=${cursor}` : "");
  const reads = (target) => app.requests.filter((item) => item === target).length;
  const shown = () => app.element("queue-body").children[0].dataset.jobId;
  const down = { id: "gpu02", online: false, error: "worker offline" };
  const up = { id: "gpu01", online: true };
  let lastServers = [up, down];
  const page = (id, next, servers = () => [up]) => () => response({
    updated_at: "2026-09-20T12:00:00Z", items: [queueItem(id)], servers: servers(),
    projects: ["a"], next_cursor: next,
  });
  app.routes.set(url(), page("one", "p2"));
  app.routes.set(url("p2"), page("two", "p3"));
  app.routes.set(url("p3"), page("three", null, () => lastServers));
  app.routes.set(url("", "a"), page("a-one", null));

  await app.context.setQueueMode("history");
  await app.context.showNextHistoryPage();
  await app.context.showPreviousHistoryPage();
  assert.equal(shown(), "one");
  assert.equal(app.element("history-page-label").textContent, "第 1 页");
  assert.equal(app.element("history-previous").disabled, true);
  await app.context.showNextHistoryPage();
  assert.equal(shown(), "two");
  assert.deepEqual([reads(url()), reads(url("p2"))], [1, 1]);

  // A page missing a server is shown with its warning but read again next time.
  await app.context.showNextHistoryPage();
  assert.match(texts(app.element("queue-errors")), /历史记录不完整/);
  await app.context.showPreviousHistoryPage();
  assert.equal(app.element("queue-errors").children.length, 0);
  lastServers = [up];
  await app.context.showNextHistoryPage();
  assert.equal(reads(url("p3")), 2);
  assert.equal(app.element("queue-errors").children.length, 0);

  // A failed page keeps the one on screen and is not remembered either.
  await app.context.showPreviousHistoryPage();
  await app.context.refresh({ manual: true });
  assert.equal(reads(url("p2")), 2);
  app.routes.set(url("p3"), () => { throw new Error("history unavailable"); });
  await app.context.showNextHistoryPage();
  assert.equal(shown(), "two");
  assert.equal(app.element("history-page-label").textContent, "第 2 页");
  assert.match(texts(app.element("queue-errors")), /history unavailable/);
  app.routes.set(url("p3"), page("three", null));
  await app.context.showNextHistoryPage();
  assert.equal(shown(), "three");

  // The manual refresh above forgot the first page, so it is read again.
  await app.context.showPreviousHistoryPage();
  await app.context.showPreviousHistoryPage();
  assert.equal(reads(url()), 2);

  // Another main view, another project and leaving history all start afresh.
  await app.context.showNextHistoryPage();
  const before = reads(url("p2"));
  app.run("setView('overview')");
  app.run("setView('queue')");
  await new Promise(setImmediate);
  assert.equal(reads(url("p2")), before + 1);
  assert.equal(app.element("history-page-label").textContent, "第 2 页");
  await app.context.showPreviousHistoryPage();
  assert.equal(reads(url()), 3);
  app.element("history-project").value = "a";
  await app.context.changeHistoryProject();
  assert.equal(shown(), "a-one");
  app.element("history-project").value = "";
  await app.context.changeHistoryProject();
  assert.equal(reads(url()), 4);
  await app.context.setQueueMode("active");
  await app.context.setQueueMode("history");
  assert.equal(reads(url()), 5);
});

test("a history page read before a refresh cannot come back as a reused page", async () => {
  const app = await dashboard();
  const first = "/api/v1/history?limit=50";
  const slow = deferred();
  const page = (id) => response({ items: [queueItem(id)], servers: [], projects: [], next_cursor: null });
  app.routes.set(first, () => slow.promise);
  const loading = app.context.setQueueMode("history");
  await app.context.setQueueMode("active");
  app.routes.set(first, () => page("fresh"));
  await app.context.setQueueMode("history");
  slow.resolve(page("late"));
  await loading;
  assert.equal(app.element("queue-body").children[0].dataset.jobId, "fresh");
  assert.equal(app.run("state.historyPages.get(null).items[0].id"), "fresh");
  assert.equal(app.element("queue-region").attributes["aria-busy"], "false");
});

test("the fleet map separates free cards from reserved ones and leads to their rows", async () => {
  const app = await dashboard();
  const card = (index, extra = {}) => ({
    index, status: "idle", processes: [], memory_used_mib: 12288, memory_total_mib: 24576,
    name: "NVIDIA GeForce RTX 3090", ...extra,
  });
  app.routes.set("/api/v1/snapshot", () => response({ summary: { idle: 2, total: 3 }, servers: [
    server("gpu01", { gpus: [
      card(0), card(1, { capacity: { jobs: [{ run_id: "next", exclusive: true, memory_mib: 1024 }] } }),
      card(2, { status: "busy" }),
    ] }),
  ] }));
  await app.poll();
  assert.equal(app.element("summary-total").textContent, 3);
  assert.equal(app.element("summary-busy").dataset.zero, "true");
  const cells = app.element("fleet-map").querySelectorAll(".fleet-cell");
  assert.deepEqual(cells.map((cell) => cell.className), [
    "fleet-cell gpu-idle", "fleet-cell gpu-idle is-reserved", "fleet-cell gpu-busy",
  ]);
  assert.match(cells[1].title, /空闲，已有预留/);
  assert.equal(cells[2].children[0].style.height, "50%");
  assert.match(texts(app.element("server-list")), /3 × RTX 3090/);
  const button = app.element("fleet-map").querySelector(".fleet-server");
  assert.equal(button.attributes["aria-label"], "跳到 GPU01，空闲 2，占用 1");
  button.onclick({});
  assert.deepEqual({ ...app.element("server-list").children[0].scrolledIntoView }, { block: "start" });
});

test("grouping the job panel keeps every reported field", async () => {
  const app = await dashboard();
  const current = job("run-a", "log", {
    project: "study", server: "gpu01", gpus: [0], batch_id: "b", purpose: "p", variant: "v", seed: "1",
    code_revision: "c", workload: "training", working_directory: "/w", command: "run", failure_reason: "bad",
    cancel_requested_at: "2026-12-26T08:44:00Z", cancel_reason: "r", console_incomplete: true,
    exclusive: false, memory_mib: 1024,
    eta: { source_kind: "logs", scope: "phase", end_at: "2099-01-01T00:00:00Z", basis: "3/4" },
    explanation: { message: "m", next_action: "retry", details: {
      progress: { phase: "train", current: 3, total: 4 },
      queue_wait: { wait_seconds: 5, blocker_seconds: {} },
      failure: { category: "disk_full", evidence: "ENOSPC" },
      memory_peaks: [{ gpu_index: 0, observed_peak_mib: 1, samples: 1, max_gap_seconds: 1 }],
      output_disk: { directory: "/out", free_bytes: 1, required_mib: 1 },
      gpus: [{ allocated_index: 0, jobs: [{ run_id: "peer", exclusive: false, memory_mib: 1 }] }],
      observation: {
        health: { status: "active", message: "h", last_activity_at: "2026-12-26T08:44:00Z" },
        result: { status: "stale", path: "/r", message: "s", modified_at: "2026-12-26T08:44:00Z" },
        health_history: [{ status: "active", message: "x", observed_at: "2026-12-26T08:44:00Z" }],
      },
    } },
  });
  app.routes.set("/api/v1/jobs/run-a", () => response(current));
  await app.context.selectJob("run-a");
  const expected = app.context.jobDetailLines(current).map(([label]) => label).sort();
  assert.ok(expected.length > 30, `${expected.length} fields`);
  assert.deepEqual(app.detailLines().map((line) => line.label).sort(), [...expected]);
  assert.equal(app.detailLines()[0].label, "失败线索");
  assert.equal(app.detail().querySelector(".job-progress").children[0].style.width, "75%");
});

test("the panel stacks under the list at the same width in the script and the stylesheet", () => {
  const css = readFileSync(resolve(__dirname, "../src/gpuops/web/static/styles.css"), "utf8");
  const width = script.match(/const STACKED_LAYOUT = "\(max-width: (\d+)px\)"/)[1];
  const rules = css.split(`@media (max-width: ${width}px) {`)[1].split("@media")[0];
  assert.match(rules, /\.queue-layout \{ grid-template-columns: minmax\(0, 1fr\); \}/);
});

test("a redraw returns focus to the same control", async () => {
  const app = await dashboard();
  let line = 0;
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", `line ${++line}`)));
  await app.context.selectJob("run-a");
  const button = app.detail().querySelector(".danger-button");
  app.context.document.activeElement = Object.assign(button, { closest: () => null });
  await app.poll();
  const next = app.detail().querySelector(".danger-button");
  assert.notEqual(next, button);
  assert.deepEqual({ ...next.focusOptions }, { preventScroll: true });
});

test("job reports throughput and MFU with the correct scope and missing data", async () => {
  const app = await dashboard();
  const lines = compute => Object.fromEntries(app.context.jobDetailLines(
    job("r", "", {workload:"training", explanation: {details:{compute}}})));
  assert.equal(lines()["算力上报"], "未上报");
  const partial = job("r", "", {explanation: {details: {report_status: "partial"}}});
  assert.match(Object.fromEntries(app.context.jobDetailLines(partial))["算力上报"], /日志不完整/);
  const offline = app.context.jobDetailLines(job("r", "", {detail_error:"explanation unavailable"}));
  assert.match(Object.fromEntries(offline)["算力上报"], /读取失败，无法判断/);
  assert.match(lines({issue:"invalid_record"})["算力上报"], /记录无效/);
  const report = {phase:"train", precision:"bf16", elapsed_seconds: 20, gpu_count: 2,
    tflops_per_second: 160, tflops_per_second_per_gpu: 80, observed_at:"2026-12-30T00:00:00Z"};
  const values = lines({...report, mfu_percent:112.7, peak_tflops:142, allows_sharing:true, issue:"above_peak"});
  assert.equal(values["作业类别"], "训练");
  assert.match(values["阶段平均吞吐"], /160 TFLOP\/s · 2 卡平均 80/);
  assert.match(values.MFU, /112.7%.*142.*允许共享.*高于理论峰值/);
  assert.equal(lines({...report, issue:"peak_unknown"}).MFU, "该型号或精度暂无理论峰值");
  const unknown = { ...report, issue: "peak_unknown" };
  assert.match(lines({ ...unknown, issue_detail: "unknown_precision" }).MFU, /未识别上报的精度/);
  assert.match(lines({ ...unknown, issue_detail: "unknown_model" }).MFU, /显卡型号暂无理论峰值/);
  const invalid = lines({ issue: "invalid_record", rejected_records: 2, issue_detail: "extra_fields" });
  assert.match(invalid["上报提示"], /忽略 2 条.*多余字段/);
  assert.equal(invalid.MFU, undefined);
});

test("job details separate the latest count from phase totals and flag incomplete coverage", async () => {
  const app = await dashboard();
  const latest = {
    phase: "eval", precision: "bf16", elapsed_seconds: 20, flops: 5e13,
    tflops_per_second: 2.5, mfu_percent: 3.521, peak_tflops: 71, gpu_count: 1,
    observed_at: "2026-12-30T00:00:00Z",
  };
  const single = { ...latest, segments: 1 };
  const details = (phases) => Object.fromEntries(app.context.computeLines({ ...latest, phases }));
  const one = details([single]);
  assert.match(one["算力上报"], /50 TFLOPs/);
  assert.equal(one["分阶段汇总"], undefined);
  const repeated = { ...single, segments: 2, elapsed_seconds: 40, flops: 1e14 };
  assert.match(details([repeated])["分阶段汇总"], /eval.*2 段.*100 TFLOPs/);

  const training = {
    phase: "training", precision: "bf16", segments: 3, elapsed_seconds: 300, flops: 2.4e16,
    tflops_per_second: 80, mfu_percent: 112.7, issue: "above_peak",
  };
  const compute = {
    ...latest, phases: [training, single], allows_sharing: true,
    possibly_incomplete: true, rejected_records: 1, last_rejection: "elapsed_exceeds_job_age",
  };
  app.routes.set("/api/v1/jobs/run-a", () => response(job("run-a", "", { explanation: { details: { compute } } })));
  await app.context.selectJob("run-a");
  const fields = Object.fromEntries(app.detailLines().map(({ label, value }) => [label, value]));
  assert.match(fields["算力上报"], /最近一段.*eval.*50 TFLOPs/);
  assert.match(fields.MFU, /^3.521%.*允许共享/);
  assert.match(fields["上报提示"], /可能不完整.*忽略 1 条.*累计计时超过作业运行时间/);
  const summaries = fields["分阶段汇总"].split("\n");
  assert.equal(summaries.length, 2);
  assert.match(summaries[0], /training.*bf16.*3 段.*5分.*24 PFLOPs.*80 TFLOP\/s.*MFU 112.7%.*高于理论峰值/);
  assert.match(summaries[1], /eval.*bf16.*1 段.*50 TFLOPs.*2.5 TFLOP\/s.*MFU 3.521%/);
});

const RUNNING_NOW = "2026-12-31T04:00:00Z";
const before = (seconds) => new Date(Date.parse(RUNNING_NOW) - seconds * 1000).toISOString();

function runningJob(id, extra = {}) {
  return {
    run_id: id, name: id, project: "project-a", status: "running", started_at: before(9000),
    gpus: [0], gpu_uuids: { 0: "GPU-a" }, exclusive: true, report_status: "ok",
    health: { status: "active" },
    eta: { end_at: before(-7800), scope: "phase", source_kind: "logs" },
    progress: { phase: "training", current: 30, total: 100, observed_at: before(5) },
    compute: {
      phase: "training", tflops_per_second: 40, mfu_percent: 56.3, gpu_count: 1,
      observed_at: before(5),
    },
    recent: { tflops_per_second: 38, mfu_percent: 53.5, seconds: 300, trend: [39, 38, 37] },
    ...extra,
  };
}

function runningHost(id, jobs, extra = {}) {
  return { id, online: true, sampled_at: before(5), error: null, jobs, ...extra };
}

async function runningPanel(...servers) {
  const app = await dashboard();
  const show = async (...hosts) => {
    app.routes.set("/api/v1/running", () => response({ updated_at: RUNNING_NOW, servers: hosts }));
    await app.poll();
  };
  await show(...servers);
  const rows = () => app.element("running-body").querySelectorAll(".running-row");
  return {
    app,
    show,
    rows,
    row: (id) => rows().find((row) => row.querySelector(".running-name").textContent === id),
    names: () => rows().map((row) => row.querySelector(".running-name").textContent),
    counts: () => app.element("running-counts").textContent,
  };
}

test("running jobs are read only while the overview is open and fail on their own", async () => {
  const { app, names, show } = await runningPanel(runningHost("gpu01", [runningJob("run-a")]));
  const reads = () => app.requests.filter((url) => url === "/api/v1/running").length;
  app.routes.set("/api/v1/running", () => { throw new Error("running unavailable"); });
  await app.poll();
  assert.match(texts(app.element("running-refresh-error")), /running unavailable/);
  assert.deepEqual(names(), ["run-a"]);
  assert.equal(app.element("snapshot-refresh-error").children.length, 0);

  app.run('setView("queue")');
  const seen = reads();
  await app.poll();
  assert.equal(reads(), seen);
  assert.equal(app.element("connection-label").textContent, "已连接");

  app.run('setView("overview")');
  assert.equal(reads(), seen + 1);
  await new Promise(setImmediate);
  await show(runningHost("gpu01", [runningJob("run-b")]));
  assert.deepEqual(names(), ["run-b"]);
  assert.equal(app.element("running-refresh-error").children.length, 0);
});

test("a slow running read neither overlaps itself nor holds back the other panels", async () => {
  const { app } = await runningPanel();
  const slow = deferred();
  let reads = 0;
  let snapshots = 0;
  app.routes.set("/api/v1/running", () => { reads += 1; return slow.promise; });
  app.routes.set("/api/v1/snapshot", () => {
    snapshots += 1;
    return response({ summary: {}, servers: [] });
  });
  app.poll();
  await new Promise(setImmediate);
  app.poll();
  await new Promise(setImmediate);
  assert.equal(reads, 1);
  assert.equal(snapshots, 2);
  slow.resolve(response({ updated_at: RUNNING_NOW, servers: [] }));
});

test("the running counts include each card once and only current compute reports", async () => {
  const { app, counts } = await runningPanel(
    runningHost("gpu01", [
      runningJob("shared-1", { exclusive: false }),
      runningJob("shared-2", { exclusive: false }),
      runningJob("failed", { report_status: "error", gpus: [1], gpu_uuids: { 1: "GPU-b" } }),
      runningJob("old", {
        gpus: [2], gpu_uuids: { 2: "GPU-c" }, recent: undefined,
        compute: { phase: "training", tflops_per_second: 40, observed_at: before(900), stale: true },
      }),
    ]),
    runningHost("gpu02", [runningJob("lost")], { online: false, sampled_at: before(600) }),
  );
  assert.equal(counts(), "4 个作业 · 3 张卡 · 2 个有算力上报 · 另有 1 个状态未知");
  assert.match(texts(app.element("running-body")), /共享作业的 MFU 按整卡峰值计算/);
});

test("loading, offline and empty hosts are told apart", async () => {
  const { app, counts, show } = await runningPanel(
    runningHost("gpu01", [], { online: false, loading: true, sampled_at: null }),
  );
  const body = () => texts(app.element("running-body"));
  assert.match(body(), /读取中/);
  assert.equal(counts(), "");
  await show(
    runningHost("gpu01", []),
    runningHost("gpu02", [], { online: false, sampled_at: null }),
    runningHost("gpu03", [], { online: false, loading: true, sampled_at: null }),
  );
  assert.equal(counts(), "0 个作业 · gpu03 读取中 · gpu02 离线，作业未知");
  const workerError = { online: false, error_kind: "worker", error: "Worker 状态异常，作业未知" };
  await show(runningHost("gpu01", [], workerError));
  assert.match(counts(), /gpu01 作业读取失败/);
  assert.doesNotMatch(body(), /没有正在运行|离线/);
  await show(runningHost("gpu01", [runningJob("lost")], workerError));
  assert.match(body(), /作业读取失败 · 数据截至/);
  assert.doesNotMatch(body(), /离线/);
  await show(runningHost("gpu01", []), runningHost("gpu02", [], { online: false }));
  assert.match(body(), /在线机器上没有正在运行的作业/);
  await show(runningHost("gpu01", []));
  assert.match(body(), /没有正在运行的作业/);
  assert.equal(counts(), "0 个作业");
});

test("jobs that need a look come first and are never folded away", async () => {
  const normal = Array.from({ length: 13 }, (_, index) => runningJob(`normal-${index}`));
  const { app, names, show } = await runningPanel(runningHost("gpu01", [
    ...normal,
    runningJob("offline-report", { report_status: "error" }),
    runningJob("dropped", { recent: { tflops_per_second: 20, seconds: 300, trend: [40, 20], drop_percent: 47.6 } }),
    runningJob("stalled", { health: { status: "possibly_stalled" } }),
  ]));
  assert.deepEqual(names().slice(0, 4), ["stalled", "dropped", "offline-report", "normal-0"]);
  assert.equal(names().length, 12);
  assert.equal(app.element("running-alerts").textContent, "2 个需要留意");
  const more = () => app.element("running-body").querySelector(".running-more");
  assert.equal(more().textContent, "展开其余 4 个");

  app.context.document.activeElement = more();
  more().onclick();
  assert.equal(names().length, 16);
  assert.equal(more().attributes["aria-expanded"], "true");
  assert.deepEqual({ ...more().focusOptions }, { preventScroll: true });
  more().onclick();
  assert.equal(names().length, 12);

  app.media.matches = true;
  await show(runningHost("gpu01", [
    ...normal, ...Array.from({ length: 8 }, (_, index) => runningJob(`failed-${index}`, { report_status: "error" })),
  ]));
  assert.equal(names().length, 8);
  assert.ok(names().every((name) => name.startsWith("failed-")));
});

test("collapsing the running list keeps its counts and survives a poll", async () => {
  const { app, counts, rows, show } = await runningPanel(runningHost("gpu01", [runningJob("run-a")]));
  app.element("running-toggle").onclick();
  assert.equal(app.element("running-body").hidden, true);
  assert.equal(app.element("running-toggle").attributes["aria-expanded"], "false");
  await show(runningHost("gpu01", [runningJob("run-a"), runningJob("run-b")]));
  assert.equal(app.element("running-body").hidden, true);
  assert.match(counts(), /^2 个作业/);
  app.element("running-toggle").onclick();
  assert.equal(app.element("running-body").hidden, false);
  assert.equal(rows().length, 2);
});

test("a running row shows progress, remaining time and both rates", async () => {
  const { row, rows, show } = await runningPanel(runningHost("gpu01", [runningJob("run-a")]));
  const shown = texts(row("run-a"));
  assert.match(shown, /training.*30 \/ 100.*30%/);
  assert.match(shown, /2小时 10分.*阶段 /);
  assert.match(row("run-a").querySelector(".running-eta").title, /当前阶段/);
  assert.match(shown, /38\.0.*MFU 53\.5%.*40\.0.*MFU 56\.3%/);
  assert.ok(row("run-a").querySelector(".rate").children[1].attributes.viewBox);
  const drawn = rows()[0];
  await show(runningHost("gpu01", [runningJob("run-a")]));
  assert.equal(rows()[0], drawn);
  await show(runningHost("gpu01", [runningJob("run-a", {
    eta: { end_at: before(-3600), source_kind: "submitted", basis: "实际启动时间 + 提交时填写的预计时长" },
    progress: { phase: "train", current: 5, total: 8, observed_at: before(2000), stale: true, age_seconds: 720 },
  })]));
  assert.match(texts(row("run-a")), /12分前上报.*提交时估计/);
  assert.match(row("run-a").querySelector(".running-eta").title, /实际启动时间/);
});

test("running rows explain missing, old, short and implausible measurements", async () => {
  const compute = runningJob("x").compute;
  const { app, row } = await runningPanel(
    runningHost("gpu01", [
      runningJob("none", { report_status: "none", progress: undefined, compute: undefined, recent: undefined, eta: null }),
      runningJob("unreadable", { report_status: "unavailable", compute: undefined, recent: undefined }),
      runningJob("starting", { status: "starting", report_status: undefined, progress: undefined, compute: undefined, recent: undefined, eta: undefined }),
      runningJob("new-phase", { recent: undefined }),
      runningJob("short", { recent: { tflops_per_second: 38, seconds: 150, trend: [38, 38] } }),
      runningJob("high", { recent: { tflops_per_second: 90, mfu_percent: 126.8, seconds: 300, trend: [90, 90] } }),
      runningJob("other-phase", { compute: { ...compute, phase: "evaluation" } }),
      runningJob("dropped", { recent: { tflops_per_second: 20, seconds: 300, trend: [40, 20], drop_percent: 47.6 } }),
      runningJob("old", {
        recent: undefined, compute: { ...compute, observed_at: before(1500), stale: true },
        progress: { phase: "training", current: 30, total: 100, observed_at: before(1500), stale: true },
      }),
      runningJob("failed", {
        report_status: "error", recent: undefined, eta: { end_at: null },
        compute: { ...compute, observed_at: before(420), stale: true },
        progress: { phase: "training", current: 30, total: 100, observed_at: before(300), stale: true },
      }),
      runningJob("never-read", { report_status: "error", recent: undefined, compute: undefined, progress: undefined, eta: { end_at: null } }),
    ]),
    runningHost("gpu02", [runningJob("lost", { recent: undefined })], {
      online: false, sampled_at: before(1900), error: "SSH down",
    }),
  );
  const shown = (id) => texts(row(id));
  assert.match(shown("none"), /未上报.*未上报/);
  assert.match(shown("unreadable"), /日志读不到/);
  assert.match(shown("starting"), /启动中/);
  assert.match(shown("new-phase"), /近期上报不足.*40\.0/);
  assert.match(shown("short"), /近 2 分钟 · 暂无 MFU/);
  assert.match(shown("high"), /MFU 127% 需核对/);
  assert.match(shown("other-phase"), /training.*evaluation.*evaluation/);
  assert.match(shown("dropped"), /↓ 48%/);
  assert.match(row("dropped").querySelector(".rate-drop").title, /紧邻的前一时段/);
  assert.match(shown("old"), /25分前上报.*上报已过期.*25分前上报/);
  assert.doesNotMatch(shown("old"), /2小时 10分/);
  const cutoff = app.context.formatMinute(app.context.formatClock(before(300)));
  assert.ok(shown("failed").includes(`采样失败 · 数据截至 ${cutoff}`));
  assert.match(shown("failed"), /暂时无法更新/);
  assert.match(shown("never-read"), /采样失败 · 暂无数据/);
  assert.doesNotMatch(shown("failed"), /前上报|已过期/);
  assert.match(shown("lost"), /离线 · 数据截至/);
  assert.doesNotMatch(shown("lost"), /2小时 10分/);
});

test("a running job opens its details and the way back returns to the overview", async () => {
  const { app, row } = await runningPanel(runningHost("gpu01", [runningJob("run-a")]));
  app.routes.set("/api/v1/jobs/run-a?server=gpu01", () => response(job("run-a", "logs", { server: "gpu01" })));
  await row("run-a").querySelector(".running-name").onclick();
  assert.equal(app.run("state.view"), "queue");
  assert.equal(app.log().textContent, "logs");
  const back = app.detail().querySelector(".detail-back");
  assert.equal(back.textContent, "‹ 返回总览");
  // The real view contains the running list; the test document has no page tree.
  app.context.document.getElementById("view-overview").appendChild(app.element("running-body"));
  back.onclick();
  assert.equal(app.run("state.view"), "overview");
  assert.ok(row("run-a").querySelector(".running-name").focusOptions);
  const reads = () => app.requests.filter((url) => url.startsWith("/api/v1/jobs/")).length;
  await app.poll();
  assert.equal(reads(), 1, "returning to the overview must stop fetching hidden logs");
  app.run('setView("queue")');
  await app.poll();
  assert.equal(reads(), 2, "a visible, active detail panel can resume refreshing");
});
