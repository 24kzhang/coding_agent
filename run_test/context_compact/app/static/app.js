/* 前端交互：筛选、弹窗、聊天流式渲染与键盘操作。 */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const grid = $("#grid");
  const countEl = $("#count");
  const clearBtn = $("#clear");
  const emptyEl = $("#empty");
  const noticeEl = $("#notice");
  const qInput = $("#q");
  const modal = $("#modal");
  const logEl = $("#log");
  const suggestEl = $("#suggest");
  const msgEl = $("#msg");
  const sendBtn = $("#send");
  const stopBtn = $("#stop");

  const nf = new Intl.NumberFormat("zh-CN");
  const state = { category: "", target: "", equipment: "", q: "" };
  let lastCard = null;
  let current = null; // {id, name, sessionId}
  let controller = null;
  let busy = false;
  /* 正在恢复历史的面板令牌；null 表示没有进行中的恢复 */
  let restoringToken = null;

  /* ── URL 状态 ─────────────────────────── */
  function readUrl() {
    const p = new URLSearchParams(location.search);
    state.category = p.get("category") || "";
    state.target = p.get("target") || "";
    state.equipment = p.get("equipment") || "";
    state.q = p.get("q") || "";
    qInput.value = state.q;
    document.querySelectorAll(".filter-row").forEach((row) => {
      const key = row.dataset.facet;
      row.querySelectorAll(".chip").forEach((chip) => {
        const on = chip.dataset.value === state[key];
        chip.classList.toggle("is-on", on);
        chip.setAttribute("aria-pressed", String(on));
      });
    });
  }

  function writeUrl() {
    const p = new URLSearchParams();
    ["category", "target", "equipment", "q"].forEach((k) => {
      if (state[k]) p.set(k, state[k]);
    });
    const qs = p.toString();
    history.replaceState(null, "", qs ? `?${qs}` : location.pathname);
  }

  function hasFilter() {
    return Boolean(state.category || state.target || state.equipment || state.q);
  }

  /* ── 列表渲染 ─────────────────────────── */
  function skeletons(n = 8) {
    grid.innerHTML = "";
    for (let i = 0; i < n; i += 1) {
      const s = document.createElement("div");
      s.className = "skeleton";
      s.setAttribute("aria-hidden", "true");
      grid.appendChild(s);
    }
  }

  function tag(text, key) {
    const span = document.createElement("span");
    span.className = key ? "tag is-key" : "tag";
    span.textContent = text || "暂无数据";
    return span;
  }

  function card(item, index) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "card";
    btn.dataset.id = item.id;
    btn.style.animationDelay = `${Math.min(index, 12) * 22}ms`;
    btn.setAttribute("aria-label", `查看动作：${item.name}`);

    const img = document.createElement("img");
    img.src = `/media/${item.gif}`;
    img.alt = `${item.name} 动作演示`;
    img.width = 180;
    img.height = 180;
    img.loading = index < 8 ? "eager" : "lazy";
    img.decoding = "async";

    const name = document.createElement("span");
    name.className = "card-name";
    name.textContent = item.name;

    const tags = document.createElement("span");
    tags.className = "card-tags";
    tags.append(tag(item.category), tag(item.target), tag(item.equipment));

    /* 加入训练计划按钮：不能嵌套在整卡 button 内，作为同级元素放在卡片容器中 */
    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "plan-add-btn";
    addBtn.dataset.planAdd = item.id;
    addBtn.dataset.name = item.name;
    addBtn.dataset.gif = `/media/${item.gif}`;
    addBtn.textContent = "加入训练计划";
    addBtn.setAttribute("aria-label", `将 ${item.name} 加入训练计划`);
    addBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      addToPlan(addBtn);
    });

    const actions = document.createElement("span");
    actions.className = "card-actions";
    actions.appendChild(addBtn);

    btn.append(img, name, tags);
    btn.addEventListener("click", () => openDetail(item.id, btn));

    const wrap = document.createElement("div");
    wrap.className = "card-wrap";
    wrap.append(btn, actions);
    planSyncButtons();
    return wrap;
  }

  function showNotice(text, retry) {
    noticeEl.innerHTML = "";
    const span = document.createElement("span");
    span.textContent = text;
    noticeEl.appendChild(span);
    if (retry) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ghost";
      b.textContent = "重试";
      b.addEventListener("click", () => load());
      noticeEl.appendChild(b);
    }
    noticeEl.hidden = false;
  }

  async function load() {
    grid.setAttribute("aria-busy", "true");
    noticeEl.hidden = true;
    emptyEl.hidden = true;
    skeletons();
    const p = new URLSearchParams();
    ["category", "target", "equipment", "q"].forEach((k) => {
      if (state[k]) p.set(k, state[k]);
    });
    try {
      const res = await fetch(`/api/exercises?${p.toString()}`);
      if (!res.ok) throw new Error(String(res.status));
      const data = await res.json();
      grid.innerHTML = "";
      const frag = document.createDocumentFragment();
      data.items.forEach((item, i) => frag.appendChild(card(item, i)));
      grid.appendChild(frag);
      countEl.innerHTML = `共 <strong>${nf.format(data.count)}</strong> 个动作`;
      emptyEl.hidden = data.count !== 0;
      clearBtn.disabled = !hasFilter();
    } catch (err) {
      grid.innerHTML = "";
      countEl.textContent = "加载失败";
      showNotice("动作列表加载失败，请检查网络后重试。", true);
    } finally {
      grid.setAttribute("aria-busy", "false");
    }
  }

  /* ── 筛选交互 ─────────────────────────── */
  document.querySelectorAll(".filter-row").forEach((row) => {
    row.addEventListener("click", (e) => {
      const chip = e.target.closest(".chip");
      if (!chip) return;
      state[row.dataset.facet] = chip.dataset.value;
      row.querySelectorAll(".chip").forEach((c) => {
        const on = c === chip;
        c.classList.toggle("is-on", on);
        c.setAttribute("aria-pressed", String(on));
      });
      writeUrl();
      load();
    });
  });

  let timer = 0;
  qInput.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      state.q = qInput.value.trim();
      writeUrl();
      load();
    }, 260);
  });

  function clearAll() {
    state.category = "";
    state.target = "";
    state.equipment = "";
    state.q = "";
    qInput.value = "";
    document.querySelectorAll(".filter-row").forEach((row) => {
      row.querySelectorAll(".chip").forEach((c) => {
        const on = c.dataset.value === "";
        c.classList.toggle("is-on", on);
        c.setAttribute("aria-pressed", String(on));
      });
    });
    writeUrl();
    load();
  }
  clearBtn.addEventListener("click", clearAll);
  $("#empty-clear").addEventListener("click", clearAll);
  window.addEventListener("popstate", () => {
    readUrl();
    load();
  });

  /* ── 详情弹窗 ─────────────────────────── */
  function fact(dl, label, value) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value || "暂无数据";
    dl.append(dt, dd);
  }

  function fmtDate(iso) {
    if (!iso) return "暂无数据";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return new Intl.DateTimeFormat("zh-CN", { dateStyle: "long", timeStyle: "short" }).format(d);
  }

  function renderDetail(item) {
    $("#m-id").textContent = `动作编号 ${item.id}`;
    $("#m-title").textContent = item.name || "暂无数据";
    const tags = $("#m-tags");
    tags.innerHTML = "";
    [item.category, item.body_part, item.target, item.equipment].forEach((v) => tags.appendChild(tag(v, true)));

    const img = $("#m-gif");
    img.src = `/media/${item.gif}`;
    img.alt = `${item.name} 动作演示`;

    $("#m-desc").textContent = (item.instructions && item.instructions.zh) || "暂无数据";
    const steps = $("#m-steps");
    steps.innerHTML = "";
    const list = (item.instruction_steps && item.instruction_steps.zh) || [];
    if (list.length === 0) {
      const li = document.createElement("li");
      li.textContent = "暂无数据";
      steps.appendChild(li);
    } else {
      list.forEach((s) => {
        const li = document.createElement("li");
        li.textContent = s;
        steps.appendChild(li);
      });
    }

    const facts = $("#m-facts");
    facts.innerHTML = "";
    fact(facts, "目标肌肉", item.target);
    fact(facts, "肌肉群", item.muscle_group);
    fact(facts, "协同肌肉", (item.secondary_muscles || []).join("、"));
    fact(facts, "所需器械", item.equipment);
    fact(facts, "动作分类", item.category);
    fact(facts, "身体部位", item.body_part);

    const meta = $("#m-meta");
    meta.innerHTML = "";
    fact(meta, "媒体编号", item.media_id);
    fact(meta, "创建时间", fmtDate(item.created_at));
    fact(meta, "版权说明", item.attribution);
    /* 原始字段完整路径以纯文本展示，不加载静图 */
    fact(meta, "静图路径（image）", item.image);
    fact(meta, "动图路径（gif_url）", item.gif_url);
    fact(meta, "GIF 文件名", item.gif);
  }

  function sessionKey(id) {
    return `chat:${id}`;
  }

  function sessionId(id) {
    let sid = sessionStorage.getItem(sessionKey(id));
    if (!sid) {
      sid = crypto.randomUUID();
      sessionStorage.setItem(sessionKey(id), sid);
    }
    return sid;
  }

  function bubble(role, text) {
    const div = document.createElement("div");
    div.className = `bubble ${role}`;
    div.textContent = text;
    logEl.appendChild(div);
    logEl.scrollTop = logEl.scrollHeight;
    return div;
  }

  function welcome() {
    logEl.innerHTML = "";
    bubble("bot", "你好！我是你的动作教练。关于这个动作的要点、常见错误、适合人群，都可以问我。");
    suggestEl.hidden = false;
  }

  /* 从服务端恢复该动作会话的用户可见历史（不含 system 上下文）。
     恢复期间禁止发送；若用户已产生新气泡则不再清空列表，避免抹掉正在流式输出的内容。 */
  async function restoreHistory(sid, id, token) {
    /* 恢复状态按面板令牌隔离：只有当前面板的恢复请求才能改变 restoringToken */
    restoringToken = token;
    try {
      const p = new URLSearchParams({ session_id: sid, exercise_id: id });
      const res = await fetch(`/api/chat/history?${p.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      if (token !== current || !modal.open) return;
      if (!Array.isArray(data.messages) || data.messages.length === 0) return;
      /* 历史只插入到欢迎语之后，绝不整体清空列表，避免抹掉已产生的新消息 */
      const anchor = logEl.querySelector(".bubble.bot");
      const frag = document.createDocumentFragment();
      data.messages.forEach((m) => {
        const div = document.createElement("div");
        div.className = `bubble ${m.role === "user" ? "user" : "bot"}`;
        div.textContent = m.content;
        frag.appendChild(div);
      });
      if (anchor) anchor.after(frag);
      else logEl.appendChild(frag);
      logEl.scrollTop = logEl.scrollHeight;
      suggestEl.hidden = true;
    } catch (err) {
      /* 历史恢复失败时保留欢迎语，不影响继续提问 */
    } finally {
      /* 只复位自己登记的恢复状态，过期面板不得影响新面板 */
      if (restoringToken === token) restoringToken = null;
    }
  }

  /* 清空上一个动作的详情内容，避免加载失败时残留旧信息 */
  function resetDetail() {
    $("#m-id").textContent = "动作编号 —";
    $("#m-title").textContent = "正在加载…";
    $("#m-tags").innerHTML = "";
    const img = $("#m-gif");
    img.removeAttribute("src");
    img.alt = "";
    $("#m-desc").textContent = "正在加载…";
    $("#m-steps").innerHTML = "";
    $("#m-facts").innerHTML = "";
    $("#m-meta").innerHTML = "";
  }

  async function openDetail(id, trigger) {
    lastCard = trigger || null;
    abortStream();
    welcome();
    msgEl.value = "";
    resetDetail();
    const sid = sessionId(id);
    current = { id, name: "", sessionId: sid };
    const token = current;
    modal.showModal();
    document.body.style.overflow = "hidden";
    $("#close").focus();
    try {
      const res = await fetch(`/api/exercises/${encodeURIComponent(id)}`);
      if (!res.ok) throw new Error(String(res.status));
      const item = await res.json();
      if (token !== current) return;
      current.name = item.name;
      renderDetail(item);
    } catch (err) {
      if (token !== current) return;
      resetDetail();
      $("#m-title").textContent = "动作详情加载失败";
      $("#m-desc").textContent = "请关闭弹窗后重试。";
    }
    restoreHistory(sid, id, token);
  }

  function closeModal() {
    abortStream();
    /* 使当前面板令牌失效：旧流的回调与 finally 不再操作任何面板状态 */
    current = null;
    if (restoringToken) restoringToken = null;
    modal.close();
  }

  modal.addEventListener("close", () => {
    document.body.style.overflow = "";
    if (lastCard) lastCard.focus();
  });
  $("#close").addEventListener("click", closeModal);
  modal.addEventListener("cancel", (e) => {
    e.preventDefault();
    closeModal();
  });

  /* ── 聊天 ─────────────────────────────── */
  function setBusy(on) {
    busy = on;
    sendBtn.disabled = on;
    stopBtn.hidden = !on;
    msgEl.disabled = on;
  }

  function abortStream() {
    if (controller) {
      controller.abort();
      controller = null;
    }
    setBusy(false);
  }

  /* 按空行分帧，同时兼容 \n\n 与 \r\n\r\n 两种换行 */
  function parseFrames(buffer, onEvent) {
    const sep = /\r?\n\r?\n/;
    let match = sep.exec(buffer);
    while (match) {
      const frame = buffer.slice(0, match.index);
      buffer = buffer.slice(match.index + match[0].length);
      let event = "message";
      const dataLines = [];
      frame.split(/\r?\n/).forEach((line) => {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      });
      if (dataLines.length) {
        try {
          onEvent(event, JSON.parse(dataLines.join("\n")));
        } catch (err) {
          /* 忽略无法解析的帧 */
        }
      }
      match = sep.exec(buffer);
    }
    return buffer;
  }

  async function send(text) {
    const message = (text || "").trim();
    /* 历史恢复未完成时禁止发送，避免晚到的历史覆盖新消息 */
    if (!message || busy || !current) return;
    if (restoringToken === current) return;
    const token = current;
    const sid = current.sessionId;
    const exId = current.id;
    suggestEl.hidden = true;
    bubble("user", message);
    const bot = bubble("bot", "正在思考…");
    bot.classList.add("thinking");
    const ctrl = new AbortController();
    controller = ctrl;
    setBusy(true);
    let acc = "";
    let failed = false;

    /* 只有本次请求仍是当前流、且面板仍属于同一动作时才允许写 DOM */
    const alive = () => token === current && controller === ctrl && modal.open;

    const handle = (event, data) => {
      if (!alive()) return;
      if (event === "delta") {
        if (bot.classList.contains("thinking")) {
          bot.classList.remove("thinking");
          bot.textContent = "";
          bot.classList.add("cursor");
        }
        acc += data.text || "";
        bot.textContent = acc;
        logEl.scrollTop = logEl.scrollHeight;
      } else if (event === "error") {
        failed = true;
        bot.classList.remove("thinking", "cursor");
        bot.classList.add("error");
        bot.textContent = data.message || "模型服务暂时不可用，请稍后重试";
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "ghost retry";
        retry.textContent = "重试";
        retry.addEventListener("click", () => {
          bot.remove();
          send(message);
        });
        bot.appendChild(retry);
      } else if (event === "done") {
        bot.classList.remove("cursor");
      }
    };

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sid, exercise_id: exId, message }),
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) throw new Error(String(res.status));
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = parseFrames(buffer, handle);
      }
      if (alive() && !acc && !failed) {
        bot.classList.remove("thinking");
        bot.classList.add("error");
        bot.textContent = "模型服务暂时不可用，请稍后重试";
      }
    } catch (err) {
      if (!alive()) return;
      bot.classList.remove("thinking", "cursor");
      if (err && err.name === "AbortError") {
        bot.classList.add("error");
        bot.textContent = acc ? `${acc}\n（已中断）` : "已中断本次回复。";
      } else {
        bot.classList.add("error");
        bot.textContent = "网络异常，回复失败。请重试。";
      }
    } finally {
      /* 旧流结束不得清除新流的 controller，也不得修改新面板状态 */
      if (controller === ctrl) {
        controller = null;
        setBusy(false);
        if (token === current && modal.open) msgEl.focus();
      }
    }
  }

  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = msgEl.value;
    /* 恢复历史期间不发送，也不清空输入框，避免静默丢弃用户输入 */
    if (restoringToken === current) {
      showChatHint("正在恢复聊天记录，请稍候…");
      return;
    }
    msgEl.value = "";
    send(text);
  });

  function showChatHint(text) {
    let hint = $("#chat-hint");
    if (!hint) {
      hint = document.createElement("p");
      hint.id = "chat-hint";
      hint.className = "chat-hint";
      hint.setAttribute("role", "status");
      hint.setAttribute("aria-live", "polite");
      $("#composer").before(hint);
    }
    hint.textContent = text;
    hint.hidden = false;
    clearTimeout(showChatHint.timer);
    showChatHint.timer = setTimeout(() => {
      hint.hidden = true;
    }, 2600);
  }

  msgEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("#composer").requestSubmit();
    }
  });

  stopBtn.addEventListener("click", () => {
    if (controller) controller.abort();
  });

  suggestEl.addEventListener("click", (e) => {
    const btn = e.target.closest(".suggest-item");
    if (!btn) return;
    send(btn.dataset.q);
  });

  /* ── 弹窗内焦点循环兜底 ───────────────── */
  modal.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    const focusables = modal.querySelectorAll(
      'button:not([disabled]):not([hidden]), textarea:not([disabled]), a[href], input:not([disabled])'
    );
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });

  /* ── 训练计划草稿 ─────────────────────── */
  const PLAN_DRAFT_KEY = "workout-plan-draft";
  const planState = { items: [], updatedAt: null };

  function planSyncButtons() {
    document.querySelectorAll("[data-plan-add]").forEach((btn) => {
      const id = btn.dataset.planAdd;
      const inPlan = planState.items.some((it) => it.exerciseId === id);
      btn.disabled = inPlan;
      btn.textContent = inPlan ? "已加入" : "加入训练计划";
      btn.setAttribute("aria-pressed", String(inPlan));
    });
  }

  async function addToPlan(btn) {
    const id = btn.dataset.planAdd;
    if (planState.items.some((it) => it.exerciseId === id)) return;
    btn.disabled = true;
    btn.textContent = "加入中…";
    try {
      const res = await fetch(`/api/exercises/${encodeURIComponent(id)}`);
      if (!res.ok) throw new Error(String(res.status));
      const item = await res.json();
      planState.items.push({
        exerciseId: id,
        name: item.name,
        gifUrl: `/media/${item.gif}`,
        sets: 3,
        reps: 10,
        durationSec: null,
        restSec: 60,
      });
      planState.updatedAt = new Date().toISOString();
      planSave();
      planSyncButtons();
      planRender();
      planMessage(`已将「${item.name}」加入训练计划`);
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "加入训练计划";
      planMessage("加入失败，请重试。", true);
    }
  }

  function planSave() {
    localStorage.setItem(
      PLAN_DRAFT_KEY,
      JSON.stringify({ version: 1, items: planState.items, updatedAt: planState.updatedAt })
    );
  }

  function planEstimate(it) {
    const perSet = it.durationSec ? it.durationSec : (it.reps || 0) * 3;
    return it.sets * perSet + it.restSec * Math.max(it.sets - 1, 0);
  }

  function formatDuration(sec) {
    if (!sec || sec <= 0) return "0 分钟";
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    const parts = [];
    if (h) parts.push(`${h} 小时`);
    if (m) parts.push(`${m} 分钟`);
    if (s && h === 0) parts.push(`${s} 秒`);
    return parts.join(" ") || "0 分钟";
  }

  function planField(label, value, min, max, step, onChange) {
    const wrap = document.createElement("label");
    wrap.className = "plan-field";
    const span = document.createElement("span");
    span.className = "plan-field-label";
    span.textContent = label;
    const input = document.createElement("input");
    input.type = "number";
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(value);
    input.className = "plan-field-input";
    input.addEventListener("change", () => {
      let v = parseInt(input.value, 10);
      if (Number.isNaN(v)) v = min;
      v = Math.max(min, Math.min(max, v));
      input.value = String(v);
      onChange(v);
    });
    wrap.append(span, input);
    return wrap;
  }

  function planItemEl(it, idx) {
    const row = document.createElement("div");
    row.className = "plan-item";
    row.dataset.idx = String(idx);

    const meta = document.createElement("div");
    meta.className = "plan-meta";

    const order = document.createElement("span");
    order.className = "plan-order";
    order.textContent = `${idx + 1}`;

    const img = document.createElement("img");
    img.className = "plan-thumb";
    img.src = it.gifUrl || "";
    img.alt = `${it.name} 动作演示`;
    img.width = 56;
    img.height = 56;
    img.loading = "lazy";
    img.decoding = "async";

    const info = document.createElement("div");
    info.className = "plan-info";
    const nameEl = document.createElement("span");
    nameEl.className = "plan-name";
    nameEl.textContent = it.name;
    const detail = document.createElement("span");
    detail.className = "plan-est";
    const repsText = it.durationSec ? `时长 ${it.durationSec} 秒` : `${it.reps} 次`;
    detail.textContent = `${it.sets} 组 × ${repsText} · 休息 ${it.restSec} 秒`;
    info.append(nameEl, detail);

    meta.append(order, img, info);

    const fields = document.createElement("div");
    fields.className = "plan-fields";

    fields.appendChild(planField("组数", it.sets, 1, 20, 1, (v) => { it.sets = v; planAfterEdit(); }));
    if (it.durationSec != null) {
      fields.appendChild(planField("时长(秒)", it.durationSec, 1, 3600, 1, (v) => { it.durationSec = v; planAfterEdit(); }));
    } else {
      fields.appendChild(planField("次数", it.reps, 1, 200, 1, (v) => { it.reps = v; planAfterEdit(); }));
    }
    fields.appendChild(planField("休息(秒)", it.restSec, 0, 600, 1, (v) => { it.restSec = v; planAfterEdit(); }));

    const actions = document.createElement("div");
    actions.className = "plan-tools";

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "plan-tool";
    upBtn.textContent = "上移";
    upBtn.disabled = idx === 0;
    upBtn.addEventListener("click", () => { planMove(idx, -1); });

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "plan-tool";
    downBtn.textContent = "下移";
    downBtn.disabled = idx === planState.items.length - 1;
    downBtn.addEventListener("click", () => { planMove(idx, 1); });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "plan-tool is-danger";
    delBtn.textContent = "删除";
    delBtn.addEventListener("click", () => { planDelete(idx); });

    actions.append(upBtn, downBtn, delBtn);

    row.append(meta, fields, actions);
    return row;
  }

  /* ── 训练计划摘要：按目标肌肉聚合 ───────── */
  /* 动作编号 → target 缓存；只缓存成功结果，失败项下次渲染会重试 */
  const targetCache = new Map();
  /* 摘要渲染令牌：草稿变化后，晚到的旧请求结果不得覆盖新摘要 */
  let briefToken = 0;

  function briefTargetOf(it) {
    if (it.target) return it.target;
    return targetCache.get(it.exerciseId) || "";
  }

  function briefAggregate() {
    const groups = new Map();
    let totalSec = 0;
    let pending = 0;
    planState.items.forEach((it) => {
      const sec = it.estimatedSeconds || planEstimate(it);
      totalSec += sec;
      const target = briefTargetOf(it);
      if (!target) {
        pending += 1;
        return;
      }
      const g = groups.get(target) || { target, count: 0, seconds: 0 };
      g.count += 1;
      g.seconds += sec;
      groups.set(target, g);
    });
    const rows = [...groups.values()].sort(
      (a, b) => b.count - a.count || b.seconds - a.seconds || a.target.localeCompare(b.target, "zh-CN")
    );
    return { rows, totalSec, pending };
  }

  function briefRowEl(row) {
    const li = document.createElement("li");
    li.className = "plan-brief-row";
    li.dataset.target = row.target;
    li.dataset.count = String(row.count);
    li.dataset.seconds = String(row.seconds);

    const name = document.createElement("span");
    name.className = "plan-brief-target";
    name.textContent = row.target;

    const count = document.createElement("span");
    count.className = "plan-brief-count";
    count.textContent = `${row.count} 个动作`;

    const time = document.createElement("span");
    time.className = "plan-brief-time";
    time.textContent = `预计 ${formatDuration(row.seconds)}`;

    li.append(name, count, time);
    return li;
  }

  function briefRender() {
    const list = $("#plan-brief-list");
    const totalEl = $("#plan-brief-total");
    const clearBtn = $("#plan-brief-clear");
    if (!list || !totalEl) return;
    const { rows, totalSec, pending } = briefAggregate();

    list.innerHTML = "";
    const frag = document.createDocumentFragment();
    rows.forEach((row) => frag.appendChild(briefRowEl(row)));
    if (pending > 0) {
      const li = document.createElement("li");
      li.className = "plan-brief-row is-pending";
      li.dataset.target = "";
      const name = document.createElement("span");
      name.className = "plan-brief-target";
      name.textContent = "目标肌肉待补齐";
      const count = document.createElement("span");
      count.className = "plan-brief-count";
      count.textContent = `${pending} 个动作`;
      const time = document.createElement("span");
      time.className = "plan-brief-time";
      time.textContent = "时长已计入合计";
      li.append(name, count, time);
      frag.appendChild(li);
    }
    list.appendChild(frag);

    if (planState.items.length === 0) {
      totalEl.textContent = "暂无动作，先加入一个动作开始编排。";
    } else {
      const parts = [`共 ${planState.items.length} 个动作`, `${rows.length} 个目标肌肉`];
      if (pending > 0) parts.push(`${pending} 个待补齐`);
      parts.push(`预计 ${formatDuration(totalSec)}`);
      totalEl.textContent = parts.join(" · ");
    }
    if (clearBtn) clearBtn.disabled = planState.items.length === 0;
  }

  /* 按 exerciseId 调用详情接口补齐 target，再本地聚合；不新增后端接口 */
  async function briefFillTargets() {
    const token = briefToken;
    const missing = [
      ...new Set(
        planState.items
          .filter((it) => !briefTargetOf(it))
          .map((it) => it.exerciseId)
          .filter(Boolean)
      ),
    ];
    if (missing.length === 0) return;
    await Promise.all(
      missing.map(async (id) => {
        try {
          const res = await fetch(`/api/exercises/${encodeURIComponent(id)}`);
          if (!res.ok) return;
          const item = await res.json();
          if (item && item.target) targetCache.set(id, item.target);
        } catch (err) {
          /* 网络失败：保留待补齐状态，下次渲染重试 */
        }
      })
    );
    if (token !== briefToken) return;
    briefRender();
  }

  function planRender() {
    const drawer = $("#plan-drawer");
    const list = $("#plan-list");
    const summaryEl = $("#plan-summary");
    const badgeEl = $("#plan-badge");
    const emptyEl = $("#plan-empty");
    if (!drawer || !list) return;
    list.innerHTML = "";

    const items = planState.items;
    const totalSec = items.reduce((sum, it) => sum + (it.estimatedSeconds || planEstimate(it)), 0);
    if (summaryEl) {
      summaryEl.textContent = `共 ${items.length} 个动作 · 预计 ${totalSec} 秒（${formatDuration(totalSec)}）`;
    }
    if (badgeEl) {
      badgeEl.textContent = String(items.length);
      badgeEl.hidden = items.length === 0;
    }
    if (emptyEl) emptyEl.hidden = items.length !== 0;
    /* 摘要随草稿实时更新：先本地聚合，再补齐缺失的 target */
    briefToken += 1;
    briefRender();
    briefFillTargets();
    if (items.length === 0) return;

    const frag = document.createDocumentFragment();
    items.forEach((it, idx) => frag.appendChild(planItemEl(it, idx)));
    list.appendChild(frag);
  }

  function planAfterEdit() {
    planState.updatedAt = new Date().toISOString();
    planSave();
    planRender();
    planSyncButtons();
  }

  function planMove(idx, dir) {
    const j = idx + dir;
    if (j < 0 || j >= planState.items.length) return;
    [planState.items[idx], planState.items[j]] = [planState.items[j], planState.items[idx]];
    planAfterEdit();
  }

  function planDelete(idx) {
    planState.items.splice(idx, 1);
    planAfterEdit();
    planMessage("已从计划中移除该动作");
  }

  function showPlanErrors(errors) {
    const list = $("#plan-errors");
    const messages = (Array.isArray(errors) ? errors : []).map((e) => {
      const pos = Number.isInteger(e.index) && e.index >= 0 ? `第 ${e.index + 1} 项` : "计划";
      const field = e.field ? `（${e.field}）` : "";
      return `${pos}${field}：${e.message || "参数无效"}`;
    });
    if (list) {
      list.innerHTML = "";
      messages.forEach((message) => {
        const li = document.createElement("li");
        li.textContent = message;
        list.appendChild(li);
      });
      list.hidden = messages.length === 0;
    }
    planMessage(messages.length ? "计划校验失败，请按列表修正参数。" : "计划校验失败，请检查参数。", true);
  }

  function planMessage(text, isError = false) {
    const toast = $("#plan-toast");
    if (!toast) return;
    toast.textContent = text;
    toast.classList.toggle("is-error", isError);
    toast.hidden = false;
    clearTimeout(planMessage.timer);
    planMessage.timer = setTimeout(() => { toast.hidden = true; }, 2200);
  }

  async function planValidateWithBackend() {
    const res = await fetch("/api/plan/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        items: planState.items.map((it) => ({
          exerciseId: it.exerciseId,
          sets: it.sets,
          reps: it.reps == null ? undefined : it.reps,
          durationSec: it.durationSec == null ? undefined : it.durationSec,
          restSec: it.restSec,
        })),
      }),
    });
    return res.json();
  }

  async function planSaveBackend() {
    try {
      const data = await planValidateWithBackend();
      if (!data || !data.ok) {
        showPlanErrors(data && data.errors);
        return;
      }
      planState.items = data.plan.items;
      planState.updatedAt = data.plan.updatedAt;
      planSave();
      planRender();
      planSyncButtons();
      const errors = $("#plan-errors");
      if (errors) errors.hidden = true;
      planMessage("计划已保存");
    } catch (err) {
      planMessage("保存失败，请检查网络后重试。", true);
    }
  }

  async function planExport() {
    try {
      const data = await planValidateWithBackend();
      if (!data || !data.ok) {
        showPlanErrors(data && data.errors);
        return;
      }
      const blob = new Blob([JSON.stringify(data.plan, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `workout-plan-${Date.now()}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      planMessage("已导出计划 JSON");
    } catch (err) {
      planMessage("导出失败，请检查网络后重试。", true);
    }
  }

  function planClear() {
    if (!confirm("确定要清空训练计划吗？此操作不可撤销。")) return;
    planState.items = [];
    planState.updatedAt = null;
    localStorage.removeItem(PLAN_DRAFT_KEY);
    planRender();
    planSyncButtons();
    const errors = $("#plan-errors");
    if (errors) errors.hidden = true;
    planMessage("已清空训练计划");
  }

  function planToggle() {
    const drawer = $("#plan-drawer");
    if (!drawer) return;
    const open = !drawer.classList.contains("is-open");
    drawer.classList.toggle("is-open", open);
    drawer.setAttribute("aria-hidden", String(!open));
    $("#plan-toggle")?.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("plan-open", open);
    if (open) planRender();
  }

  function planClose() {
    const drawer = $("#plan-drawer");
    if (!drawer) return;
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
    $("#plan-toggle")?.setAttribute("aria-expanded", "false");
    document.body.classList.remove("plan-open");
  }

  function planLoad() {
    try {
      const raw = localStorage.getItem(PLAN_DRAFT_KEY);
      if (raw) {
        const draft = JSON.parse(raw);
        if (!draft || !Array.isArray(draft.items)) throw new Error("invalid draft");
        planState.items = draft.items;
        planState.updatedAt = draft.updatedAt || null;
      }
    } catch (err) {
      planMessage("计划草稿无法解析，已保留原始数据。", true);
    }
    planRender();
    planSyncButtons();
  }

  const planToggleBtn = $("#plan-toggle");
  if (planToggleBtn) planToggleBtn.addEventListener("click", planToggle);
  const planCloseBtn = $("#plan-close");
  if (planCloseBtn) planCloseBtn.addEventListener("click", planClose);
  const planSaveBtn = $("#plan-save");
  if (planSaveBtn) planSaveBtn.addEventListener("click", planSaveBackend);
  const planExportBtn = $("#plan-export");
  if (planExportBtn) planExportBtn.addEventListener("click", planExport);
  const planClearBtn = $("#plan-clear");
  if (planClearBtn) planClearBtn.addEventListener("click", planClear);
  /* 摘要区“清空”入口：与抽屉底部清空共用同一确认与草稿清理逻辑 */
  const planBriefClearBtn = $("#plan-brief-clear");
  if (planBriefClearBtn) planBriefClearBtn.addEventListener("click", planClear);

  const mPlanAddBtn = $("#m-plan-add");
  if (mPlanAddBtn) {
    mPlanAddBtn.addEventListener("click", async () => {
      const id = mPlanAddBtn.dataset.id;
      if (!id || planState.items.some((it) => it.exerciseId === id)) return;
      mPlanAddBtn.disabled = true;
      mPlanAddBtn.textContent = "加入中…";
      try {
        const res = await fetch(`/api/exercises/${encodeURIComponent(id)}`);
        if (!res.ok) throw new Error(String(res.status));
        const item = await res.json();
        planState.items.push({ exerciseId: id, name: item.name, gifUrl: `/media/${item.gif}`, sets: 3, reps: 10, durationSec: null, restSec: 60 });
        planState.updatedAt = new Date().toISOString();
        planSave();
        planRender();
        planSyncButtons();
        mPlanAddBtn.textContent = "已加入";
        mPlanAddBtn.setAttribute("aria-pressed", "true");
        planMessage(`已将「${item.name}」加入训练计划`);
      } catch (err) {
        mPlanAddBtn.disabled = false;
        mPlanAddBtn.textContent = "加入训练计划";
        planMessage("加入失败，请重试。", true);
      }
    });
  }

  const origOpenDetail = openDetail;
  openDetail = async function (id, trigger) {
    await origOpenDetail(id, trigger);
    const btn = $("#m-plan-add");
    if (!btn || !current || current.id !== id) return;
    btn.dataset.id = id;
    const inPlan = planState.items.some((it) => it.exerciseId === id);
    btn.disabled = inPlan;
    btn.textContent = inPlan ? "已加入" : "加入训练计划";
    btn.setAttribute("aria-pressed", String(inPlan));
  };

  planLoad();
  readUrl();
  load();
})();
