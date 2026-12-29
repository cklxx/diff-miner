const state = {
  scenarios: [],
  issues: [],
  runs: [],
  channels: [],
  profiles: [],
  workers: [],
};

const STATUS_LABEL = {
  mined: ['已挖出', 'pill-muted'],
  verified: ['已复现', 'pill-blue'],
  eng_confirmed: ['研发已确认', 'pill-amber'],
  pushed_qa: ['已推 QA', 'pill-green'],
  resolved: ['已闭环', 'pill-green'],
  false_positive: ['误报归档', 'pill-muted'],
};

const BUCKET_LABEL = {
  storage_product: ['存储产品', 'pill-blue'],
  metaops_self: ['MetaOps 自身', 'pill-amber'],
};

const SEV_PILL = {
  critical: 'pill-red',
  high: 'pill-amber',
  medium: 'pill-blue',
  low: 'pill-muted',
};

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add('hidden'), 3400);
}

async function api(path, opts = {}) {
  const resp = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
    ...opts,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

function renderWeeklyChart(trend) {
  const container = document.getElementById('weekly-chart');
  if (!trend || !trend.length) {
    container.innerHTML = '<div class="muted">暂无周趋势数据</div>';
    return;
  }
  const maxVal = Math.max(1, ...trend.map((t) => t.total_mined));
  const w = 480;
  const h = 156;
  const padB = 26;
  const padT = 20;
  const usableH = h - padB - padT;
  const barW = Math.min(34, Math.floor((w - 24) / trend.length) - 10);
  const gap = (w - 24) / trend.length;

  const gridLine = `<line x1="10" y1="${h - padB}" x2="${w - 10}" y2="${h - padB}" stroke="#e2e8f0" stroke-width="1"/>`;
  const bars = trend.map((item, idx) => {
    const x = 12 + idx * gap + (gap - barW) / 2;
    const hStorage = (item.storage_product / maxVal) * usableH;
    const hMeta = (item.metaops_self / maxVal) * usableH;
    const yStorage = h - padB - hStorage;
    const yMeta = yStorage - hMeta;
    const lbl = item.iso_week.slice(-3);
    return `
      <g>
        <rect x="${x}" y="${yStorage}" width="${barW}" height="${Math.max(0, hStorage)}" rx="3" fill="#2563eb"></rect>
        <rect x="${x}" y="${yMeta}" width="${barW}" height="${Math.max(0, hMeta)}" rx="3" fill="#d97706"></rect>
        <text x="${x + barW / 2}" y="${Math.max(13, yMeta - 5)}" text-anchor="middle" font-size="11" fill="#334155" font-weight="600">${item.total_mined}</text>
        <text x="${x + barW / 2}" y="${h - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(lbl)}</text>
      </g>`;
  }).join('');

  container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${gridLine}${bars}</svg>`;
}

async function loadHealthAndProfiles() {
  const [health, profData] = await Promise.all([api('/api/health'), api('/api/harness/profiles')]);
  const host = health.host || {};
  const wc = health.worker_nodes_count || 1;
  document.getElementById('host-subtitle').textContent =
    `主控节点：${host.hostname || 'local'} (${host.cpus || '?'} vCPU) · Zero-GPU 节点池 ${wc} 台（支持单机 / 多机大规模并行仿真）`;

  const pill = document.getElementById('health-pill');
  const v = health.validator_backends || {};
  const caps = health.runner_capabilities || {};
  const parts = [
    health.active_harness.model,
    health.active_harness.has_api_key ? 'Ark Key ✓' : '未配 Key',
    caps.ckpt_sim ? 'ckpt-sim ✓' : 'ckpt-sim -',
    v.metaops_verifier ? 'MetaOps ✓' : 'MetaOps -',
    v.exec_diff ? 'exec_diff ✓' : 'exec_diff -',
  ];
  pill.textContent = parts.join(' · ');
  pill.className = `pill ${health.active_harness.has_api_key ? 'pill-green' : 'pill-amber'}`;

  state.profiles = profData.profiles || [];
  const sel = document.getElementById('global-profile-select');
  sel.innerHTML = state.profiles.map((p) =>
    `<option value="${esc(p.name)}" ${p.name === 'active' ? 'selected' : ''}>${esc(p.name)} (${esc(p.model)})</option>`
  ).join('');

  document.getElementById('harness-base-url').value = profData.active.base_url || '';
  document.getElementById('harness-model').value = profData.active.model || '';
  document.getElementById('profiles-list').innerHTML = state.profiles.map((p) => `
    <div class="list-item">
      <div class="list-item-head">
        <strong>${esc(p.name)}</strong>
        <span class="pill ${p.has_api_key ? 'pill-green' : 'pill-muted'}">${p.has_api_key ? esc(p.api_key_preview) : '未配 Key'}</span>
      </div>
      <div class="muted">${esc(p.base_url)} · <code>${esc(p.model)}</code></div>
    </div>`).join('');

  document.getElementById('host-caps-box').innerHTML = `
    <div class="list-item"><div class="list-item-head"><strong>主机</strong><span>${esc(host.hostname)} (${esc(host.cpus)} vCPU)</span></div><div class="muted">${esc(host.platform)}</div></div>
    <div class="list-item"><div class="list-item-head"><strong>工作虚拟环境</strong><span class="pill ${caps.ckpt_sim ? 'pill-green' : 'pill-amber'}">${caps.ckpt_sim ? '就绪' : '缺少 ckpt-sim'}</span></div><div class="muted"><code>${esc(caps.work_python)}</code></div></div>
    <div class="list-item"><div class="list-item-head"><strong>真实轨迹数据源</strong><span class="pill ${caps.trace_file ? 'pill-green' : 'pill-muted'}">${caps.trace_file ? '真实 JSONL' : '本机生成'}</span></div><div class="muted"><code>${esc(caps.trace_file || '自动生成临时轨迹')}</code></div></div>
    <div class="list-item"><div class="list-item-head"><strong>C 拦截器编译 (gcc) / tmpfs</strong><span class="pill ${caps.gcc && caps.tmpfs_available ? 'pill-green' : 'pill-muted'}">${caps.gcc ? 'gcc ✓' : 'gcc -'} · ${caps.tmpfs_available ? '/dev/shm ✓' : 'disk'}</span></div><div class="muted">MetaOps: <code>${esc(caps.metaops_path || '未定位')}</code></div></div>
  `;
}

async function loadWeekly() {
  const m = await api('/api/metrics/weekly');
  document.getElementById('current-week-label').textContent = `(${m.current_week})`;
  document.getElementById('kpi-total').textContent = m.this_week.total_mined;
  document.getElementById('kpi-split').textContent =
    `存储产品 ${m.this_week.storage_product} · MetaOps 自身 ${m.this_week.metaops_self}`;
  document.getElementById('kpi-verified').textContent = m.this_week.local_verified;
  document.getElementById('kpi-eng').textContent = m.this_week.eng_confirmed;
  document.getElementById('kpi-qa').textContent = m.this_week.pushed_qa;
  document.getElementById('kpi-alltime').textContent =
    `累计有效 ${m.all_time.total_mined} · 已推 QA ${m.all_time.pushed_qa}`;

  document.getElementById('flow-mined').textContent = `${m.all_time.total_mined} 个累计有效`;
  document.getElementById('flow-verified').textContent = `${m.all_time.local_verified} 个已复现验证`;
  document.getElementById('flow-eng').textContent = `${m.all_time.eng_confirmed} 个研发确认`;
  document.getElementById('flow-qa').textContent = `${m.all_time.pushed_qa} 个已推 QA`;
  renderWeeklyChart(m.weekly_trend);
}

async function loadScenarios() {
  state.scenarios = await api('/api/scenarios');
  const grid = document.getElementById('scenarios-grid');
  grid.innerHTML = state.scenarios.map((sc) => {
    const isMeta = sc.category === 'metaops';
    const last = sc.latest_run;
    const verdict = last?.validator?.overall_verdict;
    const verdictBadge = last
      ? `<span class="pill ${verdict === 'PASS' ? 'pill-green' : verdict === 'FAIL' ? 'pill-red' : 'pill-amber'}">${esc(verdict || last.status)} · ${last.duration_s ?? '-'}s</span>`
      : '<span class="pill pill-muted">未运行</span>';
    return `
      <div class="scenario-card ${isMeta ? 'metaops-card' : ''}">
        <div>
          <div class="list-item-head">
            <span class="pill ${isMeta ? 'pill-amber' : 'pill-blue'}">${isMeta ? '+1 MetaOps' : '业务场景'}</span>
            ${verdictBadge}
          </div>
          <div class="scenario-title">${esc(sc.name)}</div>
          <p class="scenario-desc">${esc(sc.description)}</p>
        </div>
        <div class="scenario-cmd">${esc(sc.real_workload_summary)}</div>
        <div>
          <div class="scenario-stats">
            <span>有效问题 <strong>${sc.issue_count}</strong></span>
            <span>已推 QA <strong>${sc.pushed_qa_count}</strong></span>
          </div>
          <div class="scenario-foot">
            ${last ? `<button class="btn btn-sm btn-ghost" data-inspect-run="${esc(last.id)}">实测数据</button>` : `<span class="muted">${esc(sc.id)}</span>`}
            <button class="btn btn-sm btn-primary" data-mine-scenario="${esc(sc.id)}">实跑挖掘</button>
          </div>
        </div>
      </div>`;
  }).join('');

  grid.querySelectorAll('[data-mine-scenario]').forEach((btn) => {
    btn.addEventListener('click', () => runScenarioMine(btn.dataset.mineScenario, btn));
  });
  grid.querySelectorAll('[data-inspect-run]').forEach((btn) => {
    btn.addEventListener('click', () => openRunDetail(btn.dataset.inspectRun));
  });

  const opts = state.scenarios.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join('');
  const prevFilter = document.getElementById('filter-scenario').value;
  document.getElementById('filter-scenario').innerHTML = `<option value="">全部场景 (N+1)</option>${opts}`;
  document.getElementById('filter-scenario').value = prevFilter;
  document.getElementById('custom-scenario-select').innerHTML = opts;
  document.getElementById('execdiff-scenario-select').innerHTML = opts;
}

async function runScenarioMine(scenarioId, btn) {
  const mode = document.getElementById('global-mine-mode').value;
  const profileName = document.getElementById('global-profile-select').value;
  const [tp, dp, pp] = (document.getElementById('global-scale-select').value || '1:2:1').split(':').map(Number);
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = '实跑中...';
  try {
    const res = await api('/api/mine', {
      method: 'POST',
      body: JSON.stringify({
        scenario_id: scenarioId,
        harness_mode: mode,
        profile_name: profileName,
        params: { tp, dp, pp },
        persist_issues: true,
      }),
    });
    if (res.error) {
      toast(`运行失败: ${res.error}`);
    } else {
      toast(`${scenarioId} 实跑完成 (${res.run.duration_s}s)，产出 ${(res.issues || []).length} 个问题`);
    }
    await refreshAll();
  } catch (e) {
    toast(`执行异常: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

async function loadIssues() {
  const params = new URLSearchParams();
  const sc = document.getElementById('filter-scenario').value;
  const bk = document.getElementById('filter-bucket').value;
  const st = document.getElementById('filter-status').value;
  if (sc) params.set('scenario_id', sc);
  if (bk) params.set('target_bucket', bk);
  if (st) params.set('status', st);
  state.issues = await api(`/api/issues?${params.toString()}`);
  document.getElementById('issues-count-label').textContent = `${state.issues.length} 条`;

  const tbody = document.getElementById('issues-tbody');
  if (!state.issues.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="muted">暂无问题记录。点击上方场景卡片的「实跑挖掘」或「+ 新增问题」。</td></tr>';
    return;
  }
  tbody.innerHTML = state.issues.map((it) => {
    const [stLbl, stCls] = STATUS_LABEL[it.status] || [it.status, 'pill-muted'];
    const [bkLbl, bkCls] = BUCKET_LABEL[it.target_bucket] || [it.target_bucket, 'pill-muted'];
    const engQa = `${it.eng_owner || '-'} / ${it.qa_ticket || '-'}`;
    return `
      <tr class="clickable" data-issue-id="${esc(it.id)}">
        <td><code>${esc(it.id)}</code></td>
        <td><strong>${esc(it.title)}</strong></td>
        <td>${esc(it.scenario_id)}</td>
        <td><span class="pill ${bkCls}">${esc(bkLbl)}</span></td>
        <td><span class="pill ${SEV_PILL[it.severity] || 'pill-muted'}">${esc(it.severity)}</span></td>
        <td><span class="pill ${stCls}">${esc(stLbl)}</span></td>
        <td class="muted">${esc(engQa)}</td>
        <td class="muted">${esc(it.iso_week)}</td>
      </tr>`;
  }).join('');

  tbody.querySelectorAll('[data-issue-id]').forEach((tr) => {
    tr.addEventListener('click', () => openIssueDetail(tr.dataset.issueId));
  });
}

async function openIssueDetail(issueId) {
  const it = await api(`/api/issues/${issueId}`);
  const channels = state.channels.length ? state.channels : await api('/api/comms/channels');
  document.getElementById('detail-title').textContent = `${it.id} · ${it.title}`;
  const chOpts = channels.map((c) => `<option value="${esc(c.id)}">${esc(c.name)} (${esc(c.kind)})</option>`).join('');
  const [bkLbl, bkCls] = BUCKET_LABEL[it.target_bucket] || [it.target_bucket, 'pill-muted'];
  const [stLbl, stCls] = STATUS_LABEL[it.status] || [it.status, 'pill-muted'];

  const body = document.getElementById('detail-body');
  body.innerHTML = `
    <div class="inline-controls">
      <span class="pill ${bkCls}">${esc(bkLbl)}</span>
      <span class="pill ${stCls}">${esc(stLbl)}</span>
      <span class="pill ${SEV_PILL[it.severity] || 'pill-muted'}">${esc(it.severity)}</span>
      <span class="muted">场景 ${esc(it.scenario_id)} · 节点 ${esc(it.verify_host || '本机')} · ${esc(it.iso_week)}</span>
    </div>
    <div>
      <div class="kpi-label">问题根因与实测数据</div>
      <p style="margin:4px 0 0">${esc(it.summary || '暂无摘要')}</p>
    </div>
    ${it.repro_cmd ? `<div><div class="kpi-label">本机复现命令</div><pre class="code-box">${esc(it.repro_cmd)}</pre></div>` : ''}
    ${Object.keys(it.evidence || {}).length ? `<div><div class="kpi-label">实测证据 JSON</div><pre class="code-box">${esc(JSON.stringify(it.evidence, null, 2))}</pre></div>` : ''}

    <div class="stage-box">
      <h4>步骤 2 · Zero-GPU 复现与证据核对</h4>
      <div class="form-row">
        <label>复现备注<input id="d-verify-notes" type="text" value="${esc(it.verify_notes || '')}" placeholder="例如：连续重跑 2 次均稳定复现"></label>
      </div>
      <div class="inline-controls" style="margin-top:8px">
        <label class="field-inline"><input id="d-verify-ok" type="checkbox" ${it.local_verified ? 'checked' : ''}> 已在纯 CPU 节点确认复现</label>
        <span class="spacer"></span>
        <button class="btn btn-sm btn-primary" id="btn-save-verify">保存复现状态</button>
      </div>
    </div>

    <div class="stage-box">
      <h4>步骤 3 & 4 · 研发确认与推送 QA</h4>
      <div class="form-row">
        <label>研发确认人<input id="d-eng-owner" type="text" value="${esc(it.eng_owner || '')}" placeholder="姓名或邮箱前缀"></label>
        <label>研发结论<input id="d-eng-notes" type="text" value="${esc(it.eng_notes || '')}" placeholder="确认根因或排期计划"></label>
      </div>
      <div class="inline-controls" style="margin-top:8px">
        <button class="btn btn-sm" id="btn-save-eng">保存研发确认</button>
        <select id="d-qa-channel">${chOpts}</select>
        <input id="d-qa-ticket" type="text" value="${esc(it.qa_ticket || '')}" placeholder="可选 QA 单号">
        <button class="btn btn-sm btn-primary" id="btn-push-qa">推送 QA</button>
      </div>
    </div>

    <div class="inline-controls">
      <button class="btn btn-sm" id="btn-export-harbor">导出 Harbor 任务</button>
      <button class="btn btn-sm" id="btn-promote-kb">沉淀至共享知识库</button>
      <button class="btn btn-sm" id="btn-mark-fp">标为误报</button>
      <button class="btn btn-sm" id="btn-mark-resolved">标为已闭环</button>
      <span class="spacer"></span>
      <button class="btn btn-sm btn-ghost" id="btn-delete-issue" style="color:#dc2626">删除</button>
    </div>
  `;

  document.getElementById('btn-save-verify').onclick = async () => {
    await api(`/api/issues/${issueId}/verify`, {
      method: 'POST',
      body: JSON.stringify({
        local_verified: document.getElementById('d-verify-ok').checked,
        verify_notes: document.getElementById('d-verify-notes').value,
      }),
    });
    toast('已更新本机复现状态');
    await refreshAll();
    await openIssueDetail(issueId);
  };

  document.getElementById('btn-save-eng').onclick = async () => {
    const owner = document.getElementById('d-eng-owner').value.trim();
    if (!owner) return toast('请填写研发确认人');
    await api(`/api/issues/${issueId}/confirm-eng`, {
      method: 'POST',
      body: JSON.stringify({ eng_owner: owner, eng_notes: document.getElementById('d-eng-notes').value }),
    });
    toast('已保存研发确认');
    await refreshAll();
    await openIssueDetail(issueId);
  };

  document.getElementById('btn-push-qa').onclick = async () => {
    try {
      const res = await api(`/api/issues/${issueId}/push-qa`, {
        method: 'POST',
        body: JSON.stringify({
          channel_id: document.getElementById('d-qa-channel').value,
          qa_ticket: document.getElementById('d-qa-ticket').value.trim(),
        }),
      });
      toast(`已推送 QA（回执 ${res.dispatch.event.id}）`);
      await refreshAll();
      await openIssueDetail(issueId);
    } catch (e) {
      toast(`推送失败: ${e.message}`);
    }
  };

  document.getElementById('btn-export-harbor').onclick = async () => {
    const res = await api(`/api/harbor/tasks/export-issue/${issueId}`, { method: 'POST' });
    toast(`已导出 Harbor 回归任务：${res.slug}（校验：${res.validation.valid ? '通过' : '失败'}）`);
    await loadKnowledgeAndSkills();
  };

  document.getElementById('btn-promote-kb').onclick = async () => {
    await api(`/api/issues/${issueId}/promote-knowledge`, { method: 'POST' });
    toast('已沉淀至共享知识库');
    await loadKnowledgeAndSkills();
  };

  document.getElementById('btn-mark-fp').onclick = async () => {
    await api(`/api/issues/${issueId}`, { method: 'PATCH', body: JSON.stringify({ status: 'false_positive' }) });
    toast('已标记误报');
    closeModal('issue-detail-modal');
    await refreshAll();
  };

  document.getElementById('btn-mark-resolved').onclick = async () => {
    await api(`/api/issues/${issueId}`, { method: 'PATCH', body: JSON.stringify({ status: 'resolved' }) });
    toast('已标记闭环');
    closeModal('issue-detail-modal');
    await refreshAll();
  };

  document.getElementById('btn-delete-issue').onclick = async () => {
    await api(`/api/issues/${issueId}`, { method: 'DELETE' });
    toast('已删除');
    closeModal('issue-detail-modal');
    await refreshAll();
  };

  document.getElementById('issue-detail-modal').classList.remove('hidden');
}

async function openRunDetail(runId) {
  const r = await api(`/api/runs/${runId}`);
  document.getElementById('run-detail-title').textContent = `${r.id} · ${r.scenario_id} (${r.host_name || 'local'})`;
  document.getElementById('run-detail-body').innerHTML = `
    <div class="inline-controls">
      <span class="pill ${r.status === 'completed' ? 'pill-green' : 'pill-red'}">${esc(r.status)}</span>
      <span class="muted">模式 ${esc(r.mode)} · 模型 ${esc(r.model)} · 耗时 ${r.duration_s ?? '-'}s · 产出 ${r.findings_count} 个问题</span>
    </div>
    ${r.error ? `<pre class="code-box" style="color:#b91c1c">${esc(r.error)}</pre>` : ''}
    ${r.validator?.harbor_trial ? `<div><div class="kpi-label">Harbor 试次产物 (result.json / reward.json / ATIF trajectory.json)</div><pre class="code-box">${esc(JSON.stringify(r.validator.harbor_trial, null, 2))}</pre></div>` : ''}
    <div><div class="kpi-label">Zero-GPU 实测遥测 (execution_result.json)</div><pre class="code-box">${esc(JSON.stringify(r.execution, null, 2))}</pre></div>
    <div><div class="kpi-label">验证器检查与差异抽取 (validator_result.json)</div><pre class="code-box">${esc(JSON.stringify(r.validator, null, 2))}</pre></div>
    <div><div class="kpi-label">Claude Code SDK Harness 输出</div><pre class="code-box">${esc(JSON.stringify(r.harness, null, 2))}</pre></div>
  `;
  document.getElementById('run-detail-modal').classList.remove('hidden');
}

async function loadRuns() {
  state.runs = await api('/api/runs');
  const tbody = document.getElementById('runs-tbody');
  if (!state.runs.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted">暂无本机实跑记录</td></tr>';
    return;
  }
  tbody.innerHTML = state.runs.map((r) => {
    const v = r.validator?.overall_verdict || '-';
    const vCls = v === 'PASS' ? 'pill-green' : v === 'FAIL' ? 'pill-red' : 'pill-amber';
    return `
      <tr class="clickable" data-run-id="${esc(r.id)}">
        <td><code>${esc(r.id)}</code></td>
        <td>${esc(r.scenario_id)}</td>
        <td class="muted">${esc(r.mode)} · ${esc(r.model)}</td>
        <td><span class="pill ${vCls}">${esc(v)}</span></td>
        <td><span class="pill ${r.status === 'completed' ? 'pill-green' : 'pill-red'}">${esc(r.status)}</span></td>
        <td>${r.findings_count}</td>
        <td class="muted">${r.duration_s != null ? `${r.duration_s}s` : '-'}</td>
      </tr>`;
  }).join('');
  tbody.querySelectorAll('[data-run-id]').forEach((tr) => {
    tr.addEventListener('click', () => openRunDetail(tr.dataset.runId));
  });
}

async function loadKnowledgeAndSkills() {
  const [kb, skills, hbStatus, hbTasks] = await Promise.all([
    api('/api/knowledge'),
    api('/api/skills'),
    api('/api/harbor/status'),
    api('/api/harbor/tasks'),
  ]);
  document.getElementById('kb-entries-list').innerHTML = kb.entries.length
    ? kb.entries.map((e) => `
      <div class="list-item">
        <div class="list-item-head">
          <strong>${esc(e.title)}</strong>
          <span class="pill pill-blue">${esc(e.scenario_id)} · ${esc(e.kind)}</span>
        </div>
        <div class="muted">${esc(e.content)}</div>
      </div>`).join('')
    : '<div class="muted">暂无动态条目，可在问题详情中一键沉淀或点击上方新增。</div>';

  document.getElementById('kb-files-list').innerHTML = kb.files.map((f) => `
    <details class="list-item">
      <summary><strong>${esc(f.path)}</strong></summary>
      <pre class="code-box" style="margin-top:8px">${esc(f.content)}</pre>
    </details>`).join('');

  document.getElementById('harbor-status-pill').textContent =
    `Harbor v${hbStatus.harbor_version} · ${hbStatus.atif_schema_version}`;
  document.getElementById('harbor-status-summary').textContent = hbStatus.overall_status_zh || '';
  const stPill = (st) =>
    st === 'implemented' ? 'pill-green' : st === 'extended' ? 'pill-blue' : 'pill-amber';
  document.getElementById('harbor-caps-list').innerHTML = (hbStatus.capabilities || []).map((c) => `
    <div class="list-item">
      <div class="list-item-head">
        <strong>${esc(c.name)}</strong>
        <span class="pill ${stPill(c.status)}">${esc(c.status_zh)}</span>
      </div>
      <div class="muted"><code>${esc(c.artifact)}</code> — ${esc(c.detail)}</div>
    </div>`).join('');

  document.getElementById('harbor-tasks-list').innerHTML = (hbTasks || []).map((t) => `
    <div class="list-item">
      <div class="list-item-head">
        <strong>${esc(t.task_id)}</strong>
        <span class="pill ${t.valid ? 'pill-green' : 'pill-red'}">${t.valid ? esc(t.protocol_state) : 'invalid'} · ${esc(t.kind)}</span>
      </div>
      <div class="muted"><code>${esc(t.rel_path || t.path)}</code> · 容器声明：${esc(t.container_status)}</div>
    </div>`).join('');

  document.getElementById('skills-list').innerHTML = skills.map((s) => `
    <details class="list-item" open>
      <summary><strong>${esc(s.name)}</strong> <span class="muted">(${esc(s.path)})</span></summary>
      <pre class="code-box" style="margin-top:8px">${esc(s.content)}</pre>
    </details>`).join('');
}

async function loadChannels() {
  const [channels, workers] = await Promise.all([api('/api/comms/channels'), api('/api/workers')]);
  state.channels = channels;
  state.workers = workers;
  document.getElementById('channels-list').innerHTML = channels.map((c) => `
    <div class="list-item">
      <div class="list-item-head">
        <strong>${esc(c.name)}</strong>
        <span class="pill ${c.enabled ? 'pill-green' : 'pill-muted'}">${esc(c.kind)} · ${c.enabled ? '启用' : '停用'}</span>
      </div>
      <div class="muted">目标：${esc(c.target || '未绑定')} · ID <code>${esc(c.id)}</code></div>
    </div>`).join('');

  document.getElementById('workers-list').innerHTML = workers.map((w) => `
    <div class="list-item">
      <div class="list-item-head">
        <strong>${esc(w.name)}</strong>
        <div class="inline-controls">
          <span class="pill pill-blue">${w.cpus ? `${w.cpus} vCPU` : 'Zero-GPU'}</span>
          <button class="btn btn-sm btn-ghost" data-probe-worker="${esc(w.id)}">探活</button>
        </div>
      </div>
      <div class="muted">SSH: <code>${esc(w.ssh_host)}</code>${w.work_dir ? ` · ${esc(w.work_dir)}` : ''}</div>
    </div>`).join('');

  document.querySelectorAll('[data-probe-worker]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      btn.textContent = '探测中...';
      try {
        const res = await api(`/api/workers/${btn.dataset.probeWorker}/probe`, { method: 'POST' });
        toast(res.reachable ? `节点可达: ${res.hostname} (${res.cpus} vCPU / ${res.ram_gib} GiB)` : `不可达: ${res.error}`);
        await loadChannels();
      } finally {
        btn.disabled = false;
        btn.textContent = '探活';
      }
    });
  });
}

function closeModal(id) {
  document.getElementById(id).classList.add('hidden');
}

async function refreshAll() {
  await Promise.all([
    loadHealthAndProfiles(),
    loadWeekly(),
    loadScenarios(),
    loadIssues(),
    loadRuns(),
    loadKnowledgeAndSkills(),
    loadChannels(),
  ]);
}

function bindEvents() {
  document.getElementById('btn-refresh').onclick = refreshAll;
  document.getElementById('btn-open-add-issue').onclick = () =>
    document.getElementById('add-issue-modal').classList.remove('hidden');

  document.querySelectorAll('[data-close]').forEach((b) => {
    b.onclick = () => closeModal(b.dataset.close);
  });

  document.querySelectorAll('#main-tabs .tab').forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll('#main-tabs .tab').forEach((t) => t.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      tab.classList.add('active');
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add('active');
    };
  });

  ['filter-scenario', 'filter-bucket', 'filter-status'].forEach((id) => {
    document.getElementById(id).onchange = loadIssues;
  });

  document.getElementById('add-issue-form').onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    await api('/api/issues', { method: 'POST', body: JSON.stringify(Object.fromEntries(fd.entries())) });
    e.target.reset();
    closeModal('add-issue-modal');
    toast('已新增问题');
    await refreshAll();
  };

  document.getElementById('btn-run-custom-cmd').onclick = async (e) => {
    const cmd = document.getElementById('custom-cmd-input').value.trim();
    const sc = document.getElementById('custom-scenario-select').value;
    const nodeMode = document.getElementById('custom-nodes-mode').value;
    if (!cmd) return toast('请先输入待执行命令');
    const nodes =
      nodeMode === 'pool'
        ? (state.workers || []).filter((w) => w.enabled).map((w) => w.ssh_host)
        : ['localhost'];
    const btn = e.target;
    btn.disabled = true;
    btn.textContent = '执行中...';
    try {
      const res = await api('/api/mine', {
        method: 'POST',
        body: JSON.stringify({
          scenario_id: sc,
          custom_cmd: cmd,
          params: { nodes },
          harness_mode: document.getElementById('global-mine-mode').value,
          profile_name: document.getElementById('global-profile-select').value,
          persist_issues: true,
        }),
      });
      toast(`命令执行完毕 (${res.run.duration_s}s)，产出 ${(res.issues || []).length} 个问题`);
      await refreshAll();
    } catch (err) {
      toast(`执行失败: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = '执行并挖掘';
    }
  };

  document.getElementById('btn-run-execdiff').onclick = async (e) => {
    const targetPath = document.getElementById('execdiff-path-input').value.trim();
    const sc = document.getElementById('execdiff-scenario-select').value;
    if (!targetPath) return toast('请先输入轨迹目录或 request.json 路径');
    const btn = e.target;
    const out = document.getElementById('execdiff-output');
    btn.disabled = true;
    btn.textContent = '评估中...';
    out.classList.remove('hidden');
    out.textContent = '正在运行对称 A/B 白盒评估 (exec_diff)...';
    try {
      const res = await api('/api/exec-diff', {
        method: 'POST',
        body: JSON.stringify({ target_path: targetPath, scenario_id: sc, persist_issues: false }),
      });
      out.textContent = res.report_markdown || JSON.stringify(res.summary_scores, null, 2);
      toast(`ExecDiff 完成：裁决 ${res.overall_verdict}`);
    } catch (err) {
      out.textContent = err.message;
      toast(`ExecDiff 失败: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = '运行 ExecDiff';
    }
  };

  document.getElementById('btn-toggle-kb-form').onclick = () =>
    document.getElementById('kb-form').classList.toggle('hidden');

  document.getElementById('kb-form').onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    await api('/api/knowledge', {
      method: 'POST',
      body: JSON.stringify({ ...Object.fromEntries(fd.entries()), append_to_file: true }),
    });
    e.target.reset();
    document.getElementById('kb-form').classList.add('hidden');
    toast('已新增知识条目');
    await loadKnowledgeAndSkills();
  };

  document.getElementById('btn-toggle-channel-form').onclick = () =>
    document.getElementById('channel-form').classList.toggle('hidden');

  document.getElementById('channel-form').onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    await api('/api/comms/channels', {
      method: 'POST',
      body: JSON.stringify({ ...Object.fromEntries(fd.entries()), enabled: true }),
    });
    e.target.reset();
    document.getElementById('channel-form').classList.add('hidden');
    toast('已保存通讯通道');
    await loadChannels();
  };

  document.getElementById('btn-toggle-worker-form').onclick = () =>
    document.getElementById('worker-form').classList.toggle('hidden');

  document.getElementById('worker-form').onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    await api('/api/workers', {
      method: 'POST',
      body: JSON.stringify({ ...Object.fromEntries(fd.entries()), enabled: true }),
    });
    e.target.reset();
    document.getElementById('worker-form').classList.add('hidden');
    toast('已添加纯 CPU 节点');
    await Promise.all([loadHealthAndProfiles(), loadChannels()]);
  };

  document.getElementById('btn-test-harness').onclick = async () => {
    const out = document.getElementById('harness-test-output');
    out.textContent = '正在调用 Claude Code SDK Ping...';
    try {
      const body = {
        base_url: document.getElementById('harness-base-url').value.trim() || null,
        model: document.getElementById('harness-model').value.trim() || null,
      };
      const key = document.getElementById('harness-api-key').value.trim();
      if (key) body.api_key = key;
      const res = await api('/api/harness/test', { method: 'POST', body: JSON.stringify(body) });
      out.textContent = JSON.stringify(res, null, 2);
      toast(res.ok ? `Harness 连通 (${res.duration_s}s)` : `Harness 失败: ${res.error}`);
    } catch (e) {
      out.textContent = e.message;
      toast(`测试失败: ${e.message}`);
    }
  };
}

bindEvents();
refreshAll().catch((e) => toast(`初始化失败: ${e.message}`));
