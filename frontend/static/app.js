/* ================================================================
   Detective AI — Frontend App v20
   Single-page application, no framework
   ================================================================ */

// The backend normally serves this page itself. GitHub Pages can only host
// the page, so there the calls go to the backend on Render.
const HOSTED_BACKEND = 'https://majorproject-q2xa.onrender.com';
const API = window.location.origin.endsWith('.github.io')
    ? HOSTED_BACKEND : window.location.origin;

let lastLoadedCases = [];           // cache so modal/selection helpers don't re-fetch
const selectedCaseIds = new Set();  // dashboard multi-select
let currentInvCaseId = null;        // the investigation being followed
let investigationTimer = null;
let selectedQACaseId = null;
const qaHistory = {};               // case id -> [{question, answer}]
let currentReport = null;
let currentReportCaseId = null;

/* ── Small helpers ───────────────────────────────────────────── */

function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[c]);
}

function fmtDuration(seconds) {
    seconds = Math.max(0, Math.round(Number(seconds) || 0));
    const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60), s = seconds % 60;
    if (h) return `${h}h ${String(m).padStart(2, '0')}m`;
    if (m) return `${m}m ${String(s).padStart(2, '0')}s`;
    return `${s}s`;
}

function fmtBytes(n) {
    if (!n) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return `${n.toFixed(i ? 1 : 0)} ${units[i]}`;
}

function fmtDateTime(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    return isNaN(d) ? String(iso) : d.toLocaleString('en-GB', {
        day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
    });
}

function pct(x) { return `${Math.round((Number(x) || 0) * 100)}%`; }

function frameUrl(videoId, t, w = 320) {
    return `${API}/api/v1/video/${encodeURIComponent(videoId)}/frame?t=${(Number(t) || 0).toFixed(1)}&w=${w}`;
}

async function apiGet(path) {
    try {
        const r = await fetch(`${API}${path}`);
        return await r.json();
    } catch (e) {
        console.error('GET', path, e);
        return null;
    }
}

async function apiPost(path, data) {
    try {
        const r = await fetch(`${API}${path}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });
        return await r.json();
    } catch (e) {
        console.error('POST', path, e);
        return null;
    }
}

function toast(msg, type = 'info') {
    const c = document.getElementById('toastContainer');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => {
        el.style.opacity = '0';
        el.style.transform = 'translateX(16px)';
        el.style.transition = '250ms ease';
        setTimeout(() => el.remove(), 260);
    }, 4200);
}

function statusBadge(status) {
    const cls = status === 'completed' ? 'badge-completed'
        : status === 'running' ? 'badge-running'
        : status === 'failed' ? 'badge-failed'
        : status === 'evidence_ingested' ? 'badge-ingested'
        : 'badge-pending';
    const label = status === 'evidence_ingested' ? 'Evidence ready'
        : status === 'completed' ? 'Report ready'
        : String(status || 'pending').replace(/_/g, ' ');
    return `<span class="badge ${cls}">${esc(label)}</span>`;
}

/* ── Clicks on anything with data-action ─────────────────────── */

const actions = {
    'open-case':        el => openCaseDetail(el.dataset.id),
    'toggle-case':      el => toggleCaseSelect(el.dataset.id),
    'delete-case':      el => deleteSingleCase(el.dataset.id),
    'investigate-case': el => { closeModal(); investigateCase(el.dataset.id); },
    'report-case':      el => { closeModal(); openCaseReport(el.dataset.id); },
    'ask-case':         el => { closeModal(); openCaseAsk(el.dataset.id); },
    'evidence-case':    el => openEvidence(el.dataset.id),
    'copy-id':          el => copyCaseId(el.dataset.id),
    'close-modal':      () => closeModal(),
    'select-qa-case':   el => selectQACase(el.dataset.id),
    'load-report':      el => loadReport(el.dataset.id),
    'suggest':          el => { document.getElementById('qaQuestion').value = el.dataset.q; askQuestion(); },
    'show-evidence':    el => showEvidenceItem(el.dataset.ref, el.dataset.scope),
    'show-clip':        el => showClip(el.dataset.case, el.dataset.ref),
    'what-if':          el => whatIf(el.dataset.ref, el),
    'print-report':     () => {
        // A printed report shows everything: open what is folded away.
        document.querySelectorAll('#reportContent details').forEach(d => { d.open = true; });
        window.print();
    },
    'download-report':  () => downloadReport(),
    'toggle-section':   el => el.closest('.collapsible')?.classList.toggle('open'),
};

document.addEventListener('click', event => {
    const el = event.target.closest('[data-action]');
    if (!el) return;
    const handler = actions[el.dataset.action];
    if (!handler) return;
    if (el.tagName !== 'INPUT') event.preventDefault();
    event.stopPropagation();
    handler(el);
});

/* ── Utility bar: accessibility controls ─────────────────────── */

let govFontStep = 0;
function adjustTextSize(delta) {
    govFontStep = delta === 0 ? 0 : Math.max(-2, Math.min(4, govFontStep + delta));
    document.documentElement.style.fontSize = (15 + govFontStep) + 'px';
}

function toggleHighContrast() {
    const on = document.body.classList.toggle('high-contrast');
    const btn = document.getElementById('contrastToggleBtn');
    if (btn) btn.classList.toggle('active', on);
}

function updateGovClock() {
    const el = document.getElementById('govClock');
    if (!el) return;
    const now = new Date();
    el.textContent = now.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) +
        ' · ' + now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
}
updateGovClock();
setInterval(updateGovClock, 30000);

/* ── System status (is an AI model configured, is one out of budget) ── */

async function refreshSystemStatus() {
    const s = await apiGet('/api/v1/system/status');
    const dot = document.getElementById('systemDot');
    const text = document.getElementById('systemStatusText');
    const box = document.getElementById('systemStatus');
    if (!s) {
        dot.style.background = 'var(--red)';
        text.textContent = 'Server not reachable';
        return;
    }
    if (!s.models) {
        dot.style.background = 'var(--amber)';
        text.textContent = 'Server is out of date';
        box.title = 'The backend is running an older version than this page. Redeploy it.';
        return;
    }
    const spent = Object.entries(s.usage || {}).filter(([, u]) => !u.available);
    if (!s.ai_configured) {
        dot.style.background = 'var(--amber)';
        text.textContent = 'No AI key: motion scan only';
        box.title = 'GROQ_API_KEY is not set. Videos are scanned for movement, but nothing can be described, investigated or asked.';
    } else if (spent.length) {
        dot.style.background = 'var(--amber)';
        text.textContent = 'AI quota partly used up';
        box.title = spent.map(([model, u]) =>
            `${model}: ${u.unavailable_reason} (about ${Math.ceil(u.unavailable_for_seconds / 60)} min)`).join('\n');
    } else {
        dot.style.background = 'var(--green)';
        text.textContent = 'System Operational';
        box.title = `Vision: ${s.models.vision}\nInvestigation: ${s.models.investigator_and_reporter}\nCritic: ${s.models.critic}`;
    }
}

/* ── Tab navigation ──────────────────────────────────────────── */

function switchTab(tabName) {
    document.querySelectorAll('.tab').forEach(t => {
        const active = t.dataset.tab === tabName;
        t.classList.toggle('active', active);
        t.setAttribute('aria-selected', active);
    });
    document.querySelectorAll('.page').forEach(p => {
        p.classList.toggle('active', p.id === `page-${tabName}`);
    });
    if (tabName === 'dashboard')   refreshDashboard();
    if (tabName === 'reports')     refreshReports();
    if (tabName === 'ask')         refreshQACases();
    if (tabName === 'investigate') refreshCaseOptions();
    window.scrollTo({ top: 0 });
}

document.querySelectorAll('.tab').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

function switchSubTab(name, btn) {
    document.querySelectorAll('.sub-page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.sub-tab').forEach(b => b.classList.remove('active'));
    const page = document.getElementById(`sub-${name}`);
    if (page) page.classList.add('active');
    if (btn)  btn.classList.add('active');
}

/* ── Modal ───────────────────────────────────────────────────── */

function openModal(html, wide = false) {
    document.getElementById('modalBody').innerHTML = html;
    document.getElementById('modalCard').classList.toggle('modal-wide', wide);
    document.getElementById('modalOverlay').style.display = 'flex';
}

function closeModal() {
    document.getElementById('modalOverlay').style.display = 'none';
    document.getElementById('modalBody').innerHTML = '';
}

document.getElementById('modalOverlay').addEventListener('click', event => {
    if (event.target === event.currentTarget) closeModal();
});
document.addEventListener('keydown', event => { if (event.key === 'Escape') closeModal(); });

/* ── Dashboard ───────────────────────────────────────────────── */

async function loadCases() {
    const d = await apiGet('/api/v1/cases');
    if (d && d.cases) lastLoadedCases = d.cases;
    return lastLoadedCases;
}

async function refreshDashboard() {
    const cases = await loadCases();

    const liveIds = new Set(cases.map(c => c.id));
    [...selectedCaseIds].forEach(id => { if (!liveIds.has(id)) selectedCaseIds.delete(id); });

    document.getElementById('totalCases').textContent     = cases.length;
    document.getElementById('activeCases').textContent    = cases.filter(c => c.status === 'running').length;
    document.getElementById('completedCases').textContent = cases.filter(c => c.status === 'completed').length;
    document.getElementById('failedCases').textContent    = cases.filter(c => c.status === 'failed').length;

    const list = document.getElementById('casesList');
    const selectAllWrap = document.getElementById('selectAllWrap');

    if (!cases.length) {
        list.innerHTML = `<div class="empty-state">
            <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.3-4.3"></path></svg>
            <p>No cases yet</p>
            <span>Ingest evidence to open your first case</span>
        </div>`;
        selectAllWrap.style.display = 'none';
        updateBulkDeleteUI();
        return;
    }

    selectAllWrap.style.display = 'flex';
    document.getElementById('selectAllCases').checked = cases.every(c => selectedCaseIds.has(c.id));

    list.innerHTML = cases.map(c => {
        const date = c.created_at ? new Date(c.created_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }) : 'N/A';
        const running = c.status === 'running';
        const selected = selectedCaseIds.has(c.id);
        return `<div class="case-item${selected ? ' selected' : ''}">
            <input type="checkbox" class="case-checkbox" ${selected ? 'checked' : ''} data-action="toggle-case" data-id="${esc(c.id)}" aria-label="Select case">
            <div class="case-item-main" data-action="open-case" data-id="${esc(c.id)}">
                <div class="case-item-title">${esc(c.title)}</div>
                <div class="case-item-meta">${esc(c.id)} &middot; ${esc(date)}</div>
            </div>
            <div class="case-item-actions">
                <button class="btn-ghost btn-sm" data-action="evidence-case" data-id="${esc(c.id)}">Evidence</button>
                <button class="btn-ghost btn-sm" data-action="ask-case" data-id="${esc(c.id)}">Ask</button>
                ${running ? '' : `<button class="btn-ghost btn-sm" data-action="investigate-case" data-id="${esc(c.id)}">Investigate</button>`}
                ${c.status === 'completed' ? `<button class="btn-ghost btn-sm" data-action="report-case" data-id="${esc(c.id)}">Report</button>` : ''}
                ${statusBadge(c.status)}
                <button class="case-item-delete" title="Delete case" data-action="delete-case" data-id="${esc(c.id)}">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                </button>
            </div>
        </div>`;
    }).join('');

    updateBulkDeleteUI();
}

function toggleCaseSelect(caseId) {
    if (selectedCaseIds.has(caseId)) selectedCaseIds.delete(caseId);
    else selectedCaseIds.add(caseId);
    refreshDashboard();
}

function toggleSelectAllCases(checked) {
    if (checked) lastLoadedCases.forEach(c => selectedCaseIds.add(c.id));
    else selectedCaseIds.clear();
    refreshDashboard();
}

function updateBulkDeleteUI() {
    document.getElementById('selectedCount').textContent = selectedCaseIds.size;
    document.getElementById('deleteSelectedBtn').style.display = selectedCaseIds.size > 0 ? 'inline-flex' : 'none';
}

async function deleteCaseById(caseId) {
    try {
        const r = await fetch(`${API}/api/v1/cases/${encodeURIComponent(caseId)}`, { method: 'DELETE' });
        return await r.json();
    } catch (e) {
        return null;
    }
}

function forgetCase(caseId) {
    selectedCaseIds.delete(caseId);
    delete qaHistory[caseId];
    if (selectedQACaseId === caseId) selectedQACaseId = null;
}

async function deleteSingleCase(caseId) {
    if (!confirm(`Delete this case (${caseId})? Its evidence, kept footage and report are removed too. This cannot be undone.`)) return;
    const result = await deleteCaseById(caseId);
    if (result && result.status === 'success') {
        toast('Case deleted', 'success');
        forgetCase(caseId);
        closeModal();
        refreshDashboard();
    } else {
        toast(result?.message || 'Failed to delete case', 'error');
    }
}

async function deleteSelectedCases() {
    const ids = [...selectedCaseIds];
    if (!ids.length) return;
    if (!confirm(`Delete ${ids.length} selected case(s)? Their evidence, kept footage and reports are removed too. This cannot be undone.`)) return;

    toast(`Deleting ${ids.length} case(s)…`, 'info');
    const results = await Promise.all(ids.map(deleteCaseById));
    const failed = results.filter(r => !r || r.status !== 'success').length;

    if (failed) toast(`Deleted ${ids.length - failed} case(s), ${failed} failed`, 'error');
    else toast(`Deleted ${ids.length} case(s)`, 'success');

    ids.forEach(forgetCase);
    refreshDashboard();
}

async function clearHistory() {
    if (!confirm('Clear ALL data? Every case, all evidence, kept footage, statements and reports are deleted. This cannot be undone.')) return;
    toast('Clearing all data…', 'info');
    try {
        const r = await fetch(`${API}/api/v1/clear`, { method: 'DELETE' });
        const result = await r.json();
        if (result && result.status === 'success') {
            toast('All data cleared', 'success');
            selectedCaseIds.clear();
            Object.keys(qaHistory).forEach(k => delete qaHistory[k]);
            selectedQACaseId = null;
            refreshDashboard();
        } else {
            toast(result?.message || 'Failed to clear data', 'error');
        }
    } catch (e) {
        toast('Failed to clear data: is the server running?', 'error');
    }
}

/* ── Case detail ─────────────────────────────────────────────── */

function openCaseDetail(caseId) {
    const c = lastLoadedCases.find(x => x.id === caseId);
    if (!c) return;
    const running = c.status === 'running';
    openModal(`
        <h2 class="card-title" style="margin-bottom:0.25rem">${esc(c.title)}</h2>
        ${c.description ? `<p class="muted" style="margin-bottom:0.6rem">${esc(c.description)}</p>` : ''}
        <div class="muted-label">Case ID</div>
        <div class="case-id-box">
            <code>${esc(c.id)}</code>
            <button class="case-id-copy" data-action="copy-id" data-id="${esc(c.id)}">Copy</button>
        </div>
        <div class="modal-meta-row"><span>Status</span><span>${statusBadge(c.status)}</span></div>
        <div class="modal-meta-row"><span>Created</span><span>${esc(fmtDateTime(c.created_at) || 'N/A')}</span></div>
        <div class="modal-meta-row"><span>Investigation finished</span><span>${esc(fmtDateTime(c.completed_at) || '—')}</span></div>
        <div class="modal-actions">
            <button class="btn-primary btn-sm" data-action="evidence-case" data-id="${esc(c.id)}">View evidence</button>
            <button class="btn-ghost btn-sm" data-action="ask-case" data-id="${esc(c.id)}">Ask about this case</button>
            ${running ? '' : `<button class="btn-ghost btn-sm" data-action="investigate-case" data-id="${esc(c.id)}">Investigate</button>`}
            ${c.status === 'completed' ? `<button class="btn-ghost btn-sm" data-action="report-case" data-id="${esc(c.id)}">View report</button>` : ''}
            <button class="btn-ghost btn-sm" style="color:var(--red)" data-action="delete-case" data-id="${esc(c.id)}">Delete</button>
        </div>
    `);
}

function copyCaseId(caseId) {
    navigator.clipboard?.writeText(caseId).then(
        () => toast('Case ID copied to clipboard', 'success'),
        () => toast('Could not copy: select and copy manually', 'error')
    );
}

function openCaseReport(caseId) {
    switchTab('reports');
    setTimeout(() => loadReport(caseId), 120);
}

function openCaseAsk(caseId) {
    switchTab('ask');
    setTimeout(() => selectQACase(caseId), 120);
}

async function investigateCase(caseId) {
    switchTab('investigate');
    const cases = lastLoadedCases.length ? lastLoadedCases : await loadCases();
    const c = cases.find(x => x.id === caseId);
    document.getElementById('invCaseId').value = caseId;
    const titleField = document.getElementById('invTitle');
    if (c && c.title) titleField.value = c.title;
    const description = c?.description || '';
    // An automatic "video ingested" note is not a question to investigate.
    document.getElementById('invDescription').value =
        /^(Auto-created|Video ')/.test(description) ? '' : description;
    document.getElementById('invDescription').focus();
}

/* ── Evidence browser ────────────────────────────────────────── */

function clipThumb(video, clip, w = 200) {
    if (!video.has_footage) return '';
    const tiles = clip.tiles || [];
    const t = tiles.length ? tiles[Math.floor(tiles.length / 2)]
        : ((Number(clip.start_s) || 0) + (Number(clip.end_s) || 0)) / 2;
    return `<img class="clip-thumb" loading="lazy" alt="" src="${esc(frameUrl(video.video_id, t, w))}" onerror="this.style.display='none'">`;
}

function renderVideoEvidence(video, caseId, limit = 0) {
    const where = video.time_kind === 'video'
        ? 'Start time not known: moments are positions in the video'
        : `Starts ${esc(String(video.start_time || '').replace('T', ' '))} (${esc(video.clock_source || 'clock')})`;
    const facts = [
        `Length ${fmtDuration(video.duration_s)}`,
        `${video.clips_total ?? video.clips.length} activity clip(s)`,
        `${video.clips_described ?? 0} described by the vision model`,
    ];
    if (video.activity_seconds != null) facts.push(`movement for ${fmtDuration(video.activity_seconds)}`);

    const people = (video.people || []).map(p => `
        <div class="person-chip"><strong>${esc(p.id)}</strong> ${esc(p.look)}
            <span class="muted">&middot; ${esc(p.first_seen)} to ${esc(p.last_seen)}</span></div>`).join('');

    const clips = limit ? video.clips.slice(0, limit) : video.clips;
    const clipRows = clips.map(clip => `
        <div class="clip-row" data-action="show-clip" data-case="${esc(caseId)}" data-ref="${esc(clip.ref)}">
            ${clipThumb(video, clip)}
            <div class="clip-row-body">
                <div class="clip-row-time">${esc(clip.t_start)} &ndash; ${esc(clip.t_end)}
                    <span class="ref-tag">${esc(clip.ref)}</span>
                    ${clip.described ? '' : '<span class="tag tag-unconfirmed">not looked at yet</span>'}
                </div>
                <div class="clip-row-text">${esc(clip.headline || clip.text)}</div>
            </div>
        </div>`).join('');
    const more = limit && video.clips.length > limit
        ? `<div class="muted" style="margin-top:0.5rem">${video.clips.length - limit} more clip(s): open the case's evidence to see them all.</div>` : '';

    return `<div class="evidence-video">
        <div class="evidence-video-head">
            <div class="evidence-video-title">${esc(video.ref)} &middot; Camera ${esc(video.camera || 'unknown')}${video.name ? ` <span class="muted">(${esc(video.name)})</span>` : ''}</div>
            <div class="muted">${facts.join(' &middot; ')}</div>
            <div class="muted">${where}</div>
            ${video.clock_note ? `<div class="muted fine-print">${esc(video.clock_note)}</div>` : ''}
        </div>
        ${video.summary ? `<p class="evidence-summary">${esc(video.summary)}</p>` : ''}
        ${video.note ? `<div class="notice notice-warn">${esc(video.note)}</div>` : ''}
        ${people ? `<div class="section-label">People seen (labels from appearance, not identities)</div><div class="person-chips">${people}</div>` : ''}
        ${clips.length ? `<div class="section-label">Activity, in time order</div>${clipRows}${more}`
            : '<div class="muted">No movement was detected in this recording.</div>'}
    </div>`;
}

function renderEvidence(overview, caseId, clipLimit = 0) {
    const parts = [];
    (overview.processing || []).forEach(job => parts.push(
        `<div class="notice notice-info">Still processing ${esc(job.filename)}: ${esc(job.message)} (${Math.round(job.progress * 100)}%)</div>`));
    overview.videos.forEach(v => parts.push(renderVideoEvidence(v, caseId, clipLimit)));
    if (overview.access_logs.length) {
        parts.push(`<div class="section-label">Access-control log (${overview.access_logs.length} entries)</div>` +
            overview.access_logs.map(l => `<div class="record-row"><span class="ref-tag">${esc(l.ref)}</span>
                <span class="record-time">${esc(l.time)}</span> ${esc(l.text)}</div>`).join(''));
    }
    if (overview.statements.length) {
        parts.push(`<div class="section-label">Witness statements (${overview.statements.length})</div>` +
            overview.statements.map(s => `<div class="record-row"><span class="ref-tag">${esc(s.ref)}</span>
                <strong>${esc(s.source)}</strong> <span class="muted">(reliability ${pct(s.reliability)})</span><br>${esc(s.text)}</div>`).join(''));
    }
    if (!parts.length) parts.push('<div class="empty-state"><p>No evidence in this case yet</p><span>Upload a video, access logs or a statement</span></div>');
    return parts.join('');
}

const evidenceCache = {};   // case id -> overview (for showing a single clip)

async function fetchEvidence(caseId) {
    const d = await apiGet(`/api/v1/cases/${encodeURIComponent(caseId)}/evidence`);
    if (d && d.status === 'success') {
        evidenceCache[caseId] = d.data;
        return d.data;
    }
    return null;
}

async function openEvidence(caseId) {
    openModal('<div class="empty-state"><p>Loading evidence…</p></div>', true);
    const overview = await fetchEvidence(caseId);
    if (!overview) { openModal('<div class="empty-state"><p style="color:var(--red)">Could not load the evidence for this case.</p></div>'); return; }
    openModal(`
        <h2 class="card-title">${esc(overview.case.title)}</h2>
        <div class="muted" style="margin-bottom:1rem">Case ${esc(caseId)}</div>
        ${renderEvidence(overview, caseId)}
        <div class="modal-actions">
            <button class="btn-primary btn-sm" data-action="ask-case" data-id="${esc(caseId)}">Ask about this case</button>
            <button class="btn-ghost btn-sm" data-action="investigate-case" data-id="${esc(caseId)}">Investigate</button>
        </div>`, true);
}

function framesStrip(videoId, times) {
    return `<div class="frame-strip">${times.map(t =>
        `<img loading="lazy" alt="Frame at ${Number(t).toFixed(0)}s" src="${esc(frameUrl(videoId, t, 360))}" onerror="this.style.display='none'">`).join('')}</div>`;
}

function spreadTimes(start, end, count) {
    start = Number(start) || 0; end = Math.max(Number(end) || start, start + 0.5);
    return Array.from({ length: count }, (_, i) => start + (end - start) * (i + 0.5) / count);
}

async function showClip(caseId, ref) {
    const overview = evidenceCache[caseId] || await fetchEvidence(caseId);
    if (!overview) return;
    for (const video of overview.videos) {
        const clip = video.clips.find(c => c.ref === ref);
        if (!clip) continue;
        const tiles = clip.tiles || [];
        const times = tiles.length ? tiles.filter((_, i) => i % Math.ceil(tiles.length / 8) === 0).slice(0, 8)
            : spreadTimes(clip.start_s, clip.end_s, 6);
        openModal(`
            <h2 class="card-title">${esc(clip.t_start)} &ndash; ${esc(clip.t_end)} <span class="ref-tag">${esc(ref)}</span></h2>
            <div class="muted" style="margin-bottom:0.75rem">Camera ${esc(video.camera)} &middot; ${clip.described ? 'described by the vision model' : 'only the motion and person detector looked at this'}</div>
            <p class="evidence-summary">${esc(clip.text)}</p>
            ${video.has_footage ? framesStrip(video.video_id, times) : '<div class="muted">The footage was not kept, so its frames cannot be shown.</div>'}
            <div class="modal-actions">
                <button class="btn-ghost btn-sm" data-action="evidence-case" data-id="${esc(caseId)}">Back to all evidence</button>
            </div>`, true);
        return;
    }
}

/* A piece of evidence cited by a report or an answer. `scope` says where to
   find it: 'report' (the open report's index) or 'qa' (the last answer). */
let lastAnswerSources = {};

function showEvidenceItem(ref, scope) {
    const item = scope === 'qa' ? lastAnswerSources[ref] : (currentReport?.evidence_index || {})[ref];
    if (!item) { toast(`No stored detail for ${ref}`, 'info'); return; }
    const kind = { video_clip: 'Video clip', video: 'Recording', access_log: 'Access-log entry',
                   witness_statement: 'Witness statement', other: 'Evidence' }[item.kind] || 'Evidence';
    const hasClip = item.kind === 'video_clip' && item.video_id && item.start_s != null;
    openModal(`
        <h2 class="card-title">${esc(kind)} <span class="ref-tag">${esc(ref)}</span></h2>
        <div class="muted" style="margin-bottom:0.75rem">${esc(item.source || '')}${item.time ? ` &middot; ${esc(item.time)}` : ''}
            &middot; source reliability ${pct(item.reliability)}${item.observed === false ? ' &middot; only a detector looked at this' : ''}</div>
        <p class="evidence-summary">${esc(item.text)}</p>
        ${hasClip ? framesStrip(item.video_id, spreadTimes(item.start_s, item.end_s, 6)) : ''}
    `, hasClip);
}

/* ── Ingest: video ───────────────────────────────────────────── */

function uploadWithProgress(url, formData, onProgress) {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', url);
        xhr.responseType = 'json';
        xhr.upload.onprogress = (e) => onProgress(e.loaded, e.lengthComputable ? e.total : 0);
        xhr.onload = () => resolve(xhr.response);
        xhr.onerror = () => reject(new Error('Upload failed: is the server running?'));
        xhr.send(formData);
    });
}

async function pollVideoJob(jobId, onUpdate) {
    // Long videos run for many minutes; poll gently and tolerate blips.
    let failures = 0;
    while (true) {
        await new Promise(r => setTimeout(r, 2000));
        try {
            const r = await fetch(`${API}/api/v1/ingest/video/jobs/${encodeURIComponent(jobId)}`);
            const res = await r.json();
            if (res.status !== 'success') {
                return { status: 'failed', message: res.message, error: res.message };
            }
            failures = 0;
            onUpdate(res.data);
            if (res.data.status === 'completed' || res.data.status === 'failed') return res.data;
        } catch (e) {
            if (++failures >= 15) {
                return { status: 'failed', message: 'Lost contact with the server while processing.' };
            }
        }
    }
}

function stageLabel(stage) {
    return ({
        queued: 'Queued',
        scan: 'Scanning for movement',
        vision: 'Describing what happens',
        summaries: 'Writing the account',
        store: 'Saving',
        done: 'Done',
        failed: 'Failed',
    })[stage] || stage;
}

const UPLOAD_BUTTON_HTML = `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg> Upload &amp; Process Video`;

async function ingestVideo() {
    const file = document.getElementById('videoFile').files[0];
    if (!file) { toast('Please select a video file', 'error'); return; }

    const btn = document.getElementById('videoUploadBtn');
    btn.disabled = true;
    btn.textContent = 'Uploading…';
    document.getElementById('videoResult').style.display = 'none';

    const prog = document.getElementById('uploadProgress');
    const fill = document.getElementById('uploadFill');
    const lbl  = document.getElementById('uploadLabel');
    prog.style.display = 'flex';
    const setBar = (percent, text) => {
        fill.style.width = `${Math.max(0, Math.min(100, percent)).toFixed(1)}%`;
        lbl.textContent = text;
    };

    const fd = new FormData();
    fd.append('file', file);
    fd.append('case_id', document.getElementById('videoCaseId').value.trim());
    fd.append('camera_id', document.getElementById('videoCamera').value.trim());
    fd.append('start_time', document.getElementById('videoStart').value);
    fd.append('detail', document.getElementById('videoDetail').value);

    try {
        // 1) Upload, with real byte progress (fetch cannot report it).
        const result = await uploadWithProgress(`${API}/api/v1/ingest/video`, fd, (sent, total) => {
            setBar(total ? (sent / total) * 100 : 0,
                   `Uploading… ${fmtBytes(sent)} of ${fmtBytes(total)}`);
        });
        if (!result || result.status !== 'success') {
            toast(result?.message || 'Video upload failed', 'error');
            showResult('videoResult', result, 'error');
            prog.style.display = 'none';
            return;
        }

        const caseId = result.data?.case_id || '';
        if (caseId) document.getElementById('videoCaseId').value = caseId;
        refreshDashboard();
        btn.textContent = 'Processing…';
        setBar(0, 'Upload complete, processing started');

        // 2) Follow the background job until it finishes.
        const job = await pollVideoJob(result.data.job_id, (j) => {
            const elapsed = j.elapsed_seconds ? ` · ${fmtDuration(j.elapsed_seconds)} so far` : '';
            setBar(j.progress * 100, `${stageLabel(j.stage)}: ${j.message}${elapsed}`);
        });

        if (job.status === 'completed') {
            setBar(100, 'Processing complete');
            toast('Video processed', 'success');
            await renderVideoResult(job.result, caseId);
        } else {
            toast(job.message || 'Video processing failed', 'error');
            showResult('videoResult', { message: job.message || 'Video processing failed', data: job.error ? { error: job.error } : null }, 'error');
        }
        refreshDashboard();
        refreshSystemStatus();
    } catch (e) {
        toast(e?.message || 'Upload failed: is the server running?', 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = UPLOAD_BUTTON_HTML;
    }
}

async function renderVideoResult(result, caseId) {
    const el = document.getElementById('videoResult');
    el.style.display = 'block';
    const stats = [
        ['Length', fmtDuration(result.duration_s)],
        ['Activity clips', result.clips],
        ['Described', `${result.clips_described_by_vision} of ${result.clips}`],
        ['People labelled', result.people_labelled ?? 0],
        ['Took', fmtDuration(result.processing_seconds)],
    ];
    const clock = result.time_kind === 'clock'
        ? `Times are clock times (${esc(result.clock_source)}): the recording starts ${esc(String(result.start_time || '').replace('T', ' '))}.`
        : `The recording start time is not known, so moments are given as positions in the video. ${esc(result.clock_note || '')} Enter a start time and upload again to get clock times.`;
    el.innerHTML = `<div class="card result-rich">
        <div class="result-rich-head">
            <div>
                <div class="result-title" style="color:var(--green)">Video processed &middot; camera ${esc(result.camera_id)}</div>
                <div class="muted">Case ID: <code>${esc(caseId)}</code></div>
            </div>
            <div class="result-rich-actions">
                <button class="btn-primary btn-sm" data-action="ask-case" data-id="${esc(caseId)}">Ask about it</button>
                <button class="btn-ghost btn-sm" data-action="investigate-case" data-id="${esc(caseId)}">Investigate</button>
            </div>
        </div>
        <div class="meta-grid" style="margin:0.9rem 0">${stats.map(([k, v]) =>
            `<div class="meta-item"><div class="meta-key">${esc(k)}</div><div class="meta-val">${esc(v)}</div></div>`).join('')}</div>
        ${result.summary ? `<p class="evidence-summary">${esc(result.summary)}</p>` : ''}
        <div class="muted">${clock}</div>
        ${result.note ? `<div class="notice notice-warn" style="margin-top:0.75rem">${esc(result.note)}</div>` : ''}
        <div id="videoResultEvidence" style="margin-top:1rem"><div class="muted">Loading the timeline…</div></div>
    </div>`;
    const overview = await fetchEvidence(caseId);
    const box = document.getElementById('videoResultEvidence');
    if (box && overview) {
        const video = overview.videos.find(v => v.video_id === result.video_id) || overview.videos[overview.videos.length - 1];
        box.innerHTML = video ? renderVideoEvidence(video, caseId, 12) : '';
    }
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/* ── Ingest: logs ────────────────────────────────────────────── */

async function ingestLogs() {
    const content = document.getElementById('logContent').value.trim();
    const source  = document.getElementById('logSource').value.trim() || 'badge_system';
    const caseId  = document.getElementById('logCaseId').value.trim();

    if (!content) { toast('Please enter log data', 'error'); return; }
    try { JSON.parse(content); } catch { toast('That is not valid JSON: please check the log data', 'error'); return; }

    toast('Processing access logs…', 'info');
    const result = await apiPost('/api/v1/ingest/logs', { content, format: 'json', source, case_id: caseId });

    if (result && result.status === 'success') {
        toast(result.message, 'success');
        if (result.data?.case_id) document.getElementById('logCaseId').value = result.data.case_id;
        showResult('logsResult', result, 'success');
    } else {
        toast(result?.message || 'Ingestion failed', 'error');
        showResult('logsResult', result, 'error');
    }
}

/* ── Ingest: statement ───────────────────────────────────────── */

async function ingestStatement() {
    const text        = document.getElementById('stmtText').value.trim();
    const source      = document.getElementById('stmtSource').value.trim();
    const timestamp   = document.getElementById('stmtTimestamp').value;
    const eventTime   = document.getElementById('stmtEventTime').value;
    const caseId      = document.getElementById('stmtCaseId').value.trim();
    const reliability = parseFloat(document.getElementById('stmtReliability').value) || 0.7;

    if (!text)   { toast('Please enter the statement text', 'error'); return; }
    if (!source) { toast('Please enter the witness name or role', 'error'); return; }

    toast('Storing the statement…', 'info');
    const result = await apiPost('/api/v1/ingest/statements', {
        text, source,
        timestamp:         timestamp || new Date().toISOString().slice(0, 19),
        event_time:        eventTime || null,
        reliability_score: reliability,
        case_id:           caseId,
    });

    if (result && result.status === 'success') {
        toast(result.message, 'success');
        if (result.data?.case_id) document.getElementById('stmtCaseId').value = result.data.case_id;
        showResult('stmtResult', result, 'success');
    } else {
        toast(result?.message || 'Ingestion failed', 'error');
        showResult('stmtResult', result, 'error');
    }
}

function showResult(id, result, type) {
    const el = document.getElementById(id);
    el.style.display = 'block';
    el.className = `result-card ${type}`;
    const title = result?.message || (type === 'success' ? 'Done' : 'Something went wrong');
    const data = result?.data || {};
    const lines = [];
    if (data.case_id) lines.push(`Case ID: ${data.case_id}`);
    if (data.entry_count != null) lines.push(`Entries stored: ${data.entry_count}`);
    if (data.error) lines.push(String(data.error));
    el.innerHTML = `
        <div class="result-title">${esc(title)}</div>
        ${lines.length ? `<div class="result-pre">${lines.map(esc).join('\n')}</div>` : ''}
    `;
}

/* ── Investigation ───────────────────────────────────────────── */

const LAUNCH_BUTTON_HTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg> Launch Investigation`;
const STEP_ORDER = ['investigator', 'trajectory', 'critic', 'rebuttal', 'reporter', 'verifier', 'completed'];
const PHASE_TO_STEP = {
    running: 'investigator', investigation: 'investigator', investigator: 'investigator',
    trajectory: 'trajectory', critic: 'critic', rebuttal: 'rebuttal',
    reporter: 'reporter', verifier: 'verifier', finalize: 'verifier', completed: 'completed',
};
const PHASE_TEXT = {
    investigator: 'Investigator: reading the evidence and proposing explanations',
    trajectory:   'Trajectory: reconstructing who was where, seen and inferred',
    critic:       'Critic: attacking the leading explanation',
    rebuttal:     'Investigator: answering the objections',
    reporter:     'Reporter: writing the report',
    verifier:     'Auditor: checking every claim against its evidence',
    finalize:     'Assembling the final report',
};

async function refreshCaseOptions() {
    const cases = await loadCases();
    document.getElementById('invCaseOptions').innerHTML =
        cases.map(c => `<option value="${esc(c.id)}">${esc(c.title)}</option>`).join('');
}

function resetLaunchButton() {
    const btn = document.getElementById('launchBtn');
    btn.disabled = false;
    btn.innerHTML = LAUNCH_BUTTON_HTML;
}

async function startInvestigation() {
    const caseId      = document.getElementById('invCaseId').value.trim();
    const title       = document.getElementById('invTitle').value.trim();
    const description = document.getElementById('invDescription').value.trim();
    const maxRounds   = parseInt(document.getElementById('invMaxRounds').value) || 3;

    if (!caseId) { toast('Choose the case to investigate: enter its Case ID', 'error'); return; }

    const btn = document.getElementById('launchBtn');
    btn.disabled = true;
    btn.textContent = 'Launching…';

    const result = await apiPost('/api/v1/investigate/', {
        case_id: caseId, title, description, max_rounds: maxRounds,
    });

    if (result && result.status === 'success') {
        currentInvCaseId = result.data.case_id;
        toast('Investigation started', 'success');
        showPipeline(currentInvCaseId, result.data.evidence);
        pollStatus(currentInvCaseId);
    } else {
        toast(result?.message || 'Failed to start the investigation', 'error');
        resetLaunchButton();
    }
}

function showPipeline(caseId, evidence) {
    document.getElementById('pipelineCard').style.display = 'block';
    document.getElementById('pipelineCaseId').textContent = `Case: ${caseId}`;
    const e = evidence || {};
    const parts = [];
    if (e.videos) parts.push(`${e.videos} video(s), ${e.clips_described}/${e.video_clips} clips described`);
    if (e.access_log_entries) parts.push(`${e.access_log_entries} log entries`);
    if (e.witness_statements) parts.push(`${e.witness_statements} statement(s)`);
    document.getElementById('pipelineLog').textContent =
        `> Investigation started${parts.length ? ` on ${parts.join(', ')}` : ''}\n`;
    document.getElementById('viewReportAction').style.display = 'none';
    setPipelineStep('investigator');
}

function setPipelineStep(current, failed = false) {
    const idx = STEP_ORDER.indexOf(current);
    STEP_ORDER.forEach((s, i) => {
        const el = document.getElementById(`ps-${s}`);
        if (!el) return;
        const done = i < idx || (current === 'completed' && i === idx);
        el.className = 'pipeline-step' + (done ? ' done' : i === idx && !failed ? ' active' : '');
    });
}

function pollStatus(caseId) {
    const log = document.getElementById('pipelineLog');
    let seen = '';
    let polls = 0;
    if (investigationTimer) clearInterval(investigationTimer);

    const say = line => { log.textContent += `> ${line}\n`; log.scrollTop = log.scrollHeight; };

    investigationTimer = setInterval(async () => {
        if (++polls > 900) { clearInterval(investigationTimer); return; }   // 30 minutes
        const d = await apiGet(`/api/v1/investigate/${encodeURIComponent(caseId)}`);
        if (!d || !d.data) return;
        const { status, phase, current_round, error } = d.data;

        const key = `${phase}:${current_round}`;
        if (status === 'running' && key !== seen && PHASE_TEXT[phase]) {
            // A round is one review by the Critic: it is counted when the
            // Critic finishes, so the rebuttal that follows is the same round.
            const n = Math.max(1, (current_round || 0) + (phase === 'critic' ? 1 : 0));
            const round = (phase === 'critic' || phase === 'rebuttal') ? ` (round ${n})` : '';
            say(PHASE_TEXT[phase] + round);
            setPipelineStep(PHASE_TO_STEP[phase] || 'investigator');
            seen = key;
        }

        if (status === 'completed') {
            clearInterval(investigationTimer);
            setPipelineStep('completed');
            say('Investigation completed: the report is ready');
            toast('Investigation complete: the report is ready', 'success');
            document.getElementById('viewReportAction').style.display = 'flex';
            resetLaunchButton();
            refreshSystemStatus();
        } else if (status === 'failed') {
            clearInterval(investigationTimer);
            const reason = error || 'Unknown error: check the server log.';
            setPipelineStep(PHASE_TO_STEP[seen.split(':')[0]] || 'investigator', true);
            say(`Investigation failed: ${reason}`);
            toast(reason, 'error');
            resetLaunchButton();
            refreshSystemStatus();
        }
    }, 2000);
}

function goToReport() {
    if (!currentInvCaseId) return;
    openCaseReport(currentInvCaseId);
}

/* ── Reports ─────────────────────────────────────────────────── */

async function refreshReports() {
    const cases = await loadCases();
    const completed = cases.filter(c => c.status === 'completed');
    const list = document.getElementById('reportsCaseList');

    if (!completed.length) {
        list.innerHTML = `<div class="empty-state">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>
            <p>No completed reports</p><span>Finish an investigation first</span>
        </div>`;
        return;
    }

    list.innerHTML = completed.map(c => `
        <div class="report-case-item${c.id === currentReportCaseId ? ' selected' : ''}" data-action="load-report" data-id="${esc(c.id)}">
            <div>
                <div class="report-case-item-title">${esc(c.title)}</div>
                <div class="report-case-item-id">${esc(c.id)}</div>
            </div>
        </div>
    `).join('');
}

async function loadReport(caseId) {
    currentReportCaseId = caseId;
    document.querySelectorAll('#reportsCaseList .report-case-item').forEach(el => {
        el.classList.toggle('selected', el.dataset.id === caseId);
    });

    document.getElementById('reportEmpty').style.display = 'none';
    const viewer = document.getElementById('reportContent');
    viewer.style.display = 'block';
    viewer.innerHTML = `<div class="card"><div class="empty-state"><p>Loading report…</p></div></div>`;

    const d = await apiGet(`/api/v1/report/${encodeURIComponent(caseId)}`);
    if (!d || d.status !== 'success' || !d.data?.report) {
        viewer.innerHTML = `<div class="card"><div class="empty-state"><p style="color:var(--red)">Report not available: ${esc(d?.message || 'unknown error')}</p></div></div>`;
        return;
    }
    currentReport = d.data.report;
    renderReport(currentReport, caseId);
}

function downloadReport() {
    if (!currentReport) return;
    const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `investigation-report-${currentReportCaseId || 'case'}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
}

/* Evidence a claim cites, as clickable references. */
function refChips(refs, index, scope = 'report') {
    refs = (refs || []).filter(Boolean);
    if (!refs.length) return '';
    return `<span class="ref-chips">${refs.map(ref => {
        const item = (index || {})[ref];
        const label = item?.time ? `${ref} · ${String(item.time).split(' ').pop()}` : ref;
        return `<button class="ref-chip" data-action="show-evidence" data-scope="${esc(scope)}" data-ref="${esc(ref)}" title="${esc(item?.text || '')}">${esc(label)}</button>`;
    }).join('')}</span>`;
}

function auditTag(entry) {
    const audit = entry.audit;
    if (entry.is_confirmed === false || audit === 'UNSUPPORTED') {
        return `<span class="tag tag-unconfirmed" title="${esc(entry.audit_note || '')}">Unconfirmed</span>`;
    }
    if (audit === 'PARTLY') return `<span class="tag tag-inferred" title="${esc(entry.audit_note || '')}">Partly supported</span>`;
    if (audit === 'SUPPORTED') return `<span class="tag tag-observed" title="${esc(entry.audit_note || '')}">Checked</span>`;
    return '';
}

function section(title, body, extraClass = '') {
    return body ? `<div class="card report-block ${extraClass}"><div class="report-section-title">${title}</div>${body}</div>` : '';
}

function paragraphs(text) {
    return String(text || '').split(/\n\s*\n|\n/).map(p => p.trim()).filter(Boolean)
        .map(p => `<p>${esc(p)}</p>`).join('');
}

function confidenceBar(value, small = false) {
    const p = Math.round((Number(value) || 0) * 100);
    const cls = p >= 75 ? 'conf-high' : p >= 55 ? 'conf-med' : 'conf-low';
    return `<div class="confidence-track${small ? ' small' : ''}"><div class="confidence-fill ${cls}" style="width:${p}%"></div></div>`;
}

function evidenceLinks(links, index, withWhatIf) {
    return (links || []).map(link => `
        <div class="link-row">
            <span class="strength strength-${esc(link.strength || 'moderate')}">${esc(link.strength || 'moderate')}</span>
            ${refChips([link.ref], index)}
            <span class="link-why">${esc(link.why || '')}</span>
            ${withWhatIf ? `<button class="btn-ghost btn-sm what-if-btn" data-action="what-if" data-ref="${esc(link.ref)}">What if this were false?</button>` : ''}
        </div>`).join('');
}

function objectionCard(o, index) {
    const outcome = o.outcome === 'rebutted' ? 'Answered' : o.outcome === 'partly' ? 'Partly answered'
        : o.outcome === 'conceded' ? 'Conceded: it stands' : 'Not answered';
    const text = o.objection_text || o.objection || o.finding || '';
    return `<div class="objection-card ${o.resolved ? 'resolved' : ''}">
        <div><span class="objection-severity">${esc(o.severity || '')}</span>
            ${o.target_claim ? `<span class="muted">On &ldquo;${esc(o.target_claim)}&rdquo;</span>` : ''}</div>
        <div class="objection-text">${esc(text)}</div>
        ${o.alternative_explanation ? `<div class="muted">Could instead be: ${esc(o.alternative_explanation)}</div>` : ''}
        ${o.resolution_text ? `<div class="objection-answer"><strong>${esc(outcome)}.</strong> ${esc(o.resolution_text)} ${refChips(o.resolution_evidence, index)}</div>` : ''}
        ${!o.resolved && o.would_resolve ? `<div class="muted">What would settle it: ${esc(o.would_resolve)}</div>` : ''}
    </div>`;
}

function renderReport(report, caseId) {
    const viewer = document.getElementById('reportContent');
    const index = report.evidence_index || {};
    const conclusion = report.primary_conclusion || {};
    const assessment = report.confidence_assessment || {};
    const confidence = assessment.overall_confidence ?? conclusion.confidence ?? 0;
    const p = Math.round(confidence * 100);
    const level = assessment.level || report.confidence_level || (p >= 75 ? 'high' : p >= 55 ? 'medium' : 'low');
    const confColor = p >= 75 ? 'var(--green)' : p >= 55 ? 'var(--amber)' : 'var(--red)';
    const meta = report.metadata || {};
    const verification = report.verification || {};
    const overviewStats = report.evidence_overview || {};

    /* 1. Header */
    const analysed = [];
    if (overviewStats.videos) analysed.push(`${overviewStats.videos} recording(s), ${fmtDuration(overviewStats.footage_seconds)} of footage, ${overviewStats.clips_described} of ${overviewStats.video_clips} activity clips described`);
    if (overviewStats.access_log_entries) analysed.push(`${overviewStats.access_log_entries} access-log entries`);
    if (overviewStats.witness_statements) analysed.push(`${overviewStats.witness_statements} witness statement(s)`);
    const header = `<div class="card report-head">
        <div class="report-head-top">
            <div>
                <h2 class="report-title">${esc(report.title || 'Investigation Report')}</h2>
                <div class="muted">Case ${esc(caseId)}${report.generated_at ? ` &middot; generated ${esc(fmtDateTime(report.generated_at))}` : ''}</div>
            </div>
            <div class="report-tools no-print">
                <button class="btn-ghost btn-sm" data-action="print-report">Print / Save as PDF</button>
                <button class="btn-ghost btn-sm" data-action="download-report">Download JSON</button>
            </div>
        </div>
        ${report.question ? `<div class="report-question"><span class="muted-label">Question investigated</span>${esc(report.question)}</div>` : ''}
        ${analysed.length ? `<div class="muted" style="margin-top:0.6rem">Evidence analysed: ${esc(analysed.join('; '))}.</div>` : ''}
    </div>`;

    /* 2. Bottom line + conclusion */
    const confirmed = assessment.is_confirmed;
    const conclusionCard = `<div class="card report-block conclusion-card">
        <div class="report-section-title">Bottom line</div>
        <p class="report-summary">${esc(report.summary || 'No summary available.')}</p>
        <div class="report-section-title" style="margin-top:1.1rem">What we conclude</div>
        <p class="conclusion-text">${esc(conclusion.hypothesis || conclusion.title || 'No conclusion reached.')}
            ${conclusion.audit === 'UNSUPPORTED' ? '<span class="tag tag-unconfirmed">Auditor: not supported</span>' : ''}</p>
        <div class="confidence-row">
            <div class="confidence-num" style="color:${confColor}">${p}%</div>
            <div style="flex:1">
                <div class="confidence-label">Confidence: <strong>${esc(level)}</strong>
                    ${confirmed === true ? '<span class="tag tag-observed">Established</span>' : ''}
                    ${confirmed === false ? '<span class="tag tag-unconfirmed">Unconfirmed</span>' : ''}</div>
                ${confidenceBar(confidence)}
            </div>
        </div>
        ${assessment.basis ? `<div class="muted">${esc(assessment.basis)} ${esc(assessment.note || '')}</div>` : (assessment.note ? `<div class="muted">${esc(assessment.note)}</div>` : '')}
        ${assessment.how_computed ? `<div class="muted fine-print">How this number is computed: ${esc(assessment.how_computed)}</div>` : ''}
    </div>`;

    /* 3. Key findings */
    const findings = (report.key_findings || []).map(f => typeof f === 'string' ? { text: f } : f);
    const findingsHtml = findings.length ? `<ol class="finding-list">${findings.map(f => `
        <li class="${f.is_confirmed === false ? 'unconfirmed' : ''}">
            <span>${esc(f.text)}</span> ${auditTag(f)} ${refChips(f.evidence, index)}
            ${f.is_confirmed === false && f.audit_note ? `<div class="muted">Auditor: ${esc(f.audit_note)}</div>` : ''}
        </li>`).join('')}</ol>` : '';

    /* 4. People */
    const people = report.people || [];
    const peopleHtml = people.length ? `<div class="people-grid">${people.map(person => `
        <div class="person-card">
            <div class="person-label">${esc(person.label || person.id || 'Person')}
                <span class="muted">${esc([person.video, person.camera].filter(Boolean).join(' · '))}</span></div>
            <div>${esc(person.appearance || person.look || '')}</div>
            <div class="muted">Seen ${esc(person.first_seen || '?')} to ${esc(person.last_seen || '?')}</div>
        </div>`).join('')}</div>
        <div class="muted fine-print">Labels were given from appearance only. They are not identities.</div>` : '';

    /* 5. Timeline */
    const timeline = report.timeline || [];
    const timelineHtml = timeline.map(item => {
        const inferred = item.is_inferred === true || item.inferred === true || item.movement_type === 'inferred';
        const tag = inferred ? '<span class="tag tag-inferred">Inferred</span>' : '<span class="tag tag-observed">Observed</span>';
        const refs = item.evidence || item.evidence_ids || [];
        const first = index[refs[0]];
        const thumb = first && first.kind === 'video_clip' && first.video_id && first.start_s != null
            ? `<img class="timeline-thumb" loading="lazy" alt="" src="${esc(frameUrl(first.video_id, (Number(first.start_s) + Number(first.end_s)) / 2, 200))}" onerror="this.style.display='none'">` : '';
        const routes = (item.possible_routes || []).length ? `<div class="muted">Possible routes: ${item.possible_routes.map((r, i) =>
            `${esc(r.join(' → '))} (${pct((item.route_probabilities || [])[i])})`).join('; ')}</div>` : '';
        return `<div class="timeline-item${item.is_confirmed === false ? ' unconfirmed' : ''}">
            <div class="timeline-time">${esc(item.time || item.timestamp || '?')}</div>
            <div class="timeline-event">${esc(item.event || item.description || '')} ${tag}
                ${item.is_confirmed === false ? '<span class="tag tag-unconfirmed">Unconfirmed</span>' : ''}
                ${refChips(refs, index)}${routes}
                ${item.is_confirmed === false && item.audit_note ? `<div class="muted">Auditor: ${esc(item.audit_note)}</div>` : ''}</div>
            ${thumb}
        </div>`;
    }).join('');

    /* 6. Explanations considered */
    const alternatives = report.alternative_hypotheses || report.rejected_hypotheses || [];
    const adopted = conclusion.title || conclusion.hypothesis ? `<div class="hypothesis-card adopted">
        <div class="hypothesis-head"><div class="hypothesis-title">${esc(conclusion.title || conclusion.hypothesis)}</div>
            <span class="tag tag-observed">Adopted</span><span class="hypothesis-conf">${p}%</span></div>
        ${confidenceBar(confidence, true)}
        ${conclusion.description ? `<div class="hypothesis-reason">${esc(conclusion.description)}</div>` : ''}
    </div>` : '';
    const altHtml = alternatives.map(h => {
        if (typeof h === 'string') return `<div class="hypothesis-card"><div class="hypothesis-reason">${esc(h)}</div></div>`;
        const rejected = h.status === 'rejected' || h.status === 'pruned';
        return `<div class="hypothesis-card">
            <div class="hypothesis-head"><div class="hypothesis-title">${esc(h.title || h.hypothesis || 'Alternative')}</div>
                <span class="tag ${rejected ? 'tag-unconfirmed' : 'tag-inferred'}">${rejected ? 'Rejected' : 'Not adopted'}</span>
                ${!rejected && h.confidence != null ? `<span class="hypothesis-conf">${pct(h.confidence)}</span>` : ''}</div>
            ${!rejected && h.confidence != null ? confidenceBar(h.confidence, true) : ''}
            ${h.description ? `<div class="hypothesis-reason">${esc(h.description)}</div>` : ''}
            ${h.rejection_reason || h.reason ? `<div class="hypothesis-why"><strong>${rejected ? 'Rejected because' : 'Why not'}:</strong> ${esc(h.rejection_reason || h.reason)}</div>` : ''}
            ${rejected && h.confidence != null ? `<div class="muted fine-print">A rejection is a judgement made on the reason above. Counted on its evidence and the objections to it alone, this explanation stood at ${pct(h.confidence)}.</div>` : ''}
            ${h.critic_reason ? `<div class="muted">Critic (${esc(h.critic_verdict)}): ${esc(h.critic_reason)}</div>` : ''}
            ${(h.objections || []).length ? `<details class="alt-objections"><summary>The Critic's objections to this explanation (${h.objections.length})</summary>${h.objections.map(o => objectionCard(o, index)).join('')}</details>` : ''}
        </div>`;
    }).join('');
    const legacyOthers = (report.other_possibilities_considered || []).map(t =>
        `<div class="hypothesis-card"><div class="hypothesis-reason">${esc(t)}</div></div>`).join('');

    /* 7. The conclusion's evidence, with counterfactuals */
    const supporting = conclusion.supporting_evidence || [];
    const contradicting = conclusion.contradicting_evidence || [];
    const canWhatIf = Array.isArray(report.hypotheses) && report.hypotheses.length > 0;
    const restsOn = (supporting.length || contradicting.length) ? `
        ${supporting.length ? `<div class="section-label">Supports the conclusion</div>${evidenceLinks(supporting.map(normaliseLink), index, canWhatIf)}` : ''}
        ${contradicting.length ? `<div class="section-label">Counts against it</div>${evidenceLinks(contradicting.map(normaliseLink), index, canWhatIf)}` : ''}
        <div id="whatIfResult"></div>
        ${canWhatIf ? '<div class="muted fine-print no-print">“What if this were false?” removes that piece of evidence and recomputes every confidence.</div>' : ''}` : '';

    /* 8. Objections */
    const unresolved = report.unresolved_objections || report.critic_findings || [];
    const resolved = report.resolved_objections || [];
    const toOthers = meta.objections_to_alternatives || 0;
    const objections = (unresolved.length || resolved.length) ? `
        ${unresolved.length ? `<div class="section-label">Still open (${unresolved.length})</div>${unresolved.map(o => objectionCard(o, index)).join('')}` : '<div class="muted">No objection to the conclusion is left open.</div>'}
        ${resolved.length ? `<div class="section-label">Answered (${resolved.length})</div>${resolved.map(o => objectionCard(o, index)).join('')}` : ''}
        ${toOthers ? `<div class="muted fine-print">${toOthers} more objection(s) were raised against an explanation that led earlier; they are listed with it under “Explanations considered”.</div>` : ''}`
        : (toOthers ? `<div class="muted">The Critic raised no objection to this conclusion. Its ${toOthers} objection(s) were to an explanation that led earlier; they are listed with it under “Explanations considered”.</div>`
            : (meta.conclusion_reviewed_by_critic === true ? '<div class="muted">The Critic reviewed this conclusion and raised no objection to it.</div>' : ''));

    /* 9. Movement */
    const segments = report.trajectory || [];
    const movement = segments.length ? segments.map(s => {
        const where = s.from_camera === s.to_camera ? s.from_camera : `${s.from_camera} → ${s.to_camera}`;
        const inferred = s.movement_type === 'inferred';
        return `<div class="segment-row ${inferred ? 'inferred' : ''}">
            <div class="segment-time">${esc(s.from_time)} &ndash; ${esc(s.to_time)}</div>
            <div><strong>${esc(s.entity)}</strong> &middot; ${esc(where)}
                <span class="tag ${inferred ? 'tag-inferred' : 'tag-observed'}">${inferred ? `Inferred · ${pct(s.confidence)}` : 'Observed'}</span>
                <div class="muted">${esc(s.note || '')}</div>
                ${(s.possible_routes || []).length ? `<div class="muted">Routes: ${s.possible_routes.map((r, i) => `${esc(r.join(' → '))} (${pct((s.route_probabilities || [])[i])})`).join('; ')}</div>` : ''}
            </div></div>`;
    }).join('') : '';

    /* 10. Open questions */
    const unsure = report.things_we_are_not_sure_about || [];
    const recommendations = report.recommendations || [];
    const openHtml = (unsure.length || recommendations.length) ? `
        ${unsure.length ? `<ul class="plain-list">${unsure.map(u => `<li>${esc(u)}</li>`).join('')}</ul>` : ''}
        ${recommendations.length ? `<div class="section-label">What would settle it</div><ul class="plain-list">${recommendations.map(u => `<li>${esc(u)}</li>`).join('')}</ul>` : ''}` : '';

    /* 11. Audit and how the report was produced */
    const auditHtml = verification.claims_checked != null ? `
        <div class="audit-line ${verification.passed ? 'passed' : 'flagged'}">
            <strong>${verification.passed ? 'Audit passed' : 'Audit flagged claims'}.</strong>
            ${esc(verification.note || '')}</div>
        <div class="meta-grid" style="margin-top:0.75rem">
            ${[['Claims checked', verification.claims_checked], ['Supported', verification.claims_supported],
               ['Not supported', verification.claims_unsupported]].map(([k, v]) =>
                `<div class="meta-item"><div class="meta-key">${esc(k)}</div><div class="meta-val">${esc(v)}</div></div>`).join('')}
        </div>` : '';
    const metaRows = [
        ['Explanations considered', meta.hypotheses_considered],
        ['Rejected', meta.hypotheses_rejected],
        ['Critic objections', meta.critic_objections_total],
        ['Rebutted', meta.objections_rebutted],
        ['Open against the conclusion', meta.unresolved_objections],
        ['Rounds of critique', meta.investigation_rounds],
        ['Inferred movement', meta.inferred_segments],
        ['Evidence items', meta.evidence_items_analyzed],
    ].filter(([, v]) => v != null);
    const models = meta.models ? Object.entries(meta.models).filter(([, m]) => m)
        .map(([role, model]) => `${role}: ${model}`).join(' · ') : '';
    const methodHtml = metaRows.length ? `
        <div class="meta-grid">${metaRows.map(([k, v]) =>
            `<div class="meta-item"><div class="meta-key">${esc(k)}</div><div class="meta-val">${esc(v)}</div></div>`).join('')}</div>
        ${models ? `<div class="muted fine-print" style="margin-top:0.6rem">Models: ${esc(models)}</div>` : ''}
        ${meta.conclusion_reviewed_by_critic === false ? '<div class="notice notice-warn" style="margin-top:0.6rem">The Critic did not review the final conclusion.</div>' : ''}` : '';

    viewer.innerHTML = [
        header,
        conclusionCard,
        section('Key findings', findingsHtml),
        section('What happened', report.what_happened ? `<div class="narrative">${paragraphs(report.what_happened)}</div>` : ''),
        section('People seen', peopleHtml),
        section('Timeline', timelineHtml),
        section('Explanations considered', (adopted || altHtml || legacyOthers) ? adopted + altHtml + legacyOthers : ''),
        section('What the conclusion rests on', restsOn),
        section("The Critic's objections", objections),
        section('Movement: seen and inferred', movement),
        section('What is still not known', openHtml),
        section('Audit: was every claim checked against its evidence?', auditHtml),
        section('How this report was produced', methodHtml),
        `<div class="report-foot muted">This report describes what the evidence shows. It does not identify anyone, and an observed action does not establish intent. Treat its conclusions as leads to be verified.</div>`,
    ].join('');
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function normaliseLink(link) {
    // Reports from the offline pipeline use {evidence_id, weight, reasoning}.
    return {
        ref: link.ref || link.evidence_id,
        strength: link.strength || (link.weight >= 1.5 ? 'strong' : link.weight >= 0.8 ? 'moderate' : 'weak'),
        why: link.why || link.reasoning || '',
    };
}

/* ── Counterfactual: what if this evidence were false? ───────── */

async function whatIf(ref, button) {
    if (!currentReportCaseId) return;
    const box = document.getElementById('whatIfResult');
    if (!box) return;
    button.disabled = true;
    box.innerHTML = '<div class="notice notice-info">Recomputing without that evidence…</div>';
    const d = await apiPost('/api/v1/counterfactual/', { case_id: currentReportCaseId, evidence_ref: ref });
    button.disabled = false;
    if (!d || d.status !== 'success') {
        box.innerHTML = `<div class="notice notice-warn">${esc(d?.message || 'Could not compute the counterfactual.')}</div>`;
        return;
    }
    const r = d.data;
    const rows = (r.changes || []).map(c => `<tr>
        <td>${esc(c.title)}</td><td>${pct(c.original_confidence)}</td>
        <td>${pct(c.counterfactual_confidence)}</td>
        <td class="${c.delta < 0 ? 'neg' : 'pos'}">${c.delta > 0 ? '+' : ''}${Math.round(c.delta * 100)} pts</td></tr>`).join('');
    box.innerHTML = `<div class="notice ${r.conclusion_changed ? 'notice-warn' : 'notice-info'}">
        <strong>Without ${esc(ref)}:</strong> ${esc(r.explanation)}
        ${rows ? `<table class="whatif-table"><thead><tr><th>Explanation</th><th>Now</th><th>Without it</th><th>Change</th></tr></thead><tbody>${rows}</tbody></table>` : ''}
    </div>`;
    box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ── Q&A: ask about a case ───────────────────────────────────── */

const QA_SUGGESTIONS = [
    'What happened in this recording?',
    'Who appears, and what does each person look like?',
    'What happened in the first five minutes?',
    'Was anything carried, picked up or left behind?',
    'When was there no activity at all?',
];

async function refreshQACases() {
    const cases = await loadCases();
    const list = document.getElementById('qaCaseList');

    if (!cases.length) {
        list.innerHTML = `<div class="empty-state"><p>No cases yet</p><span>Ingest evidence first</span></div>`;
        return;
    }
    list.innerHTML = cases.map(c => `
        <div class="report-case-item${c.id === selectedQACaseId ? ' selected' : ''}" data-action="select-qa-case" data-id="${esc(c.id)}">
            <div>
                <div class="report-case-item-title">${esc(c.title)}</div>
                <div class="report-case-item-id">${esc(c.id)}</div>
            </div>
            ${statusBadge(c.status)}
        </div>`).join('');
}

function renderQAHistory() {
    const chat = document.getElementById('qaChat');
    const turns = qaHistory[selectedQACaseId] || [];
    if (!turns.length) {
        chat.innerHTML = `<div class="empty-state" id="qaEmpty">
            <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
            <p>Ask anything about this case</p>
            <span>Try one of the questions below, or type your own</span></div>`;
        return;
    }
    chat.innerHTML = turns.map(turn => userBubble(turn.question) + answerBubble(turn)).join('');
    chat.scrollTop = chat.scrollHeight;
}

function userBubble(question) {
    return `<div class="qa-bubble qa-user"><div class="qa-bubble-label">You</div><div class="qa-bubble-text">${esc(question)}</div></div>`;
}

function answerBubble(turn) {
    if (turn.error) {
        return `<div class="qa-bubble qa-ai"><div class="qa-bubble-label">Detective AI</div><div class="qa-bubble-text" style="color:var(--red)">${esc(turn.error)}</div></div>`;
    }
    const badge = turn.confidence === 'high' ? 'badge-completed' : turn.confidence === 'medium' ? 'badge-running' : 'badge-failed';
    const sources = turn.sources || [];
    sources.forEach(s => { lastAnswerSources[s.ref] = s; });
    const chips = sources.length ? `<div class="qa-evidence"><div class="qa-evidence-label">Based on</div>
        <div class="source-chips">${sources.map(s => {
            const thumb = s.kind === 'video_clip' && s.video_id && s.start_s != null
                ? `<img loading="lazy" alt="" src="${esc(frameUrl(s.video_id, (Number(s.start_s) + Number(s.end_s)) / 2, 120))}" onerror="this.style.display='none'">` : '';
            return `<button class="source-chip" data-action="show-evidence" data-scope="qa" data-ref="${esc(s.ref)}" title="${esc(s.text)}">
                ${thumb}<span><strong>${esc(s.time || s.ref)}</strong><br><span class="muted">${esc(s.source || s.kind)}</span></span></button>`;
        }).join('')}</div></div>` : '';
    return `<div class="qa-bubble qa-ai">
        <div class="qa-bubble-label">Detective AI
            <span class="badge ${badge}" style="margin-left:0.5rem">${esc(turn.confidence || 'medium')} confidence</span>
            ${turn.looked ? '<span class="badge badge-ingested" style="margin-left:0.35rem">looked at the footage again</span>' : ''}</div>
        <div class="qa-bubble-text">${esc(turn.answer)}</div>${chips}</div>`;
}

async function selectQACase(caseId) {
    selectedQACaseId = caseId;
    const cases = lastLoadedCases.length ? lastLoadedCases : await loadCases();
    const c = cases.find(x => x.id === caseId);
    refreshQACases();

    const selectedBox = document.getElementById('qaSelectedCase');
    selectedBox.style.display = 'flex';
    selectedBox.innerHTML = `<span>Asking about <strong>${esc(c?.title || caseId)}</strong> &middot; ${esc(caseId)}</span>
        <button class="btn-ghost btn-sm" data-action="evidence-case" data-id="${esc(caseId)}">View evidence</button>`;

    const suggestions = document.getElementById('qaSuggestions');
    suggestions.style.display = 'flex';
    suggestions.innerHTML = QA_SUGGESTIONS.map(q =>
        `<button class="suggestion" data-action="suggest" data-q="${esc(q)}">${esc(q)}</button>`).join('');

    renderQAHistory();
    document.getElementById('qaQuestion').focus();
}

async function askQuestion() {
    const input = document.getElementById('qaQuestion');
    const question = input.value.trim();
    if (!question) { toast('Please type a question', 'error'); return; }
    if (!selectedQACaseId) { toast('Select a case first', 'error'); return; }
    const caseId = selectedQACaseId;
    const askBtn = document.getElementById('qaAskBtn');
    if (askBtn.disabled) return;

    const chat = document.getElementById('qaChat');
    document.getElementById('qaEmpty')?.remove();
    chat.insertAdjacentHTML('beforeend', userBubble(question) +
        `<div class="qa-bubble qa-ai" id="qaThinking"><div class="qa-bubble-label">Detective AI</div><div class="qa-bubble-text qa-thinking">Looking through the evidence…</div></div>`);
    chat.scrollTop = chat.scrollHeight;
    input.value = '';
    askBtn.disabled = true;

    const turns = qaHistory[caseId] || (qaHistory[caseId] = []);
    const history = turns.filter(t => !t.error).slice(-3).map(t => ({ question: t.question, answer: t.answer }));
    const result = await apiPost(`/api/v1/qa/${encodeURIComponent(caseId)}`, { question, history });

    const turn = (result && result.status === 'success' && result.data)
        ? { question, answer: result.data.answer || 'No answer available.', confidence: result.data.confidence,
            sources: result.data.sources || [], looked: !!result.data.looked }
        : { question, error: result?.message || 'Could not get an answer: is the server running?' };
    turns.push(turn);

    askBtn.disabled = false;
    if (selectedQACaseId === caseId) {
        document.getElementById('qaThinking')?.remove();
        chat.insertAdjacentHTML('beforeend', answerBubble(turn));
        chat.scrollTop = chat.scrollHeight;
    }
    input.focus();
}

/* ── Start-up ────────────────────────────────────────────────── */

document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('videoDropZone');
    const fileInput = document.getElementById('videoFile');
    const dropText  = document.getElementById('dropText');

    const showChosen = file => {
        dropText.innerHTML = `<strong>${esc(file.name)}</strong> selected (${fmtBytes(file.size)})`;
    };
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', e => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            showChosen(e.dataTransfer.files[0]);
        }
    });
    fileInput.addEventListener('change', () => { if (fileInput.files.length) showChosen(fileInput.files[0]); });

    refreshDashboard();
    refreshSystemStatus();
    setInterval(refreshSystemStatus, 60000);
});
