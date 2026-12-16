/**
 * Paket K: Live-Spieltags-Watcher & Live-Tor-Inbox Panel für die Overturbo Director-UI.
 *
 * - Einklappbares Panel in der Sidebar (`#live_watcher_panel_body`)
 * - Pollt `GET /api/live-watcher/status` alle 3s, wenn Watcher oder Offline-Simulation aktiv ist
 * - 1-Klick-Hydration in die Director-UI über `window.SportmonksPrefill.hydrateExternalGoal(...)`
 * - Optionaler 0-Klick Auto-Render-Modus inkl. direktem MP4-Link bei fertigen Videos
 */
(function () {
    'use strict';

    const POLL_UI_MS = 3000;
    const uiState = {
        timerId: null,
        lastStatus: null,
        matchdaySsot: null,
        openConsoleIds: {},
        draftOverrides: {},
    };

    const TARGET_GRID_CELLS = [
        { id: 'auto', label: 'AUTO' },
        { id: 'top_left', label: '↖ LO' },
        { id: 'top_center', label: '↑ MO' },
        { id: 'top_right', label: '↗ RO' },
        { id: 'bottom_left', label: '↙ LU' },
        { id: 'bottom_center', label: '↓ MU' },
        { id: 'bottom_right', label: '↘ RU' },
    ];

    function defaultOverrideForItem(item) {
        const existing = uiState.draftOverrides[item.item_id] || item.director_overrides;
        if (existing) return Object.assign({}, existing);
        return {
            scene_origin: null,
            assist_type: null,
            assist_side: null,
            passer_id: '',
            first_shooter_id: '',
            layoff_player_id: '',
            shooter_id: '',
            action_formula: '',
            finish_type: null,
            target_grid: null,
            commentary_note: '',
            commentary_energy: null,
            celebration_style: null,
        };
    }

    function normalizeOverridePayload(overrides) {
        const ov = Object.assign({}, overrides || {});
        for (const field of ['passer_id', 'first_shooter_id', 'layoff_player_id', 'shooter_id']) {
            ov[field] = String(ov[field] || '').trim() || null;
        }
        for (const field of ['scene_origin', 'assist_type', 'assist_side', 'finish_type', 'commentary_energy']) {
            if (!ov[field] || ov[field] === 'auto') ov[field] = null;
        }
        ov.action_formula = String(ov.action_formula || '').trim();
        ov.commentary_note = String(ov.commentary_note || '').trim();
        return ov;
    }

    function esc(str) {
        return String(str == null ? '' : str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function statusBadgeHtml(status) {
        const s = String(status || '').toUpperCase();
        if (s === 'DETECTED') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(250,204,21,0.16); color:#facc15; border:1px solid rgba(250,204,21,0.4);">⏳ Warte auf Kommentar</span>';
        }
        if (s === 'READY') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(0,230,118,0.16); color:#00e676; border:1px solid rgba(0,230,118,0.4);">✅ Bereit</span>';
        }
        if (s === 'RENDERING') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(0,229,255,0.16); color:#00e5ff; border:1px solid rgba(0,229,255,0.4);">🎬 Rendert...</span>';
        }
        if (s === 'RENDERED') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(34,197,94,0.22); color:#4ade80; border:1px solid rgba(34,197,94,0.5);">✅ Video fertig</span>';
        }
        if (s === 'CANCELLED_VAR') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(148,163,184,0.16); color:#94a3b8; border:1px solid rgba(148,163,184,0.35);">🚫 VAR annulliert</span>';
        }
        if (s === 'ERROR') {
            return '<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(239,68,68,0.18); color:#f87171; border:1px solid rgba(239,68,68,0.45);">❌ Fehler</span>';
        }
        return `<span style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(255,255,255,0.08); color:#cbd5e1;">${esc(s)}</span>`;
    }

    function setMsg(text, isError) {
        const el = document.getElementById('lw_msg');
        if (!el) return;
        el.textContent = text || '';
        el.style.color = isError ? '#ff6b6b' : '#94a3b8';
    }

    function getSelectedViewSimple() {
        if (typeof getSelectedViewAndSide === 'function') {
            const info = getSelectedViewAndSide();
            if (info && info.view_id && info.view_id !== 'all') return info.view_id;
        }
        return 'front_view';
    }

    function renderSkeleton() {
        const host = document.getElementById('live_watcher_panel_body');
        if (!host) return;

        host.innerHTML = `
            <div style="display:flex; gap:6px; align-items:center; margin-bottom:8px;">
                <button type="button" id="lw_btn_toggle"
                    style="flex:1; padding:6px 8px; font-size:11px; font-weight:700; border-radius:6px; border:1px solid #00e676; background:rgba(0,230,118,0.14); color:#00e676; cursor:pointer;">
                    ▶ Watcher starten
                </button>
                <button type="button" id="lw_btn_sim"
                    style="flex:1.15; padding:6px 8px; font-size:11px; font-weight:700; border-radius:6px; border:1px solid rgba(250,204,21,0.55); background:rgba(250,204,21,0.12); color:#facc15; cursor:pointer;">
                    🧪 Offline-Spieltag
                </button>
                <button type="button" id="lw_btn_reset" title="Inbox & Seen-Cache zurücksetzen"
                    style="padding:6px 8px; font-size:11px; border-radius:6px; border:1px solid rgba(255,255,255,0.14); background:transparent; color:var(--text-dim); cursor:pointer;">
                    ↺
                </button>
            </div>

            <div style="margin-bottom:8px;">
                <button type="button" id="lw_btn_import_st13"
                    style="width:100%; padding:5px 8px; font-size:10.5px; font-weight:700; border-radius:6px; border:1px solid rgba(0,229,255,0.45); background:rgba(0,229,255,0.10); color:#7dd3fc; cursor:pointer;">
                    📥 Spieltag-13-Tore in Inbox laden
                </button>
            </div>

            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:6px; margin-bottom:6px;">
                <div>
                    <label style="display:block; font-size:10px; color:var(--text-dim); margin-bottom:2px;">Modus</label>
                    <select id="lw_mode" style="width:100%; padding:4px 6px; font-size:11px; background:var(--bg-dark); border:1px solid var(--border); border-radius:5px; color:#fff;">
                        <option value="inbox">📥 Inbox-Entwurf</option>
                        <option value="auto_render">⚡ 0-Klick Auto-Render</option>
                    </select>
                </div>
                <div>
                    <label style="display:block; font-size:10px; color:var(--text-dim); margin-bottom:2px;">Poll-Intervall (s)</label>
                    <input type="number" id="lw_poll_sec" value="15" min="10" max="120" step="5"
                        style="width:100%; padding:4px 6px; font-size:11px; background:var(--bg-dark); border:1px solid var(--border); border-radius:5px; color:#fff;">
                </div>
            </div>

            <div style="margin-bottom:8px;">
                <label style="display:block; font-size:10px; color:var(--text-dim); margin-bottom:2px;">Team-Filter (optional, z.B. Werder)</label>
                <input type="text" id="lw_team_filter" placeholder="Alle laufenden Spiele..."
                    style="width:100%; padding:4px 7px; font-size:11px; background:var(--bg-dark); border:1px solid var(--border); border-radius:5px; color:#fff;">
            </div>

            <div id="lw_msg" style="font-size:10px; color:#94a3b8; margin-bottom:6px; min-height:13px;"></div>

            <details id="lw_matchday_setup" style="margin-bottom:8px; padding:6px 8px; border-radius:6px; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08);">
                <summary style="cursor:pointer; font-size:10px; font-weight:700; color:#cbd5e1; list-style:none; display:flex; justify-content:space-between; align-items:center;">
                    <span>📋 Spieltags-Setup (spieltags.json)</span>
                    <span id="lw_md_badge" style="font-size:9px; color:var(--text-dim);">Nicht geladen</span>
                </summary>
                <div style="margin-top:6px;">
                    <div style="display:flex; gap:5px; margin-bottom:6px;">
                        <button type="button" id="lw_btn_md_prefill" style="flex:1; padding:4px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid rgba(0,229,255,0.45); background:rgba(0,229,255,0.12); color:#7dd3fc; cursor:pointer;">🔄 Von Sportmonks</button>
                        <button type="button" id="lw_btn_md_save" style="padding:4px 8px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid rgba(0,230,118,0.45); background:rgba(0,230,118,0.12); color:#4ade80; cursor:pointer;">💾 Speichern</button>
                    </div>
                    <div id="lw_md_fixtures" style="display:flex; flex-direction:column; gap:4px; max-height:180px; overflow-y:auto; font-size:10px;"></div>
                </div>
            </details>

            <div id="lw_live_games" style="display:none; padding:6px 8px; margin-bottom:8px; border-radius:6px; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); font-size:10px;"></div>
            <div id="lw_inbox_list" style="display:flex; flex-direction:column; gap:6px;"></div>
        `;

        const btnToggle = document.getElementById('lw_btn_toggle');
        const btnSim = document.getElementById('lw_btn_sim');
        const btnReset = document.getElementById('lw_btn_reset');
        const btnImportSt13 = document.getElementById('lw_btn_import_st13');
        const btnMdPrefill = document.getElementById('lw_btn_md_prefill');
        const btnMdSave = document.getElementById('lw_btn_md_save');

        if (btnToggle) btnToggle.addEventListener('click', toggleWatcher);
        if (btnSim) btnSim.addEventListener('click', toggleSimulation);
        if (btnReset) btnReset.addEventListener('click', resetWatcher);
        if (btnImportSt13) btnImportSt13.addEventListener('click', importMatchdayGoalsJson);
        if (btnMdPrefill) btnMdPrefill.addEventListener('click', prefillMatchdaySsot);
        if (btnMdSave) btnMdSave.addEventListener('click', saveMatchdaySsot);

        fetchMatchdaySsot();
        fetchStatus();
    }

    function ensureUiPolling(shouldPoll) {
        if (shouldPoll && !uiState.timerId) {
            uiState.timerId = window.setInterval(fetchStatus, POLL_UI_MS);
        } else if (!shouldPoll && uiState.timerId) {
            window.clearInterval(uiState.timerId);
            uiState.timerId = null;
        }
    }

    async function fetchStatus() {
        try {
            const res = await fetch('/api/live-watcher/status');
            if (!res.ok) return;
            const data = await res.json();
            uiState.lastStatus = data;
            renderStatus(data);
            const hasRendering = (data.inbox || []).some(it => it.status === 'RENDERING' || it.status === 'DETECTED');
            ensureUiPolling(Boolean(data.running || data.simulating || hasRendering));
        } catch (err) {
            // Silent UI poll retry
        }
    }

    function renderStatus(data) {
        const dot = document.getElementById('lw_status_dot');
        const badge = document.getElementById('lw_badge');
        const btnToggle = document.getElementById('lw_btn_toggle');
        const btnSim = document.getElementById('lw_btn_sim');
        const gamesBox = document.getElementById('lw_live_games');
        const inboxBox = document.getElementById('lw_inbox_list');

        const isRunning = Boolean(data.running);
        const isSim = Boolean(data.simulating);
        const inboxItems = data.inbox || [];
        const readyCount = inboxItems.filter(it => it.status === 'READY' || it.status === 'RENDERED').length;

        if (dot) {
            dot.style.background = isRunning ? '#00e676' : (isSim ? '#facc15' : '#64748b');
            dot.title = isRunning ? 'Läuft (Live)' : (isSim ? 'Offline-Simulation aktiv' : 'Gestoppt');
        }
        if (badge) {
            const stateTxt = isRunning ? 'LIVE' : (isSim ? 'SIM' : 'AUS');
            badge.textContent = `${stateTxt} · ${readyCount} Tor${readyCount === 1 ? '' : 'e'}`;
        }
        if (btnToggle) {
            if (isRunning) {
                btnToggle.textContent = '⏹ Stoppen';
                btnToggle.style.borderColor = '#ff5252';
                btnToggle.style.background = 'rgba(255,82,82,0.16)';
                btnToggle.style.color = '#ff8a80';
            } else {
                btnToggle.textContent = '▶ Watcher starten';
                btnToggle.style.borderColor = '#00e676';
                btnToggle.style.background = 'rgba(0,230,118,0.14)';
                btnToggle.style.color = '#00e676';
            }
        }
        if (btnSim) {
            btnSim.textContent = isSim ? '⏹ Sim stoppen' : '🧪 Offline-Spieltag';
        }

        if (data.last_error) {
            setMsg(`⚠️ ${data.last_error}`, true);
        } else if (isSim) {
            setMsg(`🧪 Offline-Simulation läuft · Poll #${data.poll_count || 0}`, false);
        } else if (isRunning) {
            setMsg(`📡 Aktiv (${data.poll_interval_sec || 15}s) · Poll #${data.poll_count || 0}`, false);
        } else if ((data.poll_count || 0) > 0) {
            setMsg(`Gestoppt · ${inboxItems.length} Inbox-Einträge`, false);
        } else {
            setMsg('Bereit für Live-Spieltag oder Offline-Simulation.', false);
        }

        if (gamesBox) {
            const games = data.live_fixtures || [];
            if (games.length === 0) {
                gamesBox.style.display = 'none';
                gamesBox.innerHTML = '';
            } else {
                gamesBox.style.display = 'block';
                gamesBox.innerHTML = `
                    <div style="font-size:9px; text-transform:uppercase; color:var(--accent); font-weight:700; margin-bottom:3px;">
                        🔴 Laufende Spiele (${games.length})
                    </div>
                    ${games.map(g => `
                        <div style="display:flex; justify-content:space-between; gap:6px; padding:2px 0; color:#e2e8f0;">
                            <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${esc(g.home_name)} <b>${esc(g.score_display)}</b> ${esc(g.away_name)}</span>
                            <span style="color:#facc15; font-weight:700; flex-shrink:0;">${esc(g.minute)}</span>
                        </div>
                    `).join('')}
                `;
            }
        }

        if (!inboxBox) return;
        if (inboxItems.length === 0) {
            inboxBox.innerHTML = `<div style="font-size:10px; color:var(--text-dim); text-align:center; padding:6px;">Noch keine Tore in der Live-Inbox.</div>`;
            return;
        }

        inboxBox.innerHTML = inboxItems.map(item => {
            const canOpen = Boolean(item.has_hydration && (item.status === 'READY' || item.status === 'RENDERING' || item.status === 'RENDERED'));
            const scoreFlip = item.score_before
                ? `${esc(item.score_before)} → <b>${esc(item.score_after)}</b>`
                : `<b>${esc(item.score_after)}</b>`;
            const ingestWarnings = Array.isArray(item.ingest_warnings) ? item.ingest_warnings : [];
            return `
                <div style="padding:7px 8px; border-radius:6px; background:rgba(255,255,255,0.035); border:1px solid rgba(255,255,255,0.10); font-size:11px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:4px; margin-bottom:4px;">
                        <span style="font-weight:700; color:#fff;">⚽ ${esc(item.minute)} · ${scoreFlip}</span>
                        <div style="display:flex; align-items:center; gap:4px;">
                            ${statusBadgeHtml(item.status)}
                            <button type="button" data-lw-dismiss="${esc(item.item_id)}" title="Ausblenden"
                                style="padding:1px 5px; font-size:10px; border-radius:4px; border:1px solid rgba(255,255,255,0.12); background:transparent; color:var(--text-dim); cursor:pointer;">✕</button>
                        </div>
                    </div>
                    <div style="font-size:11px; color:#e2e8f0; font-weight:600;">
                        ${esc(item.scorer_name)} <span style="font-weight:400; color:#94a3b8;">(${esc(item.scoring_team_name)})</span>
                    </div>
                    ${item.context_hint ? `<div style="font-size:9.5px; color:#fde047; background:rgba(250,204,21,0.09); border:1px solid rgba(250,204,21,0.28); border-radius:4px; padding:3px 5px; margin-top:4px; line-height:1.3;">📌 ${esc(item.context_hint)}</div>` : (item.commentary ? `<div style="font-size:10px; color:#cbd5e1; margin-top:3px; line-height:1.35;">${esc(item.commentary)}</div>` : '')}
                    ${ingestWarnings.length ? `<div style="font-size:10px; color:#fecaca; background:rgba(127,29,29,0.28); border:1px solid rgba(248,113,113,0.55); border-radius:4px; padding:4px 6px; margin-top:4px; line-height:1.35;">⚠️ Spieler-Zuordnung prüfen: ${ingestWarnings.map(esc).join(' · ')}</div>` : ''}
                    ${item.render_error ? `<div style="font-size:10px; color:#f87171; margin-top:3px;">${esc(item.render_error)}</div>` : ''}
                    <div style="display:flex; gap:5px; margin-top:6px;">
                        ${canOpen ? `
                            <button type="button" data-lw-console="${esc(item.item_id)}"
                                style="flex:1; padding:4px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid rgba(168,85,247,0.55); background:rgba(168,85,247,0.16); color:#e9d5ff; cursor:pointer;">
                                🎛️ 5-Regler-Pult
                            </button>
                            <button type="button" data-lw-open="${esc(item.item_id)}"
                                style="padding:4px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid var(--accent); background:rgba(0,229,255,0.14); color:var(--accent); cursor:pointer;">
                                🎬 UI
                            </button>
                        ` : ''}
                        ${item.video_url ? `
                            <a href="${esc(item.video_url)}" target="_blank" rel="noopener"
                                style="padding:4px 7px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid #4ade80; background:rgba(34,197,94,0.16); color:#4ade80; text-decoration:none;">
                                ▶ MP4
                            </a>
                        ` : ''}
                    </div>
                    ${uiState.openConsoleIds[item.item_id] ? renderDirectorConsoleHtml(item) : ''}
                    ${item.video_url ? `<video src="${esc(item.video_url)}" controls muted playsinline style="width:100%; max-height:190px; margin-top:6px; border-radius:5px; background:#000;"></video>` : ''}
                </div>
            `;
        }).join('');

        inboxBox.querySelectorAll('button[data-lw-open]').forEach(btn => {
            btn.addEventListener('click', () => openInboxItemInDirector(btn.dataset.lwOpen));
        });
        inboxBox.querySelectorAll('button[data-lw-dismiss]').forEach(btn => {
            btn.addEventListener('click', () => dismissInboxItem(btn.dataset.lwDismiss));
        });
        inboxBox.querySelectorAll('button[data-lw-console]').forEach(btn => {
            btn.addEventListener('click', () => {
                const id = btn.dataset.lwConsole;
                uiState.openConsoleIds[id] = !uiState.openConsoleIds[id];
                renderStatus(uiState.lastStatus);
            });
        });
        bindDirectorConsoleEvents(inboxBox);
    }

    async function toggleWatcher() {
        const isRunning = Boolean(uiState.lastStatus && uiState.lastStatus.running);
        try {
            if (isRunning) {
                const res = await fetch('/api/live-watcher/stop', { method: 'POST' });
                const data = await res.json();
                uiState.lastStatus = data;
                renderStatus(data);
                ensureUiPolling(false);
            } else {
                const body = {
                    poll_interval_sec: Math.max(10, parseFloat(document.getElementById('lw_poll_sec')?.value || '15') || 15),
                    mode: document.getElementById('lw_mode')?.value || 'inbox',
                    team_filter: (document.getElementById('lw_team_filter')?.value || '').trim(),
                    view: getSelectedViewSimple(),
                };
                const res = await fetch('/api/live-watcher/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body),
                });
                const data = await res.json();
                uiState.lastStatus = data;
                renderStatus(data);
                ensureUiPolling(true);
            }
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    async function toggleSimulation() {
        const isSim = Boolean(uiState.lastStatus && uiState.lastStatus.simulating);
        try {
            const body = isSim
                ? { action: 'stop' }
                : {
                    action: 'start',
                    tick_interval_sec: 2.0,
                    mode: document.getElementById('lw_mode')?.value || 'inbox',
                    team_filter: (document.getElementById('lw_team_filter')?.value || '').trim(),
                    view: getSelectedViewSimple(),
                    reset_before_start: true,
                };
            const res = await fetch('/api/live-watcher/simulate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const data = await res.json();
            uiState.lastStatus = data;
            renderStatus(data);
            ensureUiPolling(!isSim);
            if (!isSim) {
                window.setTimeout(fetchStatus, 700);
            }
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    async function openInboxItemInDirector(itemId) {
        if (!itemId) return;
        try {
            const baseUrl = `/api/live-watcher/inbox/${encodeURIComponent(itemId)}`;
            const draft = uiState.draftOverrides[itemId];
            const res = draft
                ? await fetch(`${baseUrl}/override`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(normalizeOverridePayload(draft)),
                })
                : await fetch(baseUrl);
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const payload = await res.json();
            if (window.SportmonksPrefill && typeof window.SportmonksPrefill.hydrateExternalGoal === 'function') {
                if (draft) {
                    delete uiState.draftOverrides[itemId];
                    const item = (uiState.lastStatus?.inbox || []).find(x => x.item_id === itemId);
                    if (item) {
                        item.director_overrides = payload.director_overrides;
                        item.ingest_warnings = payload.ingest_warnings || [];
                    }
                }
                window.SportmonksPrefill.hydrateExternalGoal(payload);
                setMsg(`✅ In Director-UI geladen: ${payload.label || itemId}`, false);
                if (draft) fetchStatus();
            } else {
                setMsg('❌ SportmonksPrefill nicht geladen.', true);
            }
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    async function importMatchdayGoalsJson() {
        try {
            setMsg('📥 Lade Spieltag-13-Tore in Live-Inbox...', false);
            const res = await fetch('/api/live-watcher/inbox/import-json', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.detail || `HTTP ${res.status}`);
            }
            if (data.status) {
                uiState.lastStatus = data.status;
                renderStatus(data.status);
            } else {
                await fetchStatus();
            }
            setMsg(`✅ ${data.imported_count ?? data.imported ?? 0} Spieltag-13-Tore in die Live-Inbox geladen.`, false);
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    async function dismissInboxItem(itemId) {
        if (!itemId) return;
        try {
            await fetch(`/api/live-watcher/inbox/${encodeURIComponent(itemId)}/dismiss`, { method: 'POST' });
            await fetchStatus();
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    function renderDirectorConsoleHtml(item) {
        const id = esc(item.item_id);
        const ov = defaultOverrideForItem(item);
        const lineup = Array.isArray(item.attacking_lineup) ? item.attacking_lineup : [];
        const makeOpts = (selectedVal, emptyLabel) => ['<option value="">' + esc(emptyLabel) + '</option>']
            .concat(lineup.map(p => `<option value="${esc(p)}" ${selectedVal === p ? 'selected' : ''}>${esc(p)}</option>`))
            .join('');
        const origin = ov.scene_origin || 'auto';

        let roleFieldsHtml = '';
        if (origin === 'cross_header_post_rebound') {
            roleFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:4px;">
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Flankengeber</label>
                        <select data-ov-field="${id}" data-field="passer_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.passer_id, 'Auto')}</select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Kopfball (Pfosten)</label>
                        <select data-ov-field="${id}" data-field="first_shooter_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.first_shooter_id, 'Auto')}</select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Nachschuss (Tor)</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.shooter_id, 'Torschütze')}</select>
                    </div>
                </div>`;
        } else if (origin === 'shot_gk_rebound') {
            roleFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px;">
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">1. Schütze (TW-Abpraller)</label>
                        <select data-ov-field="${id}" data-field="first_shooter_id" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.first_shooter_id, 'Auto')}</select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Nachschuss (Tor)</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.shooter_id, 'Torschütze')}</select>
                    </div>
                </div>`;
        } else if (origin === 'long_freekick_layoff') {
            roleFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:4px;">
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Flanke / Langer Ball</label>
                        <select data-ov-field="${id}" data-field="passer_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.passer_id, 'Auto')}</select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Ablage (Kopfball)</label>
                        <select data-ov-field="${id}" data-field="layoff_player_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.layoff_player_id, 'Optional')}</select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Vollstrecker</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.shooter_id, 'Torschütze')}</select>
                    </div>
                </div>`;
        } else {
            roleFieldsHtml = `
                <div>
                    <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">2c. Vorlagengeber</label>
                    <select data-ov-field="${id}" data-field="passer_id" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">${makeOpts(ov.passer_id, '(Automatisch / Kein)')}</select>
                </div>`;
        }
        const gridBtns = TARGET_GRID_CELLS.map(c => {
            const active = ov.target_grid ? ov.target_grid === c.id : c.id === 'auto';
            return `<button type="button" data-ov-grid="${id}" data-grid-val="${c.id}" style="padding:4px 2px; font-size:9px; font-weight:700; border-radius:4px; cursor:pointer; border:1px solid ${active ? '#00e5ff' : 'rgba(255,255,255,0.18)'}; background:${active ? 'rgba(0,229,255,0.28)' : 'rgba(0,0,0,0.3)'}; color:${active ? '#fff' : '#94a3b8'};">${c.label}</button>`;
        }).join('');

        return `
            <div data-ov-panel="${id}" style="margin-top:7px; padding:7px; border-radius:6px; background:rgba(15,23,42,0.75); border:1px solid rgba(168,85,247,0.35); display:flex; flex-direction:column; gap:6px; font-size:10px;">
                <div>
                    <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">1. Szenen-Ursprung / Multi-Step-Rezept</label>
                    <select data-ov-field="${id}" data-field="scene_origin" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                        <option value="auto" ${origin === 'auto' ? 'selected' : ''}>Automatisch / unverändert</option>
                        <option value="open_play" ${origin === 'open_play' ? 'selected' : ''}>Open Play</option>
                        <option value="long_freekick_layoff" ${origin === 'long_freekick_layoff' ? 'selected' : ''}>Langer Ball / Flanke → Ablage → Volley/Schuss</option>
                        <option value="cross_header_post_rebound" ${origin === 'cross_header_post_rebound' ? 'selected' : ''}>Flanke → Kopfball → Pfosten → Nachschuss</option>
                        <option value="shot_gk_rebound" ${origin === 'shot_gk_rebound' ? 'selected' : ''}>Schuss → TW-Abpraller → Nachschuss</option>
                        <option value="counter" ${origin === 'counter' ? 'selected' : ''}>Konter</option>
                        <option value="corner" ${origin === 'corner' ? 'selected' : ''}>Ecke</option>
                        <option value="direct_freekick" ${origin === 'direct_freekick' ? 'selected' : ''}>Direkter Freistoß</option>
                        <option value="penalty" ${origin === 'penalty' ? 'selected' : ''}>Elfmeter</option>
                        <option value="rebound" ${origin === 'rebound' ? 'selected' : ''}>Abstauber</option>
                        <option value="own_goal" ${origin === 'own_goal' ? 'selected' : ''}>Eigentor</option>
                    </select>
                </div>
                <div>
                    <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">⚡ 1-Zeilen-Kurzformel (optional, überschreibt Rezept)</label>
                    <input type="text" data-ov-field="${id}" data-field="action_formula" value="${esc(ov.action_formula || '')}" placeholder="z.B. flanke(21) -> kopfball(14, pfosten) -> nachschuss(27)" style="width:100%; padding:3px 5px; font-size:9.5px; background:#0f172a; color:#e2e8f0; border:1px solid rgba(56,189,248,0.32); border-radius:4px;">
                    <div style="display:flex; gap:3px; flex-wrap:wrap; margin-top:4px;">
                        <button type="button" data-ov-formula="${id}" data-formula="flanke(4) -> abschluss(11)" style="padding:2px 5px; font-size:8.5px; border-radius:4px; border:1px solid rgba(56,189,248,0.25); background:rgba(56,189,248,0.08); color:#bae6fd; cursor:pointer;">Flanke → Abschluss</button>
                        <button type="button" data-ov-formula="${id}" data-formula="flanke(4) -> kopfball(9, pfosten) -> nachschuss(11)" style="padding:2px 5px; font-size:8.5px; border-radius:4px; border:1px solid rgba(56,189,248,0.25); background:rgba(56,189,248,0.08); color:#bae6fd; cursor:pointer;">Pfosten-Abpraller</button>
                        <button type="button" data-ov-formula="${id}" data-formula="schuss(7, tw_abpraller) -> abstauber(11)" style="padding:2px 5px; font-size:8.5px; border-radius:4px; border:1px solid rgba(56,189,248,0.25); background:rgba(56,189,248,0.08); color:#bae6fd; cursor:pointer;">TW-Abpraller</button>
                    </div>
                </div>
                ${roleFieldsHtml}
                <div style="display:grid; grid-template-columns:1fr 0.7fr 1fr; gap:4px;">
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">2a. Vorlage-Art</label>
                        <select data-ov-field="${id}" data-field="assist_type" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                            <option value="auto" ${!ov.assist_type ? 'selected' : ''}>Auto / unverändert</option>
                            <option value="solo" ${ov.assist_type === 'solo' ? 'selected' : ''}>Solo</option>
                            <option value="flat_pass" ${ov.assist_type === 'flat_pass' ? 'selected' : ''}>Flachpass</option>
                            <option value="through_ball" ${ov.assist_type === 'through_ball' ? 'selected' : ''}>Steilpass</option>
                            <option value="high_cross" ${ov.assist_type === 'high_cross' ? 'selected' : ''}>Hohe Flanke</option>
                            <option value="header_layoff" ${ov.assist_type === 'header_layoff' ? 'selected' : ''}>Kopfball-Ablage</option>
                            <option value="rebound_deflect" ${ov.assist_type === 'rebound_deflect' ? 'selected' : ''}>Abpraller</option>
                        </select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">2b. Seite</label>
                        <select data-ov-field="${id}" data-field="assist_side" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                            <option value="auto" ${!ov.assist_side ? 'selected' : ''}>Auto</option>
                            <option value="left" ${ov.assist_side === 'left' ? 'selected' : ''}>Links</option>
                            <option value="center" ${ov.assist_side === 'center' ? 'selected' : ''}>Mitte</option>
                            <option value="right" ${ov.assist_side === 'right' ? 'selected' : ''}>Rechts</option>
                        </select>
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">3. Abschluss</label>
                        <select data-ov-field="${id}" data-field="finish_type" style="width:100%; padding:3px 4px; font-size:9.5px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                            <option value="auto" ${!ov.finish_type ? 'selected' : ''}>Auto / unverändert</option>
                            <option value="finesse" ${ov.finish_type === 'finesse' ? 'selected' : ''}>Finesse</option>
                            <option value="power" ${ov.finish_type === 'power' ? 'selected' : ''}>Powershot</option>
                            <option value="volley" ${ov.finish_type === 'volley' ? 'selected' : ''}>Volley</option>
                            <option value="header" ${ov.finish_type === 'header' ? 'selected' : ''}>Kopfball</option>
                            <option value="tap_in" ${ov.finish_type === 'tap_in' ? 'selected' : ''}>Tap-in</option>
                        </select>
                    </div>
                </div>
                <div>
                    <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">4. Tor-Zielraster (3×2)</label>
                    <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:3px; padding:4px; border:1px dashed rgba(255,255,255,0.22); border-radius:5px; background:rgba(0,0,0,0.25);">
                        ${gridBtns}
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:1.3fr 0.7fr; gap:4px;">
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">5. Kommentator-Hinweis</label>
                        <input type="text" data-ov-field="${id}" data-field="commentary_note" value="${esc(ov.commentary_note || '')}" placeholder="z.B. Kopfball-Ablage auf Volley" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                    </div>
                    <div>
                        <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">Energie</label>
                        <select data-ov-field="${id}" data-field="commentary_energy" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                            <option value="auto" ${!ov.commentary_energy ? 'selected' : ''}>Auto</option>
                            <option value="standard" ${ov.commentary_energy === 'standard' ? 'selected' : ''}>Standard</option>
                            <option value="traumtor" ${ov.commentary_energy === 'traumtor' ? 'selected' : ''}>Traumtor</option>
                            <option value="last_minute" ${ov.commentary_energy === 'last_minute' ? 'selected' : ''}>Last-Minute-Ekstase</option>
                        </select>
                    </div>
                </div>
                <div>
                    <label style="display:block; font-size:9px; color:#94a3b8; margin-bottom:2px;">6. Jubel-Stil (Act 2 Close-Up)</label>
                    <select data-ov-field="${id}" data-field="celebration_style" style="width:100%; padding:3px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;">
                        <option value="auto" ${(ov.celebration_style || 'auto') === 'auto' ? 'selected' : ''}>Auto (Pool + Fallback)</option>
                        <option value="celebrate_salute" ${ov.celebration_style === 'celebrate_salute' ? 'selected' : ''}>Salute</option>
                        <option value="celebrate_sweet" ${ov.celebration_style === 'celebrate_sweet' ? 'selected' : ''}>Sweet</option>
                        <option value="celebrate_muskle" ${ov.celebration_style === 'celebrate_muskle' ? 'selected' : ''}>Muskle</option>
                        <option value="celebrate_breakdance" ${ov.celebration_style === 'celebrate_breakdance' ? 'selected' : ''}>Breakdance</option>
                        <option value="celebrate_boxing" ${ov.celebration_style === 'celebrate_boxing' ? 'selected' : ''}>Boxing</option>
                        <option value="celebrate_bow" ${ov.celebration_style === 'celebrate_bow' ? 'selected' : ''}>Bow</option>
                        <option value="raise_arms" ${ov.celebration_style === 'raise_arms' ? 'selected' : ''}>Raise Arms</option>
                    </select>
                </div>
                <div style="display:flex; gap:5px; margin-top:2px;">
                    <button type="button" data-ov-render-silent="${id}" style="flex:1; padding:5px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid #38bdf8; background:rgba(56,189,248,0.16); color:#7dd3fc; cursor:pointer;">🎬 Stumme Vorschau (0 Credits)</button>
                    <button type="button" data-ov-render-final="${id}" style="flex:1; padding:5px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid #4ade80; background:rgba(34,197,94,0.18); color:#86efac; cursor:pointer;">🎙️ Final mit Audio rendern</button>
                </div>
            </div>
        `;
    }

    function bindDirectorConsoleEvents(rootEl) {
        rootEl.querySelectorAll('[data-ov-field]').forEach(el => {
            el.addEventListener('change', () => {
                const id = el.dataset.ovField;
                const field = el.dataset.field;
                const item = (uiState.lastStatus?.inbox || []).find(x => x.item_id === id);
                if (!item) return;
                const ov = defaultOverrideForItem(item);
                const noOverrideFields = ['scene_origin', 'assist_type', 'assist_side', 'finish_type', 'commentary_energy'];
                ov[field] = noOverrideFields.includes(field) && el.value === 'auto' ? null : el.value;
                uiState.draftOverrides[id] = ov;
                if (field === 'scene_origin') {
                    renderStatus(uiState.lastStatus);
                }
            });
        });
        rootEl.querySelectorAll('button[data-ov-grid]').forEach(btn => {
            btn.addEventListener('click', () => {
                const id = btn.dataset.ovGrid;
                const item = (uiState.lastStatus?.inbox || []).find(x => x.item_id === id);
                if (!item) return;
                const ov = defaultOverrideForItem(item);
                ov.target_grid = btn.dataset.gridVal === 'auto' ? null : btn.dataset.gridVal;
                uiState.draftOverrides[id] = ov;
                renderStatus(uiState.lastStatus);
            });
        });
        rootEl.querySelectorAll('button[data-ov-formula]').forEach(btn => {
            btn.addEventListener('click', () => {
                const panel = btn.closest('[data-ov-panel]');
                const input = panel && panel.querySelector('[data-field="action_formula"]');
                if (!input) return;
                input.value = btn.dataset.formula || '';
                input.dispatchEvent(new Event('change', { bubbles: true }));
            });
        });
        rootEl.querySelectorAll('button[data-ov-render-silent]').forEach(btn => {
            btn.addEventListener('click', () => renderInboxItemWithConsole(btn.dataset.ovRenderSilent, true));
        });
        rootEl.querySelectorAll('button[data-ov-render-final]').forEach(btn => {
            btn.addEventListener('click', () => renderInboxItemWithConsole(btn.dataset.ovRenderFinal, false));
        });
    }

    async function renderInboxItemWithConsole(itemId, silentPreview) {
        const item = (uiState.lastStatus?.inbox || []).find(x => x.item_id === itemId);
        const ov = item ? normalizeOverridePayload(defaultOverrideForItem(item)) : null;
        setMsg(silentPreview ? '🎬 Rendere stumme Vorschau (0 Credits)...' : '🎙️ Rendere Final-Clip inkl. Audio...', false);
        try {
            const res = await fetch(`/api/live-watcher/inbox/${encodeURIComponent(itemId)}/render`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ silent_preview: Boolean(silentPreview), overrides: ov }),
            });
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const data = await res.json();
            setMsg(silentPreview ? `✅ Stumme Vorschau fertig (0 Credits): ${data.video_url}` : `✅ Final mit Audio fertig: ${data.video_url}`, false);
            await fetchStatus();
        } catch (err) {
            setMsg(`❌ Render-Fehler: ${err.message}`, true);
        }
    }

    async function fetchMatchdaySsot() {
        try {
            const res = await fetch('/api/live-watcher/matchday');
            if (!res.ok) return;
            const data = await res.json();
            uiState.matchdaySsot = data.matchday_ssot || null;
            renderMatchdaySsot();
        } catch (_) {}
    }

    async function prefillMatchdaySsot() {
        setMsg('🔄 Lade Spieltag von Sportmonks...', false);
        try {
            const res = await fetch('/api/live-watcher/matchday/prefill', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const data = await res.json();
            uiState.matchdaySsot = data.matchday_ssot;
            renderMatchdaySsot();
            setMsg(`✅ Spieltag ${uiState.matchdaySsot?.matchday || ''} aus Sportmonks geladen.`, false);
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    async function saveMatchdaySsot() {
        if (!uiState.matchdaySsot) return;
        try {
            const res = await fetch('/api/live-watcher/matchday', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(uiState.matchdaySsot),
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            setMsg('💾 Spieltags-SSOT gespeichert.', false);
        } catch (err) {
            setMsg(`❌ Speichern fehlgeschlagen: ${err.message}`, true);
        }
    }

    function renderMatchdaySsot() {
        const badge = document.getElementById('lw_md_badge');
        const list = document.getElementById('lw_md_fixtures');
        const ssot = uiState.matchdaySsot;
        if (!ssot || !Array.isArray(ssot.fixtures)) {
            if (badge) badge.textContent = 'Nicht geladen';
            if (list) list.innerHTML = '<div style="color:var(--text-dim);">Noch kein Spieltag geladen.</div>';
            return;
        }
        if (badge) badge.textContent = `ST ${ssot.matchday || '?'} · ${ssot.fixtures.length} Spiele`;
        if (!list) return;
        list.innerHTML = ssot.fixtures.map((fx, i) => `
            <div style="display:flex; justify-content:space-between; align-items:center; gap:4px; padding:3px 4px; border-radius:4px; background:rgba(255,255,255,0.03);">
                <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1;" title="${esc(fx.stadium || '')}">
                    ${fx.clash ? '⚠️ ' : ''}${esc(fx.home?.name || fx.home?.club)} – ${esc(fx.away?.name || fx.away?.club)}
                </span>
                <select data-md-kit="${i}" data-side="home" style="font-size:9px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:3px;">
                    <option value="home" ${fx.home?.kit === 'home' ? 'selected' : ''}>H:Home</option>
                    <option value="away" ${fx.home?.kit === 'away' ? 'selected' : ''}>H:Away</option>
                </select>
                <select data-md-kit="${i}" data-side="away" style="font-size:9px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:3px;">
                    <option value="home" ${fx.away?.kit === 'home' ? 'selected' : ''}>A:Home</option>
                    <option value="away" ${fx.away?.kit === 'away' ? 'selected' : ''}>A:Away</option>
                </select>
            </div>
        `).join('');
        list.querySelectorAll('select[data-md-kit]').forEach(sel => {
            sel.addEventListener('change', () => {
                const idx = Number(sel.dataset.mdKit);
                const side = sel.dataset.side;
                if (uiState.matchdaySsot?.fixtures?.[idx]?.[side]) {
                    uiState.matchdaySsot.fixtures[idx][side].kit = sel.value;
                }
            });
        });
    }

    async function resetWatcher() {
        try {
            const res = await fetch('/api/live-watcher/reset', { method: 'POST' });
            const data = await res.json();
            uiState.lastStatus = data;
            renderStatus(data);
            ensureUiPolling(false);
        } catch (err) {
            setMsg(`❌ ${err.message}`, true);
        }
    }

    window.LiveWatcherUI = {
        fetchStatus,
        toggleWatcher,
        toggleSimulation,
        openInboxItemInDirector,
        dismissInboxItem,
        resetWatcher,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', renderSkeleton);
    } else {
        renderSkeleton();
    }
})();
