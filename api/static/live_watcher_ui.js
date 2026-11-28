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
    };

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
            <div id="lw_live_games" style="display:none; padding:6px 8px; margin-bottom:8px; border-radius:6px; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); font-size:10px;"></div>
            <div id="lw_inbox_list" style="display:flex; flex-direction:column; gap:6px;"></div>
        `;

        const btnToggle = document.getElementById('lw_btn_toggle');
        const btnSim = document.getElementById('lw_btn_sim');
        const btnReset = document.getElementById('lw_btn_reset');

        if (btnToggle) btnToggle.addEventListener('click', toggleWatcher);
        if (btnSim) btnSim.addEventListener('click', toggleSimulation);
        if (btnReset) btnReset.addEventListener('click', resetWatcher);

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
                    ${item.commentary ? `<div style="font-size:10px; color:#cbd5e1; margin-top:3px; line-height:1.35;">${esc(item.commentary)}</div>` : ''}
                    ${item.render_error ? `<div style="font-size:10px; color:#f87171; margin-top:3px;">${esc(item.render_error)}</div>` : ''}
                    <div style="display:flex; gap:5px; margin-top:6px;">
                        ${canOpen ? `
                            <button type="button" data-lw-open="${esc(item.item_id)}"
                                style="flex:1; padding:4px 7px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid var(--accent); background:rgba(0,229,255,0.14); color:var(--accent); cursor:pointer;">
                                🎬 In Director-UI öffnen
                            </button>
                        ` : ''}
                        ${item.video_url ? `
                            <a href="${esc(item.video_url)}" target="_blank" rel="noopener"
                                style="padding:4px 7px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid #4ade80; background:rgba(34,197,94,0.16); color:#4ade80; text-decoration:none;">
                                ▶ MP4
                            </a>
                        ` : ''}
                    </div>
                </div>
            `;
        }).join('');

        inboxBox.querySelectorAll('button[data-lw-open]').forEach(btn => {
            btn.addEventListener('click', () => openInboxItemInDirector(btn.dataset.lwOpen));
        });
        inboxBox.querySelectorAll('button[data-lw-dismiss]').forEach(btn => {
            btn.addEventListener('click', () => dismissInboxItem(btn.dataset.lwDismiss));
        });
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
            const res = await fetch(`/api/live-watcher/inbox/${encodeURIComponent(itemId)}`);
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const payload = await res.json();
            if (window.SportmonksPrefill && typeof window.SportmonksPrefill.hydrateExternalGoal === 'function') {
                window.SportmonksPrefill.hydrateExternalGoal(payload);
                setMsg(`✅ In Director-UI geladen: ${payload.label || itemId}`, false);
            } else {
                setMsg('❌ SportmonksPrefill nicht geladen.', true);
            }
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
