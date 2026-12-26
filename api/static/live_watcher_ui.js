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
        { id: 'top_left', label: '↖ LO' },
        { id: 'top_center', label: '↑ MO' },
        { id: 'top_right', label: '↗ RO' },
        { id: 'bottom_left', label: '↙ LU' },
        { id: 'bottom_center', label: '↓ MU' },
        { id: 'bottom_right', label: '↘ RU' },
    ];

    const DEFENDER_MODE_OPTIONS = [
        { id: 'auto', label: 'Auto' },
        { id: 'aerial_challenge', label: 'Luftzweikampf' },
        { id: 'tight_press', label: 'Eng dran' },
        { id: 'chase_trailing', label: 'Laufduell' },
        { id: 'lost_marker', label: 'Zuordnung verloren' },
        { id: 'block', label: 'Schussblock' },
        { id: 'slide_tackle_miss', label: 'Grätsche vorbei' },
        { id: 'slide_tackle_foul', label: 'Grätsche Foul' },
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
            finish_type: null,
            target_grid: null,
            defender_id: '',
            defender_mode: null,
            secondary_defender_id: '',
            secondary_defender_mode: null,
        };
    }

    function normalizeOverridePayload(overrides) {
        const ov = {};
        for (const field of [
            'scene_origin', 'assist_type', 'assist_side', 'passer_id',
            'first_shooter_id', 'layoff_player_id', 'shooter_id', 'finish_type',
            'target_grid', 'defender_id', 'defender_mode',
            'secondary_defender_id', 'secondary_defender_mode',
        ]) {
            ov[field] = overrides && overrides[field];
        }
        for (const field of ['passer_id', 'first_shooter_id', 'layoff_player_id', 'shooter_id', 'defender_id', 'secondary_defender_id']) {
            ov[field] = String(ov[field] || '').trim() || null;
        }
        for (const field of ['scene_origin', 'assist_type', 'assist_side', 'finish_type', 'defender_mode', 'secondary_defender_mode']) {
            if (!ov[field] || ov[field] === 'auto') ov[field] = null;
        }
        if (!ov.target_grid || ov.target_grid === 'auto') ov.target_grid = null;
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

    function statusBadgeHtml(status, item) {
        const s = String(status || '').toUpperCase();
        const needsApproval = Boolean(item && item.needs_approval);
        const errCnt = Number((item && item.error_count) || 0);
        const isDegraded = String((item && item.compositor_status) || '').toUpperCase() === 'DEGRADED';
        if (needsApproval || errCnt > 0 || isDegraded) {
            const reason = String((item && item.approval_reason) || (isDegraded ? 'COMPOSITOR_DEGRADED' : (errCnt > 0 ? `ERRORS=${errCnt}` : 'Prüfen')));
            const shortReason = reason.length > 26 ? `${reason.slice(0, 24)}…` : reason;
            return `<span title="${esc(reason)}" style="font-size:9px; padding:2px 6px; border-radius:4px; background:rgba(245,158,11,0.22); color:#fbbf24; border:1px solid rgba(245,158,11,0.6); font-weight:700;">⚠️ Freigabe nötig (${esc(shortReason)})</span>`;
        }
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

            <div style="display:flex; gap:5px; align-items:center; margin-bottom:8px;">
                <select id="lw_import_source" style="flex:1.1; padding:5px 6px; font-size:10px; background:var(--bg-dark); border:1px solid rgba(0,229,255,0.35); border-radius:6px; color:#e2e8f0;">
                    <option value="fixture_19433683">BVB vs. FCB (Fixture 19433683)</option>
                    <option value="fixture_19735076">FCA vs. SCP (Fixture 19735076)</option>
                    <option value="st13">Spieltag 13 (matchday_goals.json)</option>
                </select>
                <button type="button" id="lw_btn_import_st13"
                    style="flex:1; padding:5px 8px; font-size:10.5px; font-weight:700; border-radius:6px; border:1px solid rgba(0,229,255,0.45); background:rgba(0,229,255,0.10); color:#7dd3fc; cursor:pointer;">
                    📥 Frisch in Inbox laden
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
                    <span>📋 Spieltags-Setup (Matchday-SSOT)</span>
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
            const sbRaw = String(item.score_before || '').trim();
            const saRaw = String(item.score_after || '').trim();
            const sbNorm = sbRaw.replace(/-/g, ':');
            const saNorm = saRaw.replace(/-/g, ':');
            const scoreFlip = (sbRaw && saRaw && sbNorm !== saNorm)
                ? `${esc(sbRaw)} → <b>${esc(saRaw)}</b>`
                : `<b>${esc(saRaw || sbRaw)}</b>`;
            const ingestWarnings = Array.isArray(item.ingest_warnings) ? item.ingest_warnings : [];
            const isSetupOpen = Boolean(uiState.openConsoleIds[item.item_id]);
            const metaChips = [
                item.match_kit ? `👕 ${item.match_kit}` : '',
                item.playbook_type ? `🎯 ${item.playbook_type}${item.finish_type ? '/' + item.finish_type : ''}` : '',
                item.speculative_state ? `⚡ ${item.speculative_state}` : '',
                item.compositor_status ? `🎞️ ${item.compositor_status}` : '',
            ].filter(Boolean);
            const rawComment = String(item.raw_comment || item.commentary || '').trim();
            const shortComment = rawComment.length > 120 ? `${rawComment.slice(0, 117)}…` : rawComment;
            const briefTxt = String(item.preflight_brief || '').trim();
            return `
                <div style="padding:7px 8px; border-radius:6px; background:rgba(255,255,255,0.035); border:1px solid ${item.needs_approval ? 'rgba(245,158,11,0.45)' : 'rgba(255,255,255,0.10)'}; font-size:11px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:4px; margin-bottom:4px;">
                        <span style="font-weight:700; color:#fff;">⚽ ${esc(item.minute)} · ${scoreFlip}</span>
                        <div style="display:flex; align-items:center; gap:4px;">
                            ${statusBadgeHtml(item.status, item)}
                            <button type="button" data-lw-dismiss="${esc(item.item_id)}" title="Ausblenden"
                                style="padding:1px 5px; font-size:10px; border-radius:4px; border:1px solid rgba(255,255,255,0.12); background:transparent; color:var(--text-dim); cursor:pointer;">✕</button>
                        </div>
                    </div>
                    <div style="font-size:11px; color:#e2e8f0; font-weight:600;">
                        ${esc(item.scorer_name)} <span style="font-weight:400; color:#94a3b8;">(${esc(item.scoring_team_name)})</span>
                    </div>
                    ${metaChips.length ? `<div style="display:flex; flex-wrap:wrap; gap:4px; margin-top:4px; font-size:9px; color:#cbd5e1;">${metaChips.map(c => `<span style="padding:1px 5px; border-radius:3px; background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.10);">${esc(c)}</span>`).join('')}</div>` : ''}
                    ${item.needs_approval && item.approval_reason ? `<div style="font-size:9.5px; color:#fde68a; background:rgba(245,158,11,0.14); border:1px solid rgba(245,158,11,0.45); border-radius:4px; padding:3px 6px; margin-top:4px; line-height:1.3;">🛡️ Gate: ${esc(item.approval_reason)}</div>` : ''}
                    ${shortComment ? `<div style="font-size:9.5px; color:#cbd5e1; margin-top:3px; line-height:1.35;">💬 ${esc(shortComment)}</div>` : ''}
                    ${ingestWarnings.length ? `<div style="font-size:10px; color:#fecaca; background:rgba(127,29,29,0.28); border:1px solid rgba(248,113,113,0.55); border-radius:4px; padding:4px 6px; margin-top:4px; line-height:1.35;">⚠️ Spieler-Zuordnung prüfen: ${ingestWarnings.map(esc).join(' · ')}</div>` : ''}
                    ${briefTxt ? `<details style="margin-top:4px;"><summary style="cursor:pointer; font-size:9.5px; color:#93c5fd;">📋 Pre-Flight Brief (E:${Number(item.error_count || 0)} / W:${Number(item.warn_count || 0)})</summary><pre style="margin:4px 0 0; padding:5px; font-size:8.5px; line-height:1.3; max-height:180px; overflow:auto; background:rgba(0,0,0,0.45); border:1px solid rgba(255,255,255,0.10); border-radius:4px; color:#e2e8f0; white-space:pre-wrap;">${esc(briefTxt)}</pre></details>` : ''}
                    ${item.render_error ? `<div style="font-size:10px; color:#f87171; margin-top:3px;">${esc(item.render_error)}</div>` : ''}
                    <div style="display:flex; gap:5px; margin-top:6px;">
                        ${canOpen ? `
                            <button type="button" data-lw-console="${esc(item.item_id)}"
                                style="flex:1; padding:4px 6px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid rgba(168,85,247,0.55); background:${isSetupOpen ? 'rgba(168,85,247,0.28)' : 'rgba(168,85,247,0.14)'}; color:#e9d5ff; cursor:pointer;">
                                🎛️ Szenen-Setup ${isSetupOpen ? '▴' : '▾'}
                            </button>
                            <button type="button" data-lw-open="${esc(item.item_id)}"
                                style="flex:1.15; padding:4px 7px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid var(--accent); background:rgba(0,229,255,0.16); color:var(--accent); cursor:pointer;">
                                ⬇ In Editor übernehmen
                            </button>
                        ` : ''}
                        ${item.video_url ? `
                            <a href="${esc(item.video_url)}" target="_blank" rel="noopener"
                                style="padding:4px 7px; font-size:10px; font-weight:700; border-radius:5px; border:1px solid #4ade80; background:rgba(34,197,94,0.16); color:#4ade80; text-decoration:none;">
                                ▶ MP4
                            </a>
                        ` : ''}
                    </div>
                    ${isSetupOpen ? renderSceneSetupHtml(item) : ''}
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
                window.SportmonksPrefill.hydrateExternalGoal(payload, { forceResetOverrides: true });
                setMsg(`✅ In Editor übernommen: ${payload.label || itemId}`, false);
                const studioAnchor = document.getElementById('playbookType') || document.getElementById('formContainer');
                if (studioAnchor && typeof studioAnchor.scrollIntoView === 'function') {
                    studioAnchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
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
            const sel = document.getElementById('lw_import_source');
            const source = (sel && sel.value) ? sel.value : 'fixture_19433683';
            setMsg(`📥 Lade ${source} frisch über Ingest + Pre-Flight in Live-Inbox...`, false);
            const res = await fetch('/api/live-watcher/inbox/import-json', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ source, clear_existing: true }),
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
            setMsg(`✅ ${data.imported_count ?? data.imported ?? 0} Szenen (${data.source || source}) frisch in Live-Inbox geladen.`, false);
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

    function renderSceneSetupHtml(item) {
        const id = esc(item.item_id);
        const ov = defaultOverrideForItem(item);
        const rd = item.resolved_defaults || {};
        const normLineup = (arr) => (Array.isArray(arr) ? arr : []).map(entry => {
            if (typeof entry === 'string') return { player_id: entry, label: entry };
            const playerId = String(entry && (entry.player_id || entry.id) || '');
            return {
                player_id: playerId,
                label: String(entry && (entry.label || entry.name) || playerId),
            };
        }).filter(entry => entry.player_id);

        const atkOptions = normLineup(item.attacking_lineup);
        const defOptions = normLineup(item.defending_lineup);
        const makeOpts = (opts, selectedVal, emptyLabel) => ['<option value="">' + esc(emptyLabel) + '</option>']
            .concat(opts.map(p => `<option value="${esc(p.player_id)}" ${selectedVal === p.player_id ? 'selected' : ''}>${esc(p.label)}</option>`))
            .join('');
        const autoLabel = (resolvedVal, fallback) => resolvedVal ? `${resolvedVal} · Auto` : (fallback || 'Auto');
        const makeModeOpts = (selectedVal) => DEFENDER_MODE_OPTIONS
            .map(m => `<option value="${m.id}" ${(selectedVal || 'auto') === m.id ? 'selected' : ''}>${esc(m.label)}</option>`)
            .join('');

        const selStyle = 'width:100%; padding:4px 5px; font-size:10px; background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.16); border-radius:4px;';
        const lblStyle = 'display:block; font-size:9.5px; color:#94a3b8; margin-bottom:2px;';
        const origin = ov.scene_origin || 'auto';
        const pbType = String(rd.playbook_type || item.playbook_type || 'open_play').toLowerCase();

        let sceneCategory = 'open_play';
        if (origin === 'penalty' || (origin === 'auto' && pbType === 'penalty')) {
            sceneCategory = 'penalty';
        } else if (origin === 'corner' || (origin === 'auto' && pbType === 'corner')) {
            sceneCategory = 'corner';
        } else if (origin === 'direct_freekick' || origin === 'long_freekick_layoff' || (origin === 'auto' && pbType === 'freekick')) {
            sceneCategory = 'freekick';
        }

        const isAutoGrid = !ov.target_grid || ov.target_grid === 'auto';
        const gridBtns = TARGET_GRID_CELLS.map(c => {
            const active = ov.target_grid === c.id;
            return `<button type="button" data-ov-grid="${id}" data-grid-val="${c.id}" style="padding:5px 3px; font-size:9.5px; font-weight:700; border-radius:4px; cursor:pointer; border:1px solid ${active ? '#00e5ff' : 'rgba(255,255,255,0.18)'}; background:${active ? 'rgba(0,229,255,0.28)' : 'rgba(0,0,0,0.3)'}; color:${active ? '#fff' : '#94a3b8'};">${c.label}</button>`;
        }).join('');
        const targetGridBlock = `
            <div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:3px;">
                    <label style="font-size:9.5px; color:#94a3b8;">Tor-Ziel (3×2)</label>
                    <button type="button" data-ov-grid="${id}" data-grid-val="auto"
                        style="padding:1px 6px; font-size:9px; font-weight:700; border-radius:4px; cursor:pointer; border:1px solid ${isAutoGrid ? '#00e5ff' : 'rgba(255,255,255,0.22)'}; background:${isAutoGrid ? 'rgba(0,229,255,0.24)' : 'transparent'}; color:${isAutoGrid ? '#fff' : '#94a3b8'};">
                        Auto${rd.target_grid && isAutoGrid ? ` (${esc(rd.target_grid)})` : ''}
                    </button>
                </div>
                <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:3px; padding:4px; border:1px dashed rgba(255,255,255,0.22); border-radius:5px; background:rgba(0,0,0,0.25);">
                    ${gridBtns}
                </div>
            </div>`;

        const defenderRowHtml = (defHeading) => `
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                <div>
                    <label style="${lblStyle}">${esc(defHeading)}</label>
                    <select data-ov-field="${id}" data-field="defender_id" style="${selStyle}">
                        ${makeOpts(defOptions, ov.defender_id || '', autoLabel(rd.defender_label, 'Auto (Kader)'))}
                    </select>
                </div>
                <div>
                    <label style="${lblStyle}">Verhalten</label>
                    <select data-ov-field="${id}" data-field="defender_mode" style="${selStyle}">
                        ${makeModeOpts(ov.defender_mode)}
                    </select>
                </div>
            </div>`;

        const secondaryDefenderDetails = (summaryTxt) => `
            <details style="padding:4px 6px; border-radius:4px; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.09);">
                <summary style="cursor:pointer; font-size:9.5px; color:#cbd5e1; font-weight:600;">${esc(summaryTxt)}</summary>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px; margin-top:5px;">
                    <div>
                        <label style="${lblStyle}">2. Verteidiger</label>
                        <select data-ov-field="${id}" data-field="secondary_defender_id" style="${selStyle}">
                            ${makeOpts(defOptions, ov.secondary_defender_id || '', 'Keiner / Auto')}
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Verhalten</label>
                        <select data-ov-field="${id}" data-field="secondary_defender_mode" style="${selStyle}">
                            ${makeModeOpts(ov.secondary_defender_mode)}
                        </select>
                    </div>
                </div>
            </details>`;

        let dynamicFieldsHtml = '';
        if (sceneCategory === 'penalty') {
            dynamicFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Schütze</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.shooter_id || '', autoLabel(rd.shooter_label, 'Torschütze'))}
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Torwart</label>
                        <div style="padding:4px 6px; font-size:10px; background:rgba(255,255,255,0.04); color:#cbd5e1; border:1px solid rgba(255,255,255,0.12); border-radius:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
                            ${esc(rd.goalkeeper_label || 'Auto (Kader)')}
                        </div>
                    </div>
                </div>
                ${targetGridBlock}`;
        } else if (sceneCategory === 'corner') {
            dynamicFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Variante</label>
                        <select data-ov-field="${id}" data-field="assist_type" style="${selStyle}">
                            <option value="auto" ${!ov.assist_type ? 'selected' : ''}>${esc(autoLabel(rd.corner_variant === 'short' ? 'Kurz' : 'Direkte Flanke', 'Auto'))}</option>
                            <option value="high_cross" ${ov.assist_type === 'high_cross' ? 'selected' : ''}>Direkte Flanke</option>
                            <option value="flat_pass" ${ov.assist_type === 'flat_pass' ? 'selected' : ''}>Kurz</option>
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Seite</label>
                        <select data-ov-field="${id}" data-field="assist_side" style="${selStyle}">
                            <option value="auto" ${!ov.assist_side ? 'selected' : ''}>${esc(autoLabel(rd.assist_side === 'left' ? 'Links' : (rd.assist_side === 'right' ? 'Rechts' : ''), 'Auto'))}</option>
                            <option value="left" ${ov.assist_side === 'left' ? 'selected' : ''}>Links</option>
                            <option value="right" ${ov.assist_side === 'right' ? 'selected' : ''}>Rechts</option>
                        </select>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Schütze</label>
                        <select data-ov-field="${id}" data-field="passer_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.passer_id || '', autoLabel(rd.passer_label, 'Auto'))}
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Abnehmer</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.shooter_id || '', autoLabel(rd.shooter_label, 'Torschütze'))}
                        </select>
                    </div>
                </div>
                ${defenderRowHtml('Verteidiger am Abnehmer')}
                ${secondaryDefenderDetails('+ 2. Verteidiger / Erweitert')}`;
        } else if (sceneCategory === 'freekick') {
            const isFkCross = origin === 'long_freekick_layoff' || ov.assist_type === 'high_cross' || (origin === 'auto' && rd.freekick_variant === 'cross');
            dynamicFieldsHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Variante</label>
                        <select data-ov-field="${id}" data-field="assist_type" style="${selStyle}">
                            <option value="auto" ${!ov.assist_type ? 'selected' : ''}>${esc(autoLabel(isFkCross ? 'Flanke' : 'Direkt', 'Auto'))}</option>
                            <option value="solo" ${ov.assist_type === 'solo' ? 'selected' : ''}>Direkt</option>
                            <option value="high_cross" ${ov.assist_type === 'high_cross' ? 'selected' : ''}>Flanke</option>
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Seite</label>
                        <select data-ov-field="${id}" data-field="assist_side" style="${selStyle}">
                            <option value="auto" ${!ov.assist_side ? 'selected' : ''}>Auto</option>
                            <option value="left" ${ov.assist_side === 'left' ? 'selected' : ''}>Links</option>
                            <option value="center" ${ov.assist_side === 'center' ? 'selected' : ''}>Mitte</option>
                            <option value="right" ${ov.assist_side === 'right' ? 'selected' : ''}>Rechts</option>
                        </select>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Schütze</label>
                        <select data-ov-field="${id}" data-field="${isFkCross ? 'passer_id' : 'shooter_id'}" style="${selStyle}">
                            ${makeOpts(atkOptions, isFkCross ? (ov.passer_id || '') : (ov.shooter_id || ''), autoLabel(isFkCross ? rd.passer_label : rd.shooter_label, 'Auto'))}
                        </select>
                    </div>
                    ${isFkCross ? `
                    <div>
                        <label style="${lblStyle}">Abnehmer</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.shooter_id || '', autoLabel(rd.shooter_label, 'Torschütze'))}
                        </select>
                    </div>` : `
                    <div>
                        <label style="${lblStyle}">Torwart</label>
                        <div style="padding:4px 6px; font-size:10px; background:rgba(255,255,255,0.04); color:#cbd5e1; border:1px solid rgba(255,255,255,0.12); border-radius:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
                            ${esc(rd.goalkeeper_label || 'Auto (Kader)')}
                        </div>
                    </div>`}
                </div>
                ${defenderRowHtml('Verteidiger')}
                ${!isFkCross ? targetGridBlock : ''}`;
        } else {
            // Open Play (inkl. Konter, Flanke, Kombi, Multi-Step-Rezepte)
            let actorRowHtml = `
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Torschütze</label>
                        <select data-ov-field="${id}" data-field="shooter_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.shooter_id || '', autoLabel(rd.shooter_label, 'Torschütze'))}
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Vorlagengeber</label>
                        <select data-ov-field="${id}" data-field="passer_id" style="${selStyle}">
                            ${makeOpts(atkOptions, ov.passer_id || '', autoLabel(rd.passer_label, 'Auto / Kein'))}
                        </select>
                    </div>
                </div>`;
            if (origin === 'cross_header_post_rebound' || origin === 'shot_gk_rebound') {
                actorRowHtml = `
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                        <div>
                            <label style="${lblStyle}">${origin === 'cross_header_post_rebound' ? 'Kopfball (Pfosten)' : '1. Schütze (Parade)'}</label>
                            <select data-ov-field="${id}" data-field="first_shooter_id" style="${selStyle}">${makeOpts(atkOptions, ov.first_shooter_id || '', 'Auto')}</select>
                        </div>
                        <div>
                            <label style="${lblStyle}">Nachschuss (Tor)</label>
                            <select data-ov-field="${id}" data-field="shooter_id" style="${selStyle}">${makeOpts(atkOptions, ov.shooter_id || '', autoLabel(rd.shooter_label, 'Torschütze'))}</select>
                        </div>
                    </div>
                    <div>
                        <label style="${lblStyle}">Vorlagengeber</label>
                        <select data-ov-field="${id}" data-field="passer_id" style="${selStyle}">${makeOpts(atkOptions, ov.passer_id || '', autoLabel(rd.passer_label, 'Auto / Kein'))}</select>
                    </div>`;
            }
            dynamicFieldsHtml = `
                ${actorRowHtml}
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <div>
                        <label style="${lblStyle}">Vorlage-Art</label>
                        <select data-ov-field="${id}" data-field="assist_type" style="${selStyle}">
                            <option value="auto" ${!ov.assist_type ? 'selected' : ''}>${esc(autoLabel(rd.assist_type, 'Auto'))}</option>
                            <option value="solo" ${ov.assist_type === 'solo' ? 'selected' : ''}>Solo</option>
                            <option value="flat_pass" ${ov.assist_type === 'flat_pass' ? 'selected' : ''}>Flachpass</option>
                            <option value="through_ball" ${ov.assist_type === 'through_ball' ? 'selected' : ''}>Steilpass</option>
                            <option value="high_cross" ${ov.assist_type === 'high_cross' ? 'selected' : ''}>Hohe Flanke</option>
                            <option value="header_layoff" ${ov.assist_type === 'header_layoff' ? 'selected' : ''}>Kopfball-Ablage</option>
                            <option value="rebound_deflect" ${ov.assist_type === 'rebound_deflect' ? 'selected' : ''}>Abpraller</option>
                        </select>
                    </div>
                    <div>
                        <label style="${lblStyle}">Seite</label>
                        <select data-ov-field="${id}" data-field="assist_side" style="${selStyle}">
                            <option value="auto" ${!ov.assist_side ? 'selected' : ''}>${esc(autoLabel(rd.assist_side === 'left' ? 'Links' : (rd.assist_side === 'right' ? 'Rechts' : ''), 'Auto'))}</option>
                            <option value="left" ${ov.assist_side === 'left' ? 'selected' : ''}>Links</option>
                            <option value="center" ${ov.assist_side === 'center' ? 'selected' : ''}>Mitte</option>
                            <option value="right" ${ov.assist_side === 'right' ? 'selected' : ''}>Rechts</option>
                        </select>
                    </div>
                </div>
                <div>
                    <label style="${lblStyle}">Abschluss</label>
                    <select data-ov-field="${id}" data-field="finish_type" style="${selStyle}">
                        <option value="auto" ${!ov.finish_type ? 'selected' : ''}>${esc(autoLabel(rd.finish_type, 'Auto'))}</option>
                        <option value="finesse" ${ov.finish_type === 'finesse' ? 'selected' : ''}>Finesse</option>
                        <option value="power" ${ov.finish_type === 'power' ? 'selected' : ''}>Powershot</option>
                        <option value="volley" ${ov.finish_type === 'volley' ? 'selected' : ''}>Volley</option>
                        <option value="header" ${ov.finish_type === 'header' ? 'selected' : ''}>Kopfball</option>
                        <option value="tap_in" ${ov.finish_type === 'tap_in' ? 'selected' : ''}>Tap-in</option>
                    </select>
                </div>
                ${targetGridBlock}
                ${defenderRowHtml('Verteidiger am Torschützen')}
                ${secondaryDefenderDetails('+ 2. Verteidiger (z. B. Störer am Vorlagengeber)')}`;
        }

        return `
            <div data-ov-panel="${id}" style="margin-top:7px; padding:8px; border-radius:6px; background:rgba(15,23,42,0.78); border:1px solid rgba(168,85,247,0.35); display:flex; flex-direction:column; gap:7px; font-size:10px;">
                <div>
                    <label style="${lblStyle}">Spielzug / Szenen-Ursprung</label>
                    <select data-ov-field="${id}" data-field="scene_origin" style="${selStyle}">
                        <option value="auto" ${origin === 'auto' ? 'selected' : ''}>${esc(autoLabel(pbType, 'Automatisch / unverändert'))}</option>
                        <option value="solo_dribble" ${origin === 'solo_dribble' ? 'selected' : ''}>Solo-Lauf / Dribbling</option>
                        <option value="through_ball_break" ${origin === 'through_ball_break' ? 'selected' : ''}>Steilpass-Durchbruch</option>
                        <option value="cross_direct_finish" ${origin === 'cross_direct_finish' ? 'selected' : ''}>Flanke &amp; Direktabnahme</option>
                        <option value="double_pass" ${origin === 'double_pass' ? 'selected' : ''}>Doppelpass</option>
                        <option value="long_freekick_layoff" ${origin === 'long_freekick_layoff' ? 'selected' : ''}>Langer Ball / Flanke → Ablage → Schuss</option>
                        <option value="cross_header_post_rebound" ${origin === 'cross_header_post_rebound' ? 'selected' : ''}>Flanke → Kopfball → Pfosten → Nachschuss</option>
                        <option value="shot_gk_rebound" ${origin === 'shot_gk_rebound' ? 'selected' : ''}>Abpraller / Nachschuss (Keeper-Parade)</option>
                        <option value="open_play" ${origin === 'open_play' ? 'selected' : ''}>Open Play (Standard)</option>
                        <option value="counter" ${origin === 'counter' ? 'selected' : ''}>Konter</option>
                        <option value="corner" ${origin === 'corner' ? 'selected' : ''}>Ecke</option>
                        <option value="direct_freekick" ${origin === 'direct_freekick' ? 'selected' : ''}>Direkter Freistoß</option>
                        <option value="penalty" ${origin === 'penalty' ? 'selected' : ''}>Elfmeter</option>
                        <option value="rebound" ${origin === 'rebound' ? 'selected' : ''}>Abstauber</option>
                        <option value="own_goal" ${origin === 'own_goal' ? 'selected' : ''}>Eigentor</option>
                    </select>
                </div>
                ${dynamicFieldsHtml}
                <button type="button" data-lw-open="${id}"
                    style="width:100%; padding:6px 8px; margin-top:2px; font-size:10.5px; font-weight:700; border-radius:5px; border:1px solid var(--accent); background:rgba(0,229,255,0.18); color:#e0faff; cursor:pointer;">
                    ⬇ In Editor übernehmen
                </button>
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
                const noOverrideFields = ['scene_origin', 'assist_type', 'assist_side', 'finish_type', 'defender_mode', 'secondary_defender_mode'];
                ov[field] = noOverrideFields.includes(field) && el.value === 'auto' ? null : el.value;
                uiState.draftOverrides[id] = ov;
                if (field === 'scene_origin' || field === 'assist_type') {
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
