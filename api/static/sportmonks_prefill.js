/**
 * Paket I2: Sportmonks Live-Import & Prefill für die bestehende Overturbo Director-UI.
 *
 * Lädt ein Fixture über `GET /api/sportmonks/fixture/{fixture_id}`, zeigt kompakte
 * Tor- und Lineup-Chips in der Sidebar und hydriert beim Klick alle vorhandenen
 * Formular-Dropdowns, Canvas-Anker und `Open Play Scene Builder`-Spuren (`playerTracks`),
 * während manuelle Änderungen (z. B. `GK DIVE`, `TARGET`, Wegpunkte) jederzeit erhalten bleiben.
 */
(function () {
    'use strict';

    const state = {
        fixture: null,
        activeSelection: null, // { kind: 'goal', index: 0 } | { kind: 'lineup', side: 'home' }
        activeMeta: null,
    };

    function escapeHtml(str) {
        return String(str == null ? '' : str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function deepClone(obj) {
        return obj == null ? obj : JSON.parse(JSON.stringify(obj));
    }

    function setSelectValue(id, value) {
        const el = document.getElementById(id);
        if (!el || value == null || value === '') return false;
        const valStr = String(value);
        if (el.tagName === 'SELECT') {
            const exists = Array.from(el.options).some(opt => opt.value === valStr);
            if (!exists) {
                const opt = document.createElement('option');
                opt.value = valStr;
                opt.textContent = valStr;
                el.appendChild(opt);
            }
            el.value = valStr;
            return true;
        }
        el.value = valStr;
        return true;
    }

    function setPlayerDropdownValue(id, spriteId) {
        const sel = document.getElementById(id);
        if (!sel || !spriteId) return;
        const valStr = String(spriteId);
        if (sel.tagName !== 'SELECT') {
            sel.value = valStr;
            return;
        }
        const hasOption = Array.from(sel.options).some(opt => opt.value === valStr);
        const customInput = document.getElementById(id + '_custom');
        if (hasOption) {
            sel.value = valStr;
            if (customInput) customInput.style.display = 'none';
        } else if (Array.from(sel.options).some(opt => opt.value === '__custom__') && customInput) {
            sel.value = '__custom__';
            customInput.value = valStr;
            customInput.style.display = 'block';
        } else {
            const opt = document.createElement('option');
            opt.value = valStr;
            opt.textContent = valStr;
            sel.appendChild(opt);
            sel.value = valStr;
        }
        sel.dataset.manual = '1';
    }

    function mapViewOption(viewId, goalSide) {
        const raw = String(viewId || 'front_view').toLowerCase();
        const side = (String(goalSide || '').toLowerCase() === 'away' || raw.includes('away')) ? 'away' : 'home';
        if (raw.includes('side')) return `side_view:${side}`;
        return `front_view:${side}`;
    }

    function slugify(text) {
        return String(text || 'scene')
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '_')
            .replace(/^_+|_+$/g, '')
            .slice(0, 48) || 'scene';
    }

    function setStatus(msg, isError) {
        const el = document.getElementById('sm_status');
        if (!el) return;
        el.textContent = msg || '';
        el.style.color = isError ? '#ff6b6b' : 'var(--accent)';
    }

    function renderPanelSkeleton() {
        const host = document.getElementById('sm_panel_body');
        if (!host) return;
        host.innerHTML = `
            <div style="display:flex; gap:6px; margin-bottom:8px;">
                <input type="text" id="sm_fixture_id" value="19735100" placeholder="Fixture-ID (z.B. 19735100)"
                    style="flex:1; padding:6px 8px; font-size:12px; background:var(--bg-dark); border:1px solid var(--border); border-radius:6px; color:var(--text-main);">
                <button type="button" id="sm_btn_load"
                    style="padding:6px 10px; font-size:11px; font-weight:700; border-radius:6px; border:1px solid var(--accent); background:rgba(0,229,255,0.14); color:var(--accent); cursor:pointer; white-space:nowrap;">
                    📥 Laden
                </button>
            </div>
            <div style="display:flex; gap:6px; align-items:center; margin-bottom:8px;">
                <button type="button" id="sm_btn_sample"
                    style="flex:1; padding:5px 8px; font-size:11px; font-weight:600; border-radius:6px; border:1px solid rgba(255,255,255,0.18); background:rgba(255,255,255,0.04); color:var(--text-main); cursor:pointer;">
                    🧪 Letztes Sample laden
                </button>
                <button type="button" id="sm_btn_clear_meta" title="Sportmonks-Metadaten lösen"
                    style="padding:5px 8px; font-size:11px; border-radius:6px; border:1px solid rgba(255,255,255,0.12); background:transparent; color:var(--text-dim); cursor:pointer; display:none;">
                    ✖ Meta
                </button>
            </div>
            <div id="sm_status" style="font-size:11px; color:var(--text-dim); margin-bottom:6px; min-height:14px;"></div>
            <div id="sm_match_header" style="display:none; padding:7px 9px; margin-bottom:8px; border-radius:6px; background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); font-size:11px;"></div>
            <div id="sm_chips_goals" style="display:flex; flex-direction:column; gap:5px; margin-bottom:8px;"></div>
            <div id="sm_chips_lineups" style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;"></div>
            <div id="sm_commentary_box" style="display:none; padding:8px; margin-bottom:8px; border-radius:6px; background:rgba(0,0,0,0.32); border-left:3px solid var(--accent); font-size:11px; line-height:1.4; color:#dbeafe;"></div>
            <div id="sm_overrides_box" style="display:none; padding:8px; border-radius:6px; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); font-size:11px;"></div>
        `;

        const btnLoad = document.getElementById('sm_btn_load');
        const btnSample = document.getElementById('sm_btn_sample');
        const btnClear = document.getElementById('sm_btn_clear_meta');
        const inputId = document.getElementById('sm_fixture_id');

        if (btnLoad) btnLoad.addEventListener('click', () => loadFixture('auto'));
        if (btnSample) btnSample.addEventListener('click', () => loadFixture('sample'));
        if (btnClear) btnClear.addEventListener('click', clearActiveMetadata);
        if (inputId) {
            inputId.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    loadFixture('auto');
                }
            });
        }
    }

    async function loadFixture(source) {
        const inputEl = document.getElementById('sm_fixture_id');
        const rawId = (inputEl && inputEl.value.trim()) || '19735100';
        const fixtureId = parseInt(rawId, 10);
        if (!Number.isFinite(fixtureId) || fixtureId <= 0) {
            setStatus('Bitte gültige numerische Fixture-ID eingeben.', true);
            return;
        }

        const viewInfo = (typeof getSelectedViewAndSide === 'function')
            ? getSelectedViewAndSide()
            : { view_id: 'front_view' };
        const reqView = (viewInfo.view_id && viewInfo.view_id !== 'all') ? viewInfo.view_id : 'front_view';
        const reqAspect = document.getElementById('c_aspect')?.value || '9:16';

        setStatus(`⏳ Lade Fixture ${fixtureId} (${source})...`, false);
        try {
            const url = `/api/sportmonks/fixture/${fixtureId}?source=${encodeURIComponent(source)}&view=${encodeURIComponent(reqView)}&aspect_ratio=${encodeURIComponent(reqAspect)}`;
            const res = await fetch(url);
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }
            const data = await res.json();
            state.fixture = data;
            state.activeSelection = null;

            const badge = document.getElementById('sm_badge');
            if (badge) badge.textContent = `${data.score_display} · ${data.goals.length} Tore`;
            setStatus(`✅ Geladen (${data.source}): ${data.goals.length} Tore + 2 Startelfen`, false);

            renderFixtureChips();
        } catch (err) {
            setStatus(`❌ ${err.message}`, true);
        }
    }

    function renderFixtureChips() {
        const fx = state.fixture;
        const headerEl = document.getElementById('sm_match_header');
        const goalsEl = document.getElementById('sm_chips_goals');
        const lineupsEl = document.getElementById('sm_chips_lineups');
        if (!fx || !headerEl || !goalsEl || !lineupsEl) return;

        headerEl.style.display = 'block';
        headerEl.innerHTML = `
            <div style="font-weight:700; color:#fff; margin-bottom:2px;">
                ${escapeHtml(fx.home_name)} <span style="color:var(--accent);">${escapeHtml(fx.score_display)}</span> ${escapeHtml(fx.away_name)}
            </div>
            <div style="font-size:10px; color:var(--text-dim);">
                Proxy: <code>${escapeHtml(fx.home_team)}</code> vs <code>${escapeHtml(fx.away_team)}</code> · Quelle: <b>${escapeHtml(fx.source)}</b>
            </div>
        `;

        goalsEl.innerHTML = '';
        (fx.goals || []).forEach((g, idx) => {
            const isActive = state.activeSelection && state.activeSelection.kind === 'goal' && state.activeSelection.index === idx;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.dataset.smGoalIdx = String(idx);
            btn.style.cssText = [
                'text-align:left',
                'padding:6px 8px',
                'border-radius:6px',
                'font-size:11px',
                'font-weight:600',
                'cursor:pointer',
                'display:flex',
                'justify-content:space-between',
                'align-items:center',
                'gap:6px',
                'transition:all 0.15s',
                isActive
                    ? 'background:rgba(0,229,255,0.18); border:1px solid #00e5ff; color:#fff;'
                    : 'background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.10); color:var(--text-main);'
            ].join(';');
            btn.innerHTML = `
                <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">⚽ ${escapeHtml(g.label)}</span>
                <span style="font-size:9px; padding:2px 5px; border-radius:4px; background:rgba(255,255,255,0.08); color:var(--accent); flex-shrink:0;">${escapeHtml(g.playbook_type)}</span>
            `;
            btn.addEventListener('click', () => hydrateGoal(idx));
            goalsEl.appendChild(btn);
        });

        lineupsEl.innerHTML = '';
        ['home', 'away'].forEach((side) => {
            const lu = fx.lineups && fx.lineups[side];
            if (!lu) return;
            const isActive = state.activeSelection && state.activeSelection.kind === 'lineup' && state.activeSelection.side === side;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.dataset.smLineupSide = side;
            btn.style.cssText = [
                'flex:1',
                'padding:5px 7px',
                'border-radius:6px',
                'font-size:10px',
                'font-weight:600',
                'cursor:pointer',
                'text-align:center',
                isActive
                    ? 'background:rgba(0,230,118,0.18); border:1px solid #00e676; color:#fff;'
                    : 'background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.10); color:var(--text-main);'
            ].join(';');
            btn.textContent = lu.label;
            btn.addEventListener('click', () => hydrateLineup(side));
            lineupsEl.appendChild(btn);
        });
    }

    function renderCommentaryBox(commentary, preComments, title) {
        const box = document.getElementById('sm_commentary_box');
        if (!box) return;
        if (!commentary && (!preComments || preComments.length === 0)) {
            box.style.display = 'none';
            box.innerHTML = '';
            return;
        }
        const preHtml = (preComments || []).map(c =>
            `<div style="font-size:10px; color:#94a3b8; margin-top:4px;">↳ ${escapeHtml(c)}</div>`
        ).join('');
        box.style.display = 'block';
        box.innerHTML = `
            <div style="font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--accent); font-weight:700; margin-bottom:3px;">
                📝 Sportmonks Referenz (${escapeHtml(title)})
            </div>
            <div>${escapeHtml(commentary || '(Kein Live-Kommentar vorhanden)')}</div>
            ${preHtml}
        `;
    }

    function renderOverridesEditor() {
        const box = document.getElementById('sm_overrides_box');
        const clearBtn = document.getElementById('sm_btn_clear_meta');
        if (!box) return;
        const ovs = state.activeMeta && state.activeMeta.player_display_overrides;
        if (!ovs || Object.keys(ovs).length === 0) {
            box.style.display = 'none';
            box.innerHTML = '';
            if (clearBtn) clearBtn.style.display = state.activeMeta ? 'inline-block' : 'none';
            return;
        }
        if (clearBtn) clearBtn.style.display = 'inline-block';

        const rows = Object.entries(ovs).map(([spriteId, info]) => {
            const nameVal = escapeHtml(info && info.name != null ? info.name : '');
            const numVal = escapeHtml(info && info.number != null ? info.number : '');
            return `
                <div style="display:grid; grid-template-columns: 74px 1fr 44px; gap:4px; align-items:center; margin-top:4px;">
                    <code style="font-size:10px; color:var(--text-dim); overflow:hidden; text-overflow:ellipsis;">${escapeHtml(spriteId)}</code>
                    <input type="text" data-ov-sprite="${escapeHtml(spriteId)}" data-ov-field="name" value="${nameVal}" placeholder="Anzeigename"
                        style="padding:3px 5px; font-size:10px; background:var(--bg-dark); border:1px solid var(--border); border-radius:4px; color:#fff;">
                    <input type="number" data-ov-sprite="${escapeHtml(spriteId)}" data-ov-field="number" value="${numVal}" placeholder="#"
                        style="padding:3px 4px; font-size:10px; background:var(--bg-dark); border:1px solid var(--border); border-radius:4px; color:var(--accent); text-align:center;">
                </div>
            `;
        }).join('');

        box.style.display = 'block';
        box.innerHTML = `
            <div style="font-size:10px; font-weight:700; color:#cbd5e1; margin-bottom:2px;">
                🏷️ Display-Overrides (Sprite → Echtname / #)
            </div>
            ${rows}
        `;

        box.querySelectorAll('input[data-ov-sprite]').forEach((inp) => {
            inp.addEventListener('input', () => {
                if (!state.activeMeta) return;
                const sp = inp.dataset.ovSprite;
                const fld = inp.dataset.ovField;
                if (!state.activeMeta.player_display_overrides[sp]) {
                    state.activeMeta.player_display_overrides[sp] = {};
                }
                if (fld === 'number') {
                    const parsed = parseInt(inp.value, 10);
                    if (Number.isFinite(parsed)) {
                        state.activeMeta.player_display_overrides[sp].number = parsed;
                    } else {
                        delete state.activeMeta.player_display_overrides[sp].number;
                    }
                } else {
                    state.activeMeta.player_display_overrides[sp].name = inp.value;
                }
                if (typeof updateJsonPreview === 'function') updateJsonPreview();
            });
        });
    }

    function hydrateCommonTeamsAndContext(pb) {
        if (pb.home_team) setSelectValue('global_home_team', pb.home_team);
        if (pb.away_team) setSelectValue('global_away_team', pb.away_team);
        if (typeof populateGlobalKits === 'function') {
            populateGlobalKits('home', pb.home_kit || 'home', pb.home_gk_kit || 'gk');
            populateGlobalKits('away', pb.away_kit || 'away', pb.away_gk_kit || 'gk_away');
        }

        const pbTypeSel = document.getElementById('playbookType');
        if (pbTypeSel && pb.playbook_type) {
            pbTypeSel.value = pb.playbook_type;
            if (typeof renderForm === 'function') renderForm();
        }

        // View, Aspect & Crowd
        if (pb.aspect_ratio) setSelectValue('c_aspect', pb.aspect_ratio);
        if (pb.ambient_crowd) setSelectValue('f_ambient_crowd', pb.ambient_crowd);
        const viewOpt = mapViewOption(pb.view, pb.goal_side);
        const viewSel = document.getElementById('c_view');
        if (viewSel && Array.from(viewSel.options).some(o => o.value === viewOpt)) {
            viewSel.value = viewOpt;
            if (typeof onViewChange === 'function') onViewChange();
        }

        // Match Context
        const mc = pb.match_context || {};
        const mcHome = document.getElementById('mc_home_team');
        const mcAway = document.getElementById('mc_away_team');
        const mcHS = document.getElementById('mc_home_score');
        const mcAS = document.getElementById('mc_away_score');
        const mcTime = document.getElementById('mc_time');
        if (mcHome) mcHome.value = mc.home_team || pb.home_team || '';
        if (mcAway) mcAway.value = mc.away_team || pb.away_team || '';
        if (mcHS && mc.home_score != null) mcHS.value = String(mc.home_score);
        if (mcAS && mc.away_score != null) mcAS.value = String(mc.away_score);
        if (mcTime && (mc.time_str || pb.match_minute)) {
            mcTime.value = mc.time_str || pb.match_minute;
        }
    }

    function hydrateGoalObject(goal, fixtureMeta) {
        if (!goal) return;
        const fx = fixtureMeta || state.fixture || {
            fixture_id: goal.fixture_id || 0,
            team_display_overrides: goal.team_display_overrides || {},
        };
        const pb = goal.playbook || {};
        const pbType = pb.playbook_type || goal.playbook_type;

        state.activeMeta = {
            playbook_type: pbType,
            attacking_team: pb.attacking_team,
            defending_team: pb.defending_team,
            gk_kit: pb.gk_kit,
            play_pattern: pb.play_pattern,
            celebration_closeup: pb.celebration_closeup !== undefined ? Boolean(pb.celebration_closeup) : true,
            celebration_transition: pb.celebration_transition || 'wipe',
            match_minute: pb.match_minute || goal.minute,
            score: pb.score || goal.score_before,
            out_name: `sm_${fx.fixture_id || goal.fixture_id || 0}_g${goal.index || 1}_${slugify(goal.scorer_name)}`,
            player_display_overrides: deepClone(pb.player_display_overrides || goal.player_display_overrides || {}),
            team_display_overrides: deepClone(pb.team_display_overrides || goal.team_display_overrides || fx.team_display_overrides || {}),
        };

        hydrateCommonTeamsAndContext(pb);

        if (pbType === 'penalty') {
            setSelectValue('f_trajectory', pb.ball_trajectory || 'power');
            setSelectValue('f_target', pb.target || 'goal_right_down');
            setSelectValue('f_outcome', pb.is_goal === false ? (pb.gk_behavior || 'block') : 'goal');
            if (typeof onOutcomeChange === 'function') onOutcomeChange();
            setSelectValue('f_gk_dive', pb.gk_dive || 'auto');
            setSelectValue('f_shooter_foot', pb.shooter_foot || 'auto');
            if (pb.cast) {
                setPlayerDropdownValue('p_shooter', pb.cast.shooter);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
            }
            if (typeof drawPenaltyOverlay === 'function') drawPenaltyOverlay();
        } else if (pbType === 'corner') {
            setSelectValue('f_corner_delivery_type', pb.delivery_type || 'cross');
            if (typeof onCornerDeliveryTypeChange === 'function') onCornerDeliveryTypeChange();
            setSelectValue('f_corner_side', pb.corner_side || 'left');
            setSelectValue('f_finish_type', pb.finish_type || 'header');
            setSelectValue('f_kicker_foot', pb.kicker_foot || 'auto');
            setSelectValue('f_striker_foot', pb.striker_foot || 'right');
            setSelectValue('f_target', pb.target || 'goal_right_down');

            if (pb.has_followup) {
                setSelectValue('f_outcome', 'block');
                if (typeof onCornerOutcomeChange === 'function') onCornerOutcomeChange();
                setSelectValue('f_corner_block_direction', pb.block_direction || 'ins_feld');
                if (typeof onCornerBlockDirectionChange === 'function') onCornerBlockDirectionChange();
                const fuCheck = document.getElementById('f_corner_has_followup');
                if (fuCheck) fuCheck.checked = true;
                if (typeof onCornerHasFollowupChange === 'function') onCornerHasFollowupChange();
                setSelectValue('f_corner_followup_actor', pb.followup_actor || 'striker');
                if (typeof onCornerFollowupActorChange === 'function') onCornerFollowupActorChange();
                if (pb.followup_player) setPlayerDropdownValue('p_corner_followup_player', pb.followup_player);
                setSelectValue('f_corner_followup_action', pb.followup_action || 'volley');
                if (typeof onCornerFollowupActionChange === 'function') onCornerFollowupActionChange();
                setSelectValue('f_corner_followup_target', pb.followup_target || 'goal_right_down');
            } else {
                setSelectValue('f_outcome', pb.is_goal === false ? (pb.gk_behavior || 'block') : 'goal');
                if (typeof onCornerOutcomeChange === 'function') onCornerOutcomeChange();
                const fuCheck = document.getElementById('f_corner_has_followup');
                if (fuCheck) fuCheck.checked = false;
            }

            if (pb.cast) {
                setPlayerDropdownValue('p_kicker', pb.cast.kicker);
                setPlayerDropdownValue('p_striker', pb.cast.striker);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
            }

            const ca = goal.canvas_anchors || {};
            if (typeof cornerAnchors !== 'undefined' && cornerAnchors && ca.corner_anchor_target) {
                cornerAnchors.target = deepClone(ca.corner_anchor_target);
                cornerAnchors.presetKey = null;
            }
            if (typeof cornerReboundAnchor !== 'undefined' && ca.rebound_anchor) {
                cornerReboundAnchor = deepClone(ca.rebound_anchor);
            }
            if (typeof drawCornerRoute === 'function') drawCornerRoute();
        } else if (pbType === 'freekick') {
            setSelectValue('f_delivery_type', pb.delivery_type || 'direct_shot');
            if (typeof onDeliveryTypeChange === 'function') onDeliveryTypeChange();
            setSelectValue('f_trajectory', pb.ball_trajectory || 'curveshoot');
            setSelectValue('f_target', pb.target || 'goal_right_corner');
            setSelectValue('f_outcome', pb.is_goal === false ? (pb.gk_behavior || 'block') : 'goal');
            setSelectValue('f_shooter_foot', pb.shooter_foot || 'auto');
            if (pb.cast) {
                setPlayerDropdownValue('p_shooter', pb.cast.shooter);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
            }
        } else if (pbType === 'open_play') {
            const tracks = deepClone(goal.sequencer_tracks || {});
            const trackKeys = Object.keys(tracks);
            if (typeof playerTracks !== 'undefined') {
                playerTracks = tracks;
                activePlayerTrackId = trackKeys.length > 0 ? trackKeys[0] : null;
            }
            if (typeof switchOpenPlayMode === 'function') {
                switchOpenPlayMode('sequencer');
            }
            if (pb.cast) {
                setPlayerDropdownValue('p_passer', pb.cast.passer);
                setPlayerDropdownValue('p_striker', pb.cast.striker);
                setPlayerDropdownValue('p_defender', pb.cast.defender);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
            }
            if (typeof syncPlayerTracksToSteps === 'function') syncPlayerTracksToSteps();
            if (typeof renderPlayerTracksUI === 'function') renderPlayerTracksUI();
            if (typeof drawOpenPlayRoute === 'function') drawOpenPlayRoute();
        }

        renderFixtureChips();
        renderCommentaryBox(goal.commentary, goal.pre_context_comments, goal.label);
        renderOverridesEditor();

        if (typeof updateJsonPreview === 'function') updateJsonPreview();
        setStatus(`✅ Szene geladen: ${goal.label}`, false);
    }

    function hydrateGoal(index) {
        const fx = state.fixture;
        if (!fx || !fx.goals || !fx.goals[index]) return;
        state.activeSelection = { kind: 'goal', index };
        hydrateGoalObject(fx.goals[index], fx);
    }

    function hydrateExternalGoal(goalPayload) {
        if (!goalPayload) return;
        state.activeSelection = null;
        hydrateGoalObject(goalPayload, {
            fixture_id: goalPayload.fixture_id || 0,
            team_display_overrides: goalPayload.team_display_overrides || {},
        });
    }

    function fillLineupSlots(side, teamLineup) {
        if (!teamLineup) return;
        const formStr = teamLineup.formation || '4-2-3-1';
        setSelectValue(`f_${side}_formation`, formStr);
        if (typeof updateSquadSlots === 'function') updateSquadSlots(side, true);

        const gkEl = document.getElementById(`slot_${side}_gk`);
        if (gkEl && teamLineup.gk) gkEl.value = teamLineup.gk;

        const parts = formStr.split('-').map(Number);
        let defs = 4, mids = 5, fwds = 1;
        if (parts.length === 3) {
            defs = parts[0]; mids = parts[1]; fwds = parts[2];
        } else if (parts.length === 4) {
            defs = parts[0]; mids = parts[1] + parts[2]; fwds = parts[3];
        }
        const players = teamLineup.players || [];
        let cursor = 0;
        for (let i = 1; i <= defs; i++) {
            const el = document.getElementById(`slot_${side}_def${i}`);
            if (el && players[cursor]) el.value = players[cursor];
            cursor++;
        }
        for (let i = 1; i <= mids; i++) {
            const el = document.getElementById(`slot_${side}_mid${i}`);
            if (el && players[cursor]) el.value = players[cursor];
            cursor++;
        }
        for (let i = 1; i <= fwds; i++) {
            const el = document.getElementById(`slot_${side}_fwd${i}`);
            if (el && players[cursor]) el.value = players[cursor];
            cursor++;
        }
    }

    function hydrateLineup(side) {
        const fx = state.fixture;
        if (!fx || !fx.lineups || !fx.lineups[side]) return;
        const entry = fx.lineups[side];
        const pb = entry.playbook || {};

        state.activeSelection = { kind: 'lineup', side };
        state.activeMeta = {
            playbook_type: 'lineup',
            attacking_team: pb.home_team,
            defending_team: pb.away_team,
            gk_kit: pb.gk_kit,
            out_name: `sm_${fx.fixture_id}_lineup_${side}_${slugify(entry.team_name)}`,
            player_display_overrides: deepClone(pb.player_display_overrides || {}),
            team_display_overrides: deepClone(pb.team_display_overrides || fx.team_display_overrides || {}),
        };

        hydrateCommonTeamsAndContext(pb);
        if (pb.cast) {
            fillLineupSlots('home', pb.cast.home_team);
            fillLineupSlots('away', pb.cast.away_team);
        }
        if (typeof drawLineupCanvas === 'function') drawLineupCanvas();

        renderFixtureChips();
        renderCommentaryBox(
            `Startelf ${entry.team_name} (${entry.formation}) — ${pb.cast?.home_team?.players?.length || 10} Feldspieler + TW geladen.`,
            [],
            entry.label
        );
        renderOverridesEditor();

        if (typeof updateJsonPreview === 'function') updateJsonPreview();
        setStatus(`✅ Aufstellung geladen: ${entry.label}`, false);
    }

    function clearActiveMetadata() {
        state.activeMeta = null;
        state.activeSelection = null;
        renderFixtureChips();
        renderCommentaryBox('', [], '');
        renderOverridesEditor();
        if (typeof updateJsonPreview === 'function') updateJsonPreview();
        setStatus('Sportmonks-Metadaten gelöst (manueller Modus).', false);
    }

    /**
     * Hook aus `buildPayload()` in `api/index.html`.
     * Behält Sportmonks-Metadaten (`player_display_overrides`, `attacking_team`, `defending_team`,
     * `gk_kit`, `play_pattern`, `celebration_closeup`, `match_minute`, `score`) bei,
     * OHNE manuelle Dropdown- oder Sequencer-Änderungen des Users zu überschreiben.
     */
    function applyMetadataToPayload(payload) {
        const meta = state.activeMeta;
        if (!meta || !payload) return payload;
        if (meta.playbook_type && payload.playbook_type !== meta.playbook_type) return payload;

        if (meta.attacking_team) payload.attacking_team = meta.attacking_team;
        if (meta.defending_team) payload.defending_team = meta.defending_team;
        if (meta.gk_kit) payload.gk_kit = meta.gk_kit;
        if (meta.play_pattern) payload.play_pattern = meta.play_pattern;
        if (meta.celebration_closeup !== undefined) {
            payload.celebration_closeup = Boolean(meta.celebration_closeup);
        }
        if (meta.celebration_transition) {
            payload.celebration_transition = meta.celebration_transition;
        }
        if (meta.match_minute) payload.match_minute = meta.match_minute;
        if (meta.score) payload.score = meta.score;
        if (meta.out_name) payload.out_name = meta.out_name;
        if (meta.player_display_overrides && Object.keys(meta.player_display_overrides).length > 0) {
            payload.player_display_overrides = deepClone(meta.player_display_overrides);
        }
        if (meta.team_display_overrides && Object.keys(meta.team_display_overrides).length > 0) {
            payload.team_display_overrides = deepClone(meta.team_display_overrides);
        }
        return payload;
    }

    window.SportmonksPrefill = {
        loadFixture,
        hydrateGoal,
        hydrateExternalGoal,
        hydrateLineup,
        clearActiveMetadata,
        applyMetadataToPayload,
        getState: () => state,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', renderPanelSkeleton);
    } else {
        renderPanelSkeleton();
    }
})();
