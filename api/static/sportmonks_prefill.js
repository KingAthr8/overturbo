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

    function normalizePlayerIdentity(value) {
        return String(value == null ? '' : value)
            .replace(/\s*\(#?\d+\)\s*$/, '')
            .normalize('NFD')
            .replace(/[\u0300-\u036f]/g, '')
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '_')
            .replace(/^_+|_+$/g, '');
    }

    function resolveRosterPlayer(value, teamRole) {
        const rawId = String(value == null ? '' : value).trim();
        if (!rawId || typeof getClubRosterData !== 'function') {
            return { playerId: rawId, found: false, rosterAvailable: false };
        }

        const meta = state.activeMeta || {};
        const fallbackClubId = teamRole === 'defense'
            ? document.getElementById('global_away_team')?.value
            : document.getElementById('global_home_team')?.value;
        const clubId = teamRole === 'defense'
            ? (meta.defending_team || fallbackClubId)
            : (meta.attacking_team || fallbackClubId);
        const roster = getClubRosterData(clubId);
        const players = Array.isArray(roster?.all) ? roster.all : [];
        if (players.length === 0) {
            return { playerId: rawId, found: false, rosterAvailable: false };
        }

        const identity = normalizePlayerIdentity(rawId);
        const overrides = meta.player_display_overrides || {};
        const match = players.find((playerId) => {
            const override = overrides[playerId] || {};
            const aliases = [
                playerId,
                typeof formatPlayerLabel === 'function' ? formatPlayerLabel(playerId) : '',
                override.name,
            ];
            return aliases.some(alias => normalizePlayerIdentity(alias) === identity);
        });
        return {
            playerId: match || rawId,
            found: Boolean(match),
            rosterAvailable: true,
        };
    }

    function normalizeSequencerTracks(tracks) {
        const overrides = (state.activeMeta && state.activeMeta.player_display_overrides) || {};
        Object.values(tracks).forEach((track) => {
            const role = track.team_role === 'defense' ? 'defense' : 'attack';
            const hasPlayerId = Boolean(String(track.player_id || '').trim());
            const rawId = String(track.player_id || track.label || '').trim();
            const resolved = resolveRosterPlayer(rawId, role);
            track.player_id = resolved.playerId;

            const override = overrides[track.player_id] || {};
            const name = override.name
                || (typeof formatPlayerLabel === 'function'
                    ? formatPlayerLabel(track.player_id)
                    : track.player_id);
            const number = override.number;
            track.label = !hasPlayerId && track.label
                ? track.label
                : (number != null && String(number).trim() !== ''
                    ? `${name} (#${number})`
                    : name);
        });
        return tracks;
    }

    function getMissingRosterWarnings(goal, playbook) {
        const event = goal.event_payload || {};
        const cast = playbook.cast || {};
        const actors = [
            {
                role: 'Torschütze',
                value: cast.shooter || cast.striker || cast.attacker
                    || event.shooter_id || goal.scorer_id || goal.scorer_name,
            },
            {
                role: 'Vorlagengeber',
                value: cast.passer || event.passer_id || goal.assist_id || goal.assist_name,
            },
        ];
        const warnings = [];
        const seen = new Set();
        actors.forEach(({ role, value }) => {
            if (!value) return;
            const resolved = resolveRosterPlayer(value, 'attack');
            const identity = normalizePlayerIdentity(value);
            if ((resolved.rosterAvailable && resolved.found) || seen.has(identity)) return;
            seen.add(identity);
            const meta = state.activeMeta || {};
            const clubId = meta.attacking_team
                || document.getElementById('global_attacking_team')?.value
                || document.getElementById('global_home_team')?.value
                || 'Angriffsteam';
            const clubName = (typeof CLUBS !== 'undefined' && CLUBS[clubId]?.label) || clubId;
            warnings.push(resolved.rosterAvailable
                ? `${role} „${String(value)}“ fehlt im geladenen Kader von ${clubName}; es wurde kein Ersatzspieler ausgewählt.`
                : `${role} „${String(value)}“ konnte nicht gegen den Kader von ${clubName} geprüft werden; die Spieler-ID bleibt unverändert.`
            );
        });
        return warnings;
    }

    function mapViewOption(viewId, goalSide, replayMode) {
        const rawView = String(viewId || '').trim().toLowerCase();
        const rawReplay = String(replayMode || '').trim().toLowerCase();
        const candidates = [rawView, rawReplay];
        for (const cand of candidates) {
            if (!cand) continue;
            if (cand === 'side_to_front_replay') return 'side_to_front_replay';
            if (cand === 'front_to_closeup_to_goal_replay') return 'front_to_closeup_to_goal_replay';
            if (cand === 'front_to_side_celeb' || cand === 'front_to_closeup_celeb') return 'front_to_side_celeb';
            if (cand === 'goal_review') return 'goal_review';
        }
        const raw = rawView || 'front_view';
        if (raw.includes('side')) return 'side_view';
        return 'front_view';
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
            <div id="sm_ingest_warnings_box" style="display:none; padding:8px; margin-bottom:8px; border-radius:6px; background:rgba(245,158,11,0.14); border:1px solid #f59e0b; border-left:3px solid #f59e0b; font-size:11px; line-height:1.4; color:#fde68a;"></div>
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

    function renderIngestWarnings(warnings) {
        const box = document.getElementById('sm_ingest_warnings_box');
        if (!box) return;
        const list = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
        if (list.length === 0) {
            box.style.display = 'none';
            box.innerHTML = '';
            return;
        }
        const itemsHtml = list.map(w => `<div style="margin-top:3px;">• ${escapeHtml(String(w))}</div>`).join('');
        box.style.display = 'block';
        box.innerHTML = `
            <div style="font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:#fbbf24; font-weight:700; margin-bottom:2px;">
                ⚠️ Ingest-Warnungen (${list.length})
            </div>
            ${itemsHtml}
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

    function hydrateCommonTeamsAndContext(pb, options) {
        const forceReset = Boolean(options && options.forceResetOverrides);
        if (pb.home_team) setSelectValue('global_home_team', pb.home_team);
        if (pb.away_team) setSelectValue('global_away_team', pb.away_team);
        if (pb.attacking_team) {
            setSelectValue('global_attacking_team', pb.attacking_team);
            setSelectValue('f_attacking_team', pb.attacking_team);
            if (typeof window.setAttackingTeam === 'function') {
                window.setAttackingTeam(pb.attacking_team);
            }
        }
        if (typeof populateGlobalKits === 'function') {
            populateGlobalKits('home', pb.home_kit || 'home', pb.home_gk_kit || 'gk_home');
            populateGlobalKits('away', pb.away_kit || 'home', pb.away_gk_kit || 'gk_home');
        }

        const pbTypeSel = document.getElementById('playbookType');
        if (pbTypeSel && pb.playbook_type) {
            pbTypeSel.value = pb.playbook_type;
            if (typeof renderForm === 'function') renderForm({ skipViewChange: true });
        }

        // View, Aspect & Crowd
        if (pb.aspect_ratio) setSelectValue('c_aspect', pb.aspect_ratio);
        if (pb.ambient_crowd) setSelectValue('f_ambient_crowd', pb.ambient_crowd);
        const viewOpt = mapViewOption(pb.view, pb.goal_side, pb.replay_mode);
        const viewSel = document.getElementById('c_view');
        if (viewSel && Array.from(viewSel.options).some(o => o.value === viewOpt)) {
            if (typeof isViewManuallyChanged !== 'undefined') isViewManuallyChanged = true;
            viewSel.value = viewOpt;
            if (typeof syncQuickSwitchBar === 'function') syncQuickSwitchBar(viewOpt);
            if (typeof onViewChange === 'function') onViewChange({ skipReproject: true });
        }

        // Match Context & Celebration Optionen
        const mc = pb.match_context || {};
        const mcHome = document.getElementById('mc_home_team');
        const mcAway = document.getElementById('mc_away_team');
        const mcHS = document.getElementById('mc_home_score');
        const mcAS = document.getElementById('mc_away_score');
        const mcTime = document.getElementById('mc_time');
        if (mcHome) {
            mcHome.value = mc.home_team || pb.home_team || '';
            mcHome.dataset.manual = '1';
        }
        if (mcAway) {
            mcAway.value = mc.away_team || pb.away_team || '';
            mcAway.dataset.manual = '1';
        }
        if (mcHS && mc.home_score != null) mcHS.value = String(mc.home_score);
        if (mcAS && mc.away_score != null) mcAS.value = String(mc.away_score);
        if (mcTime && (mc.time_str || pb.match_minute != null)) {
            let timeStr = mc.time_str != null ? String(mc.time_str) : String(pb.match_minute || '').trim();
            if (timeStr && !timeStr.includes(':') && !timeStr.includes("'")) {
                timeStr = `${timeStr}:00`;
            }
            if (timeStr) mcTime.value = timeStr;
        }
        if (pb.broadcast_overlay_style) setSelectValue('f_broadcast_overlay_style', pb.broadcast_overlay_style);
        const brandTagEl = document.getElementById('f_creator_brand_tag');
        if (brandTagEl && pb.creator_brand_tag) brandTagEl.value = pb.creator_brand_tag;
        const comVolEl = document.getElementById('f_commentary_vol');
        if (comVolEl && pb.commentary_volume != null) {
            comVolEl.value = String(pb.commentary_volume);
            const comVolVal = document.getElementById('commentary_vol_val');
            if (comVolVal) comVolVal.textContent = Number(pb.commentary_volume).toFixed(2);
        }
        const celCloseEl = document.getElementById('f_celebration_closeup');
        if (celCloseEl && pb.celebration_closeup !== undefined) {
            celCloseEl.checked = Boolean(pb.celebration_closeup);
        }
        if (typeof window !== 'undefined' && pb.celebration_closeup !== undefined) {
            window._hydratedCelebrationCloseup = Boolean(pb.celebration_closeup);
        }
        if (pb.celebration_transition) {
            if (document.getElementById('f_celebration_transition')) {
                setSelectValue('f_celebration_transition', pb.celebration_transition);
            }
            if (typeof window !== 'undefined') {
                window._hydratedCelebrationTransition = String(pb.celebration_transition);
            }
        }
        const defModelEl = document.getElementById('f_defense_behavior_model');
        if (defModelEl) {
            if (forceReset && defModelEl.dataset) {
                delete defModelEl.dataset.userEdited;
            }
            if (!defModelEl.dataset?.userEdited) {
                const pbTypeLow = String(pb.playbook_type || '').toLowerCase();
                const isSetPiece = pbTypeLow === 'corner' || pbTypeLow === 'freekick' || pbTypeLow === 'free_kick';
                const pattern = String(pb.play_pattern || '').toLowerCase();
                const isCounter = pattern.includes('counter') || (Array.isArray(pb.steps) && pb.steps.some(s => s && s.step_type === 'tackle'));
                const suggested = pb.defense_behavior_model || (isSetPiece ? 'corner_box_defense' : (isCounter ? 'high_press_recovery' : 'compact_back4'));
                setSelectValue('f_defense_behavior_model', suggested);
                if (typeof window !== 'undefined' && typeof window.updateDefenseBehaviorHint === 'function') {
                    window.updateDefenseBehaviorHint(suggested);
                }
            }
        }
    }

    function hydrateStudioDefenderMatchups(goal, pb) {
        const matchups = Array.isArray(pb.defender_matchups) ? pb.defender_matchups : [];
        const ov = goal.director_overrides || pb.director_overrides || {};
        const rd = goal.resolved_defaults || {};
        const defLineup = Array.isArray(goal.defending_lineup) ? goal.defending_lineup : [];

        const isPlaceholderDef = (val) => {
            if (typeof window !== 'undefined' && typeof window.isInternalPlaceholderPlayerId === 'function') {
                return window.isInternalPlaceholderPlayerId(val);
            }
            const low = String(val || '').trim().toLowerCase();
            return !low || low === 'ghost_player' || low === 'none' || low === 'null' || low.startsWith('ghost') || low.startsWith('dummy');
        };
        const rawPrimaryId = (matchups[0] && matchups[0].defender_id) || ov.defender_id || '';
        const primaryId = isPlaceholderDef(rawPrimaryId) ? '' : String(rawPrimaryId).trim();
        const primaryMode = (matchups[0] && matchups[0].mode) || ov.defender_mode || 'auto';
        const rawSecId = (matchups[1] && matchups[1].defender_id) || ov.secondary_defender_id || '';
        const secId = isPlaceholderDef(rawSecId) ? '' : String(rawSecId).trim();
        const secMode = (matchups[1] && matchups[1].mode) || ov.secondary_defender_mode || 'auto';
        const cleanDefLineup = defLineup.filter(entry => {
            const pid = typeof entry === 'string' ? entry : String(entry?.player_id || entry?.id || '');
            return !isPlaceholderDef(pid);
        });

        if (typeof window !== 'undefined' && typeof window.populateMatchupDefenderSelects === 'function') {
            window.populateMatchupDefenderSelects(cleanDefLineup, {
                primaryId,
                secId,
                emptyLabel1: rd.defender_label ? `${rd.defender_label} · Auto` : 'Auto (Kader)',
                emptyLabel2: 'Keiner / Auto',
            });
        } else {
            const populateDefSelect = (elId, selectedVal, emptyLabel) => {
                const el = document.getElementById(elId);
                if (!el) return;
                if (el.tagName === 'SELECT') {
                    const opts = [`<option value="">${escapeHtml(emptyLabel)}</option>`];
                    const seen = new Set();
                    cleanDefLineup.forEach(entry => {
                        const pid = typeof entry === 'string' ? entry : String(entry?.player_id || entry?.id || '');
                        const lbl = typeof entry === 'string' ? entry : String(entry?.label || entry?.name || pid);
                        if (pid && !isPlaceholderDef(pid) && !seen.has(pid)) {
                            seen.add(pid);
                            opts.push(`<option value="${escapeHtml(pid)}">${escapeHtml(lbl)}</option>`);
                        }
                    });
                    if (selectedVal && !isPlaceholderDef(selectedVal) && !seen.has(selectedVal)) {
                        opts.push(`<option value="${escapeHtml(selectedVal)}">${escapeHtml(selectedVal)}</option>`);
                    }
                    el.innerHTML = opts.join('');
                }
                el.value = selectedVal || '';
            };

            populateDefSelect(
                'f_matchup_defender_id',
                primaryId,
                rd.defender_label ? `${rd.defender_label} · Auto` : 'Auto (Kader)'
            );
            populateDefSelect('f_matchup_sec_defender_id', secId, 'Keiner / Auto');
        }
        setSelectValue('f_matchup_defender_mode', primaryMode || 'auto');
        setSelectValue('f_matchup_sec_defender_mode', secMode || 'auto');
        if (typeof window !== 'undefined' && typeof window.refreshMatchupAnchorSelects === 'function') {
            window.refreshMatchupAnchorSelects([matchups[0] || {}, matchups[1] || {}]);
        }

        if (typeof window !== 'undefined' && typeof window.updateMatchupSummary === 'function') {
            window.updateMatchupSummary();
            const summaryEl = document.getElementById('studio_defender_matchup_summary');
            if (summaryEl && !primaryId && (!primaryMode || primaryMode === 'auto') && !secId && (!secMode || secMode === 'auto') && rd.defender_label) {
                summaryEl.textContent = `Vorschlag: ${rd.defender_label} · Auto`;
            }
        } else {
            const summaryEl = document.getElementById('studio_defender_matchup_summary');
            if (summaryEl) {
                if (primaryId || (primaryMode && primaryMode !== 'auto')) {
                    summaryEl.textContent = `Aktiv: ${primaryId || rd.defender_label || 'Auto'} (${primaryMode || 'auto'})` + (secId ? ` · + ${secId} (${secMode || 'auto'})` : '');
                } else {
                    summaryEl.textContent = rd.defender_label ? `Vorschlag: ${rd.defender_label} · Auto` : 'Keine manuelle 1v1-Zuordnung';
                }
            }
        }
    }

    function hydrateGoalObject(goal, fixtureMeta, options) {
        if (!goal) return;
        const forceReset = Boolean(options && options.forceResetOverrides);
        if (typeof playerTracks !== 'undefined') {
            playerTracks = {};
            activePlayerTrackId = null;
        }
        if (typeof sequencerSteps !== 'undefined') sequencerSteps = [];
        if (typeof activeSequencerAnchor !== 'undefined') activeSequencerAnchor = null;
        if (typeof ballSpawn !== 'undefined') ballSpawn = null;
        if (typeof sequencerPreflightWarnings !== 'undefined') sequencerPreflightWarnings = [];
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
            commentary_note: pb.commentary_note || goal.commentary_note || (pb.match_context && pb.match_context.commentary_note) || '',
            commentary_energy: pb.commentary_energy || goal.commentary_energy || (pb.match_context && pb.match_context.commentary_energy) || null,
            player_display_overrides: deepClone(pb.player_display_overrides || goal.player_display_overrides || {}),
            team_display_overrides: deepClone(pb.team_display_overrides || goal.team_display_overrides || fx.team_display_overrides || {}),
        };

        hydrateCommonTeamsAndContext(pb, options);
        hydrateStudioDefenderMatchups(goal, pb);
        if (forceReset) {
            const readerStatusEl = document.getElementById('timelineReaderStatus');
            if (readerStatusEl) {
                readerStatusEl.textContent = goal.label
                    ? `✅ Watcher-Szene übernommen: ${goal.label}`
                    : '';
            }
        }
        const noteEl = document.getElementById('f_commentary_note');
        if (noteEl) noteEl.value = state.activeMeta.commentary_note;
        const energyEl = document.getElementById('f_commentary_energy');
        if (energyEl) {
            const energy = state.activeMeta.commentary_energy || 'auto';
            if (!Array.from(energyEl.options).some(option => option.value === energy)) {
                energyEl.add(new Option(energy, energy));
            }
            energyEl.value = energy;
        }

        if (pbType === 'penalty') {
            const penTraj = pb.shot_style === 'panenka' ? 'panenka' : (pb.ball_trajectory || 'power');
            setSelectValue('f_trajectory', penTraj);
            setSelectValue('f_target', pb.target || 'goal_right_down');
            setSelectValue('f_shooter_foot', pb.shooter_foot || 'auto');
            const caPen = goal.canvas_anchors || {};
            if (pb.has_followup) {
                setSelectValue('f_outcome', 'block');
                if (typeof onOutcomeChange === 'function') onOutcomeChange();
                setSelectValue('f_block_direction', pb.block_direction || 'ins_feld');
                if (typeof onBlockDirectionChange === 'function') onBlockDirectionChange();
                const penFuCheck = document.getElementById('f_has_followup');
                if (penFuCheck) penFuCheck.checked = true;
                if (typeof onHasFollowupChange === 'function') onHasFollowupChange();
                setSelectValue('f_followup_actor', pb.followup_actor || 'shooter');
                if (typeof onFollowupActorChange === 'function') onFollowupActorChange();
                if (pb.followup_player) setPlayerDropdownValue('p_followup_player', pb.followup_player);
                setSelectValue('f_followup_action', pb.followup_action || 'volley');
                if (typeof onFollowupActionChange === 'function') onFollowupActionChange();
                setSelectValue('f_followup_target', pb.followup_target || 'goal_right_corner');
                if (typeof penaltyReboundAnchor !== 'undefined') {
                    penaltyReboundAnchor = caPen.rebound_anchor ? deepClone(caPen.rebound_anchor) : null;
                }
            } else {
                setSelectValue('f_outcome', pb.is_goal === false ? (pb.gk_behavior || 'block') : 'goal');
                if (typeof onOutcomeChange === 'function') onOutcomeChange();
                setSelectValue('f_gk_dive', pb.gk_dive || 'auto');
                const penFuCheck = document.getElementById('f_has_followup');
                if (penFuCheck) penFuCheck.checked = false;
                if (typeof penaltyReboundAnchor !== 'undefined') penaltyReboundAnchor = null;
            }
            if (typeof _updatePenaltyReboundAnchorUI === 'function') _updatePenaltyReboundAnchorUI();
            if (pb.cast) {
                setPlayerDropdownValue('p_shooter', pb.cast.shooter);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
            }
            if (typeof drawPenaltyOverlay === 'function') drawPenaltyOverlay();
        } else if (pbType === 'corner') {
            setSelectValue('f_corner_delivery_type', pb.delivery_type || 'cross');
            const shortVar = pb.short_variant || pb.short_action || 'short_cross';
            setSelectValue('f_corner_short_action', shortVar);
            if (typeof _updateCornerModeUI === 'function') {
                _updateCornerModeUI();
            } else if (typeof onCornerDeliveryTypeChange === 'function') {
                onCornerDeliveryTypeChange();
            }
            setSelectValue('f_corner_side', pb.corner_side || 'left');
            if (typeof onCornerSideChange === 'function') onCornerSideChange();
            setSelectValue('f_finish_type', pb.finish_type || 'header');
            if (typeof onCornerFinishTypeChange === 'function') onCornerFinishTypeChange();
            setSelectValue('f_kicker_foot', pb.kicker_foot || 'auto');
            setSelectValue('f_striker_foot', pb.striker_foot || 'right');
            setSelectValue('f_target', pb.target || 'goal_right_down');
            const cornerGkBeh = (pb.gk_behavior === 'stay_on_line' || pb.gk_behavior === 'claim_cross')
                ? pb.gk_behavior
                : 'stay_on_line';
            setSelectValue('f_corner_gk_behavior', cornerGkBeh);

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
                const srecId = pb.short_receiver || pb.cast.short_receiver;
                if (srecId) setPlayerDropdownValue('p_short_receiver', srecId);
                const kEl = document.getElementById('p_kicker');
                const sEl = document.getElementById('p_striker');
                if (kEl && sEl && kEl.value && kEl.value === sEl.value && kEl.value !== '__custom__') {
                    const altOpt = Array.from(kEl.options).find(o => o.value && o.value !== '__custom__' && o.value !== sEl.value);
                    if (altOpt) kEl.value = altOpt.value;
                }
            } else if (pb.short_receiver) {
                setPlayerDropdownValue('p_short_receiver', pb.short_receiver);
            }

            const ca = goal.canvas_anchors || {};
            if (typeof cornerAnchors !== 'undefined' && cornerAnchors) {
                cornerAnchors.short_anchor = ca.short_anchor ? deepClone(ca.short_anchor) : null;
                cornerAnchors.shortPresetKey = null;
                if (ca.corner_anchor_target) {
                    cornerAnchors.target = deepClone(ca.corner_anchor_target);
                    cornerAnchors.presetKey = null;
                }
            }
            if (typeof cornerReboundAnchor !== 'undefined') {
                cornerReboundAnchor = ca.rebound_anchor ? deepClone(ca.rebound_anchor) : null;
            }
            if (typeof _updateCornerReboundAnchorUI === 'function') _updateCornerReboundAnchorUI();
            if (typeof _updateCornerAnchorUI === 'function') _updateCornerAnchorUI();
            if (typeof _updateCornerShortAnchorUI === 'function') _updateCornerShortAnchorUI();
            if (typeof drawCornerRoute === 'function') drawCornerRoute();
        } else if (pbType === 'freekick') {
            const fkDelivery = pb.delivery_type || 'direct_shot';
            setSelectValue('f_delivery_type', fkDelivery);
            if (typeof onFreekickDeliveryChange === 'function') onFreekickDeliveryChange();
            if (pb.layoff_direction) setSelectValue('f_layoff_direction', pb.layoff_direction);
            if (pb.layoff_offset_x != null) setSelectValue('f_layoff_offset_x', String(pb.layoff_offset_x));
            if (pb.layoff_offset_y != null) setSelectValue('f_layoff_offset_y', String(pb.layoff_offset_y));
            setSelectValue('f_trajectory', pb.ball_trajectory || 'curveshoot');
            if (pb.finish_type) {
                setSelectValue('f_finish_type', pb.finish_type);
                if (typeof onFreekickFinishTypeChange === 'function') onFreekickFinishTypeChange();
            }
            if (pb.striker_foot) setSelectValue('f_striker_foot', pb.striker_foot);
            setSelectValue('f_shooter_foot', pb.shooter_foot || 'auto');
            const wallJumpEl = document.getElementById('f_wall_jump');
            if (wallJumpEl && pb.wall_jump != null) {
                wallJumpEl.checked = Boolean(pb.wall_jump);
            }

            const fkOutVal = pb.is_goal === false ? (pb.gk_behavior || 'block') : 'goal';
            if (fkDelivery === 'cross') {
                setSelectValue('f_cross_target', pb.target || 'goal_right_corner');
                setSelectValue('f_target', pb.target || 'goal_right_corner');
                if (pb.has_followup) {
                    setSelectValue('f_cross_outcome', 'block');
                    if (typeof onFreekickCrossOutcomeChange === 'function') onFreekickCrossOutcomeChange();
                    setSelectValue('f_fk_cross_block_direction', pb.block_direction || 'ins_feld');
                    if (typeof onFreekickCrossBlockDirectionChange === 'function') onFreekickCrossBlockDirectionChange();
                    const fkCrossFu = document.getElementById('f_fk_cross_has_followup');
                    if (fkCrossFu) fkCrossFu.checked = true;
                    if (typeof onFreekickCrossHasFollowupChange === 'function') onFreekickCrossHasFollowupChange();
                    setSelectValue('f_fk_cross_followup_actor', pb.followup_actor || 'striker');
                    if (typeof onFreekickCrossFollowupActorChange === 'function') onFreekickCrossFollowupActorChange();
                    if (pb.followup_player) setPlayerDropdownValue('p_fk_cross_followup_player', pb.followup_player);
                    setSelectValue('f_fk_cross_followup_action', pb.followup_action || 'volley');
                    if (typeof onFreekickCrossFollowupActionChange === 'function') onFreekickCrossFollowupActionChange();
                    setSelectValue('f_fk_cross_followup_target', pb.followup_target || 'goal_right_corner');
                } else {
                    setSelectValue('f_cross_outcome', fkOutVal);
                    if (typeof onFreekickCrossOutcomeChange === 'function') onFreekickCrossOutcomeChange();
                    const fkCrossFu = document.getElementById('f_fk_cross_has_followup');
                    if (fkCrossFu) fkCrossFu.checked = false;
                }
            } else {
                setSelectValue('f_target', pb.target || 'goal_right_corner');
                if (pb.has_followup) {
                    setSelectValue('f_outcome', 'block');
                    if (typeof onFreekickOutcomeChange === 'function') onFreekickOutcomeChange();
                    setSelectValue('f_fk_block_direction', pb.block_direction || 'ins_feld');
                    if (typeof onFreekickBlockDirectionChange === 'function') onFreekickBlockDirectionChange();
                    const fkFu = document.getElementById('f_fk_has_followup');
                    if (fkFu) fkFu.checked = true;
                    if (typeof onFreekickHasFollowupChange === 'function') onFreekickHasFollowupChange();
                    setSelectValue('f_fk_followup_actor', pb.followup_actor || 'attacker');
                    if (typeof onFreekickFollowupActorChange === 'function') onFreekickFollowupActorChange();
                    if (pb.followup_player) setPlayerDropdownValue('p_fk_followup_player', pb.followup_player);
                    setSelectValue('f_fk_followup_action', pb.followup_action || 'volley');
                    if (typeof onFreekickFollowupActionChange === 'function') onFreekickFollowupActionChange();
                    setSelectValue('f_fk_followup_target', pb.followup_target || 'goal_right_corner');
                } else {
                    setSelectValue('f_outcome', fkOutVal);
                    if (typeof onFreekickOutcomeChange === 'function') onFreekickOutcomeChange();
                    const fkFu = document.getElementById('f_fk_has_followup');
                    if (fkFu) fkFu.checked = false;
                }
            }

            if (pb.cast) {
                setPlayerDropdownValue('p_shooter', pb.cast.shooter);
                setPlayerDropdownValue('p_gk', pb.cast.gk);
                if (pb.cast.passer) setPlayerDropdownValue('p_fk_passer', pb.cast.passer);
                if (pb.cast.striker) setPlayerDropdownValue('p_striker', pb.cast.striker);
            }

            const caFk = goal.canvas_anchors || {};
            if (typeof currentClickX !== 'undefined') {
                if (caFk.spot_pos && caFk.spot_pos.x != null && caFk.spot_pos.y != null) {
                    currentClickX = Number(caFk.spot_pos.x);
                    currentClickY = Number(caFk.spot_pos.y);
                } else if (pb.click_x != null && pb.click_y != null) {
                    currentClickX = Number(pb.click_x);
                    currentClickY = Number(pb.click_y);
                }
            }
            if (typeof freekickCrossAnchors !== 'undefined' && freekickCrossAnchors) {
                freekickCrossAnchors.target = caFk.cross_target ? deepClone(caFk.cross_target) : null;
            }
            if (typeof freekickReboundAnchor !== 'undefined') {
                freekickReboundAnchor = caFk.rebound_anchor ? deepClone(caFk.rebound_anchor) : null;
            }
            if (typeof _updateFreekickCrossAnchorUI === 'function') _updateFreekickCrossAnchorUI();
            if (typeof _updateFreekickReboundAnchorUI === 'function') _updateFreekickReboundAnchorUI();
            if (typeof _updateFreekickPositionUI === 'function') _updateFreekickPositionUI();
            if (typeof drawMarker === 'function') drawMarker(currentClickX, currentClickY);
        } else if (pbType === 'open_play') {
            const caOpenPlay = goal.canvas_anchors || {};
            if (typeof ballSpawn !== 'undefined') {
                const hydratedBallSpawn = pb.ball_spawn || caOpenPlay.ball_spawn || null;
                ballSpawn = hydratedBallSpawn ? deepClone(hydratedBallSpawn) : null;
            }
            if (typeof sequencerPreflightWarnings !== 'undefined') {
                sequencerPreflightWarnings = Array.isArray(caOpenPlay.preflight_warnings)
                    ? caOpenPlay.preflight_warnings.slice()
                    : [];
            }
            // Alle aktiven 1-Klick-Template-Markierungen (z.B. 'Doppelpass & Flanke') zurücksetzen,
            // damit kein Demo-Preset (Aouchiche / Adamu) die echte Tor-Szene überschreibt!
            document.querySelectorAll('.btn-seq-tpl').forEach(btn => {
                btn.classList.remove('active');
                btn.style.borderColor = '';
                btn.style.color = '';
                btn.style.fontWeight = '';
                btn.style.background = '';
            });
            if (typeof window.activePlaymakerPreset !== 'undefined') {
                window.activePlaymakerPreset = null;
            }

            const useEightWayEl = document.getElementById('f_use_eight_way');
            if (useEightWayEl && pb.use_eight_way !== undefined) {
                useEightWayEl.checked = Boolean(pb.use_eight_way);
            }
            let tracks = deepClone(goal.sequencer_tracks || {});
            let trackKeys = Object.keys(tracks);
            // Fallback: falls sequencer_tracks fehlen, Spuren deterministisch aus pb.steps + pb.cast bauen
            if (trackKeys.length === 0 && Array.isArray(pb.steps) && pb.steps.length > 0) {
                const actorMap = {};
                const screenPoint = (pos, fallback) => (
                    pos && Number.isFinite(pos.x) && Number.isFinite(pos.y) ? { x: pos.x, y: pos.y } : fallback
                );
                let tIdx = 0;
                pb.steps.forEach((st) => {
                    const aid = String(st.actor || '').trim();
                    if (!aid || aid === 'gk') return;
                    if (!actorMap[aid]) {
                        tIdx += 1;
                        const k = `p${tIdx}`;
                        actorMap[aid] = k;
                        tracks[k] = {
                            id: k,
                            player_id: aid,
                            label: aid,
                            team_role: 'attack',
                            spawn_pos: screenPoint(st.start_pos, { x: 1180 + (tIdx - 1) * 160, y: 920 }),
                            actions: [],
                        };
                    }
                    tracks[actorMap[aid]].actions.push({
                        action_type: st.step_type || 'carry',
                        camera_focus: st.camera_focus || 'auto',
                        camera_zoom: st.camera_zoom ?? null,
                        secondary_actor: st.step_type === 'tackle' ? (st.secondary_actor || null) : null,
                        tackle_style: st.tackle_style || 'stand',
                        victim_behavior: st.victim_behavior || 'ground_freeze',
                        target_pos: screenPoint(st.target_pos, { x: 1280, y: 840 }),
                        finish_type: st.finish_type || 'finesse',
                        finish_target: st.finish_target || pb.target || 'goal_right_down',
                        outcome: st.outcome || 'goal',
                        pass_style: st.pass_style || 'flat',
                        pass_target: st.secondary_actor ? (actorMap[st.secondary_actor] || null) : null,
                    });
                });
                trackKeys = Object.keys(tracks);
            }
            trackKeys.forEach(k => {
                if (tracks[k]) {
                    tracks[k].team_role = (tracks[k].team_role === 'defense') ? 'defense' : 'attack';
                }
            });
            tracks = normalizeSequencerTracks(tracks);
            trackKeys = Object.keys(tracks);
            if (typeof playerTracks !== 'undefined') {
                playerTracks = tracks;
                activePlayerTrackId = trackKeys.length > 0 ? trackKeys[0] : null;
            }
            if (typeof switchOpenPlayMode === 'function') {
                switchOpenPlayMode('sequencer', { suppressDefaultTemplate: true });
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

        const ingestWarnings = Array.isArray(goal.ingest_warnings)
            ? goal.ingest_warnings.slice()
            : (Array.isArray(pb.ingest_warnings) ? pb.ingest_warnings.slice() : []);
        ingestWarnings.push(...getMissingRosterWarnings(goal, pb));
        renderFixtureChips();
        renderCommentaryBox(goal.commentary, goal.pre_context_comments, goal.label);
        renderIngestWarnings(ingestWarnings);
        renderOverridesEditor();

        if (typeof updateJsonPreview === 'function') updateJsonPreview();
        if (ingestWarnings.length > 0) {
            setStatus(`⚠️ Szene geladen (${ingestWarnings.length} Ingest-Hinweis): ${goal.label}`, true);
        } else {
            setStatus(`✅ Szene geladen: ${goal.label}`, false);
        }
    }

    function hydrateGoal(index) {
        const fx = state.fixture;
        if (!fx || !fx.goals || !fx.goals[index]) return;
        state.activeSelection = { kind: 'goal', index };
        hydrateGoalObject(fx.goals[index], fx);
    }

    function hydrateExternalGoal(goalPayload, options) {
        if (!goalPayload) return;
        state.activeSelection = null;
        hydrateGoalObject(goalPayload, {
            fixture_id: goalPayload.fixture_id || 0,
            team_display_overrides: goalPayload.team_display_overrides || {},
        }, options);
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
        renderIngestWarnings([]);
        renderOverridesEditor();
        if (typeof updateJsonPreview === 'function') updateJsonPreview();
        setStatus('Sportmonks-Metadaten gelöst (manueller Modus).', false);
    }

    /**
     * Hook aus `buildPayload()` in `api/index.html`.
     * Behält Sportmonks-Metadaten (`player_display_overrides`, `attacking_team`, `defending_team`,
     * `gk_kit`, `play_pattern`, `celebration_closeup`, `match_minute`, `score` und Kommentar-Regie) bei,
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
        getActiveMeta: () => state.activeMeta,
        getState: () => state,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', renderPanelSkeleton);
    } else {
        renderPanelSkeleton();
    }
})();
