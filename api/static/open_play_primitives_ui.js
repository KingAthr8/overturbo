/**
 * Paket J1: UI-Helfer für atomare Open-Play-Bausteine im Director-UI Sequencer.
 *
 * Kapselt:
 *  - Angreifer/Verteidiger-Umschaltung (`team_role`: "attack" | "defense") inkl. Gegner-Kaderliste
 *  - Default-Aktionen & Formularfelder für `aerial_duel`, `self_layoff`, `clearance_fail`
 *  - Synchronisation in `sequencerSteps` (1:1 zum Backend `open_play_primitives.py`)
 *  - Canvas-Visualisierung (farbliche Abgrenzung für Verteidiger + Duel/Vorlage/Querschläger)
 */
(function () {
    'use strict';

    const PRIMITIVE_TYPES = new Set(['clearance_fail', 'aerial_duel', 'self_layoff', 'lob_finish', 'gk_parry', 'gk_parry_step']);

    const PRIMITIVE_BADGES = {
        aerial_duel:    { badge: 'seq-badge-skill',  icon: '💥', title: 'Luftzweikampf (Kopfball-Duell)' },
        self_layoff:    { badge: 'seq-badge-pass',   icon: '🗣️', title: 'Selbst vorlegen (Kopf / Fuß)' },
        clearance_fail: { badge: 'seq-badge-tackle', icon: '🛡️', title: 'Klärungsversuch / Querschläger (2. Ball)' },
        lob_finish:     { badge: 'seq-badge-finish', icon: '🪶', title: 'Lupfer / Spitzeln (Lob)' },
        gk_parry:       { badge: 'seq-badge-tackle', icon: '🧤', title: 'TW-Parade (Abpraller)' },
        gk_parry_step:  { badge: 'seq-badge-tackle', icon: '🧤', title: 'TW-Parade (Abpraller)' },
    };

    function getClubIdForRole(teamRole) {
        const meta = (typeof window !== 'undefined' && window.SportmonksPrefill)
            ? (typeof window.SportmonksPrefill.getActiveMeta === 'function'
                ? window.SportmonksPrefill.getActiveMeta()
                : (typeof window.SportmonksPrefill.getState === 'function' ? window.SportmonksPrefill.getState()?.activeMeta : null))
            : null;
        const homeId = document.getElementById('global_home_team')?.value || 'werder_bremen';
        const awayId = document.getElementById('global_away_team')?.value || 'vfb_stuttgart';
        if (teamRole === 'defense') {
            return meta?.defending_team || awayId;
        }
        return meta?.attacking_team || homeId;
    }

    function getDefaultPlayerForRole(teamRole, usedSet) {
        const clubId = getClubIdForRole(teamRole);
        const roster = (typeof getClubRosterData === 'function') ? getClubRosterData(clubId) : { all: [], defenders: [] };
        const pool = (teamRole === 'defense' && roster.defenders && roster.defenders.length > 0)
            ? roster.defenders.concat(roster.all || [])
            : (roster.all || []);
        const pick = pool.find(pid => !usedSet || !usedSet.has(pid));
        return pick || pool[0] || (teamRole === 'defense' ? 'chabot' : 'fullkrug');
    }

    function buildRoleAwarePlayerOptionsHTML(selectedPlayerId, teamRole) {
        const primaryClubId = getClubIdForRole(teamRole);
        const otherClubId = getClubIdForRole(teamRole === 'defense' ? 'attack' : 'defense');
        const primaryClub = (typeof CLUBS !== 'undefined' && CLUBS[primaryClubId]) ? CLUBS[primaryClubId] : { label: primaryClubId };
        const otherClub = (typeof CLUBS !== 'undefined' && CLUBS[otherClubId]) ? CLUBS[otherClubId] : { label: otherClubId };
        const primaryRoster = (typeof getClubRosterData === 'function') ? getClubRosterData(primaryClubId) : { all: [] };
        const otherRoster = (typeof getClubRosterData === 'function') ? getClubRosterData(otherClubId) : { all: [] };
        const fmt = (pid) => (typeof formatPlayerLabel === 'function') ? formatPlayerLabel(pid) : pid;

        const roleLabel = (teamRole === 'defense') ? '🛡️ Gegner-Kader (Verteidigung)' : '⚔️ Angreifer-Kader';
        const otherLabel = (teamRole === 'defense') ? '⚔️ Heim-/Angriffs-Kader' : '🛡️ Gegner-Kader';

        let html = `<optgroup label="${roleLabel}: ${primaryClub.label || primaryClubId}">`;
        (primaryRoster.all || []).forEach(pid => {
            html += `<option value="${pid}" ${pid === selectedPlayerId ? 'selected' : ''}>${fmt(pid)}</option>`;
        });
        html += `</optgroup>`;

        if (otherClubId !== primaryClubId && (otherRoster.all || []).length > 0) {
            html += `<optgroup label="${otherLabel}: ${otherClub.label || otherClubId}">`;
            otherRoster.all.forEach(pid => {
                html += `<option value="${pid}" ${pid === selectedPlayerId ? 'selected' : ''}>${fmt(pid)}</option>`;
            });
            html += `</optgroup>`;
        }

        const allKnown = new Set([...(primaryRoster.all || []), ...(otherRoster.all || [])]);
        if (selectedPlayerId && !allKnown.has(selectedPlayerId)) {
            html = `<option value="${selectedPlayerId}" selected>${fmt(selectedPlayerId)}</option>` + html;
        }
        return html;
    }

    function buildTeamRoleSelectorHTML(trackId, track) {
        const role = (track && track.team_role === 'defense') ? 'defense' : 'attack';
        return `
            <div class="form-group" style="flex:1.1;">
                <label>⚔️ / 🛡️ Team-Rolle</label>
                <select onchange="window.OpenPlayPrimitivesUI.onTrackTeamRoleChange('${trackId}', this.value)" style="width:100%;">
                    <option value="attack" ${role === 'attack' ? 'selected' : ''}>⚔️ Angreifer (Offense)</option>
                    <option value="defense" ${role === 'defense' ? 'selected' : ''}>🛡️ Verteidiger (Gegner)</option>
                </select>
            </div>
        `;
    }

    function onTrackTeamRoleChange(trackId, newRole) {
        if (typeof playerTracks === 'undefined' || !playerTracks[trackId]) return;
        const tr = playerTracks[trackId];
        const curRole = (tr.team_role === 'defense') ? 'defense' : 'attack';
        const role = (newRole === 'defense') ? 'defense' : 'attack';
        if (curRole === role) {
            tr.team_role = role;
            return;
        }
        tr.team_role = role;
        tr.role = (role === 'defense') ? 'defender' : 'striker';
        tr.color = (role === 'defense') ? '#ff5252' : '#00e676';

        // Nur dann automatisch neuen Spieler vorschlagen, wenn der aktuelle nicht zum Ziel-Kader gehört
        const targetClubId = getClubIdForRole(role);
        const targetRoster = (typeof getClubRosterData === 'function') ? getClubRosterData(targetClubId) : { all: [] };
        const targetPool = Array.isArray(targetRoster?.all) ? targetRoster.all : [];
        if (!tr.player_id || !targetPool.includes(tr.player_id)) {
            const used = new Set(Object.entries(playerTracks).filter(([k]) => k !== trackId).map(([, v]) => v.player_id));
            const nextPid = getDefaultPlayerForRole(role, used);
            if (nextPid) {
                tr.player_id = nextPid;
                tr.label = (typeof formatPlayerLabel === 'function') ? formatPlayerLabel(nextPid) : nextPid;
            }
        }

        if (typeof syncPlayerTracksToSteps === 'function') syncPlayerTracksToSteps();
        if (typeof renderPlayerTracksUI === 'function') renderPlayerTracksUI();
        if (typeof drawOpenPlayRoute === 'function') drawOpenPlayRoute();
        if (typeof updateJsonPreview === 'function') updateJsonPreview();
    }

    function resolveReceiverRunOrSpawnPos(recTrack) {
        if (!recTrack) return null;
        const acts = recTrack.actions || [];
        for (let i = 0; i < acts.length; i++) {
            const a = acts[i];
            if (a.action_type === 'turn' || a.action_type === 'idle') continue;
            if (a.action_type === 'run' && a.target_pos) {
                return { x: a.target_pos.x, y: a.target_pos.y };
            }
            break;
        }
        return recTrack.spawn_pos ? { x: recTrack.spawn_pos.x, y: recTrack.spawn_pos.y } : null;
    }

    function createDefaultPrimitiveAction(actionType, activeTrackId, curPos, tracks) {
        const px = curPos ? curPos.x : 1200;
        const py = curPos ? curPos.y : 880;
        const trackKeys = Object.keys(tracks || {});
        const otherKeys = trackKeys.filter(k => k !== activeTrackId);

        if (actionType === 'aerial_duel') {
            const curRole = tracks?.[activeTrackId]?.team_role === 'defense' ? 'defense' : 'attack';
            const oppRole = curRole === 'defense' ? 'attack' : 'defense';
            const defTrackKey = otherKeys.find(k => (tracks[k]?.team_role || 'attack') === oppRole);
            const challengerId = defTrackKey ? tracks[defTrackKey].player_id : getDefaultPlayerForRole(oppRole);
            return {
                action_type: 'aerial_duel',
                challenger_id: challengerId,
                winner: 'actor',
                self_follow: true,
                arc_height: 90,
                view_override: 'auto',
                target_pos: { x: Math.max(480, px - 130), y: Math.max(740, py - 35) },
            };
        }

        if (actionType === 'self_layoff') {
            return {
                action_type: 'self_layoff',
                body_part: 'head',
                arc_height: 85,
                view_override: 'auto',
                target_pos: { x: Math.max(480, px - 120), y: Math.max(740, py - 30) },
            };
        }

        if (actionType === 'clearance_fail') {
            const nextKey = otherKeys[0] || '';
            const nextPos = nextKey ? resolveReceiverRunOrSpawnPos(tracks[nextKey]) : null;
            return {
                action_type: 'clearance_fail',
                body_part: 'head',
                target_actor: nextKey,
                target_sync: nextKey ? 'receiver_run' : 'free_pitch',
                arc_height: 130,
                view_override: 'auto',
                target_pos: nextPos ? { x: nextPos.x, y: nextPos.y } : { x: Math.min(2000, px + 140), y: Math.max(740, py + 25) },
            };
        }

        if (actionType === 'gk_parry' || actionType === 'gk_parry_step') {
            const nextKey = otherKeys[0] || '';
            const nextPos = nextKey ? resolveReceiverRunOrSpawnPos(tracks[nextKey]) : null;
            return {
                action_type: 'gk_parry',
                dive_side: 'auto',
                parry_height: 'auto',
                recovery_mode: 'stay_down',
                target_actor: nextKey,
                target_sync: nextKey ? 'receiver_run' : 'free_pitch',
                arc_height: 95,
                target_pos: nextPos ? { x: nextPos.x, y: nextPos.y } : { x: 1180, y: 810 },
            };
        }

        return null;
    }

    function renderPrimitiveActionFieldsHTML(trackId, idx, act, tracks, trackKeys) {
        const aType = act.action_type;
        const otherKeys = (trackKeys || []).filter(k => k !== trackId);
        const fmt = (pid) => (typeof formatPlayerLabel === 'function') ? formatPlayerLabel(pid) : pid;

        if (aType === 'aerial_duel') {
            const curRole = tracks?.[trackId]?.team_role === 'defense' ? 'defense' : 'attack';
            const oppRole = curRole === 'defense' ? 'attack' : 'defense';
            return `
                <div class="form-row" style="margin-bottom:8px">
                    <div class="form-group">
                        <label>🥊 Gegenspieler (Luftzweikampf)</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'challenger_id', this.value)">
                            ${buildRoleAwarePlayerOptionsHTML(act.challenger_id || '', oppRole)}
                        </select>
                    </div>
                    <div class="form-group">
                        <label>🏆 Duell-Gewinner</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'winner', this.value)">
                            <option value="actor" ${(!act.winner || act.winner === 'actor') ? 'selected' : ''}>✅ Aktiver Spieler gewinnt</option>
                            <option value="challenger" ${act.winner === 'challenger' ? 'selected' : ''}>🛡️ Gegenspieler gewinnt</option>
                        </select>
                    </div>
                </div>
                <div class="form-row" style="margin-bottom:8px; align-items:center;">
                    <div class="form-group checkbox-group" style="margin-bottom:0; flex:1.6;">
                        <input type="checkbox" id="op_self_follow_${trackId}_${idx}" ${act.self_follow ? 'checked' : ''}
                            onchange="updateTrackActionField('${trackId}', ${idx}, 'self_follow', this.checked)">
                        <label for="op_self_follow_${trackId}_${idx}">🏃 In eigenen Lauf vorlegen (Nachsetzen)</label>
                    </div>
                    <div class="form-group" style="flex:1;">
                        <label>Bogenhöhe (px)</label>
                        <input type="number" value="${act.arc_height || 90}" min="30" max="240" step="10"
                            onchange="updateTrackActionField('${trackId}', ${idx}, 'arc_height', parseFloat(this.value) || 90)">
                    </div>
                </div>
            `;
        }

        if (aType === 'self_layoff') {
            return `
                <div class="form-row" style="margin-bottom:8px">
                    <div class="form-group">
                        <label>Mitnahme-Körperteil</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'body_part', this.value)">
                            <option value="head" ${(!act.body_part || act.body_part === 'head') ? 'selected' : ''}>🗣️ Kopf (Header-Mitnahme)</option>
                            <option value="foot" ${act.body_part === 'foot' ? 'selected' : ''}>🦶 Fuß (Vorlegen im Lauf)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Bogenhöhe (px)</label>
                        <input type="number" value="${act.arc_height || 85}" min="15" max="200" step="10"
                            onchange="updateTrackActionField('${trackId}', ${idx}, 'arc_height', parseFloat(this.value) || 85)">
                    </div>
                </div>
            `;
        }

        if (aType === 'clearance_fail') {
            return `
                <div class="form-row" style="margin-bottom:8px">
                    <div class="form-group">
                        <label>Klärungs-Körperteil</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'body_part', this.value)">
                            <option value="head" ${(!act.body_part || act.body_part === 'head') ? 'selected' : ''}>🗣️ Kopf (Querschläger)</option>
                            <option value="foot" ${act.body_part === 'foot' ? 'selected' : ''}>🦶 Fuß (Fehlklärung)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>2. Ball / Nächster Akteur</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'target_actor', this.value)">
                            <option value="" ${!act.target_actor ? 'selected' : ''}>📍 Freier Raum (Auto)</option>
                            ${otherKeys.map(k => {
                                const tr = tracks[k];
                                const roleIco = tr.team_role === 'defense' ? '🛡️' : '⚔️';
                                const pLabel = tr.label || fmt(tr.player_id) || k;
                                return `<option value="${k}" ${act.target_actor === k ? 'selected' : ''}>${roleIco} ${pLabel}</option>`;
                            }).join('')}
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Ziel-Sync</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'target_sync', this.value)">
                            <option value="receiver_run" ${(!act.target_sync || act.target_sync === 'receiver_run' || act.target_sync === 'auto') ? 'selected' : ''}>🏃 In den Lauf</option>
                            <option value="receiver_stand" ${act.target_sync === 'receiver_stand' ? 'selected' : ''}>🧍 In den Fuß</option>
                            <option value="free_pitch" ${act.target_sync === 'free_pitch' ? 'selected' : ''}>📍 Freier Punkt</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Bogenhöhe (px)</label>
                        <input type="number" value="${act.arc_height || 130}" min="30" max="260" step="10"
                            onchange="updateTrackActionField('${trackId}', ${idx}, 'arc_height', parseFloat(this.value) || 130)">
                    </div>
                </div>
            `;
        }

        if (aType === 'gk_parry' || aType === 'gk_parry_step') {
            return `
                <div class="form-row" style="margin-bottom:8px">
                    <div class="form-group">
                        <label>🧤 Hecht-Seite</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'dive_side', this.value)">
                            <option value="auto" ${(!act.dive_side || act.dive_side === 'auto') ? 'selected' : ''}>⚡ Auto (nach Schussziel)</option>
                            <option value="left" ${act.dive_side === 'left' ? 'selected' : ''}>⬅️ Links</option>
                            <option value="right" ${act.dive_side === 'right' ? 'selected' : ''}>➡️ Rechts</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Parade-Höhe</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'parry_height', this.value)">
                            <option value="auto" ${(!act.parry_height || act.parry_height === 'auto') ? 'selected' : ''}>⚡ Auto</option>
                            <option value="low" ${act.parry_height === 'low' ? 'selected' : ''}>⬇️ Flach</option>
                            <option value="mid" ${act.parry_height === 'mid' ? 'selected' : ''}>↔️ Halbhoch</option>
                            <option value="high" ${act.parry_height === 'high' ? 'selected' : ''}>⬆️ Hoch</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>TW danach</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'recovery_mode', this.value)">
                            <option value="stay_down" ${(!act.recovery_mode || act.recovery_mode === 'stay_down') ? 'selected' : ''}>🛌 Bleibt liegen (geschlagen)</option>
                            <option value="scramble" ${act.recovery_mode === 'scramble' ? 'selected' : ''}>🏃 Nachsetzen (&gt;1.6s)</option>
                        </select>
                    </div>
                </div>
                <div class="form-row" style="margin-bottom:8px">
                    <div class="form-group">
                        <label>Abpraller -> Nächster Akteur</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'target_actor', this.value)">
                            <option value="" ${!act.target_actor ? 'selected' : ''}>📍 Freier Abprallpunkt (zieh-bar)</option>
                            ${otherKeys.map(k => {
                                const tr = tracks[k];
                                const roleIco = tr.team_role === 'defense' ? '🛡️' : '⚔️';
                                const pLabel = tr.label || fmt(tr.player_id) || k;
                                return `<option value="${k}" ${act.target_actor === k ? 'selected' : ''}>${roleIco} ${pLabel}</option>`;
                            }).join('')}
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Ziel-Sync</label>
                        <select onchange="updateTrackActionField('${trackId}', ${idx}, 'target_sync', this.value)">
                            <option value="receiver_run" ${(!act.target_sync || act.target_sync === 'receiver_run' || act.target_sync === 'auto') ? 'selected' : ''}>🏃 In den Lauf</option>
                            <option value="receiver_stand" ${act.target_sync === 'receiver_stand' ? 'selected' : ''}>🧍 In den Fuß</option>
                            <option value="free_pitch" ${act.target_sync === 'free_pitch' ? 'selected' : ''}>📍 Freier Punkt</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Abprall-Bogenhöhe (px)</label>
                        <input type="number" value="${act.arc_height || 95}" min="25" max="240" step="10"
                            onchange="updateTrackActionField('${trackId}', ${idx}, 'arc_height', parseFloat(this.value) || 95)">
                    </div>
                </div>
            `;
        }

        return '';
    }

    function syncPrimitiveActionToStep(aType, act, curK, pActor, curPos, tracks, trackKeys, actorIdMap, actorLookup, actionsMap, cursors, stepsOut) {
        const teamRole = (tracks[curK] && tracks[curK].team_role === 'defense') ? 'defense' : 'attack';
        const rawTarget = act.target_actor;
        const nextK = rawTarget ? (actorLookup[String(rawTarget).toLowerCase()] || actorLookup[rawTarget] || null) : null;
        let tPos = act.target_pos ? { x: act.target_pos.x, y: act.target_pos.y } : { x: curPos[curK].x, y: curPos[curK].y };

        function consumeReceiverRunIfSynced(recK) {
            const targetSync = String(act.target_sync || 'receiver_run').toLowerCase();
            let recStartPos = undefined;
            let recAction = act.receiver_action || 'fast_run';
            let recView = act.receiver_view || 'auto';
            if (!recK || recK === curK || !actionsMap || !cursors || !actionsMap[recK]) {
                return { targetPos: tPos, recStartPos, recAction, recView };
            }
            const recActs = actionsMap[recK] || [];
            let recIdx = cursors[recK] || 0;
            const recActor = actorIdMap[recK] || recK;
            let lastTurnView = null;

            if (targetSync === 'receiver_run' || targetSync === 'auto') {
                while (recIdx < recActs.length) {
                    const nxt = recActs[recIdx];
                    if (nxt.action_type === 'turn') {
                        const tv = nxt.view_override || 'auto';
                        if (tv && tv !== 'auto') lastTurnView = tv;
                        if (Array.isArray(stepsOut)) {
                            stepsOut.push({
                                step_type: 'turn',
                                camera_focus: nxt.camera_focus || 'auto',
                                camera_zoom: nxt.camera_zoom ?? null,
                                actor: recActor,
                                action_override: nxt.action_override || 'turn_to_run_r',
                                view_override: tv,
                                duration: nxt.duration || 0.7,
                                start_pos: { x: curPos[recK].x, y: curPos[recK].y },
                                target_pos: null,
                            });
                        }
                        cursors[recK]++;
                        recIdx++;
                    } else if (nxt.action_type === 'idle') {
                        if (Array.isArray(stepsOut)) {
                            stepsOut.push({
                                step_type: 'idle',
                                camera_focus: nxt.camera_focus || 'auto',
                                camera_zoom: nxt.camera_zoom ?? null,
                                actor: recActor,
                                duration: nxt.duration || 1.0,
                                start_pos: { x: curPos[recK].x, y: curPos[recK].y },
                                target_pos: null,
                            });
                        }
                        cursors[recK]++;
                        recIdx++;
                    } else {
                        break;
                    }
                }
                if (recIdx < recActs.length && recActs[recIdx].action_type === 'run') {
                    const runAct = recActs[recIdx];
                    recStartPos = { x: curPos[recK].x, y: curPos[recK].y };
                    recAction = runAct.action_override || 'fast_run';
                    if (runAct.view_override && runAct.view_override !== 'auto') {
                        recView = runAct.view_override;
                    } else if (lastTurnView) {
                        recView = lastTurnView;
                    }
                    const runEnd = runAct.target_pos ? { x: runAct.target_pos.x, y: runAct.target_pos.y } : recStartPos;
                    cursors[recK]++;
                    return { targetPos: runEnd, recStartPos, recAction, recView };
                }
            }
            if (targetSync === 'receiver_stand' && curPos[recK]) {
                return { targetPos: { x: curPos[recK].x, y: curPos[recK].y }, recStartPos, recAction, recView };
            }
            return { targetPos: tPos, recStartPos, recAction, recView };
        }

        if (aType === 'clearance_fail') {
            const syncRes = consumeReceiverRunIfSynced(nextK);
            tPos = syncRes.targetPos;
            return {
                step: {
                    step_type: 'clearance_fail',
                    actor: pActor,
                    team_role: teamRole,
                    secondary_actor: nextK ? actorIdMap[nextK] : undefined,
                    body_part: act.body_part || 'head',
                    arc_height: act.arc_height || 130,
                    view_override: act.view_override || 'auto',
                    receiver_start_pos: syncRes.recStartPos,
                    receiver_action: syncRes.recAction,
                    receiver_view: syncRes.recView,
                    start_pos: { x: curPos[curK].x, y: curPos[curK].y },
                    target_pos: tPos,
                },
                nextCarrier: nextK,
                newPos: tPos,
            };
        }

        if (aType === 'aerial_duel') {
            const chalRaw = act.challenger_id || act.secondary_actor || '';
            const chalK = chalRaw ? (actorLookup[String(chalRaw).toLowerCase()] || actorLookup[chalRaw]) : null;
            const chalActor = chalK ? actorIdMap[chalK] : chalRaw;
            const selfFollow = Boolean(act.self_follow);
            const syncRes = selfFollow ? { targetPos: tPos, recStartPos: undefined, recAction: 'fast_run', recView: 'auto' } : consumeReceiverRunIfSynced(nextK);
            tPos = syncRes.targetPos;
            return {
                step: {
                    step_type: 'aerial_duel',
                    actor: pActor,
                    team_role: teamRole,
                    challenger_id: chalActor || undefined,
                    secondary_actor: nextK ? actorIdMap[nextK] : (chalActor || undefined),
                    winner: act.winner || 'actor',
                    self_follow: selfFollow,
                    arc_height: act.arc_height || 90,
                    view_override: act.view_override || 'auto',
                    receiver_start_pos: syncRes.recStartPos,
                    receiver_action: syncRes.recAction,
                    receiver_view: syncRes.recView,
                    start_pos: { x: curPos[curK].x, y: curPos[curK].y },
                    target_pos: tPos,
                },
                nextCarrier: selfFollow ? curK : nextK,
                newPos: tPos,
                moveSelf: selfFollow,
            };
        }

        if (aType === 'self_layoff') {
            return {
                step: {
                    step_type: 'self_layoff',
                    actor: pActor,
                    team_role: teamRole,
                    body_part: act.body_part || 'head',
                    arc_height: act.arc_height || 85,
                    view_override: act.view_override || 'auto',
                    start_pos: { x: curPos[curK].x, y: curPos[curK].y },
                    target_pos: tPos,
                },
                nextCarrier: curK,
                newPos: tPos,
                moveSelf: true,
            };
        }

        if (aType === 'gk_parry' || aType === 'gk_parry_step') {
            const syncRes = consumeReceiverRunIfSynced(nextK);
            tPos = syncRes.targetPos;
            return {
                step: {
                    step_type: 'gk_parry',
                    actor: act.actor || 'gk',
                    team_role: 'defense',
                    secondary_actor: nextK ? actorIdMap[nextK] : undefined,
                    dive_side: act.dive_side || 'auto',
                    parry_height: act.parry_height || 'auto',
                    recovery_mode: act.recovery_mode || 'stay_down',
                    arc_height: act.arc_height || 95,
                    receiver_start_pos: syncRes.recStartPos,
                    receiver_action: syncRes.recAction,
                    receiver_view: syncRes.recView,
                    target_pos: tPos,
                },
                nextCarrier: nextK,
                newPos: tPos,
            };
        }

        return null;
    }

    function drawPrimitiveActionOnCanvas(ctx, track, act, sPos, tPos, lineWidth, isTrackActive) {
        const aType = act.action_type;
        if (!PRIMITIVE_TYPES.has(aType)) return false;

        const isDef = (track && track.team_role === 'defense');
        let strokeCol = '#ffb300';
        let label = '';
        if (aType === 'aerial_duel') {
            strokeCol = '#ffab00';
            label = act.self_follow ? '💥 Luftduell + Nachsetzen' : '💥 Luftzweikampf';
            // Dual-Ring am Kopfball-Duellpunkt
            ctx.save();
            ctx.beginPath();
            ctx.arc(sPos.x, sPos.y, 14, 0, 2 * Math.PI);
            ctx.strokeStyle = '#ffab00';
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.restore();
        } else if (aType === 'self_layoff') {
            strokeCol = '#ffd54f';
            label = (act.body_part === 'foot') ? '👟 Selbst-Vorlage' : '🗣️ Kopfball-Mitnahme';
        } else if (aType === 'clearance_fail') {
            strokeCol = isDef ? '#ff5252' : '#ff7043';
            label = (act.body_part === 'foot') ? '🛡️ Fehlklärung (Fuß)' : '🛡️ Querschläger (Kopf)';
        } else if (aType === 'gk_parry' || aType === 'gk_parry_step') {
            strokeCol = '#00e5ff';
            label = '🧤 TW-Parade (Abpraller)';
        }

        ctx.save();
        ctx.setLineDash([7, 4]);
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = lineWidth + 0.6;
        if (isTrackActive) {
            ctx.shadowColor = strokeCol;
            ctx.shadowBlur = 6;
        }
        ctx.beginPath();
        ctx.moveTo(sPos.x, sPos.y);
        // Leichte Parabelkrümmung auf dem Canvas für klare visuelle Trennung
        const midX = (sPos.x + tPos.x) / 2;
        const midY = (sPos.y + tPos.y) / 2 - 22;
        ctx.quadraticCurveTo(midX, midY, tPos.x, tPos.y);
        ctx.stroke();
        if (typeof drawArrowHead === 'function') {
            drawArrowHead(ctx, midX, midY, tPos.x, tPos.y, strokeCol, 12);
        }
        ctx.font = 'bold 10px sans-serif';
        ctx.fillStyle = '#fff';
        ctx.textAlign = 'center';
        ctx.fillText(label, midX, midY - 6);
        ctx.restore();
        return true;
    }

    window.OpenPlayPrimitivesUI = {
        PRIMITIVE_TYPES,
        PRIMITIVE_BADGES,
        buildTeamRoleSelectorHTML,
        buildRoleAwarePlayerOptionsHTML,
        onTrackTeamRoleChange,
        createDefaultPrimitiveAction,
        renderPrimitiveActionFieldsHTML,
        syncPrimitiveActionToStep,
        drawPrimitiveActionOnCanvas,
    };
})();
