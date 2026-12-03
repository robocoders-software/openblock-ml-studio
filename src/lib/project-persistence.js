/* ── ML Project Persistence (.ob format) ────────────────────────────
   All ML assets live on disk under:
     <userData>/ml-projects/<projectId>/

   The main process reads/writes that directory directly.
   The .ob ZIP is produced by bundling that directory (will-download
   hook or explicit save dialog); opening an .ob extracts it back.

   Flow:
     • Any ML write (add image, record audio, train) goes to FS in real-time.
     • saveXxxProject({showDialog:false}) — just refreshes project.json and
       tells main which project is active for the next blocks save.
     • saveXxxProject({showDialog:true})  — shows a Save As dialog; main bundles
       the entire ML directory into the chosen .ob file.
     • loadXxxProject(projectId)  — tells main to extract ml/ from the CLI-opened
       .ob file into <userData>/ml-projects/<projectId>/; returns project.json.
   ─────────────────────────────────────────────────────────────── */

import {fsWriteFile, loadProjectImagesFromFS, loadProjectAudioFromFS} from './ml-fs.js';
import {
    loadImageClassifier, getMobileNet,
    loadSoundClassifier, startListening, stopListening,
    loadTextClassifier, classifyText,
    setActiveModel
} from './ml-engine.js';

const getIpc = () => {
    try { return window.require('electron').ipcRenderer; } catch (_) { return null; }
};

/* ── Label safety net ──────────────────────────────────────────────
   A defect somewhere in the rename/refresh path can leave a label as the same
   unit string repeated many times (e.g. "PositivePositivePositive…"). Collapse any
   label that is a unit repeated ≥3 times back to the unit, so corruption can never be
   persisted or shown. ≥3 repetitions of a multi-char unit is virtually never a real
   class name, so this is safe (a deliberate "byebye" — 2× — is left untouched). */
const collapseRepeats = s => {
    if (typeof s !== 'string' || s.length < 3) return s;
    for (let p = 1; p <= Math.floor(s.length / 3); p++) {
        if (s.length % p !== 0) continue;
        const unit  = s.slice(0, p);
        const times = s.length / p;
        if (times >= 3 && unit.repeat(times) === s) return unit;
    }
    return s;
};
const sanitizeLabels = labels => (Array.isArray(labels) ? labels.map(collapseRepeats) : labels);

export {collapseRepeats, sanitizeLabels};

/* ═══════════════════════════════════════════════════════════════
   IMAGE CLASSIFIER
═══════════════════════════════════════════════════════════════ */

/**
 * Persist image project metadata and notify main process.
 * @param {boolean} [opts.showDialog=true]
 */
export const saveImageProject = async (project, labels, disabledLabels, trainingData, classifier, opts) => {
    const showDialog = !opts || opts.showDialog !== false;
    const ipc = getIpc();
    if (!ipc) return {success: false, error: 'no ipc'};

    /* Build index: label → [sampleId, ...] so samples survive a reload */
    const trainingIndex = {};
    for (const [label, samples] of Object.entries(trainingData || {})) {
        trainingIndex[label] = (samples || []).map(s => s.id);
    }

    /* Keep project.json on disk up-to-date */
    const now = Date.now();
    try {
        await fsWriteFile(project.id, 'project.json', JSON.stringify({
            id:            project.id,
            name:          project.name,
            type:          project.type || 'images',
            labels: sanitizeLabels(labels),
            disabledLabels,
            trainingIndex,
            trained:       !!classifier,
            createdAt:     project.createdAt || now,
            updatedAt:     now,
            savedAt:       now
        }));
    } catch (e) {
        console.error('[persistence] saveImageProject: failed to write project.json:', e);
        return {success: false, error: e.message};
    }

    if (showDialog) {
        return ipc.invoke('ml-save-ob-file', project.id, project.name);
    }
    return {success: true};
};

/**
 * Restore image project from an .ob file opened via the blocks editor.
 * Returns null if the .ob contains no ML data.
 */
export const loadImageProject = async (projectId) => {
    const ipc = getIpc();
    if (!ipc) return null;

    /* Main extracts ml/ from the .ob into <userData>/ml-projects/<projectId>/ */
    const meta = await ipc.invoke('ml-get-loaded-data', projectId);
    // Distinguish "no ML data in file" from "load error"
    if (!meta || meta.noMlData) return null;
    if (meta.loadError) {
        console.error('[persistence] ml-get-loaded-data error:', meta.loadError);
        return null;
    }
    if (!meta.labels) return null;

    const savedLabels = meta.labels;

    /* Rebuild lightweight trainingData from the training index */
    const trainingData = {};
    for (const label of savedLabels) trainingData[label] = [];
    for (const [label, ids] of Object.entries(meta.trainingIndex || {})) {
        if (!trainingData[label]) trainingData[label] = [];
        for (const id of ids) {
            trainingData[label].push({id, type: 'image'});
        }
    }

    /* Restore classifier if a trained model was bundled */
    let classifier = null, net = null;
    if (meta.trained) {
        try {
            net        = await getMobileNet();
            classifier = await loadImageClassifier(projectId, savedLabels);
        } catch (e) {
            console.warn('[persistence] image model load failed:', e.message);
        }
    }

    /* Expose the restored model so the blocks editor VM extension can use it immediately,
       fixing the race condition where blocks render before window.__openblockMLModel is set. */
    if (classifier && net) {
        setActiveModel({
            projectId,
            projectName:   meta.name || '',
            type:          meta.type || 'images',
            labels:        savedLabels,
            classifier,
            mobileNet:     net,
            trainingStatus: 'ready'
        });
    }

    return {
        name:           meta.name || '',
        labels:         savedLabels,
        disabledLabels: meta.disabledLabels || [],
        trainingData,
        classifier,
        net
    };
};

/* ═══════════════════════════════════════════════════════════════
   AUDIO CLASSIFIER
═══════════════════════════════════════════════════════════════ */

/**
 * Persist audio project metadata and notify main process.
 * @param {boolean} [opts.showDialog=true]
 */
export const saveAudioProject = async (project, labels, disabledLabels, trainingData, isTrained, opts) => {
    const showDialog = !opts || opts.showDialog !== false;
    const ipc = getIpc();
    if (!ipc) return {success: false, error: 'no ipc'};

    const trainingIndex = {};
    for (const [label, samples] of Object.entries(trainingData || {})) {
        trainingIndex[label] = (samples || []).map(s => s.id);
    }

    const now = Date.now();
    try {
        await fsWriteFile(project.id, 'project.json', JSON.stringify({
            id:            project.id,
            name:          project.name,
            type:          'sounds',
            labels: sanitizeLabels(labels),
            disabledLabels,
            trainingIndex,
            trained:       isTrained,
            createdAt:     project.createdAt || now,
            updatedAt:     now,
            savedAt:       now
        }));
    } catch (e) {
        console.error('[persistence] saveAudioProject: failed to write project.json:', e);
        return {success: false, error: e.message};
    }

    if (showDialog) {
        return ipc.invoke('ml-save-ob-file', project.id, project.name);
    }
    return {success: true};
};

/**
 * Restore audio project from an .ob file opened via the blocks editor.
 * Returns null if the .ob contains no ML data.
 */
export const loadAudioProject = async (projectId) => {
    const ipc = getIpc();
    if (!ipc) return null;

    const meta = await ipc.invoke('ml-get-loaded-data', projectId);
    if (!meta || meta.noMlData) return null;
    if (meta.loadError) {
        console.error('[persistence] ml-get-loaded-data error (audio):', meta.loadError);
        return null;
    }
    if (!meta.labels) return null;

    const savedLabels = meta.labels;

    const trainingData = {};
    for (const label of savedLabels) trainingData[label] = [];
    for (const [label, ids] of Object.entries(meta.trainingIndex || {})) {
        if (!trainingData[label]) trainingData[label] = [];
        for (const id of ids) {
            trainingData[label].push({id, type: 'audio'});
        }
    }

    /* Enrich trainingData with spectrogram data from FS */
    const enriched = await loadProjectAudioFromFS(projectId, trainingData);

    /* Restore the transfer recognizer from the bundled model */
    let modelRestored = false;
    if (meta.trained) {
        try {
            const cls = await loadSoundClassifier(projectId, savedLabels);
            modelRestored = !!cls;
            if (cls) {
                setActiveModel({
                    projectId,
                    projectName:    meta.name || '',
                    type:           'sounds',
                    labels:         savedLabels,
                    trainingStatus: 'ready',
                    startListening,
                    stopListening
                });
            }
        } catch (e) {
            console.warn('[persistence] audio model load failed:', e.message);
        }
    }

    return {
        name:           meta.name || '',
        labels:         savedLabels,
        disabledLabels: meta.disabledLabels || [],
        trainingData:   enriched,
        modelRestored
    };
};

/* ═══════════════════════════════════════════════════════════════
   TEXT CLASSIFIER
═══════════════════════════════════════════════════════════════ */

export const saveTextProject = async (project, labels, trainingData, isTrained, opts) => {
    const showDialog = !opts || opts.showDialog !== false;
    const ipc = getIpc();
    if (!ipc) return {success: false, error: 'no ipc'};

    /* Text samples are small — store text inline in trainingIndex */
    const trainingIndex = {};
    for (const [label, samples] of Object.entries(trainingData || {})) {
        trainingIndex[label] = (samples || []).map(s => ({id: s.id, text: s.text || ''}));
    }

    const now = Date.now();
    try {
        await fsWriteFile(project.id, 'project.json', JSON.stringify({
            id:           project.id,
            name:         project.name,
            type:         'text',
            labels: sanitizeLabels(labels),
            trainingIndex,
            trained:      isTrained,
            createdAt:    project.createdAt || now,
            updatedAt:    now,
            savedAt:      now
        }));
    } catch (e) {
        console.error('[persistence] saveTextProject: failed to write project.json:', e);
        return {success: false, error: e.message};
    }

    if (showDialog) {
        return ipc.invoke('ml-save-ob-file', project.id, project.name);
    }
    return {success: true};
};

export const loadTextProject = async (projectId) => {
    const ipc = getIpc();
    if (!ipc) return null;

    const meta = await ipc.invoke('ml-get-loaded-data', projectId);
    if (!meta || meta.noMlData) return null;
    if (meta.loadError) {
        console.error('[persistence] ml-get-loaded-data error (text):', meta.loadError);
        return null;
    }
    if (!meta.labels) return null;

    const savedLabels = meta.labels;

    /* Rebuild trainingData — text samples are stored inline in trainingIndex.
       Collapse each key through collapseRepeats so samples saved under a corrupted
       "PositivePositive…" key re-attach to the clean "Positive" label (which savedLabels
       already is) instead of being orphaned under a name no card renders. */
    const trainingData = {};
    for (const label of savedLabels) trainingData[label] = [];
    for (const [rawLabel, items] of Object.entries(meta.trainingIndex || {})) {
        const label = collapseRepeats(rawLabel);
        if (!trainingData[label]) trainingData[label] = [];
        for (const item of (Array.isArray(items) ? items : [])) {
            if (item && item.text !== undefined) {
                trainingData[label].push({id: item.id, type: 'text', text: item.text});
            }
        }
    }

    let modelRestored = false;
    if (meta.trained) {
        try {
            const cls = await loadTextClassifier(projectId, savedLabels);
            modelRestored = !!cls;
            if (cls) {
                setActiveModel({
                    projectId,
                    projectName:    meta.name || '',
                    type:           'text',
                    labels:         savedLabels,
                    trainingStatus: 'ready',
                    classifyText
                });
            }
        } catch (e) {
            console.warn('[persistence] text model load failed:', e.message);
        }
    }

    return {
        name:         meta.name || '',
        labels:       savedLabels,
        trainingData,
        modelRestored
    };
};

/* ═══════════════════════════════════════════════════════════════
   WEB: activate a model that is already stored in this browser
═══════════════════════════════════════════════════════════════ */

/**
 * Make a stored model the active one for the blocks editor — the same thing the
 * desktop's loadXxxProject functions do once main has handed them the metadata,
 * without the Electron round-trip. `meta` is {id, name, type, labels, trained}.
 * Untrained models still get their type/labels set so the right blocks show.
 * Resolves true when a trained classifier was loaded.
 */
export const activateStoredModel = async meta => {
    const projectId = meta.id;
    const labels = sanitizeLabels(meta.labels || []);
    const base = {projectId, projectName: meta.name || '', type: meta.type || 'images', labels};
    if (!meta.trained) {
        setActiveModel({...base, trainingStatus: 'idle'});
        return false;
    }
    try {
        if (base.type === 'sounds') {
            const cls = await loadSoundClassifier(projectId, labels);
            if (cls) {
                setActiveModel({...base, trainingStatus: 'ready', startListening, stopListening});
                return true;
            }
        } else if (base.type === 'text') {
            const cls = await loadTextClassifier(projectId, labels);
            if (cls) {
                setActiveModel({...base, trainingStatus: 'ready', classifyText});
                return true;
            }
        } else {
            const mobileNet = await getMobileNet();
            const classifier = await loadImageClassifier(projectId, labels);
            if (classifier) {
                setActiveModel({...base, trainingStatus: 'ready', classifier, mobileNet});
                return true;
            }
        }
    } catch (e) {
        console.warn('[persistence] activateStoredModel failed:', e.message);
    }
    // Model files missing/unreadable — keep the right block type, no predictions.
    setActiveModel({...base, trainingStatus: 'idle'});
    return false;
};
