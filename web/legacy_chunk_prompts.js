const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

// The preview tooltips' palette, repeated rather than shared: the editor and the preview are
// separate files on purpose, and a section must be coloured the same way in both.
const CHUNK_COLORS = ["#f4b942", "#45b7d1", "#ef6f91", "#72c472", "#a98bea", "#f08a4b", "#55c7b3", "#d6cf57", "#6f9ee8", "#d676d4"];
const PROMPT_SECTION_COLORS = {
    subject_definitions: "#f08a4b",
    summary: "#f4b942",
    retention_analysis: "#d6cf57",
    detailed_description: "#45b7d1",
    integrated_multimodal_description: "#45b7d1",
    overall_soundscape: "#72c472",
    non_diegetic_music: "#a98bea",
    non_diegetic_audio: "#ef6f91",
};
const PROMPT_SECTION_NEUTRAL = "#b8b8d0";
const PROMPT_SECTION_HEADER = "subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music|non_diegetic_audio";
// The one section the tooltips show on their own; every other group starts folded.
const OPEN_BY_DEFAULT = ["detailed_description"];
// The box falls back to these when the browser will not say, and a box is never taller than that.
const BOX_LINE_HEIGHT = 16;
const BOX_PADDING = 8;
const BOX_MAX_ROWS = 60;

const CHUNK_PATTERN = /^--8<--\[ Chunk ([1-9][0-9]*) \]--8<--------8<---------8<--------[ \t]*$/m;
const PHASE_PATTERN = /^--8<--\[ Chunk ([1-9][0-9]*)\.([1-9][0-9]*) \]--8<--------8<---------8<--------[ \t]*$/m;
const AUDIO_PATTERN = /^--8<--\[ Chunk ([1-9][0-9]*) audio \]--8<--------8<---------8<--------[ \t]*$/m;


// The same delimiters the provider reads and writes.
function chunkMarker(number) {
    return `--8<--[ Chunk ${number} ]--8<--------8<---------8<--------`;
}


function phaseMarker(number, phase) {
    return `--8<--[ Chunk ${number}.${phase} ]--8<--------8<---------8<--------`;
}


function audioMarker(number) {
    return `--8<--[ Chunk ${number} audio ]--8<--------8<---------8<--------`;
}


function parseBlocks(text) {
    const parts = String(text || "").split(CHUNK_PATTERN);
    const blocks = [];
    for (let index = 1; index + 1 < parts.length; index += 2) {
        // The teacher-audio prompt sits inside the chunk's own block, beside the sub-chunk prompts.
        const written = parts[index + 1].split(AUDIO_PATTERN);
        let source = written[0];
        let audio = "";
        for (let position = 1; position < written.length; position += 2) {
            // The audio section ends where the sub-chunk sections begin: those still belong to the
            // chunk, so they go back into the text they were cut out of.
            const spoken = written[position + 1];
            const following = spoken.search(PHASE_PATTERN);
            if (following >= 0) {
                const audioText = spoken.slice(0, following).trim();
                if (audioText) audio = audioText;
                source += spoken.slice(following);
            } else if (spoken.trim()) {
                audio = spoken.trim();
            }
            if (position + 2 < written.length) source += written[position + 2];
        }
        const sections = source.split(PHASE_PATTERN);
        const block = { text: sections[0].trim(), phases: [], audio };
        for (let position = 1; position + 2 < sections.length; position += 3) {
            const authored = sections[position + 2].trim();
            if (authored) block.phases[Number(sections[position + 1]) - 1] = authored;
        }
        blocks.push(block);
    }
    return blocks;
}


function formatBlocks(blocks) {
    return blocks.map((block, index) => {
        let written = `${chunkMarker(index + 1)}\n${block.text}`;
        if (String(block.audio || "").trim()) written += `\n${audioMarker(index + 1)}\n${String(block.audio).trim()}`;
        block.phases.forEach((phaseText, position) => {
            if (!String(phaseText || "").trim()) return;
            written += `\n${phaseMarker(index + 1, position + 1)}\n${String(phaseText).trim()}`;
        });
        return written;
    }).join("\n\n");
}


// A small synchronous digest: enough to tell a box the owner wrote from the text the button
// generated, and cheap enough to keep one per chunk, sub-chunk and audio prompt in the workflow.
function digest(text) {
    let hash = 2166136261;
    const source = String(text || "");
    for (let index = 0; index < source.length; index += 1) {
        hash ^= source.charCodeAt(index);
        hash = Math.imul(hash, 16777619);
    }
    return (hash >>> 0).toString(36);
}


// What the button generated, and what it means for one part of a chunk.
const GENERATED_TEXT_COLOR = "#e8c07a";
// The preview node tints each chunk from the same list, in the same order.
function chunkTint(number) {
    return CHUNK_COLORS[(Math.max(1, number) - 1) % CHUNK_COLORS.length];
}


// How many lines of its own box a text takes, wrapped, plus the one line the owner asked for.
function bodyLines(body) {
    const height = Number(body.scrollHeight);
    const lineHeight = BOX_LINE_HEIGHT;
    if (!Number.isFinite(height) || height <= 0) return Math.max(1, String(body.value).split("\n").length);
    return Math.max(1, Math.round((height - BOX_PADDING) / lineHeight));
}


// The height a drag left behind, in rows, so a resized box can be written down and restored.
function bodyHeightInRows(body) {
    const height = Number(body.offsetHeight);
    if (!Number.isFinite(height) || height <= 0) return 0;
    return Math.min(BOX_MAX_ROWS, Math.max(1, Math.round((height - BOX_PADDING) / BOX_LINE_HEIGHT)));
}


// The field a section header names, without its colon: `detailed_description`.
function promptSectionField(label) {
    return String(label || "").replace(/\s*:\s*$/, "").toLowerCase();
}


function promptSectionColor(label) {
    return PROMPT_SECTION_COLORS[promptSectionField(label)] || PROMPT_SECTION_NEUTRAL;
}


// A prompt is the sections its own field labels name. Every section keeps its header verbatim, so
// the text is only grouped, never rewritten on its way to the editor or back to the widget.
function promptSections(text) {
    const source = String(text || "");
    const headers = [...source.matchAll(new RegExp("^[ \\t]*(?:" + PROMPT_SECTION_HEADER + ")[ \\t]*:", "gim"))];
    const sections = [];
    if (!headers.length) {
        if (source) sections.push({ label: "", start: 0, headerEnd: 0, end: source.length });
        return sections;
    }
    if (headers[0].index > 0) sections.push({ label: "", start: 0, headerEnd: 0, end: headers[0].index });
    for (const [index, header] of headers.entries()) {
        sections.push({
            label: header[0].trim(),
            start: header.index,
            headerEnd: header.index + header[0].length,
            end: index + 1 < headers.length ? headers[index + 1].index : source.length,
        });
    }
    return sections;
}


// A section's own text, without the blank lines that separate it from the next one. They are put
// back when the section is written, so a box that loses its trailing blank line cannot swallow the
// section after it.
function sectionBoundaries(text, section) {
    const raw = String(text).slice(section.headerEnd, section.end);
    const content = raw.replace(/[ \t\r\n]+$/, "");
    return { body: content, bodyEnd: section.headerEnd + content.length };
}


// One section as the tooltips frame it: the field's own colour on the left, a tinted body, and a
// header that folds it away. The header text itself is not editable, so it cannot be lost by a
// careless keystroke, and putting the section back together is exact.
function sectionCard(section, text, open, rows, edited, title, onEdit, onToggle, onResize) {
    const field = promptSectionField(section.label);
    const color = promptSectionColor(section.label);
    const card = document.createElement("div");
    card.style.cssText = `margin:0 0 5px 0;border-left:2px solid ${color};border-radius:3px;background:color-mix(in srgb, ${color} 14%, black);`;
    const head = document.createElement("div");
    head.style.cssText = "display:flex;align-items:center;gap:5px;padding:3px 6px;cursor:pointer;user-select:none;";
    const caret = document.createElement("span");
    caret.textContent = open ? "▾" : "▸";
    caret.style.cssText = `color:${color};font:700 10px monospace;`;
    const heading = document.createElement("span");
    heading.textContent = title || section.label || "(opening)";
    // The tooltip writes a section's header in its own colour, lifted towards white.
    heading.style.cssText = `color:color-mix(in srgb, ${color} 55%, white);font-weight:700;`;
    head.append(caret, heading);
    head.addEventListener("click", onToggle);
    card.append(head);
    if (open) {
        const body = document.createElement("textarea");
        body.spellcheck = false;
        body.value = sectionBoundaries(text, section).body;
        body.style.cssText = `display:block;width:100%;box-sizing:border-box;min-height:24px;resize:vertical;border:0;border-top:1px solid rgba(255,255,255,.08);background:transparent;color:${edited ? GENERATED_TEXT_COLOR : "#ddd"};padding:4px 6px;font:11px/1.45 monospace;white-space:pre-wrap;word-break:break-word;`;
        body.rows = rows;
        body.addEventListener("input", () => onEdit(section, body.value));
        // A drag of the little resize corner has no event of its own; the end of the drag is the
        // moment to remember what the owner chose.
        body.addEventListener("mouseup", () => onResize(section, bodyHeightInRows(body)));
        body.addEventListener("pointerup", () => onResize(section, bodyHeightInRows(body)));
        card.append(body);
    }
    card.dataset.hrSection = field;
    return card;
}


app.registerExtension({
    name: "HR.Endless.LegacyChunkPrompts",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "HREndlessLegacyChunkPrompts") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            const editor = this.widgets.find(widget => widget.name === "chunk_prompts");
            // The panel is the editing surface, so the raw multiline widget keeps the value but
            // stops drawing a second copy of it.
            const hideRawWidget = () => {
                if (!editor) return;
                editor.hidden = true;
                editor.options = editor.options || {};
                editor.options.hidden = true;
            };
            hideRawWidget();
            const button = this.addWidget("button", "Generate chunk prompts", null, async () => {
                if (this.legacyBakePending) return;
                try {
                    const graph = await app.graphToPrompt();
                    const ownEntry = Object.entries(graph.output).find(([id, node]) => node.class_type === "HREndlessLegacyChunkPrompts" && (id === String(this.id) || id === String(this.getNodeLocatorId?.())));
                    if (!ownEntry) throw new Error("Could not locate this provider in the executable graph.");
                    const providerId = ownEntry[0];
                    const samplers = Object.entries(graph.output).filter(([, node]) => node.class_type === "HREndlessSampler" && String(node.inputs.pre_production?.[0]) === providerId);
                    if (samplers.length !== 1) throw new Error("Connect this provider to exactly one HR Endless Sampler before generating prompts.");
                    if (editor.value.trim() && !window.confirm("Replace the edited chunk prompts with newly generated legacy prompts?")) return;
                    const [samplerId, sampler] = samplers[0];
                    // HTTP LAN pages may lack randomUUID; this ID only correlates UI replies.
                    const requestId = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
                    const inputs = {};
                    // The baker is fed the sampler's own sources, so it reads the clip length off the
                    // real latent and the reference kinds off the real conditioner instead of
                    // guessing at the graph: nothing here is inspected or interpreted, the links are
                    // copied as they are and the backend does the rest.
                    for (const name of ["latent_image", "guider", "prompt", "fps", "chunk_frames", "video_continuation", "video_continuation_method", "chunk_type"]) {
                        if (!(name in sampler.inputs)) throw new Error(`Sampler input '${name}' is missing.`);
                        inputs[name] = sampler.inputs[name];
                    }
                    inputs.target_node = providerId;
                    inputs.request_id = requestId;
                    // Queue only the prompt baker and its real input ancestors.
                    const output = { [samplerId]: { class_type: "HREndlessLegacyPromptBake", inputs } };
                    const visit = node => {
                        for (const value of Object.values(node.inputs)) {
                            if (!Array.isArray(value) || value.length !== 2 || typeof value[1] !== "number") continue;
                            const id = String(value[0]);
                            if (output[id]) continue;
                            if (!graph.output[id]) throw new Error(`Missing upstream node ${id}.`);
                            output[id] = graph.output[id];
                            visit(output[id]);
                        }
                    };
                    visit(output[samplerId]);
                    this.legacyBakePending = { requestId, originalText: editor.value };
                    button.name = "Generating chunk prompts…";
                    await api.queuePrompt(0, { output, workflow: graph.workflow });
                } catch (error) {
                    this.legacyBakePending = null;
                    button.name = "Generate chunk prompts";
                    window.alert(error.message || String(error));
                }
            });

            // --- the editor panel -------------------------------------------------
            const root = document.createElement("div");
            root.style.cssText = "display:flex;flex-direction:column;gap:3px;width:100%;height:100%;box-sizing:border-box;padding:6px;background:#1b1b1b;border-radius:5px;color:#ccc;font:11px sans-serif;--comfy-widget-min-height:260px;--comfy-widget-height:340px;";
            const chunkRow = document.createElement("div");
            chunkRow.style.cssText = "display:flex;flex-wrap:wrap;gap:2px;align-items:flex-end;padding-left:2px;";
            const phaseRow = document.createElement("div");
            phaseRow.style.cssText = "display:flex;flex-wrap:wrap;gap:2px;align-items:flex-end;padding-left:2px;";
            const list = document.createElement("div");
            list.style.cssText = "flex:1;overflow-y:auto;padding:5px;background:#141414;border:1px solid rgba(255,255,255,.10);border-radius:0 4px 4px 4px;";
            const historyRow = document.createElement("div");
            historyRow.style.cssText = "display:flex;align-items:center;gap:5px;";
            const historySelect = document.createElement("select");
            historySelect.title = "Texts this button replaced, newest first. Picking one puts it back.";
            historySelect.style.cssText = "flex:1;background:#141414;color:#ccc;border:1px solid rgba(255,255,255,.12);border-radius:4px;font:11px sans-serif;padding:2px 4px;";
            historySelect.addEventListener("change", () => {
                const entry = history()[Number(historySelect.value)];
                historySelect.value = "";
                if (!entry) return;
                load(entry.text, null);
                if (editor) {
                    editor.value = formatBlocks(state.blocks);
                    editor.callback?.(editor.value);
                }
                this.setDirtyCanvas(true, true);
            });
            historyRow.append(historySelect);
            root.append(chunkRow, phaseRow, list, historyRow);
            this.addDOMWidget("legacy_prompt_editor", "hr_legacy_prompt_editor", root, { serialize: false, margin: 5 });

            // --- the text behind it ------------------------------------------------
            this.legacyEditor = { blocks: [], chunk: 0, phase: -1, audio: false, phaseByChunk: {}, structure: null, text: "", paintedSections: 0 };
            const state = this.legacyEditor;
            const selected = () => state.blocks[state.chunk];
            const currentText = () => {
                const block = selected();
                if (!block) return "";
                if (state.audio) return block.audio || "";
                return state.phase >= 0 ? (block.phases[state.phase] ?? block.text) : block.text;
            };
            // Editing one section rewrites that section's slice and nothing else. The offsets a card
            // carries belong to the last paint, and every keystroke moves what follows the caret, so
            // the section is found again in the text as it stands now rather than trusted.
            // One write path for all three kinds of box: a chunk's video prompt, one of its sub-chunks,
            // or its teacher-audio prompt. The section is found again in the text as it stands — the
            // offsets a card carries belong to the last paint and every keystroke moves what follows the
            // caret — and the separator after it stays out of the box, so a section cannot detach from
            // what follows it.
            const writeSection = (section, body) => {
                const holding = selected();
                if (!holding) return;
                const text = currentText();
                const field = promptSectionField(section.label);
                // An empty text has one unnamed section to type into, and paint draws exactly that box.
                const fresh = promptSections(text).find(candidate => promptSectionField(candidate.label) === field) || (!text ? { headerEnd: 0, end: 0 } : null);
                if (!fresh) {
                    // The box outlived the section it was drawn for — a header was typed into it, or the
                    // text was replaced underneath it — so the panel is rebuilt and this keystroke is
                    // dropped rather than spliced at an offset that belongs to another section.
                    paint();
                    return;
                }
                const { bodyEnd } = sectionBoundaries(text, fresh);
                const written = text.slice(0, fresh.headerEnd) + body + text.slice(bodyEnd);
                if (state.audio) {
                    // An audio prompt emptied back to nothing stops being authored, which hands the
                    // chunk's own text to the audio stage again.
                    holding.audio = String(body).trim() ? written : "";
                } else if (state.phase >= 0) {
                    // A sub-chunk box emptied back to nothing stops being authored, which is how a
                    // phase goes back to the render's own handling.
                    if (String(body).trim()) holding.phases[state.phase] = written;
                    else delete holding.phases[state.phase];
                } else {
                    holding.text = written;
                }
                if (editor) {
                    editor.value = formatBlocks(state.blocks);
                    editor.callback?.(editor.value);
                }
                // A write can change which sections the text has — a header typed into a box, or a box
                // emptied — so the panel follows when the shape of the text has moved under it.
                if (promptSections(currentText()).length !== state.paintedSections) paint();
                this.setDirtyCanvas(true, true);
            };
            const phaseCount = index => {
                const structure = state.structure;
                const planned = structure?.phases?.[index];
                const authored = state.blocks[index]?.phases.length || 0;
                return Math.max(planned ? planned.frames.length : 0, authored, state.blocks[index]?.phases.filter(text => String(text || "").trim()).length || 0);
            };
            // A render that is not TaoMate has no sub-chunks; without a structure to ask, the text's
            // own sub-chunk sections are the only evidence, and that is enough after a reload.
            const subchunkTabs = () => state.structure ? Boolean(state.structure.taomate) : state.blocks.some(block => block.phases.some(text => String(text || "").trim()));
            // Which sections are folded is the owner's choice and lives on the node, so it travels
            // with the workflow and comes back after a refresh. Only the tooltip's own description
            // section starts open.
            const folded = () => (this.properties.hrLegacyFoldedSections ||= {});
            // A box's own height, per section, so it follows tab changes and comes back with the file.
            // What each generate replaced, newest first, so a generate that broke something is one
            // pick away from being undone. ponytail: ten entries, each a full copy of the prompts, is
            // the ceiling this rollback aid is worth in a workflow file; raising it should come with a
            // way to see the size first.
            const HISTORY_LIMIT = 10;
            const history = () => (this.properties.hrLegacyHistory ||= []);
            const rememberHistory = text => {
                const written = String(text || "").trim();
                if (!written || !parseBlocks(written).length) return;
                const entries = history();
                if (entries.length && entries[0].text === written) return;
                entries.unshift({ at: new Date().toLocaleTimeString(), text: written });
                entries.length = Math.min(entries.length, HISTORY_LIMIT);
                paintHistory();
            };
            // One digest per part of each chunk, of the text the button generated. A part whose text
            // no longer digests to it is the owner's writing: it is shown in its own colour and kept
            // when the prompts are regenerated.
            const generated = () => (this.properties.hrLegacyGenerated ||= {});
            const partKey = (index, extra) => `c${index}${extra === undefined ? "" : `.${extra}`}`;
            const partText = (block, extra) => !block ? "" : extra === "a" ? String(block.audio || "") : extra === undefined ? String(block.text || "") : String(block.phases[Number(extra) - 1] || "");
            const isEdited = (index, extra) => {
                const before = generated()[partKey(index, extra)];
                return typeof before === "string" && before !== digest(partText(state.blocks[index], extra));
            };
            // Take the generated text, keeping every part the owner has written since the last one and
            // recording what generation produced for the rest. A different number of chunks means the
            // two cannot be matched up, so the generated text stands as it is.
            const mergeGenerated = text => {
                const incoming = parseBlocks(text);
                const marks = generated();
                const next = {};
                const current = state.blocks;
                const matched = current.length === incoming.length;
                const merged = incoming.map((block, index) => {
                    if (!matched) {
                        next[partKey(index)] = digest(block.text);
                        Object.keys(block.phases).forEach(number => { next[partKey(index, number)] = digest(block.phases[number]); });
                        next[partKey(index, "a")] = digest(block.audio);
                        return block;
                    }
                    const held = current[index];
                    const mine = (extra, value) => {
                        const before = marks[partKey(index, extra)];
                        return typeof before === "string" && before !== digest(value);
                    };
                    const keptChunk = mine(undefined, held.text);
                    const result = { text: keptChunk ? held.text : block.text, phases: [], audio: "" };
                    next[partKey(index)] = keptChunk ? marks[partKey(index)] : digest(block.text);
                    const numbers = new Set([...Object.keys(held.phases), ...Object.keys(block.phases)].map(Number));
                    for (const number of numbers) {
                        const written = held.phases[number];
                        const fresh = block.phases[number];
                        if (written !== undefined && mine(number, written)) result.phases[number] = written;
                        else if (fresh !== undefined) result.phases[number] = fresh;
                        next[partKey(index, number)] = result.phases[number] === undefined ? digest("") : (result.phases[number] === written && mine(number, written) ? marks[partKey(index, number)] : digest(result.phases[number]));
                    }
                    const keptAudio = held.audio && mine("a", held.audio);
                    result.audio = keptAudio ? held.audio : block.audio || "";
                    next[partKey(index, "a")] = keptAudio ? marks[partKey(index, "a")] : digest(result.audio);
                    return result;
                });
                this.properties.hrLegacyGenerated = next;
                return merged;
            };
            const boxSizes = () => (this.properties.hrLegacyBoxRows ||= {});
            const rememberedRows = (field, fallback) => boxSizes()[field] || Math.max(1, fallback);
            const rememberRows = (field, rows) => {
                if (!rows || boxSizes()[field] === rows) return;
                boxSizes()[field] = rows;
                this.setDirtyCanvas(true, true);
            };
            const isOpen = label => {
                const field = promptSectionField(label);
                // The unnamed section is the prose before the first field, and the whole text when the
                // panel recognises no field at all. It is never folded: a saved fold for it would hide
                // a prompt that the panel simply could not read.
                if (field === "") return true;
                if (field in folded()) return folded()[field] === false;
                // The prose before the first field is not a group, so it stays open; the groups
                // themselves start folded except the description the tooltips show on their own.
                return field === "" || OPEN_BY_DEFAULT.includes(field);
            };
            const toggleSection = label => {
                const field = promptSectionField(label);
                folded()[field] = isOpen(label);
                this.setDirtyCanvas(true, true);
                paint();
            };
            // Tabs, not buttons: the active one carries the section's edge and merges into the list.
            const tab = (active, tint, label, onPick) => {
                const element = document.createElement("button");
                element.textContent = label;
                element.style.cssText = active
                    ? `padding:3px 10px;border:1px solid rgba(255,255,255,.14);border-top:2px solid ${tint};border-bottom-color:#141414;border-radius:4px 4px 0 0;background:color-mix(in srgb, ${tint} 16%, black);color:#eee;font:700 11px sans-serif;cursor:pointer;`
                    : `padding:3px 10px;border:1px solid rgba(255,255,255,.07);border-bottom-color:transparent;border-radius:4px 4px 0 0;background:#1b1b1b;color:#9a9a9a;font:11px sans-serif;cursor:pointer;`;
                element.addEventListener("click", onPick);
                return element;
            };
            const paintHistory = () => {
                historySelect.replaceChildren();
                const placeholder = document.createElement("option");
                placeholder.textContent = history().length ? "Undo a generate…" : "No generates yet";
                placeholder.value = "";
                historySelect.append(placeholder);
                history().forEach((entry, index) => {
                    const option = document.createElement("option");
                    option.value = String(index);
                    option.textContent = `${index + 1}. ${entry.at}`;
                    historySelect.append(option);
                });
                historySelect.disabled = !history().length;
            };
            const paint = () => {
                chunkRow.replaceChildren();
                phaseRow.replaceChildren();
                list.replaceChildren();
                state.blocks.forEach((_block, index) => {
                    chunkRow.append(tab(index === state.chunk, chunkTint(index + 1), `C${index + 1}`, () => selectChunk(index)));
                });
                const count = subchunkTabs() ? phaseCount(state.chunk) : 0;
                // The teacher-audio prompt rides row two in front of the sub-chunks, marked by its own
                // tab: it is the text this chunk's audio pass is asked with.
                phaseRow.style.display = subchunkTabs() ? "flex" : "none";
                if (subchunkTabs()) {
                    phaseRow.append(tab(state.audio, chunkTint(state.chunk + 1), "Audio", () => selectAudio()));
                }
                for (let number = 0; number < count; number += 1) {
                    phaseRow.append(tab(!state.audio && number === state.phase, chunkTint(state.chunk + 1), `C${state.chunk + 1}.${number + 1}`, () => selectPhase(number)));
                }
                state.text = currentText();
                const sections = promptSections(state.text);
                state.paintedSections = sections.length;
                // An empty text still needs somewhere to be typed into: the teacher-audio prompt starts
                // that way, and so does anything the owner has just cleared.
                if (!sections.length) sections.push({ label: "", start: 0, headerEnd: 0, end: 0 });
                for (const section of sections) {
                    const field = promptSectionField(section.label);
                    const open = isOpen(section.label);
                    const chosen = boxSizes()[field];
                    const edited = isEdited(state.chunk, state.audio ? "a" : state.phase >= 0 ? String(state.phase + 1) : undefined);
                    // A text with no field the panel recognises is shown as what it is, rather than
                    // behind a header that names nothing.
                    const sole = !promptSectionField(section.label) && sections.length === 1 ? "the whole prompt" : null;
                    const card = sectionCard(section, state.text, open, chosen || 2, edited, sole, (picked, body) => writeSection(picked, body), () => toggleSection(section.label), (picked, rows) => rememberRows(promptSectionField(picked.label), rows));
                    list.append(card);
                    if (open && !chosen) {
                        // One line more than the text needs at this width, which only the browser can
                        // measure, so the fit happens once the box is in the page.
                        const body = card.children[1];
                        body.rows = bodyLines(body) + 1;
                    }
                }
                if (!state.blocks.length) list.textContent = "Generate chunk prompts to fill this in.";
            };
            // A chunk opens on its first sub-chunk, or on the one the owner left it on the last time
            // they were here; a chunk with no sub-chunks shows its own text instead.
            const rememberedPhase = index => {
                const count = subchunkTabs() ? phaseCount(index) : 0;
                if (!count) return -1;
                const remembered = state.phaseByChunk[index];
                return Number.isInteger(remembered) && remembered >= 0 && remembered < count ? remembered : 0;
            };
            const selectChunk = index => {
                state.chunk = (index + state.blocks.length) % Math.max(1, state.blocks.length);
                state.phase = rememberedPhase(state.chunk);
                state.audio = false;
                paint();
            };
            const selectPhase = number => {
                const count = Math.max(1, phaseCount(state.chunk));
                state.phase = (number + count) % count;
                state.phaseByChunk[state.chunk] = state.phase;
                state.audio = false;
                paint();
            };
            // The chunk's teacher-audio prompt is not one of its sub-chunks, so its tab toggles on its
            // own and any sub-chunk choice takes the row back.
            const selectAudio = () => {
                state.audio = !state.audio;
                paint();
            };
            const load = (text, structure) => {
                state.blocks = parseBlocks(text);
                if (structure) state.structure = structure;
                state.chunk = Math.min(state.chunk, Math.max(0, state.blocks.length - 1));
                state.phase = rememberedPhase(state.chunk);
                state.audio = false;
                paint();
            };
            // The section boxes are ordinary textareas, so the shortcuts are read off the panel as a
            // whole: Ctrl+PgUp/PgDn walks the chunks, Ctrl+Shift+PgUp/PgDn the sub-chunks, wrapping.
            root.addEventListener("keydown", event => {
                if (!event.ctrlKey || event.key !== "PageUp" && event.key !== "PageDown") return;
                event.preventDefault();
                const step = event.key === "PageDown" ? 1 : -1;
                if (event.shiftKey) selectPhase(state.phase + step);
                else selectChunk(state.chunk + step);
            }, { capture: true });
            const previousConfigure = this.onConfigure;
            this.onConfigure = function () {
                hideRawWidget();
                const applied = previousConfigure?.apply(this, arguments);
                setTimeout(() => load(editor?.value || "", null), 0);
                return applied;
            };
            load(editor?.value || "", null);
            paintHistory();

            const receive = event => {
                const pending = this.legacyBakePending;
                // No request id means a render wrote down the prompts it used, which only happens
                // when this editor was still empty and the render's own director supplied them.
                if (!pending && event.detail.request_id !== "") return;
                if (pending && event.detail.request_id !== pending.requestId) return;
                const settled = pending && editor.value !== pending.originalText && !window.confirm("The text changed while generating. Replace it with the generated prompts?");
                this.legacyBakePending = null;
                button.name = "Generate chunk prompts";
                if (settled) return;
                // What this generate is about to replace, kept so it can be undone from the list.
                rememberHistory(editor.value);
                // Regenerating keeps what the owner wrote: the incoming prompts are merged with the
                // current ones, part by part, against the digests of the last generation.
                // A text that holds no chunk at all cannot be merged with one that does.
                const merged = pending && parseBlocks(event.detail.text).length ? mergeGenerated(event.detail.text) : null;
                editor.value = merged ? formatBlocks(merged) : event.detail.text;
                editor.callback?.(editor.value);
                // The baker describes the layout it planned for, which is what the tabs are built
                // from before any text has been edited.
                let structure = null;
                try {
                    structure = event.detail.structure ? JSON.parse(event.detail.structure) : null;
                } catch (error) {
                    structure = null;
                }
                load(editor.value, structure);
                this.setDirtyCanvas(true, true);
            };
            const failed = () => {
                this.legacyBakePending = null;
                button.name = "Generate chunk prompts";
                this.setDirtyCanvas(true, true);
            };
            api.addEventListener("hr_endless_legacy_prompts", receive);
            api.addEventListener("execution_error", failed);
            api.addEventListener("execution_interrupted", failed);
            const removed = this.onRemoved;
            this.onRemoved = function () {
                api.removeEventListener("hr_endless_legacy_prompts", receive);
                api.removeEventListener("execution_error", failed);
                api.removeEventListener("execution_interrupted", failed);
                return removed?.apply(this, arguments);
            };
            this.size = [Math.max(this.size[0], 520), Math.max(this.size[1], 500)];
        };
    },
});
