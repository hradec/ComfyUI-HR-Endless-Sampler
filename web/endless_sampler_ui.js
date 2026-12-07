// Compact sampler controls, backed by the node's original ComfyUI widgets.
// Keep widget-backed input rows present so their native graph sockets remain usable.

const { app } = window.comfyAPI.app;

const NODE_NAME = "HREndlessSampler";

const SECTIONS = [
    { title: "Prompt", fields: ["prompt-pre-production"], open: true },
    { title: "Chunking", fields: ["fps", "chunk_type", "chunk_frames"], open: true },
    {
        title: "Continuation",
        fields: ["video_continuation_method", "video_continuation", "video_continuation_res", "audio_feathered_overlap"],
        open: true,
    },
    {
        title: "Output",
        fields: ["color_correction", "linear_color_compute", "compute_precision", "audio_sr"],
        open: true,
    },
    { title: "TaoMate memory", fields: ["taomate_audio_teacher", "kv_remember", "kv_cache_compression"], open: true },
    { title: "Diagnostics", fields: ["debug", "debug_stop_chunk", "debug_start_chunk"], open: false },
];

// One field can take another out of play: chunk_frames decides nothing while chunk_type is
// "shot size", so its editor is disabled and dimmed instead of showing a value nothing reads.
const GATES = [
    { controller: "chunk_type", target: "chunk_frames", isEnabled: value => value === "chunk_frames" },
];

const STYLE = {
    // The panel keeps no background of its own: ComfyUI draws the socket balls on the canvas, so the
    // parts the cards leave — the gutter they sit in, the gaps, the right of the balls — stay
    // transparent and show the node behind them, and the root handles the clicks there itself. The
    // five pixels of margin the widget is given are what the node's resize handles are grabbed in.
    root: "display:flex;flex-direction:column;gap:5px;width:100%;height:100%;box-sizing:border-box;padding:6px 5px 5px 20px;background:transparent;color:#ccc;font:11px sans-serif;overflow-y:auto;--comfy-widget-min-height:120px;--comfy-widget-height:180px;",
    section: "padding:4px 6px;background:#222;border:1px solid rgba(255,255,255,.07);border-radius:4px;",
    heading: "display:block;padding:2px 0;color:#eee;font-weight:600;font-size:11px;cursor:pointer;list-style:none;",
    row: "display:grid;grid-template-columns:minmax(90px,1fr) minmax(110px,1.2fr);gap:6px;align-items:center;min-height:27px;border-top:1px solid rgba(255,255,255,.045);",
    label: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#bfc3c8;",
    control: "width:100%;min-width:0;box-sizing:border-box;padding:3px 5px;border:1px solid rgba(255,255,255,.14);border-radius:3px;background:#161616;color:#eee;font:11px sans-serif;",
};

function inputFor(node, name) {
    return node.inputs?.find(input => input.name === name);
}

// ComfyUI places a widget-backed socket's ball on `widget.y + NODE_SLOT_HEIGHT / 2` (see the
// frontend's own arrangement of widget inputs), so half a slot is the offset between a widget's own
// y and the ball drawn beside it.
const NATIVE_SLOT_HEIGHT = 20;

// A corner drag is the only resize the owner performs by hand. Everything else reaches
// `onResize` on the same call, preview bookkeeping and layout growth included, so the hand has to
// be identified or the size lock cannot tell the two apart.
function resizedByHand(node) {
    return app.canvas?.resizing_node === node;
}

function widgetOptions(widget) {
    return widget.options || {};
}

function numericStep(widget, inputSpec) {
    const options = widgetOptions(widget);
    const schemaOptions = inputSpec?.[1] || {};
    const step = Number(options.step2 ?? options.step ?? schemaOptions.step);
    return Number.isFinite(step) && step > 0 ? step : 1;
}

function tooltipFor(widget, inputSpec) {
    return widgetOptions(widget).tooltip || widget.tooltip || inputSpec?.[1]?.tooltip || "";
}

function optionsFor(widget) {
    const values = widgetOptions(widget).values;
    if (Array.isArray(values)) return values;
    if (typeof values === "function") {
        const current = values.call(widget);
        return Array.isArray(current) ? current : [];
    }
    return [];
}

function makeControl(widget, step, inputSpec) {
    let control;
    if (widget.type === "combo") {
        control = document.createElement("select");
        for (const value of optionsFor(widget)) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = value;
            control.append(option);
        }
        control.style.cssText = STYLE.control;
    } else if (widget.type === "toggle") {
        control = document.createElement("input");
        control.type = "checkbox";
        control.style.cssText = "justify-self:end;margin-right:3px;accent-color:#45b7d1;";
    } else {
        control = document.createElement("input");
        control.type = widget.type === "number" ? "number" : "text";
        if (control.type === "number") {
            const options = widgetOptions(widget);
            const schemaOptions = inputSpec?.[1] || {};
            if (Number.isFinite(options.min ?? schemaOptions.min)) control.min = options.min ?? schemaOptions.min;
            if (Number.isFinite(options.max ?? schemaOptions.max)) control.max = options.max ?? schemaOptions.max;
            control.step = step;
            control.inputMode = "decimal";
        }
        control.autocomplete = "off";
        control.spellcheck = false;
        control.style.cssText = STYLE.control;
    }
    return control;
}

function steppedValue(widget, value, step, inputSpec) {
    const options = widgetOptions(widget);
    const schemaOptions = inputSpec?.[1] || {};
    const min = Number.isFinite(options.min ?? schemaOptions.min) ? (options.min ?? schemaOptions.min) : 0;
    const max = Number.isFinite(options.max ?? schemaOptions.max) ? (options.max ?? schemaOptions.max) : value;
    const bounded = Math.max(min, Math.min(max, value));
    const snapped = min + Math.round((bounded - min) / step) * step;
    const decimals = Math.max(0, Math.min(8, (String(step).split(".")[1] || "").length));
    return Number(snapped.toFixed(decimals));
}

app.registerExtension({
    name: "HREndlessSampler.CustomUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;

        // The originals are captured before the wrappers below replace them; capturing after
        // would hand each wrapper itself as its own predecessor.
        const previousComputeSize = nodeType.prototype.computeSize;
        const previousResize = nodeType.prototype.onResize;

        // ComfyUI sizes a sampler node to fit the latent preview it is sent, which pulls the node
        // away from the size the owner chose. The node is locked to its last hand-picked size: a
        // corner drag clears the lock so the drag may shrink it freely, and the size it settles on
        // becomes the new lock a moment later, so the next preview cannot move it again.
        // `computeSize` is read by callers that then set the size, and `setSize` by the rest, so
        // both ends report at least the lock and no resize path can slip between them.
        nodeType.prototype.computeSize = function (out) {
            const size = previousComputeSize?.apply(this, [out]) ?? this.size;
            if (!this.hrSizeLock) return size;
            return [Math.max(size[0], this.hrSizeLock[0]), Math.max(size[1], this.hrSizeLock[1])];
        };
        nodeType.prototype.onResize = function (size) {
            previousResize?.apply(this, arguments);
            // The latent-preview host calls this for its own bookkeeping, once per frame, so only a
            // real corner drag may drop the lock: treating a programmatic resize as the owner's
            // would let the preview pull the node back down to its content minimum.
            if (!resizedByHand(this)) return;
            this.hrSizeLock = null;
            if (this.hrSizeTimer != null) clearTimeout(this.hrSizeTimer);
            this.hrSizeTimer = setTimeout(() => {
                this.hrSizeTimer = null;
                if (Array.isArray(this.size) && this.size.length === 2) this.hrSizeLock = [this.size[0], this.size[1]];
            }, 250);
        };

        const inputSpecs = { ...(nodeData.input?.required || {}), ...(nodeData.input?.optional || {}) };
        const previousCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            previousCreated?.apply(this, arguments);
            const node = this;
            const widgets = new Map((node.widgets || []).map(widget => [widget.name, widget]));
            const fields = new Map();

            const root = document.createElement("div");
            root.style.cssText = STYLE.root;
            const collapsibleSections = [];

            const syncField = entry => {
                // ComfyUI rebuilds the input objects when a workflow is configured, so the socket is
                // looked up again here rather than trusted from the moment the node was created.
                entry.socket = inputFor(node, entry.name);
                const linked = entry.socket?.link != null;
                entry.control.disabled = linked;
                const tooltip = entry.tooltip || entry.label;
                // The label carries the explanation the help button used to hold.
                entry.caption.title = tooltip;
                entry.caption.setAttribute("aria-label", `${entry.label}: ${tooltip}`);
                entry.control.title = tooltip;
                if (entry.control.type === "checkbox") {
                    entry.control.checked = !!entry.widget.value;
                } else if (document.activeElement !== entry.control) {
                    entry.control.value = entry.widget.value ?? "";
                }
                entry.row.style.opacity = linked ? "0.62" : "1";
            };

            const writeField = entry => {
                if (entry.control.type === "checkbox") {
                    entry.widget.value = entry.control.checked;
                } else if (entry.control.type === "number") {
                    const value = Number(entry.control.value);
                    if (entry.control.value === "" || !Number.isFinite(value)) return;
                    entry.widget.value = steppedValue(entry.widget, value, entry.step, entry.inputSpec);
                } else {
                    entry.widget.value = entry.control.value;
                }
                entry.widget.callback?.(entry.widget.value);
                app.graph?.setDirtyCanvas?.(true, true);
                syncField(entry);
                applyGates();
            };

            const makeSection = (title, open) => {
                const section = document.createElement("details");
                section.style.cssText = STYLE.section;
                section.open = open;
                collapsibleSections.push(section);
                const heading = document.createElement("summary");
                heading.style.cssText = STYLE.heading;
                heading.textContent = title;
                heading.addEventListener("click", event => event.stopPropagation());
                section.append(heading);
                return section;
            };

            const addRow = (section, name) => {
                const widget = widgets.get(name);
                if (!widget || fields.has(name) || widget.element) return false;

                // Keep the widget-backed socket while hiding its duplicate editor: the input
                // outlives the editor, so hiding the node's widget is what removes the row.
                widget.hidden = true;
                widget.options = widget.options || {};
                widget.options.hidden = true;
                const socket = inputFor(node, name);
                const inputSpec = inputSpecs[name];
                const step = numericStep(widget, inputSpec);
                const row = document.createElement("div");
                row.style.cssText = STYLE.row;
                const caption = document.createElement("span");
                caption.style.cssText = STYLE.label;
                caption.textContent = name;


                const control = makeControl(widget, step, inputSpec);
                // The heading is kept with the row: a folded group leaves its rows without a box,
                // and their balls are gathered on that line instead. It is read back from the group
                // the row is being put in, so a row can be added to any section.
                const heading = section.querySelector("summary");
                const entry = { name, label: name, widget, socket, row, caption, control, step, inputSpec, heading, tooltip: tooltipFor(widget, inputSpec) };
                fields.set(name, entry);
                row.append(caption, control);
                section.append(row);

                control.addEventListener("input", () => writeField(entry));
                control.addEventListener("change", () => writeField(entry));
                control.addEventListener("keydown", event => event.stopPropagation());
                control.addEventListener("keyup", event => event.stopPropagation());
                syncField(entry);
                return true;
            };

            for (const sectionInfo of SECTIONS) {
                const section = makeSection(sectionInfo.title, sectionInfo.open);
                for (const name of sectionInfo.fields) addRow(section, name);
                root.append(section);
            }

            // Whatever the groups above do not name is picked up on its own and shown in one
            // catch-all group, so a parameter added to the node later appears without any UI code
            // for it. Grouping or moving it afterwards means adding its name to a section above,
            // and nothing else. The panel's own DOM widget, the widgets ComfyUI retires, and the
            // ones it has converted to inputs and already placed are all skipped.
            const known = new Set(SECTIONS.flatMap(sectionInfo => sectionInfo.fields));
            const ungrouped = (node.widgets || [])
                .filter(widget => widget && !widget.element && typeof widget.name === "string" && !widget.name.startsWith("$$") && !known.has(widget.name))
                .map(widget => widget.name);
            if (ungrouped.length) {
                const section = makeSection("Other parameters", true);
                for (const name of ungrouped) addRow(section, name);
                root.append(section);
            }

            // A gated row follows its controller on every path that can change it: an edit above,
            // a programmatic value, and the sync a workflow load or a node change performs.
            function applyGates() {
                for (const gate of GATES) {
                    const controller = fields.get(gate.controller);
                    const target = fields.get(gate.target);
                    if (!controller || !target) continue;
                    const enabled = gate.isEnabled(controller.control.value);
                    target.control.disabled = !enabled;
                    target.control.style.opacity = enabled ? "" : ".45";
                    target.row.style.opacity = enabled ? "" : ".6";
                }
            }
            applyGates();

            const previousWidgetChanged = node.onWidgetChanged;
            node.onWidgetChanged = function () {
                previousWidgetChanged?.apply(this, arguments);
                const entry = fields.get(arguments[0]);
                if (entry) syncField(entry);
                // A value written from anywhere else — the node itself, a pasted workflow, another
                // extension — lands here, so the gate is re-read on this path too.
                applyGates();
            };

            const refresh = () => {
                for (const entry of fields.values()) syncField(entry);
                applyGates();
            };
            const previousConfigure = node.onConfigure;
            node.onConfigure = function () {
                previousConfigure?.apply(this, arguments);
                // The size a workflow was saved with is the owner's choice too, so it is locked
                // before anything programmatic can pull the node down to its content minimum.
                if (Array.isArray(this.size) && this.size.length === 2) this.hrSizeLock = [this.size[0], this.size[1]];
                setTimeout(() => {
                    refresh();
                    alignSoon();
                }, 0);
            };

            const previousConnectionsChange = node.onConnectionsChange;
            node.onConnectionsChange = function () {
                previousConnectionsChange?.apply(this, arguments);
                refresh();
            };

            // The panel fills whatever box the node gives it, so a resized node is not left with a
            // panel pinned to its original height: the rows scroll inside the new box instead.
            const previousResized = node.onResized;
            node.onResized = function () {
                previousResized?.apply(this, arguments);
                root.style.height = "100%";
                app.graph?.setDirtyCanvas?.(true, true);
            };
            if (typeof ResizeObserver === "function") {
                const observer = new ResizeObserver(() => app.graph?.setDirtyCanvas?.(true, true));
                observer.observe(root);
                const previousRemoved = node.onRemoved;
                node.onRemoved = function () {
                    observer.disconnect();
                    previousRemoved?.apply(this, arguments);
                };
            }

            // The layout, the preview host and the workflow loader all end their arithmetic in
            // `setSize`, so the lock is applied here as well as in `computeSize`: a resize that
            // only reads the computed size would otherwise squeeze the node past its own lock.
            const previousSetSize = node.setSize;
            node.setSize = function (size) {
                const lock = this.hrSizeLock;
                if (lock && !resizedByHand(this)) size = [Math.max(size[0], lock[0]), Math.max(size[1], lock[1])];
                return previousSetSize.call(this, size);
            };

            // ComfyUI draws a converted input's ball on the node's edge, at the position it
            // computes from the widget the input replaced. Each hidden widget is therefore parked
            // under its own row inside the panel, which puts the ball in the panel's left gutter,
            // level with the parameter it belongs to. Only what the panel is actually showing is
            // parked: a row scrolled out of view would otherwise take its ball with it, out over the
            // canvas and away from the node, and a folded group's rows have no box at all, so their
            // balls gather on the group's own line instead.
            const alignSockets = () => {
                const scale = Number(app.canvas?.ds?.scale) || 1;
                const panelBox = root.getBoundingClientRect();
                const nodeHeight = Number(node.size?.[1]) || 0;
                for (const entry of fields.values()) {
                    // The input objects are rebuilt when a workflow is configured, so the socket is
                    // looked up by name on every pass: a reference kept from creation would take
                    // the flag and the widget below and leave them on an orphan nobody draws.
                    entry.socket = inputFor(node, entry.name);
                    // `input.widget` is only a `{name}` descriptor in this frontend; the widget the
                    // layout measures is the one the input points at, or the node's own of that
                    // name. Writing the descriptor moves nothing at all.
                    const widget = entry.socket?._widget || entry.widget;
                    const own = entry.row.getBoundingClientRect();
                    const anchor = own.height > 0 ? own : entry.heading.getBoundingClientRect();
                    const visible = anchor.height > 0 && anchor.bottom > panelBox.top && anchor.top < panelBox.bottom;
                    // ComfyUI only draws a widget-backed input's ball while it is hovered, is being
                    // dragged onto, or has a link; `alwaysVisible` is the frontend's own flag for
                    // the rest of the time (its shim-widget conversion sets the same one), and it
                    // is what follows the panel's scroller here.
                    if (entry.socket) entry.socket.alwaysVisible = visible;
                    if (!widget || !visible) continue;
                    const centre = (panel?.y || 0) + (anchor.top + anchor.height / 2 - panelBox.top) / scale;
                    const lowest = Math.max(0, nodeHeight - NATIVE_SLOT_HEIGHT);
                    widget.y = Math.min(Math.max(0, centre - NATIVE_SLOT_HEIGHT / 2), lowest);
                }
                // Hidden widgets are skipped by the node's widget layout, so nothing recomputes
                // their slots; this is the frontend's own flag for "re-lay the widget slots on the
                // next draw" (set by every widget order change), and `ponytail:` it is private.
                node._widgetSlotsDirty = true;
                app.graph?.setDirtyCanvas?.(true, true);
            };
            const alignSoon = () => setTimeout(alignSockets, 0);

            // ComfyUI insets a DOM widget by five pixels a side here, which is the strip the node's
            // resize handles are grabbed in, and the root leaves the same five on the right and at
            // the bottom, so the card area never sits over them.
            const panel = node.addDOMWidget("sampler_controls", "hr_endless_sampler_controls", root, { serialize: false, margin: 5 });
            if (panel) {
                panel.serialize = false;
                panel.serializeValue = () => undefined;
            }
            for (const section of collapsibleSections) {
                section.addEventListener("toggle", () => {
                    app.graph?.setDirtyCanvas?.(true, true);
                    alignSoon();
                });
            }
            // The panel is a DOM widget, so ComfyUI never sees a right-click on it and the node's
            // context menu cannot open. The frontend's own widgets re-issue the event onto the
            // canvas element for exactly this reason, which is what the panel does here; the ball
            // keeps its own slot menu.
            root.addEventListener("pointerdown", event => {
                if (event.button !== 2) return;
                const canvas = app.canvas?.canvas;
                if (!canvas) return;
                event.preventDefault();
                event.stopPropagation();
                canvas.dispatchEvent(new PointerEvent(event.type, event));
            }, { capture: true });
            // The browser's own menu is suppressed on the canvas by a handler of ComfyUI's, which
            // the panel never reaches; the same suppression is repeated here or it covers the node's.
            root.addEventListener("contextmenu", event => {
                event.preventDefault();
                event.stopPropagation();
            });

            // The rows scroll inside the panel while the canvas stays put, so the balls have to be
            // re-placed as the rows move under them.
            root.addEventListener("scroll", alignSoon);
            if (typeof ResizeObserver === "function") {
                const alignObserver = new ResizeObserver(alignSoon);
                alignObserver.observe(root);
                const previousRemoved = node.onRemoved;
                node.onRemoved = function () {
                    alignObserver.disconnect();
                    previousRemoved?.apply(this, arguments);
                };
            }
            alignSoon();
        };
    },
});
