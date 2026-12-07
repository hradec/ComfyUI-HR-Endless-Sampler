const { app } = window.comfyAPI.app;

// The Gemma provider keeps this widget in its schema, so an older workflow still carries a value,
// but it is a debugging switch rather than a production one and nobody should be setting it by hand.
const HIDDEN_WIDGETS = ["cache_gemma_preproduction"];

app.registerExtension({
    name: "HR.Endless.GemmaPreProduction",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "HREndlessGemmaPreProduction") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            // Hidden widgets are skipped by the node's widget layout, so the value stays in the
            // widget and in the workflow while the node draws one row less.
            const hide = () => {
                for (const name of HIDDEN_WIDGETS) {
                    const widget = this.widgets?.find(candidate => candidate.name === name);
                    if (!widget) continue;
                    widget.hidden = true;
                    widget.options = widget.options || {};
                    widget.options.hidden = true;
                }
            };
            hide();
            // A workflow load rebuilds the widgets, so the hide is put back after it.
            const previousConfigure = this.onConfigure;
            this.onConfigure = function () {
                hide();
                return previousConfigure?.apply(this, arguments);
            };
        };
    },
});
