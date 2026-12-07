// Run with: node tests/test_gemma_preproduction_ui.js
//
// The Gemma provider's cache switch is kept in the schema for older workflows but must not be drawn,
// so this checks that the widget keeps its value while the node stops showing it, and that a workflow
// load — which rebuilds the widgets — does not bring it back.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

let extension;
const app = {registerExtension: value => { extension = value; }};
vm.runInNewContext(fs.readFileSync('web/gemma_preproduction_ui.js', 'utf8'), {window: {comfyAPI: {app: {app}}}});

(async () => {
    function Node() {
        this.widgets = [
            {name: 'cache_gemma_preproduction', value: true, options: {}},
            {name: 'gemma4_mtp', value: false, options: {}},
            {name: 'production_think_budget', value: 2048, options: {}},
        ];
    }
    Node.prototype.setDirtyCanvas = () => {};

    // Another node type is left alone.
    const untouched = {prototype: {}};
    await extension.beforeRegisterNodeDef(untouched, {name: 'SomethingElse'});
    assert.equal(untouched.prototype.onNodeCreated, undefined);

    await extension.beforeRegisterNodeDef(Node, {name: 'HREndlessGemmaPreProduction'});
    const node = new Node();
    node.onNodeCreated();
    const cache = node.widgets.find(widget => widget.name === 'cache_gemma_preproduction');
    assert.equal(cache.hidden, true, 'the cache switch must not be drawn');
    assert.equal(cache.options.hidden, true, 'and must be hidden the way the layout reads it');
    assert.equal(cache.value, true, 'a workflow that set it keeps the value');
    const others = node.widgets.filter(widget => widget.name !== 'cache_gemma_preproduction');
    assert.deepEqual(others.map(widget => widget.hidden), [undefined, undefined], 'the other controls stay visible');

    // The budgets and the MTP switch are the node's real controls, so they are not in the hidden list.
    assert.equal(node.widgets.find(widget => widget.name === 'gemma4_mtp').options.hidden, undefined);

    // A workflow load arrives through onConfigure, and it rebuilds the widgets on the way.
    node.widgets = [{name: 'cache_gemma_preproduction', value: false, options: {}}];
    node.onConfigure({});
    assert.equal(node.widgets[0].hidden, true, 'the hide is put back after a load');

    console.log('Gemma provider widget check passed.');
})();
