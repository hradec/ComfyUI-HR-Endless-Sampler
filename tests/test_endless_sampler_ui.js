// Source checks for the node's own parameter panel: the row order the owner asked for and the
// gate that takes chunk_frames out of play while the source shots decide the chunk seams.
const fs = require('fs');
const path = require('path');
const assert = require('assert');

const source = fs.readFileSync(path.join(__dirname, '..', 'web', 'endless_sampler_ui.js'), 'utf8');

// prompt-pre-production sits in its own Prompt section at the top of the panel.
const promptSection = source.match(/\{ title: "Prompt", fields: \[([^\]]*)\]/);
assert.ok(promptSection, 'the Prompt section must exist');
const promptFields = promptSection[1].split(',').map(name => name.trim().replace(/"/g, ''));
assert.ok(promptFields.includes('prompt-pre-production'), 'prompt-pre-production must be listed in the Prompt section');

// taomate_audio_teacher sits in the TaoMate memory section.
const taomateSection = source.match(/\{ title: "TaoMate memory", fields: \[([^\]]*)\]/);
assert.ok(taomateSection, 'the TaoMate memory section must exist');
const taomateFields = taomateSection[1].split(',').map(name => name.trim().replace(/"/g, ''));
assert.ok(taomateFields.includes('taomate_audio_teacher'), 'taomate_audio_teacher must be listed in the TaoMate memory section');

// chunk_type sits above chunk_frames in the panel, which is why it is appended last in the schema.
const chunking = source.match(/\{ title: "Chunking", fields: \[([^\]]*)\]/);
assert.ok(chunking, 'the Chunking section must exist');
const fields = chunking[1].split(',').map(name => name.trim().replace(/"/g, ''));
assert.ok(fields.indexOf('chunk_type') >= 0 && fields.indexOf('chunk_type') < fields.indexOf('chunk_frames'), 'chunk_type must come before chunk_frames');

// The gate disables and dims chunk_frames whenever chunk_type is not "chunk_frames".
assert.match(source, /const GATES = \[\s*\{ controller: "chunk_type", target: "chunk_frames", isEnabled: value => value === "chunk_frames" \},?\s*\];/, 'the gate table must name the pair');
assert.match(source, /target\.control\.disabled = !enabled;/, 'the gated row must be disabled');
assert.match(source, /target\.row\.style\.opacity = enabled \? "" : "\.6";/, 'the gated row must be dimmed');
assert.ok(source.includes('applyGates();') && (source.match(/applyGates\(\);/g) || []).length >= 4, 'the gate must be applied on creation, on edits and on every sync');
assert.match(source, /const refresh = \(\) => \{\s*for \(const entry of fields\.values\(\)\) syncField\(entry\);\s*applyGates\(\);\s*\};/, 'a sync must re-apply the gate');
assert.match(source, /node\.onWidgetChanged = function \(\) \{[\s\S]*?applyGates\(\);\s*\};/, 'an external widget write must re-read the gate');

// A parameter the groups do not name is found on its own and shown in the catch-all group, so a new
// node widget needs no panel code; the panel's own DOM widget, the frontend's retired widgets and
// the ones already placed must not be picked up a second time.
assert.match(source, /const ungrouped = \(node\.widgets \|\| \[\]\)[\s\S]*?!widget\.element[\s\S]*?!widget\.name\.startsWith\("\$\$"\)[\s\S]*?!known\.has\(widget\.name\)/, 'the catch-all must read the node widgets and skip the ones already placed');
assert.match(source, /makeSection\("Other parameters", true\)/, 'the catch-all must have its own group');
console.log('Endless sampler panel field checks passed.');
