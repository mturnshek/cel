// Development check only; the viewer has no dependency on Node or the old repo.
// Usage: node benchmarks/archive/precision/generate_reference.js /path/to/cellular_automata_color_mixing
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const __dirname = path.dirname(fileURLToPath(import.meta.url));
import vm from 'node:vm';
import crypto from 'node:crypto';
const digest = data => crypto.createHash('sha256').update(data).digest('hex');
const names = ['snowflakes_flashing', 'shivas_locket', 'shiva_appears1', 'sketch',
    'solenoidic_whirls', 'whirlpools_brain', 'entropic_decay', 'brainwaves'];
const result = {};
for (const name of names) {
    const file = (name === 'brainwaves' ? 'whirlpools_brain' : name) + '.js';
    let source = fs.readFileSync(path.join(process.argv[2], file), 'utf8');
    const sourceHash = digest(source);
    if (name === 'brainwaves') source = source.replace('blend_coefficient = 0.004;', 'blend_coefficient = 0.04;');
    source = source.replace('return grid;', 'globalThis.snapshot = () => grid; globalThis.advance = grid.update; globalThis.paint = grid.draw; return grid;');
    source = source.replace('cellular_automata_color_mixing_animloop();', '');
    let pixels;
    const ctx = {fillStyle: [0, 0, 0], fillRect(x, y, w, h) {
        for (let yy = y; yy < Math.min(y + h, canvas.height); yy++) {
            for (let xx = x; xx < Math.min(x + w, canvas.width); xx++) {
                for (let c = 0; c < 3; c++) pixels[(yy * canvas.width + xx) * 3 + c] = Math.round(Math.max(0, Math.min(255, this.fillStyle[c])));
            }
        }
    }};
    const canvas = {getContext: () => ctx, addEventListener() {}};
    const context = vm.createContext({document: {getElementById: () => canvas},
        window: {requestAnimFrame() {}}, rgba: (...values) => values, random_byte: () => 0});
    vm.runInContext(source, context);
    pixels = Buffer.alloc(canvas.width * canvas.height * 3);
    const frames = {};
    for (let frame = 0; frame <= 60; frame++) {
        if ([0, 1, 2, 10, 60].includes(frame)) {
            const grid = context.snapshot();
            const state = Buffer.alloc(canvas.width * canvas.height * 3 * 8);
            let offset = 0;
            for (let y = 0; y < canvas.height; y++) for (let x = 0; x < canvas.width; x++) {
                for (let c = 0; c < 3; c++) {
                    if (!Number.isFinite(grid[x][y][c])) throw new Error(`${name}: non-finite cell at frame ${frame}`);
                    state.writeDoubleLE(grid[x][y][c], offset);
                    offset += 8;
                }
            }
            context.paint();
            frames[frame] = {state: digest(state), display: digest(pixels)};
        }
        if (frame < 60) context.advance();
    }
    result[name] = {file, sourceHash, width: canvas.width, height: canvas.height, frames};
    console.log(`Captured ${name}`);
}
fs.writeFileSync(path.join(__dirname, 'original_reference.json'), JSON.stringify(result, null, 2) + '\n');
