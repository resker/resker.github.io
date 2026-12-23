// Writes each shader exported by gpu/shaders.js to <dir>/<name>.wgsl so CI can validate it.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import * as shaders from '../gpu/shaders.js';

const dir = process.argv[2];
mkdirSync(dir, { recursive: true });
for (const [name, source] of Object.entries(shaders)) {
  writeFileSync(join(dir, `${name}.wgsl`), source);
}
