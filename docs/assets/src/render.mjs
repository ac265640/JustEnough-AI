// Renders docs/assets/architecture.svg to architecture.jpg (2400 px wide), after the handwriting fonts load.
// Needs Chrome and puppeteer-core:  node docs/assets/src/render.mjs [path-to-chrome]
import puppeteer from 'puppeteer-core';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const svg = path.resolve(here, '..', 'architecture.svg');
const out = path.resolve(here, '..', 'architecture.jpg');
const chrome = process.argv[2] ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const browser = await puppeteer.launch({ executablePath: chrome, headless: 'new' });
const page = await browser.newPage();
await page.setViewport({ width: 1600, height: 1240, deviceScaleFactor: 1.5 });
await page.goto(`file://${svg}`, { waitUntil: 'networkidle0' });
await new Promise((r) => setTimeout(r, 1500));
await page.screenshot({ path: out, type: 'jpeg', quality: 84 });
await browser.close();
console.log(out);
