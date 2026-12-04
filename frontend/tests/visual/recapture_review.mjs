import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '../..');
const ROOT_DIR = path.resolve(FRONTEND_DIR, '..');

const PNG_DIR = path.join(ROOT_DIR, 'design', 'mockups', 'png');
const BACKUP_DIR = path.join(ROOT_DIR, 'design', 'mockups', 'png_backup');
const HTML_FILE = path.join(ROOT_DIR, 'design', 'mockups', 'html', 'Web-Review.html');

// 1. Create backup dir and copy existing files
fs.mkdirSync(BACKUP_DIR, { recursive: true });
['Web-Review@1280.png', 'Web-Review@390.png'].forEach((file) => {
  const src = path.join(PNG_DIR, file);
  const dst = path.join(BACKUP_DIR, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, dst);
    console.log(`Backed up ${file} to ${BACKUP_DIR}`);
  }
});

// 2. Launch Chromium and capture identical to render.mjs
const browser = await chromium.launch();
const widths = [1280, 390];

for (const w of widths) {
  const ctx = await browser.newContext({
    viewport: { width: w, height: 1000 },
    reducedMotion: 'reduce',
    deviceScaleFactor: 1,
  });
  const page = await ctx.newPage();
  await page.goto('file://' + path.resolve(HTML_FILE).replace(/\\/g, '/'));
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(150);
  const fontOk = await page.evaluate(() => document.fonts.check("17px 'Pretendard GOV'"));
  const outFile = `Web-Review@${w}.png`;
  const outPath = path.join(PNG_DIR, outFile);
  await page.screenshot({ path: outPath, fullPage: true });
  const h = await page.evaluate(() => document.documentElement.scrollHeight);
  console.log(`Recaptured ${outFile}: height ${h}, fontOk: ${fontOk}`);
  await ctx.close();
}

await browser.close();
console.log('Recapture complete.');
