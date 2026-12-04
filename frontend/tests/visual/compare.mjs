import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';
import { PNG } from 'pngjs';
import pixelmatch from 'pixelmatch';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const FRONTEND_DIR = path.resolve(__dirname, '../..');
const ROOT_DIR = path.resolve(FRONTEND_DIR, '..');
const MOCKUP_PNG_DIR = path.join(__dirname, 'baseline');

const OUT_ACTUAL = path.join(__dirname, 'actual');
const OUT_DIFF = path.join(__dirname, 'diff');
const OUT_SIDE = path.join(__dirname, 'side');

[OUT_ACTUAL, OUT_DIFF, OUT_SIDE].forEach((dir) => {
  fs.mkdirSync(dir, { recursive: true });
});

const TARGETS = [
  { name: 'Web-Landing', previewPath: '/__preview/Web-Landing', heights: { 1280: 1120, 390: 2115 } },
  { name: 'Web-Login', previewPath: '/__preview/Web-Login', heights: { 1280: 900, 390: 900 } },
  { name: 'Web-Nickname', previewPath: '/__preview/Web-Nickname', heights: { 1280: 900, 390: 900 } },
  { name: 'Web-Upload', previewPath: '/__preview/Web-Upload', heights: { 1280: 900, 390: 1332 } },
  { name: 'Web-Intake', previewPath: '/__preview/Web-Intake', heights: { 1280: 900, 390: 1859 } },
  { name: 'Web-Scenes', previewPath: '/__preview/Web-Scenes', heights: { 1280: 900, 390: 1248 } },
  { name: 'Web-Review', previewPath: '/__preview/Web-Review', heights: { 1280: 1000, 390: 1630 } },
  { name: 'Web-Done', previewPath: '/__preview/Web-Done', heights: { 1280: 1000, 390: 1100 } },
  { name: 'Web-History', previewPath: '/__preview/Web-History', heights: { 1280: 1000, 390: 1000 } },
];

const WIDTHS = [1280, 390];

async function isServerRunning(url) {
  try {
    const res = await fetch(url);
    return res.ok || res.status === 404;
  } catch {
    return false;
  }
}

async function startViteServer() {
  const url = 'http://localhost:5173';
  if (await isServerRunning(url)) {
    console.log('Using existing Vite dev server at', url);
    return null;
  }

  console.log('Starting Vite dev server...');
  const child = spawn('npx', ['vite', '--port', '5173', '--host'], {
    cwd: FRONTEND_DIR,
    shell: true,
    stdio: 'ignore',
  });

  // Wait for server to become responsive
  for (let i = 0; i < 30; i++) {
    await new Promise((r) => setTimeout(r, 500));
    if (await isServerRunning(url)) {
      console.log('Vite server started at', url);
      return child;
    }
  }

  throw new Error('Failed to start Vite dev server after 15 seconds');
}

function loadPng(filePath) {
  const data = fs.readFileSync(filePath);
  return PNG.sync.read(data);
}

function createSideBySide(refPng, actPng) {
  const width = refPng.width + actPng.width;
  const height = Math.max(refPng.height, actPng.height);
  const side = new PNG({ width, height });

  // Clear with white
  side.data.fill(255);

  // Copy refPng into left half
  for (let y = 0; y < refPng.height; y++) {
    for (let x = 0; x < refPng.width; x++) {
      const srcIdx = (refPng.width * y + x) << 2;
      const dstIdx = (width * y + x) << 2;
      side.data[dstIdx] = refPng.data[srcIdx];
      side.data[dstIdx + 1] = refPng.data[srcIdx + 1];
      side.data[dstIdx + 2] = refPng.data[srcIdx + 2];
      side.data[dstIdx + 3] = refPng.data[srcIdx + 3];
    }
  }

  // Copy actPng into right half
  for (let y = 0; y < actPng.height; y++) {
    for (let x = 0; x < actPng.width; x++) {
      const srcIdx = (actPng.width * y + x) << 2;
      const dstIdx = (width * y + (x + refPng.width)) << 2;
      side.data[dstIdx] = actPng.data[srcIdx];
      side.data[dstIdx + 1] = actPng.data[srcIdx + 1];
      side.data[dstIdx + 2] = actPng.data[srcIdx + 2];
      side.data[dstIdx + 3] = actPng.data[srcIdx + 3];
    }
  }

  return side;
}

function maskArea(png, box) {
  if (!box) return;
  const startX = Math.max(0, Math.floor(box.x));
  const endX = Math.min(png.width, Math.ceil(box.x + box.width));
  const startY = Math.max(0, Math.floor(box.y));
  const endY = Math.min(png.height, Math.ceil(box.y + box.height));

  for (let y = startY; y < endY; y++) {
    for (let x = startX; x < endX; x++) {
      const idx = (png.width * y + x) << 2;
      png.data[idx] = 0;
      png.data[idx + 1] = 0;
      png.data[idx + 2] = 0;
      png.data[idx + 3] = 255;
    }
  }
}

async function runVisualTests() {
  const serverProcess = await startViteServer();

  const results = [];
  let allPassed = true;

  const browser = await chromium.launch();

  try {
    for (const target of TARGETS) {
      for (const width of WIDTHS) {
        const refFileName = `${target.name}@${width}.png`;
        const refPath = path.join(MOCKUP_PNG_DIR, refFileName);

        if (!fs.existsSync(refPath)) {
          console.warn(`Reference image missing: ${refPath}`);
          continue;
        }

        const refPng = loadPng(refPath);
        const initialHeight = target.heights[width] || 900;

        const context = await browser.newContext({
          viewport: { width, height: initialHeight },
          reducedMotion: 'reduce',
          deviceScaleFactor: 1,
        });

        const page = await context.newPage();
        const targetUrl = `http://localhost:5173${target.previewPath}`;

        await page.goto(targetUrl, { waitUntil: 'networkidle', timeout: 10000 });
        await page.evaluate(() => document.fonts.ready);
        await page.evaluate(() => document.fonts.check("17px 'Pretendard GOV'"));
        await page.waitForTimeout(300);

        // Get bounding box of video container on Landing page for masking
        let maskBox = null;
        if (target.name === 'Web-Landing') {
          const videoEl = page.locator('#landing-video-container');
          if (await videoEl.count() > 0) {
            maskBox = await videoEl.boundingBox();
          }
        }

        const actualPath = path.join(OUT_ACTUAL, refFileName);
        await page.screenshot({ path: actualPath, fullPage: true });

        const actPng = loadPng(actualPath);
        await context.close();

        // Check height difference
        const heightDiff = Math.abs(refPng.height - actPng.height);

        // Prepare unified comparison buffer of max dimensions
        const compWidth = Math.max(refPng.width, actPng.width);
        const compHeight = Math.max(refPng.height, actPng.height);

        const normRef = new PNG({ width: compWidth, height: compHeight });
        normRef.data.fill(255);
        PNG.bitblt(refPng, normRef, 0, 0, refPng.width, refPng.height, 0, 0);

        const normAct = new PNG({ width: compWidth, height: compHeight });
        normAct.data.fill(255);
        PNG.bitblt(actPng, normAct, 0, 0, actPng.width, actPng.height, 0, 0);

        // Mask video container on Landing
        if (maskBox) {
          maskArea(normRef, maskBox);
          maskArea(normAct, maskBox);
        }

        const diffPng = new PNG({ width: compWidth, height: compHeight });
        const mismatchedPixels = pixelmatch(
          normRef.data,
          normAct.data,
          diffPng.data,
          compWidth,
          compHeight,
          { threshold: 0.1 }
        );

        const totalPixels = compWidth * compHeight;
        const mismatchPct = (mismatchedPixels / totalPixels) * 100;

        // Save diff image
        const diffPath = path.join(OUT_DIFF, refFileName);
        fs.writeFileSync(diffPath, PNG.sync.write(diffPng));

        // Save side-by-side image
        const sidePng = createSideBySide(refPng, actPng);
        const sidePath = path.join(OUT_SIDE, refFileName);
        fs.writeFileSync(sidePath, PNG.sync.write(sidePng));

        // Criteria: pixel mismatch <= 1.5%, height diff <= 8px
        const heightPassed = heightDiff <= 8;
        const pixelPassed = mismatchPct <= 1.5;
        const passed = heightPassed && pixelPassed;

        if (!passed) {
          allPassed = false;
        }

        results.push({
          target: target.name,
          width,
          refHeight: refPng.height,
          actHeight: actPng.height,
          heightDiff,
          mismatchedPixels,
          totalPixels,
          mismatchPct: mismatchPct.toFixed(2),
          maskBox: maskBox ? { x: Math.round(maskBox.x), y: Math.round(maskBox.y), width: Math.round(maskBox.width), height: Math.round(maskBox.height) } : null,
          passed,
        });
      }
    }

    // Capture /__preview/components
    const compCtx = await browser.newContext({
      viewport: { width: 1280, height: 900 },
      reducedMotion: 'reduce',
      deviceScaleFactor: 1,
    });
    const compPage = await compCtx.newPage();
    await compPage.goto('http://localhost:5173/__preview/components', { waitUntil: 'networkidle' });
    await compPage.evaluate(() => document.fonts.ready);
    await compPage.waitForTimeout(300);
    const compActualPath = path.join(OUT_ACTUAL, 'Components.png');
    await compPage.screenshot({ path: compActualPath, fullPage: true });
    await compCtx.close();
  } finally {
    await browser.close();
    if (serverProcess) {
      serverProcess.kill();
    }
  }

  // Print results table
  console.log('\n=== Visual Regression Test Results ===');
  console.log(
    'Target'.padEnd(16) +
    'Width'.padEnd(8) +
    'Ref H'.padEnd(8) +
    'Act H'.padEnd(8) +
    'H Diff'.padEnd(8) +
    'Pixel Diff%'.padEnd(14) +
    'Status'
  );
  console.log('-'.repeat(70));

  for (const r of results) {
    const status = r.passed ? 'PASS' : 'FAIL';
    const maskInfo = r.maskBox ? ` (Masked: [x=${r.maskBox.x}, y=${r.maskBox.y}, w=${r.maskBox.width}, h=${r.maskBox.height}])` : '';
    console.log(
      r.target.padEnd(16) +
      String(r.width).padEnd(8) +
      String(r.refHeight).padEnd(8) +
      String(r.actHeight).padEnd(8) +
      (String(r.heightDiff) + 'px').padEnd(8) +
      (String(r.mismatchPct) + '%').padEnd(14) +
      status +
      maskInfo
    );
  }
  console.log('-'.repeat(70));
  console.log(`Total: ${results.length}, Passed: ${results.filter((r) => r.passed).length}, Failed: ${results.filter((r) => !r.passed).length}`);
  console.log(`Components preview screenshot: ${path.join(OUT_ACTUAL, 'Components.png')}`);

  if (!allPassed) {
    process.exit(1);
  }
}

runVisualTests().catch((err) => {
  console.error('Visual test failed with error:', err);
  process.exit(1);
});
