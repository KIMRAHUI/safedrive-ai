import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '../..');
const ROOT_DIR = path.resolve(FRONTEND_DIR, '..');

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

  for (let i = 0; i < 30; i++) {
    await new Promise((r) => setTimeout(r, 500));
    if (await isServerRunning(url)) {
      console.log('Vite server started at', url);
      return child;
    }
  }

  throw new Error('Failed to start Vite dev server after 15 seconds');
}

async function measure() {
  const serverChild = await startViteServer();

  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 390, height: 1600 },
    deviceScaleFactor: 1,
  });

  console.log('=== Web-Review@390 Block Measurement ===');
  const reviewHtmlUrl = `file://${path.join(ROOT_DIR, 'design', 'mockups', 'html', 'Web-Review.html').replace(/\\/g, '/')}`;
  const reviewPreviewUrl = 'http://localhost:5173/__preview/Web-Review';

  // 1. Measure Web-Review Mockup
  const pageHtml = await context.newPage();
  await pageHtml.goto(reviewHtmlUrl, { waitUntil: 'networkidle' });
  await pageHtml.evaluate(() => document.fonts.ready);

  const htmlCardHeight = await pageHtml.evaluate(() => {
    const card = document.querySelector('main > div');
    return card ? card.getBoundingClientRect().height : null;
  });
  const htmlNoticeHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('main > div > div:first-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlSectionHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('section');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlTitleInputHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('#title');
    return el ? el.parentElement.getBoundingClientRect().height : null;
  });
  const htmlBodyBoxHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('#body');
    return el ? el.parentElement.getBoundingClientRect().height : null;
  });
  const htmlButtonsHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('section > div:last-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlAsideHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('aside');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlScenesHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('aside > div:first-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlAccordionHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('aside > div:last-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlHeaderHeight = await pageHtml.evaluate(() => {
    const el = document.querySelector('header');
    return el ? el.getBoundingClientRect().height : null;
  });
  const htmlTotalHeight = await pageHtml.evaluate(() => document.body.scrollHeight);

  // 2. Measure Web-Review React Preview
  const pageReact = await context.newPage();
  await pageReact.goto(reviewPreviewUrl, { waitUntil: 'networkidle' });
  await pageReact.evaluate(() => document.fonts.ready);

  const reactCardHeight = await pageReact.evaluate(() => {
    const card = document.querySelector('main > div');
    return card ? card.getBoundingClientRect().height : null;
  });
  const reactNoticeHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('main > div > div:first-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactSectionHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('section');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactTitleInputHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('#title');
    return el ? el.parentElement.getBoundingClientRect().height : null;
  });
  const reactBodyBoxHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('#body');
    return el ? el.parentElement.getBoundingClientRect().height : null;
  });
  const reactButtonsHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('section > div:last-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactAsideHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('aside');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactScenesHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('aside > div:first-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactAccordionHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('aside > div:last-child');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactHeaderHeight = await pageReact.evaluate(() => {
    const el = document.querySelector('header');
    return el ? el.getBoundingClientRect().height : null;
  });
  const reactTotalHeight = await pageReact.evaluate(() => document.body.scrollHeight);

  console.log(JSON.stringify([
    { Block: 'Header', Mockup_H: htmlHeaderHeight, React_H: reactHeaderHeight, Diff: (reactHeaderHeight || 0) - (htmlHeaderHeight || 0) },
    { Block: 'Card (main > div)', Mockup_H: htmlCardHeight, React_H: reactCardHeight, Diff: (reactCardHeight || 0) - (htmlCardHeight || 0) },
    { Block: 'Top Notice (파란 안내띠)', Mockup_H: htmlNoticeHeight, React_H: reactNoticeHeight, Diff: (reactNoticeHeight || 0) - (htmlNoticeHeight || 0) },
    { Block: 'Section (초안 영역 전체)', Mockup_H: htmlSectionHeight, React_H: reactSectionHeight, Diff: (reactSectionHeight || 0) - (htmlSectionHeight || 0) },
    { Block: 'Title Input (제목 블록)', Mockup_H: htmlTitleInputHeight, React_H: reactTitleInputHeight, Diff: (reactTitleInputHeight || 0) - (htmlTitleInputHeight || 0) },
    { Block: 'Body Box (본문 박스)', Mockup_H: htmlBodyBoxHeight, React_H: reactBodyBoxHeight, Diff: (reactBodyBoxHeight || 0) - (htmlBodyBoxHeight || 0) },
    { Block: 'Buttons (하단 버튼들)', Mockup_H: htmlButtonsHeight, React_H: reactButtonsHeight, Diff: (reactButtonsHeight || 0) - (htmlButtonsHeight || 0) },
    { Block: 'Aside (우측/하단 사이드)', Mockup_H: htmlAsideHeight, React_H: reactAsideHeight, Diff: (reactAsideHeight || 0) - (htmlAsideHeight || 0) },
    { Block: 'Scenes (장면 썸네일 블록)', Mockup_H: htmlScenesHeight, React_H: reactScenesHeight, Diff: (reactScenesHeight || 0) - (htmlScenesHeight || 0) },
    { Block: 'Accordion (관련 조항)', Mockup_H: htmlAccordionHeight, React_H: reactAccordionHeight, Diff: (reactAccordionHeight || 0) - (htmlAccordionHeight || 0) },
    { Block: 'Total scrollHeight', Mockup_H: htmlTotalHeight, React_H: reactTotalHeight, Diff: (reactTotalHeight || 0) - (htmlTotalHeight || 0) },
  ], null, 2));

  // 3. Measure Web-Upload Mockup vs React
  console.log('\n=== Web-Upload@390 Block Measurement ===');
  const uploadHtmlUrl = `file://${path.join(ROOT_DIR, 'design', 'mockups', 'html', 'Web-Upload.html').replace(/\\/g, '/')}`;
  const uploadPreviewUrl = 'http://localhost:5173/__preview/Web-Upload';

  await pageHtml.goto(uploadHtmlUrl, { waitUntil: 'networkidle' });
  await pageHtml.evaluate(() => document.fonts.ready);
  const upHtmlCard = await pageHtml.evaluate(() => document.querySelector('main > div')?.getBoundingClientRect().height);
  const upHtmlDrop = await pageHtml.evaluate(() => document.querySelector('label[for="file"]')?.parentElement?.getBoundingClientRect().height);
  const upHtmlNotice = await pageHtml.evaluate(() => document.querySelector('ul')?.parentElement?.getBoundingClientRect().height);
  const upHtmlConsent = await pageHtml.evaluate(() => document.querySelector('input[type="checkbox"]')?.parentElement?.getBoundingClientRect().height);
  const upHtmlTotal = await pageHtml.evaluate(() => document.body.scrollHeight);

  await pageReact.goto(uploadPreviewUrl, { waitUntil: 'networkidle' });
  await pageReact.evaluate(() => document.fonts.ready);
  const upReactCard = await pageReact.evaluate(() => document.querySelector('main > div')?.getBoundingClientRect().height);
  const upReactDrop = await pageReact.evaluate(() => document.querySelector('input[type="file"]')?.parentElement?.getBoundingClientRect().height);
  const upReactNotice = await pageReact.evaluate(() => document.querySelector('ul')?.parentElement?.getBoundingClientRect().height);
  const upReactConsent = await pageReact.evaluate(() => document.querySelector('input[type="checkbox"]')?.parentElement?.getBoundingClientRect().height);
  const upReactTotal = await pageReact.evaluate(() => document.body.scrollHeight);

  console.log(JSON.stringify([
    { Block: 'Upload Card (main > div)', Mockup_H: upHtmlCard, React_H: upReactCard, Diff: (upReactCard || 0) - (upHtmlCard || 0) },
    { Block: 'Dropzone', Mockup_H: upHtmlDrop, React_H: upReactDrop, Diff: (upReactDrop || 0) - (upHtmlDrop || 0) },
    { Block: 'Notice list (올리기 전에...)', Mockup_H: upHtmlNotice, React_H: upReactNotice, Diff: (upReactNotice || 0) - (upHtmlNotice || 0) },
    { Block: 'Consent checkbox (Gemini 동의)', Mockup_H: upHtmlConsent, React_H: upReactConsent, Diff: (upReactConsent || 0) - (upHtmlConsent || 0) },
    { Block: 'Upload Total scrollHeight', Mockup_H: upHtmlTotal, React_H: upReactTotal, Diff: (upReactTotal || 0) - (upHtmlTotal || 0) },
  ], null, 2));

  await browser.close();
  if (serverChild) {
    serverChild.kill();
  }
}

measure().catch(console.error);
