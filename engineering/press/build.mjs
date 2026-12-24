// Runs README Press without changing it, with longer browser timeouts.
// Vivliostyle keeps the page busy during layout. Puppeteer gives up on a busy page after 180 s
// ("Waiting failed"), and README Press waits 300 s for the layout. A long book needs more.
// Usage: node build.mjs CONFIG [normal|high|print|all]
import { existsSync, realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve, delimiter } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
if (!process.env.PUPPETEER_EXECUTABLE_PATH && existsSync(chrome)) process.env.PUPPETEER_EXECUTABLE_PATH = chrome;
if (spawnSync('qpdf', ['--version']).error) {
  console.warn('qpdf is missing: the PDF is not linearized. Install it before a release (brew install qpdf poppler).');
  process.env.PATH = `${resolve(here, 'shim')}${delimiter}${process.env.PATH}`;
}
const press = realpathSync(fileURLToPath(import.meta.resolve('readme-press')));
const { default: puppeteer } = await import(pathToFileURL(createRequire(press).resolve('puppeteer')).href);
const launch = puppeteer.launch.bind(puppeteer);
const LIMIT = 1_800_000;
puppeteer.launch = async (options = {}) => {
  const browser = await launch({ protocolTimeout: LIMIT, ...options });
  const newPage = browser.newPage.bind(browser);
  browser.newPage = async (...args) => {
    const page = await newPage(...args);
    const waitForFunction = page.waitForFunction.bind(page);
    page.waitForFunction = (fn, opts, ...rest) => waitForFunction(fn, { ...opts, timeout: LIMIT }, ...rest);
    return page;
  };
  return browser;
};

const { runBuild } = await import('readme-press');
try {
  await runBuild({ configFile: process.argv[2], quality: process.argv[3] ?? 'normal' });
} catch (error) {
  for (let e = error; e; e = e.cause) console.error(e.stack ?? e);
  process.exit(1);
}
