// cd <a folder with playwright installed> && node <repo>/scripts/ui_round/tour.mjs <picture folder> <port> <zh|en> [desktop|phone]
//
// Opens every page and reports Chinese left in English mode, text that is cut off without a tooltip, sideways scrolling
// and errors. Company names, file names and the owner's own strategy names stay Chinese.
import { createRequire } from "node:module";

const { chromium } = createRequire(`${process.cwd()}/`)("playwright");
const [folder, port, language, size = "desktop"] = process.argv.slice(2);
const PATHS = ["/", "/market-intelligence", "/stock-replay?symbol=600519.SH", "/factors", "/fusion", "/strategy", "/runs", "/models", "/backtests", "/paper", "/council", "/runtime", "/runtime?view=sources", "/runtime?view=files", "/runtime?view=fetch", "/runtime?view=cleanup", "/governance", "/settings", "/help"];
const phone = size === "phone";

const browser = await chromium.launch();
// A phone is touched: its controls are larger than those of a narrow window, and that is what cuts a title.
const context = await browser.newContext(phone ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true } : { viewport: { width: 1440, height: 1000 } });
await context.addInitScript(([lang, theme]) => {
  const tab = { id: "a", moduleId: "tour", path: location.pathname + location.search, title: "", context: {}, pinned: false, dirty: false, status: "idle", createdAt: 1 };
  localStorage.setItem("quantagent.language", lang);
  localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, theme, railExpanded: true, dockOpen: false, tabs: [tab], activeTabId: "a", closedTabs: [], split: null }));
}, [language, phone ? "night" : "day"]);

function look() {
  const han = /[\u3400-\u9fff]/;
  const chinese = new Set();
  const cut = new Set();
  const texts = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (texts.nextNode()) {
    const element = texts.currentNode.parentElement;
    const text = texts.currentNode.textContent.trim();
    if (!text || !element.offsetParent) continue;
    if (han.test(text) && !element.closest(".vnext-language")) chinese.add(text.slice(0, 60));
    const style = getComputedStyle(element);
    if (element.clientWidth > 1 && element.scrollWidth > element.clientWidth + 1 && style.overflowX !== "visible" && style.textOverflow !== "clip" && !element.closest("[title]")) cut.add(text.slice(0, 40));
  }
  for (const element of document.querySelectorAll("[aria-label],[title],[placeholder]")) {
    for (const name of ["aria-label", "title", "placeholder"]) {
      const text = element.getAttribute(name);
      if (text && han.test(text) && !element.closest(".vnext-language")) chinese.add(`${name}=${text.slice(0, 50)}`);
    }
  }
  return { chinese: [...chinese], cut: [...cut], sideways: document.documentElement.scrollWidth - innerWidth };
}

await Promise.all(PATHS.map(async (path) => {
  const page = await context.newPage();
  const errors = [];
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text().slice(0, 120)); });
  page.on("pageerror", (error) => errors.push(String(error).slice(0, 120)));
  await page.goto(`http://127.0.0.1:${port}${path}`);
  await page.waitForLoadState("networkidle", { timeout: 15_000 }).catch(() => {});
  await page.waitForTimeout(700);
  const seen = await page.evaluate(look);
  await page.screenshot({ path: `${folder}/${language}-${size}-${path.replace(/\W+/g, "-") || "start"}.png` });
  const found = { ...(language === "en" ? { chinese: seen.chinese } : {}), cut: seen.cut, sideways: seen.sideways > 0 ? [`${seen.sideways} px`] : [], errors };
  const faults = Object.entries(found).filter(([, list]) => list.length).map(([name, list]) => `${name} ${JSON.stringify(list.slice(0, 8))}`);
  console.log(`${path}: ${faults.join("; ") || "ok"}`);
  await page.close();
}));
await browser.close();
