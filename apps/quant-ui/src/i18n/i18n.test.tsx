import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

afterEach(() => { localStorage.clear(); vi.resetModules(); vi.doUnmock("./en.json"); vi.unstubAllGlobals(); });

async function inLanguage(stored: string | null, words: Record<string, string> = {}) {
  vi.resetModules();
  vi.doMock("./en.json", () => ({ default: words }));
  if (stored) localStorage.setItem("quantagent.language", stored);
  return import("./index");
}

test("pages are Chinese until the reader chooses English", async () => {
  const { t, locale } = await inLanguage(null, { "{0} 个候选": "{0} {0:candidate|candidates}" });
  expect(t("{0} 个候选", 3)).toBe("3 个候选");
  expect([locale, document.documentElement.lang]).toEqual(["zh-CN", "zh-CN"]);
});

test("English fills in values, picks singular or plural and leaves out what is not there", async () => {
  const { t, locale } = await inLanguage("en", { "{0} 个候选": "{0} {0:candidate|candidates}", "{0}，{1}": "{1} of {0}" });
  expect([t("{0} 个候选", 1), t("{0} 个候选", 2), t("{0}，{1}", "x", 0), t("{0}，{1}", null, false)]).toEqual(["1 candidate", "2 candidates", "0 of x", " of "]);
  expect([locale, document.documentElement.lang]).toEqual(["en-US", "en-US"]);
});

test("a text without an English version stays readable in Chinese", async () => {
  const { t } = await inLanguage("en");
  expect(t("研究问题")).toBe("研究问题");
});

test("texts with links and code keep them, in the order of the language", async () => {
  const { tx } = await inLanguage("en", { "运行 {0}，再看 {1}": "See {1} after {0}" });
  const { container } = render(<p>{tx("运行 {0}，再看 {1}", <code>train</code>, <a href="/runs">runs</a>)}</p>);
  expect(container.innerHTML).toBe('<p>See <a href="/runs">runs</a> after <code>train</code></p>');
});

test("the switch names each language in itself, stores the choice and opens the page again", async () => {
  await inLanguage("zh");
  const reload = vi.fn();
  vi.stubGlobal("location", { ...window.location, reload });
  const { LanguageSwitcher } = await import("../vnext/shell/LanguageSwitcher");
  render(<LanguageSwitcher />);
  expect(screen.getByRole("button", { name: "中" }).getAttribute("aria-pressed")).toBe("true");
  expect(screen.getByRole("button", { name: "中" }).title).toBe("中文");
  fireEvent.click(screen.getByRole("button", { name: "中" }));
  expect(reload).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "EN" }));
  expect(localStorage.getItem("quantagent.language")).toBe("en");
  expect(reload).toHaveBeenCalledOnce();
});
