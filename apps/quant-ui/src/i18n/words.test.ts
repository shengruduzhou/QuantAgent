import ts from "typescript";
import { expect, test } from "vitest";
import english from "./en.json";

/** Every Chinese text of the pages goes through t() or tx() and has an English version with the same values in it. */
const CHINESE = /[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]/;
const FILES = import.meta.glob<string>("../**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true });
const holes = (text: string): string[] => [...new Set([...text.matchAll(/\{(\d+)/g)].map((hole) => hole[1]))].sort();

const wrapped = new Set<string>();
const bare: string[] = [];
for (const [file, text] of Object.entries(FILES)) {
  if (/\.test\.|\/test\/|^\.\/|LanguageSwitcher/.test(file)) continue;
  if (!CHINESE.test(text)) continue;
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith("x") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const look = (node: ts.Node): void => {
    const part = ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node) || ts.isJsxText(node)
      || ts.isTemplateHead(node) || ts.isTemplateMiddle(node) || ts.isTemplateTail(node);
    if (part && CHINESE.test(node.text)) {
      const call = node.parent;
      if (ts.isCallExpression(call) && call.arguments[0] === node && /^tx?$/.test(call.expression.getText())) wrapped.add(node.text);
      else bare.push(`${file}:${source.getLineAndCharacterOfPosition(node.getStart()).line + 1} ${node.text.trim().slice(0, 40)}`);
    }
    if (ts.isIdentifier(node) && CHINESE.test(node.text)) bare.push(`${file} name ${node.text}`);
    ts.forEachChild(node, look);
  };
  look(source);
}
const words: Record<string, string> = english;

test("no Chinese text of a page bypasses the word list", () => expect(bare).toEqual([]));
test("every text has an English version", () => expect([...wrapped].filter((text) => !words[text])).toEqual([]));
test("the word list holds nothing that no page uses", () => expect(Object.keys(words).filter((text) => !wrapped.has(text))).toEqual([]));
test("the English versions are English and keep every value", () =>
  expect(Object.entries(words).filter(([zh, en]) => CHINESE.test(en) || holes(zh).join() !== holes(en).join())).toEqual([]));
