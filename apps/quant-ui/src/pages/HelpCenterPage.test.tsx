import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test } from "vitest";
import english from "../i18n/en.json";
import { currentPath, vnextModules } from "../vnext/workspace/modules";
import { HelpCenterPage } from "./HelpCenterPage";

afterEach(() => cleanup());

test("every help link opens a page that still exists, inside QuantAgent", () => {
  render(<MemoryRouter><HelpCenterPage /></MemoryRouter>);

  expect(screen.getByRole("heading", { name: "帮助中心" })).toBeInTheDocument();
  const links = screen.getAllByRole("link").map((link) => link.getAttribute("href") ?? "");
  expect(links.length).toBeGreaterThan(5);
  for (const link of links) {
    // A retired path still redirects, so it has to be compared before that.
    expect(currentPath(link)).toBe(link);
    expect(vnextModules.map((module) => module.path)).toContain(link.split("?")[0]);
  }
});

test("what the help names in quotes is called that on a page, in both languages", () => {
  render(<MemoryRouter><HelpCenterPage /></MemoryRouter>);
  const words: Record<string, string> = english;
  const answers = screen.getAllByRole("definition").map((answer) => answer.textContent ?? "");
  const named = answers.flatMap((answer) => [...answer.matchAll(/“([^”]+)”/g)].map(([, name]) => [answer, name]));
  expect(named.length).toBeGreaterThan(2);
  expect(named.filter(([, name]) => !words[name])).toEqual([]); // the section "首次揭盲" had another name by then
  expect(named.filter(([answer, name]) => !words[answer].includes(`"${words[name]}"`))).toEqual([]);
});
