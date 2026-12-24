import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test } from "vitest";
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
