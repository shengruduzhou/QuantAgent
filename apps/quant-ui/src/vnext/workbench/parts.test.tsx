import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, test, vi } from "vitest";
import { Command, Path } from "./parts";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(document, "execCommand");
});

test("a path may break after a slash or an underscore, and its text stays as it is", () => {
  const { container } = render(<Path>/data/live/kill_switch_state.json</Path>);
  expect(container.innerHTML).toBe("<code>/<wbr>data/<wbr>live/<wbr>kill_<wbr>switch_<wbr>state.json</code>");
  expect(container.textContent).toBe("/data/live/kill_switch_state.json");
});

describe("a command", () => {
  const COMMAND = "cd /srv/quant && python3 scripts/snapshot.py --allow-network";
  const press = async (said: string): Promise<void> => {
    const { container } = render(<Command>{COMMAND}</Command>);
    expect(container.querySelector("code")).toHaveTextContent(COMMAND);
    expect(screen.getByRole("status")).toBeEmptyDOMElement();
    fireEvent.click(screen.getByRole("button", { name: "复制" }));
    expect(await screen.findByText(said)).toBe(screen.getByRole("status"));
  };

  test("is copied by one press, and the page says so", async () => {
    const writeText = vi.fn(async () => undefined);
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText } }));
    await press("已复制");
    expect(writeText.mock.calls).toEqual([[COMMAND]]);
  });

  test.each([[true, "已复制", ""], [false, "浏览器不让复制。命令已经选中，请按 Ctrl+C。", COMMAND]])("on an address without https, where a page has no clipboard, it goes the old way, or is selected: %s", async (allowed, said, selected) => {
    const taken: string[] = [];
    // jsdom has neither a clipboard nor this
    Object.defineProperty(document, "execCommand", { configurable: true, value: () => { taken.push((document.activeElement as HTMLTextAreaElement).value); return allowed; } });
    await press(said);
    expect(taken).toEqual([COMMAND]);
    expect(window.getSelection()?.toString()).toBe(selected);
    expect(document.querySelector("textarea")).toBeNull();
  });
});
