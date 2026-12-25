import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { EntityCommandPalette } from "./EntityCommandPalette";
import { Feedback } from "./Feedback";

const answer = (data: unknown): void => { vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } }))); };
beforeEach(() => answer([]));
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const show = (page: JSX.Element): unknown => render(<QueryClientProvider client={new QueryClient()}><MemoryRouter>{page}</MemoryRouter></QueryClientProvider>);

function Palette(): JSX.Element {
  const [open, setOpen] = useState(false);
  return <><button type="button" onClick={() => setOpen(true)}>找</button><EntityCommandPalette open={open} onClose={() => setOpen(false)} openPath={vi.fn()} /></>;
}

test("Tab stays inside an open dialog, and Escape gives the focus back to what opened it", () => {
  show(<><Feedback page="/paper" /><button type="button">外面</button></>);
  const opener = screen.getByRole("button", { name: "写反馈" });
  opener.focus();
  fireEvent.click(opener);
  const first = screen.getByRole("radio", { name: "有问题" });
  const text = screen.getByRole("textbox", { name: "内容" });
  expect(text).toHaveFocus();
  fireEvent.keyDown(text, { key: "Tab" }); // the save button is disabled while the note is empty
  expect(first).toHaveFocus();
  fireEvent.keyDown(first, { key: "Tab", shiftKey: true });
  expect(text).toHaveFocus();
  fireEvent.keyDown(document.body, { key: "Escape" });
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(opener).toHaveFocus();
});

test("a search without a match says how stocks are found, and one letter is no search yet", async () => {
  answer({ groups: [] });
  show(<Palette />);
  fireEvent.click(screen.getByRole("button", { name: "找" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "gzmt" } });
  expect(await screen.findByText("没有匹配的结果。股票用代码或中文名称搜索。")).toBeInTheDocument();
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "茅" } });
  expect(await screen.findByText("再输入一个字。")).toBeInTheDocument();
});

test("a search starts empty after it was closed", () => {
  show(<Palette />);
  const find = screen.getByRole("button", { name: "找" });
  fireEvent.click(find);
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "纸面" } });
  fireEvent.keyDown(document.body, { key: "Escape" }); // wherever the focus is
  expect(screen.queryByRole("dialog")).toBeNull();
  fireEvent.click(find);
  expect(screen.getByRole("combobox")).toHaveValue("");
});
