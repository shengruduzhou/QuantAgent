import "@testing-library/jest-dom/vitest";
import { configure } from "@testing-library/react";

// A page is loaded when it is opened. On a slow machine that alone takes longer than the usual second.
configure({ asyncUtilTimeout: 5_000 });

class ResizeObserverMock {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}

Object.defineProperty(globalThis, "ResizeObserver", {
  value: ResizeObserverMock,
  writable: true,
});

// jsdom has no Element.scrollTo. It lays nothing out either, so the position that was asked for is all there is.
Object.defineProperty(Element.prototype, "scrollTo", {
  value(this: Element, { top }: ScrollToOptions): void {
    this.scrollTop = top ?? 0;
  },
  writable: true,
});
