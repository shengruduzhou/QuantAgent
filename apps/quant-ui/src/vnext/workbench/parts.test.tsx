import { render } from "@testing-library/react";
import { expect, test } from "vitest";
import { Path } from "./parts";

test("a path may break after a slash or an underscore, and its text stays as it is", () => {
  const { container } = render(<Path>/data/live/kill_switch_state.json</Path>);
  expect(container.innerHTML).toBe("<code>/<wbr>data/<wbr>live/<wbr>kill_<wbr>switch_<wbr>state.json</code>");
  expect(container.textContent).toBe("/data/live/kill_switch_state.json");
});
