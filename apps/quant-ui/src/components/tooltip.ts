/**
 * A chart tooltip made of plain lines. ECharts inserts a returned string as HTML, and a
 * name in it can come from a file, so no formatter in this app returns one.
 */
export function tooltipLines(heading: string, lines: string[]): HTMLElement {
  const box = document.createElement("div");
  box.appendChild(document.createElement("strong")).textContent = heading;
  for (const line of lines) box.appendChild(document.createElement("div")).textContent = line;
  return box;
}
