/** Scrolls a list so that one of its items is in sight. `scrollIntoView` would scroll the page too, and move the place where the first Tab starts. */
export function reveal(list: HTMLElement | null | undefined, item: HTMLElement | null | undefined): void {
  if (!list || !item) return;
  const [box, target] = [list.getBoundingClientRect(), item.getBoundingClientRect()];
  // An item that is longer than the list, such as the row of a wide table, stays as it is in that direction.
  if (target.width <= box.width && (target.left < box.left || target.right > box.right)) list.scrollLeft += target.left - box.left - (box.width - target.width) / 2;
  if (target.height <= box.height && (target.top < box.top || target.bottom > box.bottom)) list.scrollTop += target.top - box.top - (box.height - target.height) / 2;
}
