/** The id of the block that shows the chosen result of a page. */
export const CHOSEN = "chosen";

/** Opens a run at the run itself: every research question and the list of runs stand above it. */
export const toRun = (id: string): string => `/runs?run=${id}#${CHOSEN}`;
