import { useMemo, useRef, useState, type ReactNode } from "react";
import { createPath, NavigationType, parsePath, Router, UNSAFE_LocationContext, type Navigator, type To } from "react-router-dom";
import { canonicalPath } from "../workspace/useWorkspaceStore";
import { useAnchor } from "./useAnchor";

const written = (to: To): string => (typeof to === "string" ? to : createPath(to));

function Pane({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  const box = useRef<HTMLElement>(null);
  useAnchor(box);
  return <section ref={box} className="vnext-workspace-pane secondary" tabIndex={0} aria-label={label}>{children}</section>;
}

/**
 * The second pane, with a navigation of its own: its address is its tab's. What its pages and links do with "the address" goes to
 * `open`, never to the browser's history, which stays the main pane's.
 * react-router allows no router inside a router. Clearing its location context lets one stand here, and only an UNSAFE_ export does that.
 */
export function SecondPane({ path, open, label, children }: { path: string; open: (path: string) => void; label: string; children: ReactNode }): JSX.Element {
  // A tab keeps no `#block`: the last one followed here is held beside it.
  const [followed, setFollowed] = useState({ path: "", hash: "", times: 0 });
  const navigator = useMemo<Navigator>(() => {
    const go = (to: To): void => {
      const address = written(to);
      setFollowed((last) => ({ path: canonicalPath(address), hash: parsePath(address).hash ?? "", times: last.times + 1 }));
      open(address);
    };
    return { createHref: written, push: go, replace: go, go: () => undefined };
  }, [open]);
  const location = { pathname: "/", search: "", ...parsePath(path), hash: followed.path === path ? followed.hash : "", state: null, key: `pane-${followed.times}` };
  return (
    <UNSAFE_LocationContext.Provider value={null as never}>
      <Router navigator={navigator} location={location} navigationType={NavigationType.Push}>
        <Pane label={label}>{children}</Pane>
      </Router>
    </UNSAFE_LocationContext.Provider>
  );
}
