import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { InstitutionalShell } from "./vnext/shell/InstitutionalShell";

function WorkstationEntry(): JSX.Element {
  const location = useLocation();
  const params = new URLSearchParams(location.search);
  if (params.has("ui")) {
    params.delete("ui");
    const search = params.toString();
    return <Navigate replace to={`${location.pathname}${search ? `?${search}` : ""}`} />;
  }
  return (
    <ErrorBoundary scope="root" location={location.pathname}>
      <InstitutionalShell />
    </ErrorBoundary>
  );
}

export function App(): JSX.Element {
  return <Routes><Route path="*" element={<WorkstationEntry />} /></Routes>;
}
