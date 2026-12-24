import React from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";
import { App } from "./App";
import "./vnext/styles/tokens.css";
import "./vnext/styles/base.css";
import "./vnext/styles/foundation.css";
import "./vnext/styles/shell.css";
import "./vnext/styles/dashboard.css";
import "./vnext/styles/workbench.css";
import "./vnext/styles/paper.css";
import "./vnext/styles/market.css";
import "./vnext/styles/council.css";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

const root = document.getElementById("root");

if (!root) {
  throw new Error("Quant UI root element is missing");
}

createRoot(root).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
);
