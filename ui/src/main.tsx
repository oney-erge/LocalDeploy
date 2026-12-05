import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "./App";
import "./styles.css";
import { ApiError, setToken } from "./lib/api";

// /ui/?token=<secret> stores the API token once, then drops it from the address bar.
const params = new URLSearchParams(window.location.search);
if (params.get("token")) {
  setToken(params.get("token") || "");
  params.delete("token");
  const rest = params.toString();
  window.history.replaceState(null, "", window.location.pathname + (rest ? `?${rest}` : "") + window.location.hash);
}

// After an update, a page left open still asks for the old build's page files, which are gone: reload once to get
// the new build instead of showing "Failed to fetch dynamically imported module". Once per minute, so a missing file
// that a reload does not bring back ends on the error page, not in a loop.
window.addEventListener("vite:preloadError", (event) => {
  const last = Number(sessionStorage.getItem("localdeploy-reloaded-at") || 0);
  if (Date.now() - last < 60_000) return;
  sessionStorage.setItem("localdeploy-reloaded-at", String(Date.now()));
  event.preventDefault();
  window.location.reload();
});

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { refetchOnWindowFocus: false, retry: (count, error) => count < 1 && !(error instanceof ApiError && error.status === 401), staleTime: 5000 },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
