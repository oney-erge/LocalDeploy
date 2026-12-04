import { Component, lazy, Suspense, useEffect, useState, type ReactNode } from "react";
import { useLocation } from "react-router";
import { HashRouter, NavLink, Navigate, Route, Routes } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { BarChart3, Compass, HardDrive, Home, Moon, Play, Plug, Settings as SettingsIcon, Sun, MessageSquare } from "lucide-react";
import { api, onUnauthorized, setToken } from "./lib/api";
import { cn } from "./lib/format";
import { Button, Dialog, Field, Input, TooltipProvider } from "./components/ui";
import { Spinner } from "./components/ui";

// Each page loads when it is first opened, so the first screen does not wait for the chat or chart libraries.
const HomePage = lazy(() => import("./pages/Home"));
const DiscoverPage = lazy(() => import("./pages/Discover"));
const LibraryPage = lazy(() => import("./pages/Library"));
const RunPage = lazy(() => import("./pages/Run"));
const ChatPage = lazy(() => import("./pages/Chat"));
const BenchmarkPage = lazy(() => import("./pages/Benchmark"));
const ClientsPage = lazy(() => import("./pages/Clients"));
const SettingsPage = lazy(() => import("./pages/Settings"));

const NAV = [
  { to: "/", label: "Home", icon: Home },
  { to: "/discover", label: "Discover", icon: Compass },
  { to: "/library", label: "Library", icon: HardDrive },
  { to: "/run", label: "Run", icon: Play },
  { to: "/chat", label: "Chat", icon: MessageSquare },
  { to: "/benchmark", label: "Benchmark", icon: BarChart3 },
  { to: "/clients", label: "Clients", icon: Plug },
  { to: "/settings", label: "Settings", icon: SettingsIcon },
];


/** One broken page shows its error instead of blanking the whole app; moving to another page clears it. */
class PageBoundary extends Component<{ children: ReactNode; resetKey: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidUpdate(previous: { resetKey: string }) {
    if (previous.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }
  render() {
    if (this.state.error)
      return (
        <div role="alert" className="rounded-lg border border-bad/30 bg-bad/8 p-4 text-sm text-bad">
          <p className="font-medium">This page hit an error.</p>
          <p className="mt-1 font-mono text-xs">{this.state.error.message}</p>
        </div>
      );
    return this.props.children;
  }
}

function Routed({ children }: { children: ReactNode }) {
  const location = useLocation();
  return <PageBoundary resetKey={location.pathname}>{children}</PageBoundary>;
}

function useTheme() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("localdeploy_theme", dark ? "dark" : "light");
    } catch {
      // ignore
    }
  }, [dark]);
  return [dark, setDark] as const;
}

function TokenDialog() {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState("");
  useEffect(() => onUnauthorized(() => setOpen(true)), []);
  return (
    <Dialog open={open} onOpenChange={setOpen} title="API token" description="This LocalDeploy was started with API_TOKEN set. Enter it once; it is kept in this browser.">
      <form
        className="flex flex-col gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          setToken(value.trim());
          setOpen(false);
          window.location.reload();
        }}
      >
        <Field label="Token">
          <Input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} autoFocus />
        </Field>
        <Button variant="primary" type="submit">
          Save
        </Button>
      </form>
    </Dialog>
  );
}

function Shell() {
  const [dark, setDark] = useTheme();
  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => api.get<{ server?: string }>("/health"),
    refetchInterval: 15000,
    retry: false,
  });
  const connected = health.data?.server === "ok";
  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 hidden h-screen w-56 shrink-0 flex-col border-r border-line bg-panel px-3 py-4 md:flex">
        <a href="#/" className="mb-6 flex items-center gap-2 px-2">
          <img src="./logo.svg" alt="" className="h-7 w-7" />
          <span className="text-lg font-semibold">LocalDeploy</span>
        </a>
        <nav aria-label="Main" className="flex flex-col gap-0.5">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                cn("flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm", isActive ? "bg-accent/10 font-medium text-accent" : "text-muted hover:bg-panel-2 hover:text-fg")
              }
            >
              <Icon className="h-4 w-4" aria-hidden />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto flex items-center justify-between px-2 pt-4">
          <span className="flex items-center gap-1.5 text-xs text-muted" data-testid="connection">
            <span className={cn("h-2 w-2 rounded-full", connected ? "bg-good" : health.isLoading ? "bg-warn" : "bg-bad")} aria-hidden />
            {connected ? "Connected" : health.isLoading ? "Connecting" : "Not connected"}
          </span>
          <Button variant="ghost" size="icon" onClick={() => setDark(!dark)} aria-label={dark ? "Light theme" : "Dark theme"}>
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto border-b border-line bg-panel px-2 py-2 md:hidden">
          {NAV.map(({ to, label }) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => cn("rounded-md px-3 py-1.5 text-sm whitespace-nowrap", isActive ? "bg-accent/10 text-accent" : "text-muted")}>
              {label}
            </NavLink>
          ))}
        </nav>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 md:px-8">
          <Routed>
          <Suspense fallback={<Spinner label="Loading…" />}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/discover" element={<DiscoverPage />} />
            <Route path="/library" element={<LibraryPage />} />
            <Route path="/run" element={<RunPage />} />
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/benchmark" element={<BenchmarkPage />} />
            <Route path="/clients" element={<ClientsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
          </Suspense>
          </Routed>
        </main>
      </div>
      <TokenDialog />
    </div>
  );
}

export default function App() {
  return (
    <HashRouter>
      <TooltipProvider>
        <Shell />
      </TooltipProvider>
    </HashRouter>
  );
}
