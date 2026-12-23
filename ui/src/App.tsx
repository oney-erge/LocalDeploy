import { Component, lazy, Suspense, useEffect, useRef, useState, type ReactNode } from "react";
import { HashRouter, NavLink, Navigate, Route, Routes, useLocation } from "react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, BarChart3, Compass, HardDrive, Home, Moon, Play, Plug, Settings as SettingsIcon, Signpost, Split, Sun, MessageSquare } from "lucide-react";
import { api, jobDone, ok, onUnauthorized, setToken, type Job } from "./lib/api";
import { cn } from "./lib/format";
import { Button, Dialog, Field, Input, Spinner, TooltipProvider } from "./components/ui";
import { Empty, ErrorNote, JobView } from "./components/common";
import { AgentRequests } from "./components/AgentRequests";

// Each page loads when it is first opened, so the first screen does not wait for the chat or chart libraries.
const HomePage = lazy(() => import("./pages/Home"));
const DiscoverPage = lazy(() => import("./pages/Discover"));
const LibraryPage = lazy(() => import("./pages/Library"));
const RunPage = lazy(() => import("./pages/Run"));
const ChatPage = lazy(() => import("./pages/Chat"));
const DecidePage = lazy(() => import("./pages/Decide"));
const RoutingPage = lazy(() => import("./pages/Routing"));
const BenchmarkPage = lazy(() => import("./pages/Benchmark"));
const BetterPage = lazy(() => import("./pages/Better"));
const ClientsPage = lazy(() => import("./pages/Clients"));
const SettingsPage = lazy(() => import("./pages/Settings"));

const NAV = [
  { to: "/", label: "Home", icon: Home },
  { to: "/discover", label: "Discover", icon: Compass },
  { to: "/library", label: "Library", icon: HardDrive },
  { to: "/run", label: "Run", icon: Play },
  { to: "/chat", label: "Chat", icon: MessageSquare },
  { to: "/decide", label: "Decide", icon: Signpost },
  { to: "/routing", label: "Routing", icon: Split },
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
    if (this.state.error) {
      // The page's code could not be fetched: LocalDeploy stopped, or an update replaced the files.
      const notLoaded = /dynamically imported module|importing a module script failed|loading chunk/i.test(this.state.error.message);
      return (
        <div role="alert" className="rounded-lg border border-bad/30 bg-bad/8 p-4 text-sm text-bad">
          <p className="font-medium">{notLoaded ? "This page could not be loaded." : "This page hit an error."}</p>
          {notLoaded ? (
            <p className="mt-1 text-fg">LocalDeploy may have stopped or been updated. If it stopped, start it again, then reload.</p>
          ) : (
            <p className="mt-1 font-mono text-xs">{this.state.error.message}</p>
          )}
          <Button size="sm" className="mt-3" onClick={() => window.location.reload()}>
            Reload page
          </Button>
        </div>
      );
    }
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
  }, [dark]);
  useEffect(() => {
    const preference = matchMedia("(prefers-color-scheme: dark)");
    function update(event: MediaQueryListEvent) {
      try {
        if (localStorage.getItem("localdeploy_theme")) return;
      } catch {
        // Follow the system when the browser blocks storage.
      }
      setDark(event.matches);
    }
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  function chooseTheme(next: boolean) {
    setDark(next);
    try {
      localStorage.setItem("localdeploy_theme", next ? "dark" : "light");
    } catch {
      // The choice still applies to this page.
    }
  }
  return [dark, chooseTheme] as const;
}

function TokenDialog() {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState("");
  const queryClient = useQueryClient();
  useEffect(() => onUnauthorized(() => setOpen(true)), []);
  return (
    <Dialog open={open} onOpenChange={setOpen} title="API token" description="This LocalDeploy was started with API_TOKEN set. Enter it once; it is kept in this browser.">
      <form
        className="flex flex-col gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          setToken(value.trim());
          setValue("");
          setOpen(false);
          queryClient.invalidateQueries();
        }}
      >
        <Field label="Token">
          <Input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} required autoFocus />
        </Field>
        <Button variant="primary" type="submit">
          Save
        </Button>
      </form>
    </Dialog>
  );
}

function JobActivity({ onClose }: { onClose: () => void }) {
  const activity = useQuery({
    queryKey: ["job-activity"],
    // The existing list endpoint reads the shared job runner, including hub jobs.
    queryFn: () => api.get<{ success: boolean; error?: string; jobs: Job[] }>("/strata/jobs").then(ok),
    refetchInterval: 3000,
  });
  const jobs = activity.data?.jobs || [];
  const recent = [...jobs.filter((job) => !jobDone(job)), ...jobs.filter(jobDone).slice(0, 5)];
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title="Activity" description="Active jobs and the five most recent finished jobs since LocalDeploy started.">
      <div className="flex flex-col gap-2">
        <ErrorNote error={activity.error} />
        {activity.isPending && <Spinner label="Loading activity…" />}
        {activity.isSuccess && recent.length === 0 && <Empty>No recent jobs.</Empty>}
        {recent.map((job) => <JobView key={job.id} jobId={job.id} refreshOnDone={false} />)}
      </div>
    </Dialog>
  );
}

function Shell() {
  const [dark, setDark] = useTheme();
  const [activityOpen, setActivityOpen] = useState(false);
  const activityButton = useRef<HTMLButtonElement | null>(null);
  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => api.get<{ server?: string }>("/health"),
    refetchInterval: 5000,  // a local request: say "Not connected" within seconds of LocalDeploy stopping
    retry: false,
  });
  const connected = health.data?.server === "ok" && !health.isError;
  const controls = (
    <>
      <span className="flex items-center gap-1.5 text-xs text-muted" data-testid="connection">
        <span className={cn("h-2 w-2 rounded-full", connected ? "bg-good" : health.isLoading ? "bg-warn" : "bg-bad")} aria-hidden />
        {connected ? "Connected" : health.isLoading ? "Connecting" : "Not connected"}
      </span>
      <div className="flex gap-1">
        <Button variant="ghost" size="icon" aria-label="Activity" onClick={(event) => {
          activityButton.current = event.currentTarget;
          setActivityOpen(true);
        }}><Activity className="h-4 w-4" /></Button>
        <Button variant="ghost" size="icon" onClick={() => setDark(!dark)} aria-label={dark ? "Light theme" : "Dark theme"}>
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>
      </div>
    </>
  );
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
          {controls}
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-line bg-panel px-3 py-1.5 md:hidden">
          <a href="#/" className="mr-auto flex items-center gap-2 text-sm font-semibold">
            <img src="./logo.svg" alt="" className="h-6 w-6" /> LocalDeploy
          </a>
          {controls}
        </div>
        <nav aria-label="Main" className="grid grid-cols-4 gap-1 border-b border-line bg-panel p-2 md:hidden">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => cn("flex flex-col items-center gap-1 rounded-md py-1.5 text-xs", isActive ? "bg-accent/10 font-medium text-accent" : "text-muted hover:bg-panel-2")}>
              <Icon className="h-4 w-4" aria-hidden />
              {label}
            </NavLink>
          ))}
        </nav>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 md:px-8">
          <AgentRequests />
          <Routed>
          <Suspense fallback={<Spinner label="Loading…" />}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/discover" element={<DiscoverPage />} />
            <Route path="/library" element={<LibraryPage />} />
            <Route path="/run" element={<RunPage />} />
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/decide" element={<DecidePage />} />
            <Route path="/routing" element={<RoutingPage />} />
            <Route path="/benchmark" element={<BenchmarkPage />} />
            <Route path="/better" element={<BetterPage />} />
            <Route path="/clients" element={<ClientsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
          </Suspense>
          </Routed>
        </main>
      </div>
      <TokenDialog />
      {activityOpen && <JobActivity onClose={() => {
        setActivityOpen(false);
        requestAnimationFrame(() => activityButton.current?.focus());
      }} />}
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
