import { useState } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Link2 } from "lucide-react";
import { api, ok, type AgentRule, type Agents, type Client } from "../lib/api";
import { Badge, Button, Card, CardTitle, Field, Select } from "../components/ui";
import { CodeBlock, CopyButton, ErrorNote, Note, PageHeader } from "../components/common";

type ClientsResponse = { clients: Client[]; gateway: string; names: string[]; mcp?: boolean };

/** What agents may change. The requests themselves show on every page (AgentRequests). */
function AgentRules() {
  const queryClient = useQueryClient();
  const agents = useQuery({ queryKey: ["agents"], queryFn: () => api.get<Agents>("/hub/agents").then(ok) });
  const save = useMutation({
    mutationFn: (body: { change: string; rule: string }) => api.post<{ success: boolean; error?: string }>("/hub/agents/rules", body).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["agents"] }),
  });
  return (
    <div className="mt-4 border-t border-line pt-3" data-testid="agent-rules">
      <p className="mb-2 text-sm">They can also change something. When an agent asks, the request shows on every page here:</p>
      <ErrorNote error={agents.error || save.error} />
      <div className="grid gap-3 sm:grid-cols-3">
        {(agents.data?.rules || []).map((entry: AgentRule) => (
          <Field key={entry.change} label={entry.title}>
            <Select value={save.isPending && save.variables.change === entry.change ? save.variables.rule : entry.rule} disabled={save.isPending} onChange={(e) => save.mutate({ change: entry.change, rule: e.target.value })}>
              <option value="ask">Ask me</option>
              <option value="allow">Always allow</option>
              <option value="never">Never</option>
            </Select>
          </Field>
        ))}
      </div>
    </div>
  );
}

/** Agents reach the gateway's own MCP tools with one address; nothing to install. */
function McpCard({ gateway }: { gateway: string }) {
  const url = `${gateway}/mcp`;
  return (
    <Card className="mb-5" data-testid="mcp">
      <CardTitle title="MCP for agents" />
      <p className="mb-3 text-sm text-muted">
        Agents can look up your models, what fits this machine and what is running. They connect with one address.
      </p>
      <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
        <Badge>MCP</Badge>
        <code className="rounded bg-panel-2 px-1.5 py-0.5">{url}</code>
        <CopyButton text={url} />
        <span className="text-muted">Streamable HTTP, for any MCP client</span>
      </div>
      <p className="mb-1 text-sm">Claude Code</p>
      <CodeBlock code={`claude mcp add --transport http localdeploy ${url}`} />
      <p className="mt-2 text-sm text-muted">
        With an API token, add <code>--header "X-API-Token: &lt;token&gt;"</code>. OpenCode, Continue and other clients are
        in docs/CLIENTS.md.
      </p>
      <AgentRules />
    </Card>
  );
}

function ClientCard({ client, names }: { client: Client; names: string[] }) {
  const queryClient = useQueryClient();
  const [defaultName, setDefaultName] = useState(client.default_model?.replace(/^localdeploy\//, "") || "");
  const configure = useMutation({
    mutationFn: () =>
      api
        .post<{ success: boolean; error?: string; path?: string; command?: string; backup?: string | null; note?: string; models?: string[] }>(`/hub/clients/${client.id}/configure`, {
          default: defaultName || undefined,
        })
        .then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["clients"] }),
  });
  const result = configure.data;
  return (
    <Card data-testid={`client-${client.id}`}>
      <CardTitle
        title={
          <span className="flex items-center gap-2">
            {client.title}
            {client.installed ? <Badge tone="good">found</Badge> : <Badge>not found</Badge>}
          </span>
        }
        hint={client.session ? "Started with your models for one session. Its own settings are not changed." : client.config_path}
      />
      {client.registered && client.registered.length > 0 && (
        <p className="mb-2 flex flex-wrap items-center gap-1 text-sm">
          <CheckCircle2 className="h-4 w-4 text-good" aria-hidden /> Has {client.registered.length} names
          {client.missing && client.missing.length > 0 && <span className="text-muted">; missing {client.missing.join(", ")}</span>}
        </p>
      )}
      <div className="flex flex-wrap items-end gap-2">
        {(
          <Field label="Default model" className="min-w-48 flex-1">
            <Select value={defaultName} onChange={(e) => setDefaultName(e.target.value)}>
              <option value="">{client.session ? "Choose automatically" : "Keep the current default"}</option>
              {names.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </Select>
          </Field>
        )}
        <Button variant="primary" busy={configure.isPending} disabled={names.length === 0 || (!client.installed && !client.session)} onClick={() => configure.mutate()}>
          <Link2 className="h-4 w-4" aria-hidden /> {client.session ? "Write the launcher" : client.registered?.length ? "Update" : "Connect"}
        </Button>
      </div>
      <ErrorNote className="mt-2" error={configure.error} />
      {client.session && names.length > 0 && (
        <p className="mt-2 text-sm text-muted">
          Or in a terminal: <code>localdeploy connect {client.id === "claude-code" ? "claude" : client.id}</code>
        </p>
      )}
      {result && (
        <Note className="mt-2">
          Written to {result.path}
          {result.backup ? ` (backup: ${result.backup})` : ""}.{result.note ? ` ${result.note}` : ""}
          {client.session && result.command && <> Run <code>{result.command}</code> in your terminal. <CopyButton text={result.command} /></>}
        </Note>
      )}
    </Card>
  );
}

function Snippets({ names }: { names: string[] }) {
  const [model, setModel] = useState(names[0] || "");
  const snippets = useQuery({
    queryKey: ["snippets", model],
    enabled: !!model,
    queryFn: () => api.get<{ success: boolean; error?: string; cards: Array<{ label: string; snippet: string; kind?: string }> }>(`/system/integration-snippets?model=${encodeURIComponent(model)}`).then(ok),
  });
  return (
    <Card>
      <CardTitle
        title="Any other app"
        hint="Anything that speaks the OpenAI or Ollama API can use every model through LocalDeploy."
        actions={
          <Select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model for the snippets">
            {names.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </Select>
        }
      />
      <ErrorNote error={snippets.error} />
      <div className="grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-2">
        {(snippets.data?.cards || []).map((card) => (
          <div key={card.label} className="min-w-0">
            <p className="mb-1 text-sm font-medium">{card.label}</p>
            <CodeBlock code={card.snippet} />
          </div>
        ))}
      </div>
    </Card>
  );
}

export default function ClientsPage() {
  const clients = useQuery({ queryKey: ["clients"], queryFn: () => api.get<ClientsResponse>("/hub/clients") });
  const [testName, setTestName] = useState("");
  const test = useMutation({ mutationFn: (name: string) => api.post<{ success: boolean; error?: string; model: string; answer: string; reasoning_only?: boolean; routed_to?: string | null }>("/hub/clients/test", { default: name }).then(ok) });
  const gateway = import.meta.env.DEV ? clients.data?.gateway || window.location.origin : window.location.origin;
  const names = clients.data?.names || [];
  // A name removed since it was picked falls back to the first one, so the test never targets a missing model.
  const testTarget = names.includes(testName) ? testName : names[0] || "";
  const endpoints = [
    { label: "OpenAI", url: `${gateway}/v1`, hint: "Codex, Kilo Code, OpenCode, Continue, most SDKs and chat apps" },
    { label: "Anthropic", url: gateway, hint: "Claude Code and other Messages API clients (/v1/messages)" },
    { label: "Ollama", url: gateway, hint: "Apps that only speak Ollama (/api/chat, /api/tags)" },
  ];
  return (
    <>
      <PageHeader title="Clients" hint="Connect coding agents and apps to your local models. They ask for a name such as local/coder, so you can change the model behind it without touching them." />
      <ErrorNote error={clients.error} className="mb-4" />
      {clients.isSuccess && names.length === 0 && <Note className="mb-4">Start a chat model first. <Link className="underline" to="/discover">Find a model</Link></Note>}
      <Card className="mb-5">
        <CardTitle title="Addresses" />
        <ul className="flex flex-col gap-2">
          {endpoints.map((e) => (
            <li key={e.label} className="flex flex-wrap items-center gap-2 text-sm">
              <Badge>{e.label}</Badge>
              <code className="rounded bg-panel-2 px-1.5 py-0.5">{e.url}</code>
              <CopyButton text={e.url} />
              <span className="text-muted">{e.hint}</span>
            </li>
          ))}
        </ul>
        {names.length > 0 && <div className="mt-4 flex flex-wrap items-end gap-2">
          <Field label="Test a model"><Select value={testTarget} onChange={(e) => { setTestName(e.target.value); test.reset(); }}>{names.map((name) => <option key={name} value={name}>{name}</option>)}</Select></Field>
          <Button busy={test.isPending} onClick={() => test.mutate(testTarget)}>Test connection</Button>
          {test.data && <span className="text-sm text-good">{test.data.model}: gateway connected · model found{test.data.routed_to ? ` · routed to ${test.data.routed_to}` : ""} · {test.data.reasoning_only
            ? "the model is replying (it spent the short test on reasoning)"
            : `streaming reply: ${test.data.answer}`}</span>}
          <ErrorNote error={test.error} />
        </div>}
      </Card>
      {clients.data?.mcp && <McpCard gateway={gateway} />}
      <div className="mb-5 grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {(clients.data?.clients || []).filter((client) => client.id !== "other").map((client) => (
          <ClientCard key={client.id} client={client} names={names} />
        ))}
      </div>
      {names.length > 0 && <Snippets names={names} />}
    </>
  );
}
