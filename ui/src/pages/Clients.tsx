import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Link2 } from "lucide-react";
import { api, ok, type Client } from "../lib/api";
import { Badge, Button, Card, CardTitle, Field, Select } from "../components/ui";
import { CodeBlock, CopyButton, ErrorNote, Note, PageHeader } from "../components/common";

type ClientsResponse = { clients: Client[]; gateway: string; names: string[] };

function ClientCard({ client, names }: { client: Client; names: string[] }) {
  const queryClient = useQueryClient();
  const [defaultName, setDefaultName] = useState(client.default_model?.replace(/^localdeploy\//, "") || "");
  const configure = useMutation({
    mutationFn: () =>
      api
        .post<{ success: boolean; error?: string; path?: string; backup?: string | null; note?: string; models?: string[] }>(`/hub/clients/${client.id}/configure`, {
          default: defaultName || undefined,
        })
        .then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["clients"] }),
  });
  const result = configure.data;
  const launcher = client.id === "claude-code";
  return (
    <Card data-testid={`client-${client.id}`}>
      <CardTitle
        title={
          <span className="flex items-center gap-2">
            {client.title}
            {client.installed ? <Badge tone="good">found</Badge> : <Badge>not found</Badge>}
          </span>
        }
        hint={client.config_path}
      />
      {client.registered && client.registered.length > 0 && (
        <p className="mb-2 flex flex-wrap items-center gap-1 text-sm">
          <CheckCircle2 className="h-4 w-4 text-good" aria-hidden /> Has {client.registered.length} names
          {client.missing && client.missing.length > 0 && <span className="text-muted">; missing {client.missing.join(", ")}</span>}
        </p>
      )}
      <div className="flex flex-wrap items-end gap-2">
        {!launcher && (
          <Field label="Default model" className="min-w-48 flex-1">
            <Select value={defaultName} onChange={(e) => setDefaultName(e.target.value)}>
              <option value="">Keep the current default</option>
              {names.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </Select>
          </Field>
        )}
        <Button variant="primary" busy={configure.isPending} disabled={!client.installed && !launcher} onClick={() => configure.mutate()}>
          <Link2 className="h-4 w-4" aria-hidden /> {launcher ? "Write the launcher" : client.registered?.length ? "Update" : "Connect"}
        </Button>
      </div>
      <ErrorNote className="mt-2" error={configure.error} />
      {result && (
        <Note className="mt-2">
          Written to {result.path}
          {result.backup ? ` (backup: ${result.backup})` : ""}.{result.note ? ` ${result.note}` : ""}
          {launcher && " Run it in PowerShell to start Claude Code on your local models for that session only."}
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
  const gateway = import.meta.env.DEV ? clients.data?.gateway || window.location.origin : window.location.origin;
  const names = clients.data?.names || [];
  const endpoints = [
    { label: "OpenAI", url: `${gateway}/v1`, hint: "Kilo Code, OpenCode, Continue, most SDKs and chat apps" },
    { label: "Anthropic", url: gateway, hint: "Claude Code and other Messages API clients (/v1/messages)" },
    { label: "Ollama", url: gateway, hint: "Apps that only speak Ollama (/api/chat, /api/tags)" },
  ];
  return (
    <>
      <PageHeader title="Clients" hint="Connect coding agents and apps to your local models. They ask for a name such as local/coder, so you can change the model behind it without touching them." />
      <ErrorNote error={clients.error} className="mb-4" />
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
      </Card>
      <div className="mb-5 grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {(clients.data?.clients || []).map((client) => (
          <ClientCard key={client.id} client={client} names={names} />
        ))}
      </div>
      {names.length > 0 && <Snippets names={names} />}
    </>
  );
}
