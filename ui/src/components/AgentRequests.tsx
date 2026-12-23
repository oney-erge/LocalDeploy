import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot, X } from "lucide-react";
import { api, ApiError, ok, type AgentRequest, type Agents } from "../lib/api";
import { ago } from "../lib/format";
import { Button, Card, CardTitle } from "./ui";
import { ErrorNote, JobView } from "./common";

const TITLE = "LocalDeploy";

/** What an agent asks to change, on every page until the user answers. The tab's title counts the requests, for someone
 *  who is working in another window. */
export function AgentRequests() {
  const queryClient = useQueryClient();
  const [allowed, setAllowed] = useState<AgentRequest | null>(null);
  const agents = useQuery({
    queryKey: ["agents"],
    queryFn: () => api.get<Agents>("/hub/agents").then(ok),
    // Not while the API token is missing: every refused request opens the token dialog again.
    refetchInterval: (query) => (query.state.error instanceof ApiError && query.state.error.status === 401 ? false : 3000),
    refetchIntervalInBackground: true,
    retry: false,
  });
  const answer = useMutation({
    mutationFn: ({ id, ...body }: { id: string; allow: boolean; always?: boolean; seen?: string[] }) =>
      api.post<{ success: boolean; error?: string; request: AgentRequest }>(`/hub/agents/requests/${id}/answer`, body).then(ok),
    onSuccess: ({ request }) => setAllowed(request.state === "allowed" ? request : null),
    onSettled: () => queryClient.invalidateQueries(),
  });
  const waiting = agents.data?.waiting || [];
  useEffect(() => {
    document.title = waiting.length ? `(${waiting.length}) ${TITLE}` : TITLE;
  }, [waiting.length]);
  if (!waiting.length && !allowed && !answer.error) return null;
  const jobId = allowed?.result?.job?.id;
  return (
    <section aria-label="Requests from agents" aria-live="polite" className="mb-5 flex flex-col gap-3">
      <ErrorNote error={answer.error} />
      {allowed && (
        <Card>
          <CardTitle
            title={allowed.title}
            hint="You allowed this."
            actions={<Button variant="ghost" size="icon" aria-label="Close" onClick={() => setAllowed(null)}><X className="h-4 w-4" /></Button>}
          />
          {jobId ? <JobView jobId={jobId} /> : allowed.result?.success === false ? <ErrorNote error={allowed.result.error} /> : <p className="text-sm text-good">Done.</p>}
        </Card>
      )}
      {waiting.map((request) => {
        const busy = answer.isPending && answer.variables.id === request.id;
        return (
          <Card key={request.id} className="border-accent" data-testid="agent-request">
            <CardTitle title={<span className="flex items-center gap-2"><Bot className="h-4 w-4 shrink-0 text-accent" aria-hidden /> An agent asks: {request.title}</span>} hint={`Asked ${ago(request.asked_at)}. Nothing happens until you answer.`} />
            <ul className="list-disc pl-5 text-sm wrap-anywhere">
              {request.facts.map((fact) => <li key={fact}>{fact}</li>)}
            </ul>
            {request.reason && <p className="mt-2 text-sm text-muted wrap-anywhere">The agent says: “{request.reason}”</p>}
            <div className="mt-3 flex flex-wrap gap-2">
              <Button variant="primary" busy={busy && answer.variables.allow && !answer.variables.always} disabled={answer.isPending} onClick={() => answer.mutate({ id: request.id, allow: true, seen: request.facts })}>
                Allow once
              </Button>
              <Button title="Agents do this from now on without asking. Change it on the Clients page." busy={busy && !!answer.variables.always} disabled={answer.isPending} onClick={() => answer.mutate({ id: request.id, allow: true, always: true, seen: request.facts })}>
                Always allow {ALWAYS[request.change] || "this"}
              </Button>
              <Button variant="ghost" busy={busy && !answer.variables.allow} disabled={answer.isPending} onClick={() => answer.mutate({ id: request.id, allow: false })}>
                No
              </Button>
            </div>
          </Card>
        );
      })}
    </section>
  );
}

const ALWAYS: Record<string, string> = { get_and_run: "downloading and starting", start_model: "starting", stop_model: "stopping" };
