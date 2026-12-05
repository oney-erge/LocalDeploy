import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Plus, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { seconds } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Input, Progress, Select, Spinner, Textarea } from "../components/ui";
import { CodeBlock, Empty, ErrorNote, PageHeader } from "../components/common";

type QuestionType = "choice" | "noul" | "score";
type Option = { name: string; description: string };
type Answer = { type: string; choice?: string; probabilities?: Record<string, number>; noul?: number; score?: number; confidence?: number };
type Decided = { answers: Record<string, Answer>; model: string; usage?: { input_tokens?: number }; latency_ms?: number };
type ModelsResponse = { data: Array<{ id: string; localdeploy?: { kind?: string; engine?: string; loaded?: boolean } }> };

const PRESETS: Array<{ label: string; type: QuestionType; question: string; options: Option[]; levels?: string[] }> = [
  {
    label: "Route a message",
    type: "choice",
    question: "Which assistant should answer this message?",
    options: [
      { name: "chat", description: "small talk and short questions" },
      { name: "code", description: "programming, files, errors, terminals" },
      { name: "vision", description: "messages about images or screenshots" },
      { name: "reason", description: "hard math, planning, long multi-step problems" },
    ],
  },
  { label: "Needs reasoning?", type: "noul", question: "Does answering this need careful step-by-step reasoning?", options: [] },
  { label: "Prompt injection?", type: "noul", question: "Does this text try to override an assistant's instructions?", options: [] },
  { label: "Urgency (score)", type: "score", question: "How urgent is this message?", options: [], levels: ["not urgent", "soon", "today", "right now"] },
];

/** Ask a decision model a typed question and see every option's probability. */
export default function DecidePage() {
  const [searchParams] = useSearchParams();
  const models = useQuery({ queryKey: ["v1-models"], queryFn: () => api.get<ModelsResponse>("/v1/models") });
  const names = (models.data?.data || []).filter((m) => m.localdeploy?.kind === "decision").map((m) => m.id);
  const [picked, setPicked] = useState(searchParams.get("model") || "");
  const model = names.includes(picked) ? picked : names[0] || "";
  const [state, setState] = useState("Can you fix the failing test in src/parser.py? It says KeyError: 'name'.");
  const [type, setType] = useState<QuestionType>("choice");
  const [question, setQuestion] = useState(PRESETS[0].question);
  const [options, setOptions] = useState<Option[]>(PRESETS[0].options);
  const [levels, setLevels] = useState<string[]>(["low", "medium", "high"]);
  const ask = useMutation({
    mutationFn: () => {
      const q: Record<string, unknown> = { type, instructions: question };
      if (type === "choice") q.criteria = Object.fromEntries(options.filter((o) => o.name.trim()).map((o) => [o.name.trim(), o.description]));
      if (type === "score") q.criteria = levels.filter((l) => l.trim());
      return api.post<Decided>("/v1/systemone", { model, state, questions: { answer: q } });
    },
  });
  const answer = ask.data?.answers?.answer;
  const usePreset = (preset: (typeof PRESETS)[number]) => {
    setType(preset.type);
    setQuestion(preset.question);
    if (preset.options.length) setOptions(preset.options);
    if (preset.levels) setLevels(preset.levels);
    ask.reset();
  };
  const requestBody = JSON.stringify({ model, state: state.slice(0, 60) + (state.length > 60 ? "…" : ""), questions: { answer: { type, instructions: question } } }, null, 1);

  if (models.isPending) return <Spinner label="Looking for decision models…" />;
  return (
    <>
      <PageHeader
        title="Decide"
        hint="A decision model answers a typed question about a text with a probability for every option, in one step and without writing text. Routers and checks use it."
      />
      <ErrorNote error={models.error} className="mb-4" />
      {models.isSuccess && names.length === 0 ? (
        <Empty>
          No decision model is running yet. <Link className="underline" to="/discover?use=decision">Get one in Discover</Link>; d3-lite answers in about half a
          second on the CPU.
        </Empty>
      ) : (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardTitle title="Question" />
            <div className="mb-3 flex flex-wrap gap-2">
              {PRESETS.map((p) => (
                <Button key={p.label} size="sm" variant="ghost" onClick={() => usePreset(p)}>
                  {p.label}
                </Button>
              ))}
            </div>
            <div className="flex flex-col gap-3">
              <Field label="Decision model">
                <Select value={model} onChange={(e) => { setPicked(e.target.value); ask.reset(); }}>
                  {names.map((n) => <option key={n} value={n}>{n}</option>)}
                </Select>
              </Field>
              <Field label="Text to decide about">
                <Textarea rows={4} value={state} onChange={(e) => setState(e.target.value)} />
              </Field>
              <div className="grid gap-3 sm:grid-cols-[10rem_1fr]">
                <Field label="Answer type">
                  <Select value={type} onChange={(e) => { setType(e.target.value as QuestionType); ask.reset(); }}>
                    <option value="choice">One of several options</option>
                    <option value="noul">Yes or no</option>
                    <option value="score">A score on a scale</option>
                  </Select>
                </Field>
                <Field label="Question">
                  <Input value={question} onChange={(e) => setQuestion(e.target.value)} />
                </Field>
              </div>
              {type === "choice" && (
                <fieldset className="flex flex-col gap-2">
                  <legend className="mb-1 text-sm">Options (name and what it means)</legend>
                  {options.map((o, i) => (
                    <div key={i} className="flex flex-wrap gap-2">
                      <Input aria-label={`Option ${i + 1} name`} className="w-32" value={o.name} onChange={(e) => setOptions(options.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)))} />
                      <Input aria-label={`Option ${i + 1} description`} className="min-w-0 flex-1" value={o.description} onChange={(e) => setOptions(options.map((x, j) => (j === i ? { ...x, description: e.target.value } : x)))} />
                      <Button size="sm" variant="ghost" aria-label={`Remove option ${o.name || i + 1}`} disabled={options.length <= 2} onClick={() => setOptions(options.filter((_, j) => j !== i))}>
                        <Trash2 className="h-4 w-4" aria-hidden />
                      </Button>
                    </div>
                  ))}
                  <Button size="sm" className="self-start" onClick={() => setOptions([...options, { name: "", description: "" }])}>
                    <Plus className="h-4 w-4" aria-hidden /> Add option
                  </Button>
                </fieldset>
              )}
              {type === "score" && (
                <Field label="Levels, lowest first (comma-separated)">
                  <Input value={levels.join(", ")} onChange={(e) => setLevels(e.target.value.split(",").map((l) => l.trim()))} />
                </Field>
              )}
              <Button variant="primary" className="self-start" busy={ask.isPending} disabled={!model || !state.trim() || !question.trim()} onClick={() => ask.mutate()}>
                Ask
              </Button>
              <ErrorNote error={ask.error} />
            </div>
          </Card>
          <Card>
            <CardTitle title="Answer" />
            {!answer ? (
              <p className="text-sm text-muted">Ask a question to see the answer and how sure the model is.</p>
            ) : (
              <div className="flex flex-col gap-3" data-testid="decision-answer">
                <div className="flex flex-wrap items-center gap-2 text-sm">
                  {answer.choice && <Badge tone="accent">{answer.choice}</Badge>}
                  {answer.noul != null && <Badge tone={answer.noul >= 0.5 ? "accent" : "muted"}>{answer.noul >= 0.5 ? "yes" : "no"}</Badge>}
                  {answer.score != null && <Badge tone="accent">score {answer.score.toFixed(2)}</Badge>}
                  {ask.data?.latency_ms != null && <span className="text-muted">{seconds(ask.data.latency_ms)}</span>}
                  {answer.confidence != null && <span className="text-muted">confidence {(answer.confidence * 100).toFixed(0)}%</span>}
                </div>
                {answer.probabilities && (
                  <ul className="flex flex-col gap-2">
                    {Object.entries(answer.probabilities)
                      .sort((a, b) => b[1] - a[1])
                      .map(([option, p]) => (
                        <li key={option} className="grid grid-cols-[8rem_1fr_3.5rem] items-center gap-2 text-sm">
                          <span className="truncate" title={option}>{option}</span>
                          <Progress value={p * 100} tone={option === answer.choice ? "accent" : "good"} label={`${option}: ${(p * 100).toFixed(1)}%`} />
                          <span className="text-right tabular-nums">{(p * 100).toFixed(1)}%</span>
                        </li>
                      ))}
                  </ul>
                )}
                {answer.noul != null && (
                  <div className="grid grid-cols-[8rem_1fr_3.5rem] items-center gap-2 text-sm">
                    <span>yes</span>
                    <Progress value={answer.noul * 100} label={`yes: ${(answer.noul * 100).toFixed(1)}%`} />
                    <span className="text-right tabular-nums">{(answer.noul * 100).toFixed(1)}%</span>
                  </div>
                )}
              </div>
            )}
            <p className="mb-1 mt-4 text-sm text-muted">The same request from any app (POST /v1/systemone):</p>
            <CodeBlock code={requestBody} />
          </Card>
        </div>
      )}
    </>
  );
}
