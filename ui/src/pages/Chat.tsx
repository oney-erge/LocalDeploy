// A chat playground on any name or profile, built on assistant-ui with a runtime that talks to the gateway's
// OpenAI-compatible API: streaming, reasoning, images, tool calls, tok/s, and two models side by side.
import { createContext, useContext, useEffect, useMemo, useRef, useState, useSyncExternalStore, type FC } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import {
  AssistantRuntimeProvider,
  ComposerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  SimpleImageAttachmentAdapter,
  ThreadPrimitive,
  AttachmentPrimitive,
  ActionBarPrimitive,
  useLocalRuntime,
  useAuiState,
  useMessageTiming,
  type AssistantRuntime,
  type ChatModelAdapter,
  type ThreadMessage,
} from "@assistant-ui/react";
import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import { ArrowUp, Bookmark, BookmarkCheck, Brain, Columns2, Copy, ImagePlus, RotateCcw, Square, Wrench, X } from "lucide-react";
import { api, ApiError, ok, streamChat, type ChatMessage } from "../lib/api";
import { cn } from "../lib/format";
import { Button, Card, Field, Input, Select, Spinner, Textarea, buttonStyles } from "../components/ui";
import { ErrorNote, PageHeader } from "../components/common";

type Settings = {
  system: string;
  temperature: string;
  maxTokens: string;
  reasoning: "default" | "on" | "off";
  tools: string;
};

function toOpenAI(messages: readonly ThreadMessage[], system: string): ChatMessage[] {
  const out: ChatMessage[] = system.trim() ? [{ role: "system", content: system.trim() }] : [];
  for (const message of messages) {
    if (message.role === "system") continue;
    const parts: Array<{ type: string; text?: string; image_url?: { url: string } }> = [];
    const all = [...message.content, ...(message.role === "user" ? message.attachments.flatMap((a) => a.content) : [])];
    for (const part of all) {
      if (part.type === "text" && part.text) parts.push({ type: "text", text: part.text });
      if (part.type === "image") parts.push({ type: "image_url", image_url: { url: part.image } });
    }
    if (message.role === "assistant") {
      const text = parts.filter((p) => p.type === "text").map((p) => p.text).join("");
      out.push({ role: "assistant", content: text });
    } else {
      out.push({ role: "user", content: parts.length === 1 && parts[0].type === "text" ? parts[0].text || "" : parts });
    }
  }
  return out;
}

function makeAdapter(target: () => { model: string; ollamaCompatible: boolean }, settings: () => Settings): ChatModelAdapter {
  return {
    async *run({ messages, abortSignal }) {
      const s = settings();
      const { model, ollamaCompatible } = target();
      const body: Record<string, unknown> = { model, messages: toOpenAI(messages, s.system) };
      if (s.temperature.trim()) body.temperature = Number(s.temperature);
      if (s.maxTokens.trim()) body.max_tokens = Number(s.maxTokens);
      if (s.reasoning !== "default") {
        if (ollamaCompatible) body.reasoning_effort = s.reasoning === "on" ? "medium" : "none";
        else body.chat_template_kwargs = { enable_thinking: s.reasoning === "on" };
      }
      if (s.tools.trim()) {
        try {
          body.tools = JSON.parse(s.tools);
        } catch {
          throw new Error("The tools are not valid JSON.");
        }
      }
      const started = Date.now();
      // Side by side, the second model may need memory the first holds while it answers: wait for it, then retry.
      const stream = async function* () {
        for (let attempt = 0; ; attempt++) {
          try {
            yield* streamChat(body, abortSignal);
            return;
          } catch (error) {
            if (!(error instanceof ApiError && error.code === "no_room") || attempt >= 60 || abortSignal.aborted) throw error;
            yield { waiting: true as const };
            await new Promise((resolve) => setTimeout(resolve, 2000));
          }
        }
      };
      for await (const delta of stream()) {
        if ("waiting" in delta) {
          yield { content: [{ type: "text" as const, text: "_Waiting for memory: the other model is still answering…_" }] };
          continue;
        }
        const content = [
          ...(delta.reasoning ? [{ type: "reasoning" as const, text: delta.reasoning }] : []),
          ...(delta.text ? [{ type: "text" as const, text: delta.text }] : []),
          ...delta.toolCalls.map((call, index) => ({
            type: "tool-call" as const,
            toolCallId: call.id || `call_${index}`,
            toolName: call.name || "tool",
            argsText: call.arguments,
            args: (() => {
              try {
                return JSON.parse(call.arguments || "{}");
              } catch {
                return {};
              }
            })(),
          })),
        ];
        const outputTokens = delta.usage?.completion_tokens;
        const generationMs = delta.firstTokenMs !== undefined ? delta.elapsedMs - delta.firstTokenMs : undefined;
        yield {
          content,
          metadata: {
            timing: {
              streamStartTime: started,
              firstTokenTime: delta.firstTokenMs,
              totalStreamTime: delta.elapsedMs,
              tokenCount: outputTokens,
              // Only a real stretch of generation gives a meaningful speed; a few tokens in a few milliseconds do not.
              tokensPerSecond: outputTokens && outputTokens >= 8 && generationMs && generationMs >= 100 ? (outputTokens / generationMs) * 1000 : undefined,
              totalChunks: 0,
              toolCallCount: delta.toolCalls.length,
            },
            custom: delta.routedTo ? { routedTo: delta.routedTo } : {},
          },
        };
      }
    },
  };
}

const markdownComponents = {
  // A model can emit an image URL. Showing its caption avoids an automatic browser request.
  img: ({ alt }: { alt?: string }) => <span className="text-muted">{alt ? `Image: ${alt}` : "Image"}</span>,
};
const MarkdownText: FC = () => <MarkdownTextPrimitive className="prose-chat text-sm leading-relaxed" components={markdownComponents} />;

const Reasoning: FC<{ text: string }> = ({ text }) => (
  <details className="my-1 rounded-md border border-line bg-panel-2 px-2 py-1 text-xs text-muted">
    <summary className="flex cursor-pointer items-center gap-1">
      <Brain className="h-3 w-3" aria-hidden /> Reasoning
    </summary>
    <p className="mt-1 whitespace-pre-wrap">{text}</p>
  </details>
);

const ToolCall: FC<{ toolName: string; argsText: string }> = ({ toolName, argsText }) => (
  <div className="my-1 rounded-md border border-accent/30 bg-accent/5 px-2 py-1 text-xs">
    <p className="flex items-center gap-1 font-medium text-accent">
      <Wrench className="h-3 w-3" aria-hidden /> Tool call: {toolName}
    </p>
    <pre className="mt-1 whitespace-pre-wrap font-mono">{argsText}</pre>
    <p className="mt-1 text-muted">LocalDeploy returns tool calls to your app; it never runs them.</p>
  </div>
);

function Stats() {
  const timing = useMessageTiming();
  const routedTo = useAuiState((s) => (s.message.role === "assistant" ? (s.message.metadata?.custom?.routedTo as string | undefined) : undefined));
  if (!timing?.totalStreamTime) return null;
  return (
    <span className="text-xs text-muted" data-testid="message-stats">
      {routedTo ? `via ${routedTo} · ` : ""}
      {timing.tokensPerSecond ? `${timing.tokensPerSecond.toFixed(1)} tok/s · ` : ""}
      {timing.firstTokenTime !== undefined ? `first token ${(timing.firstTokenTime / 1000).toFixed(2)} s · ` : ""}
      {(timing.totalStreamTime / 1000).toFixed(1)} s{timing.tokenCount ? ` · ${timing.tokenCount} tokens` : ""}
    </span>
  );
}

/** The name a thread talks to, for its messages; none where a question cannot be kept for it (a router). */
const QuestionsFor = createContext<string | null>(null);

function SaveQuestion() {
  const name = useContext(QuestionsFor);
  const queryClient = useQueryClient();
  const message = useAuiState((s) => s.message) as ThreadMessage;
  const save = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string }>("/hub/questions", { name, content: toOpenAI([message], "")[0].content }).then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["better-last", name] }),
  });
  if (!name) return null;
  const label = save.isSuccess ? "Saved for comparing models" : save.error ? save.error.message : "Save this question for comparing models";
  return (
    <Button size="icon" variant="ghost" className="self-center" aria-label={label} title={label} busy={save.isPending} disabled={save.isSuccess} onClick={() => save.mutate()}>
      {!save.isPending && (save.isSuccess ? <BookmarkCheck className="h-3.5 w-3.5" aria-hidden /> : <Bookmark className={cn("h-3.5 w-3.5", save.error && "text-bad")} aria-hidden />)}
    </Button>
  );
}

function UserMessage() {
  return (
    <MessagePrimitive.Root className="flex justify-end gap-1">
      <SaveQuestion />
      <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-3.5 py-2 text-sm text-accent-fg">
        <MessagePrimitive.Attachments
          components={{
            Attachment: () => (
              <AttachmentPrimitive.Root className="mb-1 inline-flex items-center gap-1.5 rounded bg-white/20 p-1 pr-1.5 text-xs">
                <AttachmentThumb />
                <AttachmentPrimitive.Name />
              </AttachmentPrimitive.Root>
            ),
          }}
        />
        <MessagePrimitive.Parts />
      </div>
    </MessagePrimitive.Root>
  );
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="flex flex-col items-start gap-1" data-testid="assistant-message">
      <div className="max-w-[92%] rounded-2xl rounded-bl-sm border border-line bg-panel px-3.5 py-2">
        <MessagePrimitive.Parts
          components={{
            Text: MarkdownText,
            Reasoning: ({ text }) => <Reasoning text={text} />,
            tools: { Fallback: ({ toolName, argsText }) => <ToolCall toolName={toolName} argsText={argsText} /> },
          }}
        />
        <MessagePrimitive.Error>
          <ErrorPrimitive.Root className="mt-1 text-sm text-bad">
            <ErrorPrimitive.Message />
          </ErrorPrimitive.Root>
        </MessagePrimitive.Error>
      </div>
      <div className="flex items-center gap-2 pl-1">
        <Stats />
        <ActionBarPrimitive.Root className="flex gap-1">
          <ActionBarPrimitive.Copy asChild>
            <Button size="icon" variant="ghost" aria-label="Copy">
              <Copy className="h-3.5 w-3.5" />
            </Button>
          </ActionBarPrimitive.Copy>
          <ActionBarPrimitive.Reload asChild>
            <Button size="icon" variant="ghost" aria-label="Regenerate">
              <RotateCcw className="h-3.5 w-3.5" />
            </Button>
          </ActionBarPrimitive.Reload>
        </ActionBarPrimitive.Root>
      </div>
    </MessagePrimitive.Root>
  );
}

/** A small picture of an attached image: its file before it is sent, its data afterwards. */
function AttachmentThumb() {
  const file = useAuiState((s) => s.attachment.file);
  const sent = useAuiState((s) => (s.attachment.content || []).find((part) => part.type === "image"));
  const [preview, setPreview] = useState<string>();
  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const src = (sent && "image" in sent ? sent.image : undefined) || preview;
  return src ? <img src={src} alt="" className="h-8 w-8 shrink-0 rounded object-cover" /> : null;
}

// One click asks: a first-time user sees what a local model can do before thinking of a question.
const EXAMPLES = [
  "What can you help me with?",
  "Write a short, friendly note inviting my neighbours to a barbecue",
  "Explain how a rainbow forms, in simple words",
];

function Thread({ title, composer }: { title?: string; composer: boolean }) {
  return (
    <ThreadPrimitive.Root className="flex h-full min-h-0 min-w-0 flex-col">
      {title && <p className="mb-2 truncate text-sm font-medium">{title}</p>}
      <ThreadPrimitive.Viewport className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto rounded-lg border border-line bg-panel-2/50 p-3">
        <ThreadPrimitive.Empty>
          <div className="m-auto flex max-w-md flex-col items-center gap-3 text-center text-sm text-muted">
            <p>
              Ask something. The model runs on this computer: what you type stays here, and it works without the internet.
              Answers stream in, with their speed below.
            </p>
            {composer && (
              <div className="flex flex-wrap justify-center gap-2" aria-label="Example questions">
                {EXAMPLES.map((prompt) => (
                  <ThreadPrimitive.Suggestion key={prompt} prompt={prompt} send
                    className={cn(buttonStyles({ variant: "secondary", size: "sm" }), "h-auto rounded-full border-accent/50 bg-panel py-1.5 whitespace-normal hover:border-accent")}>
                    {prompt}
                  </ThreadPrimitive.Suggestion>
                ))}
              </div>
            )}
          </div>
        </ThreadPrimitive.Empty>
        <ThreadPrimitive.Messages components={{ UserMessage, AssistantMessage }} />
      </ThreadPrimitive.Viewport>
      {composer && (
        <ComposerPrimitive.Root className="mt-3 flex flex-col gap-2 rounded-lg border border-line bg-panel p-2">
          <ComposerPrimitive.Attachments
            components={{
              Attachment: () => (
                <AttachmentPrimitive.Root className="inline-flex items-center gap-1.5 rounded-md border border-line p-1 pr-2 text-xs">
                  <AttachmentThumb />
                  <AttachmentPrimitive.Name />
                  <AttachmentPrimitive.Remove asChild>
                    <button type="button" aria-label="Remove attachment">
                      <X className="h-3 w-3" />
                    </button>
                  </AttachmentPrimitive.Remove>
                </AttachmentPrimitive.Root>
              ),
            }}
          />
          <div className="flex items-end gap-2">
            <ComposerPrimitive.AddAttachment asChild>
              <Button size="icon" variant="ghost" aria-label="Attach an image">
                <ImagePlus className="h-4 w-4" />
              </Button>
            </ComposerPrimitive.AddAttachment>
            <ComposerPrimitive.Input
              rows={1}
              placeholder="Message…"
              aria-label="Message"
              className="max-h-48 min-h-9 flex-1 resize-none bg-transparent px-1 py-2 text-sm outline-none"
            />
            <ThreadPrimitive.If running={false}>
              <ComposerPrimitive.Send asChild>
                <Button size="icon" variant="primary" aria-label="Send">
                  <ArrowUp className="h-4 w-4" />
                </Button>
              </ComposerPrimitive.Send>
            </ThreadPrimitive.If>
            <ThreadPrimitive.If running>
              <ComposerPrimitive.Cancel asChild>
                <Button size="icon" aria-label="Stop">
                  <Square className="h-4 w-4" />
                </Button>
              </ComposerPrimitive.Cancel>
            </ThreadPrimitive.If>
          </div>
        </ComposerPrimitive.Root>
      )}
    </ThreadPrimitive.Root>
  );
}

function useChatRuntime(model: string, ollamaCompatible: boolean, settings: Settings): AssistantRuntime {
  const targetRef = useRef({ model, ollamaCompatible });
  const settingsRef = useRef(settings);
  targetRef.current = { model, ollamaCompatible };
  settingsRef.current = settings;
  const adapter = useMemo(() => makeAdapter(() => targetRef.current, () => settingsRef.current), []);
  const attachments = useMemo(() => new SimpleImageAttachmentAdapter(), []);
  return useLocalRuntime(adapter, { adapters: { attachments } });
}

function useThreadRunning(runtime: AssistantRuntime) {
  const thread = runtime.thread;
  return useSyncExternalStore(thread.subscribe, () => thread.getState().isRunning);
}

function SharedComposer({ left, right }: { left: AssistantRuntime; right: AssistantRuntime }) {
  const [text, setText] = useState("");
  const leftRunning = useThreadRunning(left);
  const rightRunning = useThreadRunning(right);
  const running = leftRunning || rightRunning;
  const send = () => {
    const prompt = text.trim();
    if (!prompt || running) return;
    const message = { role: "user" as const, content: [{ type: "text" as const, text: prompt }] };
    left.thread.append(message);
    right.thread.append(message);
    setText("");
  };
  return (
    <form
      className="mt-3 flex items-end gap-2 rounded-lg border border-line bg-panel p-2"
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      <Textarea
        rows={1}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          }
        }}
        placeholder="One message to both models"
        aria-label="Message to both models"
        className="min-h-9 flex-1 resize-none border-0"
      />
      {running ? (
        <Button type="button" onClick={() => {
          if (leftRunning) left.thread.cancelRun();
          if (rightRunning) right.thread.cancelRun();
        }}><Square className="h-4 w-4" aria-hidden /> Stop</Button>
      ) : (
        <Button type="submit" variant="primary" aria-label="Send to both" disabled={!text.trim()}>
          <ArrowUp className="h-4 w-4" />
        </Button>
      )}
    </form>
  );
}

export default function ChatPage() {
  const [searchParams] = useSearchParams();
  const models = useQuery({
    queryKey: ["v1-models"],
    queryFn: () => api.get<{ data: Array<{ id: string; localdeploy?: { kind?: string; loaded?: boolean; engine?: string } }> }>("/v1/models"),
  });
  // Chat models, and routers (local/auto), which pick one of them for each message.
  const chatModels = (models.data?.data || []).filter((m) => !m.localdeploy?.kind || ["chat", "router"].includes(m.localdeploy.kind));
  const [model, setModel] = useState(() => searchParams.get("model") || "");
  const [modelB, setModelB] = useState("");
  const [compare, setCompare] = useState(false);
  const [settings, setSettings] = useState<Settings>({ system: "", temperature: "", maxTokens: "", reasoning: "default", tools: "" });
  const current = chatModels.find((m) => m.id === model)?.id || chatModels[0]?.id || "";
  const second = chatModels.find((m) => m.id === modelB)?.id || chatModels.find((m) => m.id !== current)?.id || current;
  const runtimeA = useChatRuntime(current, chatModels.find((m) => m.id === current)?.localdeploy?.engine === "ollama", settings);
  const runtimeB = useChatRuntime(second, chatModels.find((m) => m.id === second)?.localdeploy?.engine === "ollama", settings);
  const set = (key: keyof Settings, value: string) => setSettings({ ...settings, [key]: value });
  const comparable = (id: string) => (chatModels.find((m) => m.id === id)?.localdeploy?.kind === "router" ? null : id);
  const label = (id: string) => {
    const m = chatModels.find((x) => x.id === id);
    if (m?.localdeploy?.kind === "router") return `${id} (router: picks a model per message)`;
    return m?.localdeploy?.engine ? `${id} (${m.localdeploy.engine}${m.localdeploy.loaded ? ", loaded" : ""})` : id;
  };
  if (!current) {
    return (
      <>
        <PageHeader title="Chat" />
        <Card>
          {models.isPending ? <Spinner label="Loading models…" /> : models.isError ? (
            <>
              <ErrorNote error={models.error} />
              <Button className="mt-3" onClick={() => models.refetch()}>Try again</Button>
            </>
          ) : (
            <>
              <h2 className="font-semibold">Add a model to start chatting</h2>
              <p className="mt-1 text-sm text-muted">
                The quickest way is a small model (0.7 GB) that runs on this computer. Or find one that fits this machine, or
                add one you already have from Library.
              </p>
              <div className="mt-3 flex flex-wrap items-center gap-3 text-sm font-medium text-accent">
                <Link className={buttonStyles({ variant: "primary" })} to="/?start=quick-chat">Start a quick chat</Link>
                <Link className="underline" to="/discover">Find a model</Link>
                <Link className="underline" to="/library">Open Library</Link>
              </div>
            </>
          )}
        </Card>
      </>
    );
  }
  return (
    <>
      <PageHeader
        title="Chat"
        hint="Talk to any name or profile. A model that is not loaded starts on the first message, which can take a while for a large one."
        actions={
          <Button onClick={() => setCompare(!compare)} variant={compare ? "primary" : "secondary"} aria-pressed={compare}>
            <Columns2 className="h-4 w-4" aria-hidden /> Side by side
          </Button>
        }
      />
      <ErrorNote error={models.error} className="mb-3" />
      <div className="grid min-w-0 gap-5 xl:grid-cols-[minmax(0,1fr)_18rem]">
        <Card className="flex h-[max(24rem,65dvh)] min-w-0 flex-col md:h-[max(28rem,calc(100dvh-11rem))]">
          <div className="mb-3 flex flex-wrap items-end gap-2">
            <Field label={compare ? "Left" : "Model"} className="min-w-56 flex-1">
              <Select className="w-full" value={current} onChange={(e) => setModel(e.target.value)} aria-label={compare ? "Left model" : "Model"}>
                {chatModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {label(m.id)}
                  </option>
                ))}
              </Select>
            </Field>
            {compare && (
              <Field label="Right" className="min-w-56 flex-1">
                <Select className="w-full" value={second} onChange={(e) => setModelB(e.target.value)} aria-label="Right model">
                  {chatModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {label(m.id)}
                    </option>
                  ))}
                </Select>
              </Field>
            )}
          </div>
          {compare ? (
            <>
              <div className="grid min-h-0 flex-1 grid-cols-2 gap-3">
                <AssistantRuntimeProvider runtime={runtimeA}>
                  <QuestionsFor value={comparable(current)}><Thread title={current} composer={false} /></QuestionsFor>
                </AssistantRuntimeProvider>
                <AssistantRuntimeProvider runtime={runtimeB}>
                  <QuestionsFor value={comparable(second)}><Thread title={second} composer={false} /></QuestionsFor>
                </AssistantRuntimeProvider>
              </div>
              <SharedComposer left={runtimeA} right={runtimeB} />
            </>
          ) : (
            <AssistantRuntimeProvider runtime={runtimeA}>
              <QuestionsFor value={comparable(current)}><Thread composer /></QuestionsFor>
            </AssistantRuntimeProvider>
          )}
        </Card>
        <Card className="h-fit">
          <h2 className="mb-3 text-base font-semibold">Settings</h2>
          <div className="flex flex-col gap-3">
            <Field label="System prompt">
              <Textarea rows={3} value={settings.system} onChange={(e) => set("system", e.target.value)} />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="Temperature">
                <Input type="number" step="0.1" min="0" max="2" value={settings.temperature} onChange={(e) => set("temperature", e.target.value)} placeholder="model" />
              </Field>
              <Field label="Max tokens">
                <Input type="number" min="1" value={settings.maxTokens} onChange={(e) => set("maxTokens", e.target.value)} placeholder="model" />
              </Field>
            </div>
            <Field label="Reasoning" hint="For models that can think first (Qwen3 and others)">
              <Select value={settings.reasoning} onChange={(e) => set("reasoning", e.target.value)}>
                <option value="default">The model's default</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </Select>
            </Field>
            <details>
              <summary className="cursor-pointer text-sm font-medium">Tools (JSON)</summary>
              <Textarea
                rows={5}
                aria-label="Tool definitions (JSON)"
                className="mt-2 font-mono text-xs"
                value={settings.tools}
                onChange={(e) => set("tools", e.target.value)}
                placeholder='[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]'
              />
              <p className="mt-1 text-xs text-muted">Tool calls the model makes are shown, not run.</p>
            </details>
            <Link to="/clients" className="self-start text-sm font-medium text-accent underline">Connect another app</Link>
          </div>
        </Card>
      </div>
    </>
  );
}
