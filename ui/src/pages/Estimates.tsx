import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { api, ok } from "../lib/api";
import { cn, gb, tps } from "../lib/format";
import { Button, buttonStyles, Card, CardTitle, Spinner } from "../components/ui";
import { Empty, ErrorNote } from "../components/common";

type Compared = { expected: number; measured: number; off_percent: number } | null;
type Row = {
  deployment: string;
  engine: string;
  context: number | null;
  placement: string | null;
  details: { params_b?: number | null; quant?: string | null };
  vram_mb: Compared;
  ram_mb: Compared;
  speed_tps: Compared;
};
type Report = {
  success: boolean;
  error?: string;
  rows: Row[];
  typical: { memory: number | null; speed: number | null };
  too_low: { off_percent: number; deployment: string } | null;
  shared: Record<string, unknown>;
};

const REPORT_FORM = "https://github.com/oney-erge/LocalDeploy/issues/new?template=estimates.yml";

/** ``short`` is the bad direction: less memory expected than needed, or more speed than there is. */
function Cell({ value, show, short }: { value: Compared; show: (n: number) => string; short: (percent: number) => boolean }) {
  if (!value) return <td className="p-1.5 text-muted">–</td>;
  return (
    <td className="p-1.5 whitespace-nowrap">
      {show(value.expected)} <span className="text-muted">→</span> {show(value.measured)}{" "}
      <span className={cn("text-xs", short(value.off_percent) ? "text-warn" : "text-muted")}>
        {value.off_percent > 0 ? "+" : ""}
        {value.off_percent}%
      </span>
    </td>
  );
}

function save(shared: Record<string, unknown>) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(shared, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "localdeploy-estimates.json";
  link.click();
  URL.revokeObjectURL(url);
}

/** What LocalDeploy expected of each model against what was measured here. */
export function Estimates() {
  const report = useQuery({ queryKey: ["accuracy"], queryFn: () => api.get<Report>("/hub/accuracy").then(ok) });
  const rows = report.data?.rows || [];
  const { typical, too_low } = report.data || {};
  return (
    <Card data-testid="estimates">
      <CardTitle title="How good are the estimates here?" hint="Before a model runs, LocalDeploy works out the memory it needs and its speed. This compares both with what was measured when it ran on this computer." />
      <ErrorNote error={report.error} />
      {report.isPending && <Spinner label="Comparing…" />}
      {report.isSuccess && rows.length === 0 && <Empty>Nothing measured yet. Memory is measured each time a model starts, and speed by a quick check.</Empty>}
      {rows.length > 0 && (
        <>
          <p className="mb-3 text-sm">
            {typical?.memory != null && <>Half of the memory estimates are within {typical.memory}%. </>}
            {typical?.speed != null && <>Half of the speed estimates are within {typical.speed}%. </>}
            {too_low ? `The one that was most too low: ${too_low.deployment}, by ${-too_low.off_percent}%.` : "No model needed more memory than expected."}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm tabular-nums">
              <thead className="text-xs text-muted">
                <tr>
                  <th className="p-1.5 font-medium">Model</th>
                  <th className="p-1.5 font-medium">GPU memory, expected → measured</th>
                  <th className="p-1.5 font-medium">RAM</th>
                  <th className="p-1.5 font-medium">Speed</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.deployment} className="border-t border-line align-top">
                    <td className="p-1.5">
                      <span className="font-medium">{row.deployment}</span>
                      <span className="block text-xs text-muted">
                        {[row.details.params_b && `${row.details.params_b}B`, row.details.quant, row.context && `${Math.round(row.context / 1024)}K context`, row.engine].filter(Boolean).join(" · ")}
                      </span>
                    </td>
                    <Cell value={row.vram_mb} show={gb} short={(p) => p < -5} />
                    <Cell value={row.ram_mb} show={gb} short={(p) => p < -5} />
                    <Cell value={row.speed_tps} show={tps} short={(p) => p > 15} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-4 border-t border-line pt-3">
            <p className="mb-2 text-sm">
              Other computers are where estimates go wrong first. You can save these numbers as a file and attach it to a report. It has your
              GPU, your memory and the models' sizes, and no names, paths or prompts. Nothing is sent by LocalDeploy.
            </p>
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => save(report.data!.shared)}>
                <Download className="h-4 w-4" aria-hidden /> Save as a file
              </Button>
              <a className={buttonStyles({ variant: "ghost" })} href={REPORT_FORM} target="_blank" rel="noreferrer">
                Open a report on GitHub
              </a>
            </div>
            <details className="mt-2">
              <summary className="cursor-pointer text-xs text-muted">What the file contains</summary>
              <pre className="mt-1 max-h-64 overflow-auto rounded-md bg-panel-2 p-3 font-mono text-xs">{JSON.stringify(report.data!.shared, null, 2)}</pre>
            </details>
          </div>
        </>
      )}
    </Card>
  );
}
