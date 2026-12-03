const vscode = require("vscode");
const http = require("http");
const { execFile } = require("child_process");
const fs = require("fs");
const path = require("path");

function healthCheck(address) {
  return new Promise((resolve) => {
    let url;
    try { url = new URL(address); } catch { return resolve(false); }
    if (url.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) return resolve(false);
    const req = http.get(url, { timeout: 3000 }, (res) => {
      let body = "";
      res.on("data", (chunk) => { body += chunk; if (body.length > 100000) req.destroy(); });
      res.on("end", () => {
        try { const health = JSON.parse(body); resolve(res.statusCode === 200 && health.server === "ok" && health.ollama?.reachable === true); }
        catch { resolve(false); }
      });
      res.on("error", () => resolve(false));
    });
    req.on("timeout", () => req.destroy());
    req.on("error", () => resolve(false));
  });
}

function activate(context) {
  const output = vscode.window.createOutputChannel("LocalDeploy Gateway");
  let pending;
  let warned = false;
  let lastStart = 0;

  async function ensureGateway(manual = false) {
    if (pending) return pending;
    pending = (async () => {
      const config = vscode.workspace.getConfiguration("localdeploy.gateway");
      const healthUrl = config.get("healthUrl");
      if (await healthCheck(healthUrl)) {
        warned = false;
        if (manual) vscode.window.showInformationMessage("LocalDeploy and Ollama are ready.");
        return true;
      }
      if (!manual && Date.now() - lastStart < 30000) return false;
      lastStart = Date.now();
      const script = config.get("scriptPath");
      if (process.platform !== "win32" || !script || !path.isAbsolute(script) || !fs.existsSync(script)) {
        output.appendLine("Gateway startup needs a valid absolute Windows scriptPath.");
        if (!warned) vscode.window.showWarningMessage("LocalDeploy could not start. Check LocalDeploy Gateway settings and output.");
        warned = true;
        return false;
      }
      output.appendLine("Starting local LocalDeploy and Ollama services.");
      const powershell = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
      const ok = await new Promise((resolve) => {
        execFile(powershell, ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
          { windowsHide: true, timeout: 45000 }, (error, stdout, stderr) => {
            if (stdout) output.appendLine(stdout.trim());
            if (stderr) output.appendLine(stderr.trim());
            if (error) output.appendLine(`Gateway startup failed: ${error.message}`);
            resolve(!error);
          });
      });
      const ready = ok && await healthCheck(healthUrl);
      if (!ready && !warned) vscode.window.showWarningMessage("LocalDeploy could not start. Open the LocalDeploy Gateway output for details.");
      if (ready && manual) vscode.window.showInformationMessage("LocalDeploy and Ollama are ready.");
      warned = !ready;
      return ready;
    })().finally(() => { pending = undefined; });
    return pending;
  }

  context.subscriptions.push(output, vscode.commands.registerCommand("localdeploy.gateway.start", () => ensureGateway(true)));
  context.subscriptions.push(vscode.window.onDidChangeWindowState((state) => { if (state.focused) void ensureGateway(); }));
  const timer = setInterval(() => void ensureGateway(), 15000);
  context.subscriptions.push({ dispose: () => clearInterval(timer) });
  void ensureGateway();

  // Move Kilo once. Its position remains a normal VS Code layout choice that
  // the user can subsequently change; do not keep forcing it back on startup.
  if (vscode.extensions.getExtension("kilocode.kilo-code") && !context.globalState.get("kiloMovedToRight")) {
    void (async () => {
      try {
        await vscode.commands.executeCommand("vscode.moveViews", {
          viewIds: ["kilo-code.SidebarProvider"],
          destinationId: "workbench.view.extension.localdeploy-kilo"
        });
        await vscode.commands.executeCommand("kilo-code.SidebarProvider.focus");
        await context.globalState.update("kiloMovedToRight", true);
        output.appendLine("Moved Kilo Code to the secondary sidebar.");
      } catch (error) {
        output.appendLine(`Could not move the Kilo view: ${error.message || error}`);
      }
    })();
  }
}

module.exports = { activate, healthCheck };
