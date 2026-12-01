/** Compile TypeScript and package only the public benchmark evidence. */
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, lstatSync, mkdirSync, readdirSync, realpathSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const root = fileURLToPath(new URL("../", import.meta.url));
const require = createRequire(import.meta.url);
const compile = require.resolve("typescript/bin/tsc");
const assets = ["index.html", "styles.css", "mark.svg"];
const modules = ["app.js", "report.js", "schema.js", "sequence-view.js","combined-view.js"];
export const reports = ["kuairand-pure.json", "reload.json", "sequence-study.json", "sequence-http.json","combined.json","combined-outcomes.json","combined-http.json"];
export const publicFiles = [...assets, ...modules, ...reports.map(n => "reports/" + n)];

function guard(out) {
  // Only build into a dedicated directory. Never clean or overwrite an unrelated tree.
  const protectedDirs = ["feedrank","dashboard","tests","benchmarks","data","runs",".git","node_modules"];
  if (out === resolve(root) || protectedDirs.some(name => out === join(root, name) || out.startsWith(join(root, name) + sep)))
    throw new Error("Choose a separate output directory, not a source or data directory.");
  const allowed = new Set(publicFiles);
  if (existsSync(out)) {
    if (!lstatSync(out).isDirectory() || realpathSync(out) !== out) throw new Error("Output must be a real directory.");
    for (const entry of readdirSync(out, {recursive: true, withFileTypes: true})) {
      const path = join(entry.parentPath, entry.name).slice(out.length + 1).split(sep).join("/");
      if (!(entry.isDirectory() && path === "reports") && !(entry.isFile() && allowed.has(path)))
        throw new Error("Output contains unrelated files. Choose an empty output directory.");
    }
  } else if (realpathSync(dirname(out)) !== dirname(out)) {
    throw new Error("Output parent must be a real directory.");
  }
}

export function build(destination = join(root, "dist")) {
  const out = resolve(destination);
  guard(out);
  execFileSync(process.execPath, [compile, "--project", join(root, "dashboard/tsconfig.json"), "--outDir", out], {stdio: "inherit"});
  mkdirSync(join(out, "reports"), {recursive: true});
  for (const name of assets) copyFileSync(join(root, "dashboard", name), join(out, name));
  for (const name of reports) copyFileSync(join(root, "benchmarks", name), join(out, "reports", name));
  return out;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  console.log("Built dashboard:", build(process.argv[2]));
}
