// Export the validated, editable PPTX to a fixed-layout PDF preview.
// The runtime's vector PDF image decoder needs an unavailable browser Worker.
// Render the final PPTX at 2x with Artifact Tool, then compose those exact pages
// with ReportLab. The PPTX remains the editable deliverable.
import fs from "node:fs/promises";
import path from "node:path";
import {spawnSync} from "node:child_process";
import {PresentationFile, FileBlob} from "@oai/artifact-tool";

const root = process.env.FREETACMAN_ROOT || process.cwd();
const input = path.join(root,"delivery/FreeTacMan_Multisensor_Presentation.pptx");
const output = path.join(root,"delivery/FreeTacMan_Multisensor_Presentation.pdf");
const presentation = await PresentationFile.importPptx(await FileBlob.load(input));
if (presentation.slides.items.length !== 12) throw new Error("Expected 12 slides.");
const pages = path.join(root,".presentation-build","final-preview");
await fs.mkdir(pages,{recursive:true});
for (const [i, slide] of presentation.slides.items.entries()) {
  const png = await presentation.export({slide,format:"png",scale:2});
  await fs.writeFile(path.join(pages,`slide-${String(i+1).padStart(2,"0")}.png`),new Uint8Array(await png.arrayBuffer()));
}
const python = process.env.CODEX_PRIMARY_RUNTIME_PYTHON || "python3";
const result = spawnSync(python,[path.join(root,"scripts/slides_to_pdf.py"),pages,output],{encoding:"utf8"});
if (result.status !== 0) throw new Error(result.stderr || result.stdout);
console.log(result.stdout.trim());
console.log(output);
