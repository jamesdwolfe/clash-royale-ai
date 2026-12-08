const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="studio-token"]').content;
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const number = (n) => Number(n || 0).toLocaleString("en-US");
const pct = (n) => n == null ? "N/A" : `${(n * 100).toFixed(1)}%`;
const shortCard = (c) => (c || "?").split("-").map(w => w[0]?.toUpperCase()).join("");
let state = null, busy = false, activeJob = null, page = "overview", lastFrame = null;
let toastTimer, lastStructure = "", lastSources = "", lastProfiles = "";
const pages = {
  overview: ["Overview", "Your arena. Your intelligence.", "From source replays to decisions. Every step, observable."],
  data: ["Data library", "Good intelligence starts here.", "Traceable sources. Honest coverage. Battle-separated evaluation."],
  training: ["Training lab", "Learn from every decision.", "Independent weights, reproducible experiments, real GPU telemetry."],
  models: ["Model registry", "Evidence before promotion.", "Inspect, evaluate and select your frozen research checkpoints."],
  sessions: ["Sessions", "Nothing happens off the record.", "Review proposals, verified inputs and the reasons your agent waited."],
  setup: ["Environment", "Build on a verified foundation.", "Local hardware, emulator connections and explicit release gates."]
};

async function api(path, body = {}, method = "POST") {
  const response = await fetch(path, {method, headers:{"Content-Type":"application/json","X-Studio-Token":token}, ...(method === "GET" ? {} : {body:JSON.stringify(body)})});
  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).detail; } catch { detail = response.statusText; }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.status === 204 ? null : response.json();
}
function toast(message, error = false) {
  $("toast").textContent = message;
  $("toast").className = `toast${error ? " error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.add("hidden"), error ? 9000 : 5000);
}
function showPage(name) {
  if (!pages[name]) return;
  page = name;
  document.querySelectorAll(".page").forEach(el => el.classList.toggle("active", el.id === `page-${name}`));
  document.querySelectorAll(".nav-item").forEach(el => el.classList.toggle("active", el.dataset.page === name));
  [$("breadcrumb").textContent, $("page-title").textContent, $("page-description").textContent] = pages[name];
  history.replaceState(null, "", `#${name}`);
}
function selectOptions(id, values, emptyLabel) {
  const element = $(id), old = element.value;
  element.innerHTML = (emptyLabel ? `<option value="">${esc(emptyLabel)}</option>` : "") +
    values.map(([v,l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
  if (values.some(v => v[0] === old)) element.value = old;
}
function svgChart(id, history, height = 150) {
  const svg = $(id), width = 800, left = 40, right = 780, top = 12, bottom = height - 23;
  if (!history.length) {
    svg.innerHTML = `<text x="400" y="${height / 2}" text-anchor="middle" fill="#829477" font-size="12">No measured training history yet</text>`;
    return;
  }
  const max = Math.max(...history.map(p=>Math.max(p.loss,p.validation.cross_entropy))) * 1.08;
  const minStep = 0, maxStep = Math.max(1,history.at(-1).step);
  const x = n => left+(n-minStep)/maxStep*(right-left), y = n => bottom - n / max * (bottom-top);
  let html = "";
  for(let i=0;i<4;i++) {
    const value = max*i/3, yy=y(value);
    html += `<line x1="${left}" y1="${yy}" x2="${right}" y2="${yy}" stroke="#2c3625" stroke-dasharray="3 6"/><text x="5" y="${yy+3}" fill="#728964" font-size="9" font-family="monospace">${value.toFixed(1)}</text>`;
  }
  for(let i=0;i<5;i++) html+=`<text x="${left+i*(right-left)/4}" y="${height-4}" fill="#728964" font-size="9" font-family="monospace">${Math.round(maxStep*i/4)}</text>`;
  for(const [key,color] of [["loss","#c8ed9c"],["validation","#b88dde"]]) {
    const points=history.map(p=>`${x(p.step)},${y(key==="loss"?p.loss:p.validation.cross_entropy)}`).join(" ");
    html+=`<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>`;
    const p=history.at(-1);
    html+=`<circle cx="${x(p.step)}" cy="${y(key==="loss"?p.loss:p.validation.cross_entropy)}" r="3" fill="${color}"/>`;
  }
  svg.innerHTML=html;
}
function network() {
  const c=$("network-diagram"),ctx=c.getContext("2d");
  const layers=[[24,[15,35,55,75]],[110,[8,24,40,56,72,88]],[205,[16,35,54,73]],[309,[30,60]]];
  ctx.clearRect(0,0,c.width,c.height);
  layers.slice(0,-1).forEach(([x,ys],i)=>ys.forEach(y=>layers[i+1][1].forEach(yy=>{
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(layers[i+1][0],yy);ctx.strokeStyle="#354b28";ctx.lineWidth=.6;ctx.stroke();
  })));
  layers.forEach(([x,ys],l)=>ys.forEach((y,i)=>{
    ctx.beginPath();ctx.arc(x,y,l===3?4:2.6,0,Math.PI*2);ctx.fillStyle=l===3?"#b5d298":"#192115";ctx.fill();ctx.strokeStyle="#789561";ctx.stroke();
  }));
}
function statusTag(value) {
  const labels={eligible:"ELIGIBLE",license_review:"LICENSE REVIEW",schema_blocked:"INCOMPATIBLE",annotation_needed:"NEEDS LABELS"};
  return `<span class="tag ${value==="eligible"?"":"amber"}">${labels[value] || esc(value.toUpperCase())}</span>`;
}
function render() {
  const s=state,d=s.diagnostics,c=s.controller,prepared=s.datasets[0],run=s.runs[0];
  $("connection").textContent="Local service connected";
  $("gpu-name").textContent=d.gpu?.name.replace("NVIDIA GeForce ","") || "No NVIDIA GPU";
  $("gpu-detail").textContent=d.gpu ? `${(d.gpu.used_mb/1024).toFixed(1)} / ${(d.gpu.total_mb/1024).toFixed(0)} GB · ${d.gpu.temperature}°C` : `PyTorch ${d.torch}`;
  $("gpu-tag").textContent=d.cuda_available?"CUDA READY":"CPU ONLY";
  $("gpu-meter").style.width=d.gpu?`${d.gpu.used_mb/d.gpu.total_mb*100}%`:"0";
  $("decision-count").textContent=number(prepared?.counts.decisions);
  $("battle-count").textContent=prepared?`${prepared.counts.accepted_battles} battles`:"No prepared data";
  $("split-summary").textContent=prepared?`${prepared.splits.train.battles} train · ${prepared.splits.validation.battles} val · ${prepared.splits.test.battles} test`:"Battle-separated splits required";
  $("model-status").textContent=c.checkpoint?"Policy loaded":s.runs.length?`${s.runs.length} saved runs`:"Not loaded";
  $("model-detail").textContent=c.checkpoint?c.checkpoint.split("/")[0]:"Random initialization · own weights";
  $("model-tag").textContent=c.checkpoint?"FROZEN":"OFFLINE";
  $("execution-status").textContent=c.armed?"Armed":c.running?"Dry run":"Disarmed";
  $("execution-detail").textContent=c.armed?"Authorized local execution":"No touch commands enabled";
  $("execution-tag").textContent=c.armed?"INPUT ENABLED":"FAIL-CLOSED";
  $("execution-tag").className=`tag ${c.armed?"red":"amber"}`;
  $("live-badge").innerHTML=`<span class="dot ${c.frame_id?"green":""}"></span>${esc(c.state.toUpperCase().replaceAll("_"," "))}`;
  $("viewport-device").textContent=c.serial?`MuMu / ${c.serial}`:"MuMu / no device selected";
  $("frame-label").textContent=c.frame_id?`FRAME ${c.frame_id}`:"NO FRAME";
  $("frame-age").textContent=c.frame_age_ms==null?"Awaiting capture":`${c.frame_age_ms} ms frame age`;
  $("frame-dot").className=`dot ${c.frame_age_ms!=null&&c.frame_age_ms<500?"green":""}`;
  if(c.frame_id && c.frame_id!==lastFrame){$("live-frame").src=`/api/frame?t=${c.frame_id}`;lastFrame=c.frame_id;}
  $("live-frame").classList.toggle("hidden",!c.frame_id);$("arena-empty").classList.toggle("hidden",!!c.frame_id);
  $("agent-state-label").textContent=c.armed?"Authorized input is armed.":c.running?"Observing in dry-run mode.":"Observation, before action.";
  $("hand-cards").innerHTML=(c.observation?.hand || [null,null,null,null]).map(card=>`<div class="hand-card ${card?"known":""}">${card?esc(card):"?"}</div>`).join("");
  $("hand-confidence").textContent=c.observation?`${pct(c.observation.confidence)} MATCH`:"UNKNOWN";
  const elixir=c.observation?.elixir;
  $("elixir-value").innerHTML=`${elixir==null?"—":elixir} <span>/ 10</span>`;
  $("elixir-track").innerHTML=Array.from({length:10},(_,i)=>`<i class="${elixir!=null&&i<elixir?"filled":""}"></i>`).join("");
  $("top-actions").innerHTML=c.decision?.candidates?.length?c.decision.candidates.map(a=>`<div class="candidate"><span>${esc(a.action)}</span><small>${a.score.toFixed(3)}</small></div>`).join(""):`<div class="empty-inline"><span>—</span> No decision yet</div>`;
  $("train-prerequisite").textContent=prepared?`${number(prepared.counts.train_decisions)} training decisions ready.`:"Prepare eligible data to begin a run.";
  document.querySelectorAll('[data-action="quick-train"]').forEach(b=>{b.disabled=!prepared||busy;b.title=!prepared?"Prepare eligible source data first":busy?"A worker is active":"Start an independent CUDA run";});
  const structure=JSON.stringify([s.runs.map(r=>[r.id,r.checkpoints,r.status,!!r.evaluation]),s.datasets.map(r=>r.id)]);
  if(structure!==lastStructure){
    const refs=s.runs.flatMap(r=>r.checkpoints.map(p=>[`${r.id}/${p}`,`${r.id} / ${p}`]));
    selectOptions("policy-select",refs,refs.length?null:"No checkpoints available");
    selectOptions("train-resume",refs,"New random initialization");
    selectOptions("train-dataset",s.datasets.map(r=>[r.id,`${r.id} · ${r.counts.accepted_battles} battles`]),s.datasets.length?null:"Prepare data first");
    lastStructure=structure;
  }
  const job=s.jobs.find(j=>["starting","running"].includes(j.status));
  busy=!!job;activeJob=job?.id || null;
  const recent=job || s.jobs[0], progress=recent?.progress || {};
  $("job-title").textContent=recent?`${recent.kind} / ${recent.status}`:"Ready when you are";
  $("job-percent").textContent=progress.fraction!=null?`${Math.round(progress.fraction*100)}%`:busy?"RUNNING":"IDLE";
  $("job-meter").style.width=`${(progress.fraction || 0)*100}%`;
  $("job-detail").textContent=recent?.error || progress.file || (progress.step?`Step ${progress.step} · ${Math.round(progress.decisions_per_second)} decisions/s`:busy?`Scanned ${progress.scanned_battles || 0} battles`:"Downloads and training run in isolated workers.");
  $("cancel-job").classList.toggle("hidden",!job);
  $("worker-dot").className=`dot ${job?"green":""}`;
  const history=run?.history || [];
  svgChart("overview-chart",history);svgChart("lab-chart",history,260);
  $("chart-run").textContent=run?.id || "No active run";
  $("throughput").textContent=history.length?`${number(Math.round(history.at(-1).decisions_per_second))} decisions/s`:"— decisions/s";
  $("lab-status").textContent=run?.status.toUpperCase() || "IDLE";
  $("lab-metrics").innerHTML=history.length?metricHTML([["BC LOSS",history.at(-1).bc_loss.toFixed(3)],["VALIDATION CE",history.at(-1).validation.cross_entropy.toFixed(3)],["GPU ALLOCATED",`${history.at(-1).gpu_allocated_mb.toFixed(0)} MB`],["STEP",number(history.at(-1).step)]]):"";
  $("event-stream").innerHTML=s.events.slice(-25).reverse().map(e=>`<div class="event-row ${e.kind==="error"?"error":""}"><span class="event-time">${esc(e.time.slice(11,19))}</span><span class="event-kind">${esc(e.kind)}</span><span class="event-message">${esc(e.message)}</span></div>`).join("") || '<div class="empty-inline">No recorded events.</div>';
  renderData();renderRuns();renderSetup();renderSessions();
}
function metricHTML(pairs){return pairs.map(([k,v])=>`<div><label>${esc(k)}</label><strong>${esc(v)}</strong></div>`).join("");}
function empty(title,text){return `<div class="empty-state"><strong>${esc(title)}</strong>${esc(text)}</div>`;}
function renderData(){
  const hash=JSON.stringify(state.sources.map(s=>[s.id,!!s.local]));
  if(hash!==lastSources){
    $("source-table").innerHTML=state.sources.map(s=>`<tr><td><a href="https://huggingface.co/datasets/${esc(s.repo)}" target="_blank" rel="noopener">${esc(s.repo)} ↗</a><p>${esc(s.note)}</p><small>PINNED ${esc(s.revision.slice(0,12))}</small></td><td>${esc(s.kind)}</td><td>${esc(s.license)}</td><td>${statusTag(s.status)}${s.local?'<small>Downloaded &amp; hashed</small>':""}</td><td>${s.status==="eligible"?`<button class="button secondary small" data-source="${esc(s.id)}">${s.local?"Verify download":"Download"}</button>`:""}</td></tr>`).join("");
    lastSources=hash;
  }
  $("dataset-list").innerHTML=state.datasets.map(d=>`<article class="data-card"><div class="card-header"><h3>${esc(d.id)}</h3><span class="tag">BATTLE-LOCKED SPLITS</span></div><div class="metric-row">${metricHTML([["SCANNED",number(d.counts.scanned_battles)],["ACCEPTED",number(d.counts.accepted_battles)],["DECISIONS",number(d.counts.decisions)],["EXCLUDED",number(d.counts.excluded_battles)]])}</div><p class="card-notes">${Object.entries(d.splits).map(([k,v])=>`${esc(k)}: ${v.battles} battles`).join(" · ")}<br>Exclusions: ${Object.entries(d.exclusions).map(([k,v])=>`${esc(k.replaceAll("_"," "))} (${v})`).join(", ")}<br>${esc(d.quality.timing)}<br>Hand, elixir, troop positions and live tower health are unknown. Patch: ${esc(d.quality.patch)}.</p><div class="split-bar">${Object.values(d.splits).map(v=>`<i style="width:${v.battles/d.counts.accepted_battles*100}%"></i>`).join("")}</div></article>`).join("") || empty("No prepared trajectories yet.","Download the eligible replay source, then prepare the exact-deck dataset.");
}
function renderRuns(){
  $("training-runs").innerHTML=state.runs.map(r=>`<article class="run-card"><div class="card-header"><h3>${esc(r.id)}</h3><span class="tag ${r.status==="failed"?"red":"neutral"}">${esc(r.status.toUpperCase())}</span></div><div class="run-summary"><span>${esc(r.config.algorithm.toUpperCase())}</span><span>Seed ${r.config.seed}</span><span>${number(r.step || 0)} steps</span><span>${esc(r.device_name)}</span></div>${r.error?`<p class="helper">${esc(r.error)}</p>`:""}</article>`).join("") || empty("Your first experiment starts here.","Choose prepared data and launch a reproducible training run.");
  $("model-list").innerHTML=state.runs.filter(r=>r.checkpoints.length).map(r=>{
    const e=r.evaluation,m=e?.metrics;
    const reference=`${r.id}/best.pt`;
    return `<article class="model-card"><div class="card-header"><div><h3>${esc(r.id)}</h3><p class="helper">${esc(r.config.algorithm.toUpperCase())} · seed ${r.config.seed} · ${esc(r.device_name)} · ${number(r.step)} optimizer steps</p></div><span class="tag amber">RESEARCH ONLY</span></div>
    ${m?`<div class="metric-row">${metricHTML([["EXACT AGREEMENT",pct(m.exact_accuracy)],["PLAY PRECISION",pct(m.play_precision)],["PLAY RECALL",pct(m.play_recall)],["CARD ACCURACY",pct(m.card_accuracy_on_plays)],["TILE DISTANCE",m.tile_distance_given_correct_card==null?"N/A":m.tile_distance_given_correct_card.toFixed(2)]])}</div><p class="card-notes">Locked test: ${number(m.decisions)} decisions · wait fraction ${pct(m.wait_fraction)} · illegal-action rate: unknown · measured win rate: unavailable.</p><div class="evaluation-table"><table><thead><tr><th>Baseline</th><th>Exact agreement</th><th>Play precision</th><th>Play recall</th></tr></thead><tbody>${Object.entries(e.baselines).map(([k,v])=>`<tr><td>${esc(k.replaceAll("_"," "))}</td><td>${pct(v.exact_accuracy)}</td><td>${pct(v.play_precision)}</td><td>${pct(v.play_recall)}</td></tr>`).join("")}</tbody></table></div>`:'<p class="card-notes">This checkpoint has not been evaluated on the locked test split.</p>'}
    <div class="model-actions"><button class="button primary small" data-evaluate="${esc(reference)}">Evaluate best</button><button class="button secondary small" data-load="${esc(reference)}">Load for dry run</button><button class="button secondary small" data-resume="${esc(r.id)}/latest.pt">Resume latest</button><button class="button secondary small" data-promote="${esc(reference)}">Review &amp; promote</button><a class="button secondary small" href="/api/runs/${encodeURIComponent(r.id)}/export">Export report ↓</a></div></article>`;
  }).join("") || empty("No checkpoints yet.","Training saves separate best and latest checkpoints, including optimizer and random state.");
}
function renderSetup(){
  const d=state.diagnostics;
  $("diagnostic-list").innerHTML=[["Python",d.python],["PyTorch",d.torch],["CUDA runtime",d.cuda_version || "Unavailable"],["CUDA available",d.cuda_available?"Verified by PyTorch":"No"],["GPU",d.gpu?.name || "Not detected"],["Free disk",`${d.disk_free_gb} GiB`],["ADB executable",d.adb_path || "Not detected"],["Workspace",d.workspace]].map(([k,v])=>`<div class="diagnostic"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join("");
  const hash=JSON.stringify(state.profiles);
  if(hash!==lastProfiles){$("profile-list").innerHTML=state.profiles.map(p=>`<div class="profile-row"><span>${esc(p.profile.name)}<br><small class="muted">${p.profile.width} × ${p.profile.height} · ${p.validation?.passed?"validated":"unvalidated"}</small></span><button class="text-button" data-profile="${esc(p.id)}">Load</button></div>`).join("") || '<p class="helper">No calibration profiles. Connect an emulator, then freeze a frame.</p>';lastProfiles=hash;}
}
function renderSessions(){
  $("session-list").innerHTML=state.sessions.map(s=>`<article class="session-card"><div class="card-header"><h3>${esc(s.id)}</h3><span class="tag amber">${esc(s.experience_status.toUpperCase())}</span></div><p class="card-notes">Started ${esc(s.started_at)}<br>Model: ${esc(s.model)}<br>Outcome: ${esc(s.outcome || "not verified")}<br>Authorization: ${esc(s.authorization || "dry run only")}</p><div class="model-actions"><a class="button secondary small" href="/api/sessions/${encodeURIComponent(s.id)}/export">Export session ↓</a><button class="text-button" data-delete-session="${esc(s.id)}">Delete session</button></div></article>`).join("") || empty("No sessions recorded.","Start a calibrated dry run to record decisions without dispatching any inputs.");
}
async function refresh(){
  try{const r=await fetch("/api/state");if(!r.ok)throw new Error("Service unavailable");state=await r.json();render();}
  catch(e){$("connection").textContent="Local service unavailable";$("execution-status").textContent="Status unknown";}
}
function modal(title,html){$("modal-title").textContent=title;$("modal-body").innerHTML=html;$("modal").showModal();}
function bindModalSubmit(handler){$("modal-form").addEventListener("submit",async e=>{e.preventDefault();try{await handler();$("modal").close();await refresh();}catch(err){toast(err.message,true);}});}
function importDialog(){
  modal("Import normalized local replays",`<form id="modal-form"><p>Import the documented oracle-battle-v1 JSONL or Parquet schema. Data must contain battle IDs, decks, native coordinates, timestamps and outcomes. Arbitrary battle summaries are not supported.</p><label for="import-path">Absolute file path</label><input id="import-path" required placeholder="C:\\Data\\battles.jsonl"><label for="import-revision">Source revision</label><input id="import-revision" required><label for="import-license">Content license</label><input id="import-license" required minlength="2"><label for="import-review">Usage and provenance review</label><textarea id="import-review" required minlength="20"></textarea><button class="button primary full mt16">Validate &amp; prepare</button></form>`);
  bindModalSubmit(async()=>{await api("/api/import",{path:$("import-path").value,revision:$("import-revision").value,license:$("import-license").value,usage_review:$("import-review").value});toast("Import worker started.");});
}
function armDialog(){
  modal("Authorize local test inputs",`<form id="modal-form"><p>Only use an environment where automation is expressly permitted. This declaration does not override the service operator's terms. Official matchmaking is never automated. A real held-out vision benchmark must pass first.</p><label for="authorization">Environment and basis of permission</label><textarea id="authorization" minlength="20" required placeholder="Describe the authorized test environment and permission."></textarea><button class="button arm-button full mt16">Check gates &amp; arm</button></form>`);
  bindModalSubmit(async()=>{await api("/api/agent/arm",{authorization:$("authorization").value});toast("Inputs armed for the authorized local environment.");});
}
async function discover(){
  const devices=await api("/api/devices",null,"GET");
  $("device-list").innerHTML=devices.length?devices.map(d=>`<div class="profile-row"><span>${esc(d.serial)} · ${esc(d.status)}</span>${d.local?`<button type="button" class="text-button" data-serial="${esc(d.serial)}">Select</button>`:""}</div>`).join(""):'<p class="helper">No connected Android devices. Start MuMu and enable its local ADB connection.</p>';
}
async function startQuick(){
  if(!state.datasets.length)throw new Error("Prepare an eligible dataset first.");
  await api("/api/train",{dataset_id:state.datasets[0].id,algorithm:$("quick-algorithm").value,device:$("quick-device").value,steps:600,batch_size:256,seed:42});
  toast("Training worker started. CUDA availability is checked explicitly.");
}
const actions={
  stop:async()=>{await api("/api/agent/stop");toast("Stopped and disarmed. No new inputs can dispatch.");},
  download:async()=>{await api("/api/download",{source_id:"cochon"});toast("Pinned download started.");},
  prepare:async()=>{await api("/api/prepare",{source_ids:["cochon"]});toast("Data validation and split preparation started.");},
  "quick-train":startQuick,
  cancel:async()=>{if(activeJob){await api(`/api/jobs/${activeJob}/cancel`);toast("Cancellation requested. Saving completed training work.");}},
  "load-model":async()=>{if(!$("policy-select").value)throw new Error("Train a checkpoint first.");await api("/api/model/load",{reference:$("policy-select").value});toast("Frozen checkpoint loaded; input remains disarmed.");},
  "start-agent":async()=>{await api("/api/agent/start");toast("Dry run started. Proposed actions do not dispatch.");},
  step:async()=>{const d=await api("/api/agent/step");toast(d?.action || "Decision preview complete.");},
  pause:async()=>{await api("/api/agent/pause");toast("Agent paused and disarmed.");},
  arm:armDialog,
  "connect-dialog":async()=>{showPage("setup");$("serial").focus();await discover();},
  discover,calibrate:startCalibration,"import-dialog":importDialog
};
document.addEventListener("click",async e=>{
  const button=e.target.closest("button,a");if(!button)return;
  try{
    if(button.dataset.page){showPage(button.dataset.page);return;}
    if(button.dataset.action){await actions[button.dataset.action]?.();}
    else if(button.dataset.source){await api("/api/download",{source_id:button.dataset.source});toast("Download worker started.");}
    else if(button.dataset.evaluate){await api("/api/evaluate",{reference:button.dataset.evaluate});toast("Locked-test evaluation started.");}
    else if(button.dataset.load){await api("/api/model/load",{reference:button.dataset.load});showPage("overview");toast("Frozen checkpoint loaded.");}
    else if(button.dataset.resume){
      const ref=button.dataset.resume,r=state.runs.find(r=>ref.startsWith(r.id+"/"));showPage("training");
      $("train-resume").value=ref;$("train-dataset").value=r.config.dataset_id;
      for(const [id,key] of [["train-algorithm","algorithm"],["train-device","device"],["train-batch","batch_size"],["train-seed","seed"],["train-lr","learning_rate"],["train-hidden","hidden"]])$(id).value=r.config[key];
      toast("Resume settings loaded. Choose additional steps, then launch.");
    }else if(button.dataset.promote){
      const reference=button.dataset.promote;
      modal("Review a research checkpoint",`<form id="modal-form"><p>Promotion selects a research model; it does not certify live gameplay or automatically load or arm it. Inspect the locked-test baselines and document the tradeoffs.</p><label for="promotion-review">Evaluation review</label><textarea id="promotion-review" minlength="20" required></textarea><button class="button primary full mt16">Promote for research</button></form>`);
      bindModalSubmit(async()=>{await api("/api/model/promote",{reference,review:$("promotion-review").value});toast("Research selection recorded. Execution remains disarmed.");});
    }else if(button.dataset.profile){await api(`/api/profiles/${button.dataset.profile}/load`);toast("Profile loaded. Inputs disarmed.");}
    else if(button.dataset.serial){$("serial").value=button.dataset.serial;}
    else if(button.dataset.deleteSession && confirm("Permanently delete this session's local records?")){await api(`/api/sessions/${button.dataset.deleteSession}`,{},"DELETE");toast("Session deleted.");}
    await refresh();
  }catch(err){toast(err.message,true);}
});
$("training-form").addEventListener("submit",async e=>{
  e.preventDefault();
  try{
    await api("/api/train",{dataset_id:$("train-dataset").value,algorithm:$("train-algorithm").value,device:$("train-device").value,steps:+$("train-steps").value,batch_size:+$("train-batch").value,seed:+$("train-seed").value,learning_rate:+$("train-lr").value,vram_fraction:+$("train-vram").value,hidden:+$("train-hidden").value,resume:$("train-resume").value || null});
    toast("Experiment launched.");await refresh();
  }catch(err){toast(err.message,true);}
});
$("connect-form").addEventListener("submit",async e=>{e.preventDefault();try{await api("/api/connect",{serial:$("serial").value});toast("Local emulator selected. Capturing without input.");await refresh();}catch(err){toast(err.message,true);}});
$("close-modal").onclick=()=>$("modal").close();
$("grid-toggle").onclick=()=>$("arena-grid").classList.toggle("hidden");
document.addEventListener("keydown",async e=>{if(e.key==="Escape"){try{await actions.stop();await refresh();}catch(err){toast(err.message,true);}}});

let calibration=null, calibrationImage=null, points=[];
const calibrationSteps=["Arena top-left corner","Arena top-right corner","Arena bottom-right corner","Arena bottom-left corner","Card slot 1: top-left","Card slot 1: bottom-right","Card slot 2: top-left","Card slot 2: bottom-right","Card slot 3: top-left","Card slot 3: bottom-right","Card slot 4: top-left","Card slot 4: bottom-right","Battle-only anchor: top-left","Battle-only anchor: bottom-right","Elixir fill region: top-left","Elixir fill region: bottom-right"];
async function startCalibration(){
  calibration=await api("/api/freeze");points=[];
  const image=new Image();image.src=`/api/frozen-frame?t=${Date.now()}`;await image.decode();calibrationImage=image;
  const canvas=$("calibration-canvas");canvas.width=calibration.width;canvas.height=calibration.height;
  $("calibration-cards").innerHTML=[0,1,2,3].map(i=>`<label for="cal-card-${i}">Visible slot ${i+1}</label><select id="cal-card-${i}">${state.deck.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join("")}</select>`).join("");
  $("geometry-reviewed").checked=false;drawCalibration();$("calibration-dialog").showModal();
}
function drawCalibration(){
  const canvas=$("calibration-canvas"),ctx=canvas.getContext("2d");ctx.drawImage(calibrationImage,0,0);
  points.forEach(([x,y],i)=>{ctx.beginPath();ctx.arc(x,y,Math.max(4,canvas.width/100),0,Math.PI*2);ctx.fillStyle="#c8ed9c";ctx.fill();ctx.font=`${Math.max(14,canvas.width/35)}px monospace`;ctx.fillText(String(i+1),x+8,y-8);});
  $("calibration-instruction").textContent=points.length<16?`${points.length+1}/16: ${calibrationSteps[points.length]}`:"All regions selected. Identify the visible cards and verify the mapping.";
  $("calibration-save").disabled=points.length!==16;
}
$("calibration-canvas").onclick=e=>{if(!calibration || points.length===16)return;const rect=e.currentTarget.getBoundingClientRect();points.push([Math.round((e.clientX-rect.left)/rect.width*calibration.width),Math.round((e.clientY-rect.top)/rect.height*calibration.height)]);drawCalibration();};
$("calibration-reset").onclick=()=>{points=[];drawCalibration();};
$("close-calibration").onclick=()=>$("calibration-dialog").close();
$("calibration-save").onclick=async()=>{
  const region=i=>[Math.min(points[i][0],points[i+1][0]),Math.min(points[i][1],points[i+1][1]),Math.abs(points[i+1][0]-points[i][0]),Math.abs(points[i+1][1]-points[i][1])];
  try{await api("/api/calibrate",{frame_id:calibration.frame_id,profile:{name:`MuMu ${calibration.width}x${calibration.height}`,serial:calibration.serial,width:calibration.width,height:calibration.height,arena:points.slice(0,4),slots:[4,6,8,10].map(region),anchor:region(12),elixir:region(14),cards:[0,1,2,3].map(i=>$(`cal-card-${i}`).value),geometry_reviewed:$("geometry-reviewed").checked}});$("calibration-dialog").close();toast("Profile saved. Real vision validation is still required before input can arm.");await refresh();}catch(err){toast(err.message,true);}
};

const deckNames=["Hog Rider","Musketeer","Cannon","Fireball","The Log","Skeletons","Ice Golem","Ice Spirit"];
$("deck-grid").innerHTML=deckNames.map((c,i)=>`<div class="deck-card" title="${esc(c)}"><span class="card-cost">${[4,4,3,4,2,1,2,1][i]}</span><span class="card-monogram">${c.split(" ").map(w=>w[0]).join("")}</span><small>${esc(c)}</small></div>`).join("");
network();showPage(location.hash.slice(1)||"overview");
async function poll(){await refresh();setTimeout(poll,2000);}
poll();setInterval(()=>$("local-time").textContent=`${new Date().toISOString().slice(11,19)} UTC`,1000);
