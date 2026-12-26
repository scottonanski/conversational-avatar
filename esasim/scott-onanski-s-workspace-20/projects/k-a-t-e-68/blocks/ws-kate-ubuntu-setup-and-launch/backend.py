# ── EsaSim block ──────────────────────────────────────────────────────
# KATE Ubuntu Setup and Launch (ws-kate-ubuntu-setup-and-launch) · version 7 · worker block, Python: def run(ctx)
# Run Qwen 3.5 4B directly inside this NVIDIA worker job. Check, install and verify without capture. Only Launch starts the desktop, mic and webcam.
# Workspace: Scott ONanski's workspace · Author: Scott ONanski
# Saved: 2026-12-26
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   report      Files (json)              Final report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   mode        select    Action = "Check" of Check | Install | Verify | Launch
# Runs on  NVIDIA GPU. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Report only fixed milestones and prerequisite flags from the KATE installer."""
def run(ctx):
    action = ctx.params.get("mode", "Check")
    report = {"kind":"kate-1", "action":action, "progress":0}
    def show(stage, progress=None, **flags):
        report.update(flags)
        report["stage"] = stage
        if progress is not None:
            report["progress"] = progress
        ctx.telemetry("kate", dict(report))
    show("Checking desktop requirements", 2)
    try:
        result = _worker(ctx,show)
    except Exception:
        report["issue"] = report["stage"] + " did not finish. Check Runs → Logs."
        ctx.write_json("report","setup.json",report)
        show("Stopped")
        raise
    if action == "Check":
        done = "Prerequisites detected." if result["requirements_met"] else "Resolve the missing prerequisites below."
    else:
        done = {"Install":"Installation and vision checks passed.", "Verify":"Bundled portrait passed both vision checks.", "Launch":"Desktop session ended."}[action]
    show(done,100,**{key:value for key,value in result.items() if key != "action"})
    ctx.write_json("report","setup.json",report)
    return result

def _worker(ctx,show):
    import os
    import sys
    import platform
    import shutil
    import subprocess
    import tempfile
    import fcntl
    from pathlib import Path

    mode = ctx.params.get("mode", "Check")
    if mode not in ("Check", "Install", "Verify", "Launch"):
        raise ValueError("Select Check, Install, Verify or Launch")
    rev = "5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78"
    url = "https://github.com/scottonanski/conversational-avatar.git"
    base = Path.home() / ".local/share/kate-esasim"
    app = base / ("v2-" + rev)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("KATE_", "PMM_", "OLLAMA_", "GIT_", "UV_", "PYTHON", "VIRTUAL_ENV", "QT_", "HF_", "HUGGING_", "TRANSFORMERS_", "BNB_"))}
    env.update(GIT_TERMINAL_PROMPT="0",
               KATE_MIND_DB=str(base / "memory/kate_mind.db"),
               XDG_STATE_HOME=str(base / "state"), KATE_LAUNCH_BACKEND="pmm")
    env["PATH"] = str(Path.home()/".local/bin") + os.pathsep + env.get("PATH",os.defpath)
    vision = app / ".venv-gnm/bin/python"
    env["KATE_GNM_PYTHON"] = str(vision)
    def command(args, folder=app, seconds=15, capture=False):
        proc = subprocess.run(args, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                              stderr=subprocess.PIPE if "transformers==5.6.2" in args else subprocess.DEVNULL, timeout=seconds, text=True)
        if proc.returncode and proc.stderr:
            import re
            for line in proc.stderr.splitlines()[-8:]:
                ctx.log(re.sub(r"https?://\S+", "[url]", line.replace(str(Path.home()),"~"))[:180])
        return proc.returncode, (proc.stdout or "").strip()

    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use an Ubuntu desktop worker.")
    distro = platform.freedesktop_os_release()
    needs = []
    if distro.get("ID") != "ubuntu" or distro.get("VERSION_ID") not in ("24.04","26.04") or platform.machine() != "x86_64":
        needs.append("Ubuntu 24.04 or 26.04 x86-64")
    if os.geteuid() == 0:
        needs.append("a non-root desktop user")
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        needs.append("AVX2")
    for tool in "git curl uv ffmpeg pactl nvidia-smi flock".split():
        if not shutil.which(tool,path=env["PATH"]):
            needs.append(tool)
    if "nvidia-smi" not in needs and command(["nvidia-smi", "-L"], Path.home())[0]:
        needs.append("working NVIDIA driver")
    session = Path("/run/user") / str(os.getuid())
    pulse = session / "pulse/native"
    if not env.get("PULSE_SERVER") and session.is_dir() and session.stat().st_uid == os.getuid() and pulse.is_socket() and pulse.stat().st_uid == os.getuid():
        env["PULSE_SERVER"] = "unix:" + str(pulse)
        env.setdefault("XDG_RUNTIME_DIR", str(session))
    desktop = bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))
    if mode in ("Check","Launch") and not desktop:
        needs.append("foreground worker in a desktop terminal")
    if "pactl" not in needs and command(["pactl","info"],Path.home())[0]:
        needs.append("desktop audio server (run worker in a desktop terminal)")
    if not (app / ".ready-hf-851bf6e8").exists() and shutil.disk_usage(Path.home()).free < 40*1024**3:
        needs.append("40 GiB free")
    ctx.log("Missing: " + ", ".join(needs) if needs else "Basic prerequisites detected.")
    if mode == "Check":
        return {"requirements_met":not needs,"missing":needs,"installed":(app / ".ready-hf-851bf6e8").is_file(),"vision_python":vision.is_file()}
    if needs:
        show("Missing prerequisites",missing=needs)
        raise RuntimeError("Resolve missing prerequisites first. See the repository installation guide.")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (base / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (base / "memory").mkdir(exist_ok=True, mode=0o700)
    def step(label, args, folder=app, seconds=5400):
        show(label)
        ctx.log(label)
        rc, _ = command(args, folder, seconds)
        if rc:
            raise RuntimeError(label + " failed, exit " + str(rc))
    if mode == "Install" and not app.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            step("Fetch KATE source", ["git","init","-q"],tmp)
            step("Set upstream",["git","remote","add","origin",url],tmp)
            step("Download pinned revision",["git","fetch","--depth=1","origin",rev],tmp)
            step("Check out source",["git","checkout","--detach",rev],tmp)
            Path(tmp).rename(app)
    if not app.is_dir():
        raise RuntimeError("Run Install first.")
    if command(["git","rev-parse","HEAD"],capture=True)[1] != rev:
        raise RuntimeError("Unexpected local revision. Stopping.")
    import json, time, urllib.request
    ready = app / ".ready-hf-851bf6e8"
    if mode == "Install":
        ready.unlink(missing_ok=True)
    elif not ready.is_file():
        raise RuntimeError("Run Install for this version first.")
    model = "qwen3.5:4b"   # Desktop protocol label only. No registry lookup.
    hf_rev = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    cache = base / "hf-models"
    py = base / "qwen-hf-562-t211" / "bin/python"
    cfg = dict(env, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
               HF_HUB_ETAG_TIMEOUT="60", HF_HUB_DOWNLOAD_TIMEOUT="180",
               HF_HOME=str(base / "hf-cache"), HF_HUB_DISABLE_XET="1")
    if mode == "Install":
        ctx.progress(8, "Preparing the worker model environment")
        show("Preparing the worker model environment",8)
        if not py.is_file():
            step("Create isolated model environment on the worker", [sys.executable,"-m","venv",
                "--without-pip",str(py.parent.parent)],seconds=90)
        step("Install Hugging Face inference packages",["uv","pip","install","--python",str(py),"--only-binary",":all:",
            "transformers==5.6.2","accelerate==1.13.0","bitsandbytes==0.50.0","huggingface-hub==1.10.2",
            "pillow==12.2.0","safetensors==0.7.0","torch==2.11.0","torchvision==0.26.0"])
    else:
        cfg.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    show("Preparing Hugging Face Qwen on the worker",12)
    ctx.log("Qwen/Qwen3.5-4B @ "+hf_rev)
    # Keep inference dependencies and CUDA allocations isolated for the duration of this job.
    child_source = r'''# Worker-owned inference process. The desktop speaks its existing JSON protocol.
import sys, os, json, io, base64, pathlib, hashlib, time
from http.server import BaseHTTPRequestHandler, HTTPServer

root, mode, rev, alias = sys.argv[1:]
def status(msg):
    print("KATE " + msg, flush=True)

def prepare():
    import importlib.util
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Worker PyTorch has no CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen requires a BF16-capable GPU")
    from importlib.metadata import version, PackageNotFoundError
    for lib in ("torch","torchvision","transformers","bitsandbytes","accelerate"):
        try:
            status(lib+" "+version(lib))
        except PackageNotFoundError:
            status(lib+" unavailable")
    status("CUDA ready")
    bnb = pathlib.Path(importlib.util.find_spec("bitsandbytes").origin).parent
    cuda = torch.version.cuda.replace(".", "")
    if not (bnb/("libbitsandbytes_cuda"+cuda+".so")).exists():
        choices = sorted(x.stem[-3:] for x in bnb.glob("libbitsandbytes_cuda[0-9][0-9][0-9].so")
                         if x.stem[-3:-1] == cuda[:2] and x.stem[-3:] <= cuda)
        if choices:
            os.environ["BNB_CUDA_VERSION"] = choices[-1]
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    files = ["config.json","chat_template.jinja","tokenizer_config.json","tokenizer.json",
             "merges.txt","vocab.json","preprocessor_config.json","video_preprocessor_config.json",
             "model.safetensors.index.json","model.safetensors-00001-of-00002.safetensors",
             "model.safetensors-00002-of-00002.safetensors"]
    for i, name in enumerate(files):
        if i>=9:
            status("Checking pinned weight shard "+str(i-8)+" of 2")
        path = pathlib.Path(hf_hub_download("Qwen/Qwen3.5-4B", name, revision=rev, cache_dir=root,
                                            local_files_only=mode!="Install",token=False))
        if path.parent.name != rev:
            raise RuntimeError("Unexpected model revision")
        expected = path.resolve().name
        with path.open("rb") as f:
            if len(expected)==64:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            else:
                actual = hashlib.sha1(b"blob "+str(path.stat().st_size).encode()+b"\0"+f.read()).hexdigest()
        if actual != expected:
            raise RuntimeError("Model file integrity check failed: "+name)
    status("Loading Qwen 3.5 4B on CUDA in 4 bits")
    processor = AutoProcessor.from_pretrained(path.parent, local_files_only=True, trust_remote_code=False)
    status("Image processor ready")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path.parent, local_files_only=True,
        use_safetensors=True, trust_remote_code=False, device_map={"":0}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual","lm_head"])).eval()
    if model.device.type != "cuda" or not getattr(model,"is_loaded_in_4bit",False):
        raise RuntimeError("Expected 4-bit CUDA model")
    status("CUDA model allocation: %.2f GiB" % (torch.cuda.memory_allocated()/1024**3))
    return processor, model

def complete(data, emit=None):
    import torch
    from PIL import Image
    from transformers import TextStreamer
    messages = data.get("messages") or [dict(role="user",content=data.get("prompt",""),images=data.get("images",[]))]
    chat = []
    if data.get("system"):
        chat.append({"role":"system","content":data["system"]})
    if data.get("format"):
        fmt=data["format"]
        chat.append({"role":"system","content":"Answer in valid JSON only." +
                     (" Use this schema: "+json.dumps(fmt) if isinstance(fmt,dict) else "")})
    images = []
    for msg in messages:
        parts = []
        for src in msg.get("images") or []:
            img = Image.open(io.BytesIO(base64.b64decode(src.split(",")[-1],validate=True)))
            if img.width*img.height>16000000 or len(images)>=4:
                raise ValueError("Image limit")
            img.thumbnail((768,768))
            images.append(img.convert("RGB"))
            parts.append({"type":"image"})
        parts.append({"type":"text","text":str(msg.get("content",""))})
        chat.append({"role":msg["role"],"content":parts})
    prompt = processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    x = processor(text=[prompt],images=images or None,return_tensors="pt").to(model.device)
    n = x.input_ids.shape[1]
    opts = data.get("options") or {}
    count = min(2048,max(1,int(opts.get("num_predict") or 512)))
    if n + count>16384:
        raise ValueError("Context too long")
    t = float(opts.get("temperature",0.6))
    kwargs = dict(max_new_tokens=count,do_sample=t>0)
    if t>0:
        kwargs.update(temperature=t,top_p=float(opts.get("top_p",0.95)), top_k=int(opts.get("top_k",20)))
    if emit:
        class Stream(TextStreamer):
            def on_finalized_text(self,text,stream_end=False):
                if text:
                    emit(text)
        kwargs["streamer"] = Stream(processor.tokenizer,skip_prompt=True,skip_special_tokens=True)
    with torch.inference_mode():
        ids = model.generate(**x, **kwargs)[0,n:]
    return processor.tokenizer.decode(ids,skip_special_tokens=True).strip(),n,len(ids)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass
    def setup(self):
        super().setup()
        self.connection.settimeout(60)
    def send(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path=="/api/tags":
            if mode != "Launch":
                status("Desktop model discovery")
            self.send({"models":[{"model":alias,"name":alias,"digest":rev}]})
        else:
            self.send({"error":"Unknown path"},404)
    def do_POST(self):
        if self.path not in ("/api/chat","/api/generate","/api/show") or self.headers.get("Origin"):
            return self.send({"error":"Unsupported request"},400)
        length = int(self.headers.get("Content-Length",0))
        if not 0<length<=16777216:
            return self.send({"error":"Invalid size"},413)
        streaming=False
        try:
            data=json.loads(self.rfile.read(length))
            if data.get("model")!=alias:
                return self.send({"error":"Select the demo model"},400)
            if self.path=="/api/show":
                return self.send({"capabilities":["completion","vision"],"model_info":{"general.architecture":"qwen35"}})
            def record(text,done=False):
                entry = dict(model=alias,done=done,created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
                if self.path=="/api/chat":
                    entry["message"]={"role":"assistant","content":text}
                else:
                    entry["response"]=text
                return entry
            streaming=data.get("stream",True)
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type","application/x-ndjson")
                self.end_headers()
            def write(obj):
                self.wfile.write(json.dumps(obj).encode()+b"\n")
                self.wfile.flush()
            text,n,k=complete(data,(lambda s:write(record(s))) if streaming else None)
            last=record("" if streaming else text,True)
            last.update(prompt_eval_count=n,eval_count=k,done_reason="stop")
            if streaming:
                write(last)
            else:
                self.send(last)
        except (BrokenPipeError,ConnectionResetError):
            return
        except Exception as err:
            error={"error":"Qwen inference failed: "+type(err).__name__}
            if mode!="Launch":
                import traceback
                traceback.print_exc()
            if streaming:
                write(error)
            else:
                self.send(error,500)

processor,model=prepare()
with HTTPServer(("127.0.0.1",0), Handler) as server:
    status("READY "+str(server.server_port))
    server.serve_forever()
'''
    import re
    diagnostics = tempfile.TemporaryFile()
    server = subprocess.Popen([str(py),"-u","-c",child_source,str(cache),mode,hf_rev,model],env=cfg,cwd=base,
        stdin=subprocess.DEVNULL,stdout=diagnostics,stderr=subprocess.STDOUT)
    def diagnose():
        if mode=="Launch":
            return
        data=os.pread(diagnostics.fileno(),6000,max(0,os.fstat(diagnostics.fileno()).st_size-6000))
        for line in data.decode(errors="replace").splitlines()[-12:]:
            if line.strip() and not line.startswith(("KATE ","Loading weights")):
                ctx.log(re.sub(r"https?://\S+","[url]",line.replace(str(Path.home()),"~"))[:300])
    try:
        start=time.monotonic()
        sent=set()
        while True:
            output=os.pread(diagnostics.fileno(),65536,max(0,os.fstat(diagnostics.fileno()).st_size-65536)).decode(errors="replace")
            for line in output.splitlines():
                if line.startswith("KATE ") and line not in sent and not line.startswith("KATE READY"):
                    sent.add(line)
                    ctx.log(line[5:120])
                    ctx.progress(min(25,12+3*len(sent)), "Preparing Qwen")
                    show(line[5:120], min(25,12+3*len(sent)))
            m=re.search(r"^KATE READY (\d+)$",output,re.M)
            if m:
                host="http://127.0.0.1:"+m.group(1)
                break
            if server.poll() is not None or time.monotonic()-start>4200:
                raise RuntimeError("Hugging Face worker model failed to load. See the run log.")
            time.sleep(1)
        # Only the legacy desktop client uses these environment variable names.
        env.update(OLLAMA_HOST=host, OLLAMA_BASE_URL=host, PMM_MODEL=model,
                   NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def api(route,payload=None,timeout=300):
            req = urllib.request.Request(host+route, None if payload is None else json.dumps(payload).encode(),
                                         {"Content-Type":"application/json"})
            with local.open(req,timeout=timeout) as response:
                return json.load(response)
        if api("/api/tags")["models"][0]["digest"]!=hf_rev:
            raise RuntimeError("Worker model revision mismatch")
        show("Hugging Face Qwen ready on CUDA",26,model=True)
        ctx.log("Hugging Face Qwen loaded on CUDA (NF4)")
        if mode in ("Install","Verify"):
            result = api("/api/chat",{"model":model,"stream":False,
                "messages":[{"role":"user","content":"Reply with only the word hello."}],
                "options":{"temperature":0,"num_predict":16}})
            if "hello" not in result["message"]["content"].lower():
                raise RuntimeError("Qwen text check failed")
            show("Qwen text generation passed",28,text=True)
            ctx.log("Qwen text generation passed")
            prompt={"model":model,"stream":True,"messages":[{"role":"user","content":"Reply with only the word blue."}],
                    "options":{"temperature":0,"num_predict":16}}
            req=urllib.request.Request(host+"/api/chat", json.dumps(prompt).encode(), {"Content-Type":"application/json"})
            with local.open(req,timeout=180) as response:
                parts=[json.loads(line) for line in response if line.strip()]
            if not parts or not parts[-1].get("done") or "blue" not in "".join(
                    p.get("message",{}).get("content","") for p in parts[:-1]).lower():
                raise RuntimeError("Qwen streaming check failed")
            ctx.log("Qwen streamed text passed")
        if mode == "Install":
            ctx.progress(30,"Installing KATE")
            # Emit only known stage names. Never forward command output or environment.
            stages = {"+ git submodule": "Fetch pinned FLOAT submodule",
                      "+ uv python": "Prepare Python",
                      "+ uv sync": "Sync locked Python packages",
                      "+ .venv/bin/python -m scripts.install_assets": "Download and verify KATE assets",
                      "+ .venv/bin/python -m scripts.install_whistle_engine": "Install speech engine",
                      "+ .venv/bin/python -m scripts.doctor": "Check CUDA, assets and worker model"}
            with tempfile.TemporaryFile() as trace:
                proc = subprocess.Popen(["bash","-x","setup.sh","--pmm"],cwd=app,env=env,
                    stdin=subprocess.DEVNULL,stdout=trace,stderr=subprocess.STDOUT)
                offset = 0
                stage = "Setup"
                count = 0
                start = time.monotonic()
                while True:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-start > 5400:
                            proc.kill()
                            proc.wait()
                            raise RuntimeError(stage + " timed out")
                    chunk = os.pread(trace.fileno(), 1048576, offset)
                    offset += len(chunk)
                    for line in chunk.decode(errors="replace").splitlines():
                        for prefix, label in stages.items():
                            if line.startswith(prefix) and label != stage:
                                stage = label
                                show(stage, 35)
                                ctx.log(stage)
                        if line.startswith("Downloading ") and stage == "Download and verify KATE assets":
                            count += 1
                            ctx.log("Fetching asset " + str(count))
                    if proc.returncode is not None:
                        break
                if proc.returncode:
                    import re
                    errors = os.pread(trace.fileno(), 4096, max(0,offset-4096)).decode(errors="replace")
                    for msg in errors.splitlines()[-4:]:
                        if msg.startswith(("Kate setup check failed.", "Kate asset installation failed.", "error:", "ModuleNotFoundError:", "ImportError:", "RuntimeError:", "ValueError:", "OSError:", "PermissionError:", "sounddevice.PortAudioError:")):
                            ctx.log(re.sub(r"https?://\S+", "[url]", msg.replace(str(Path.home()), "~"))[:300])
                    raise RuntimeError(stage + " failed, exit " + str(proc.returncode))
            show("Setting up GNM",70,runtime=True)
            ctx.progress(70,"Preparing vision")
            if not vision.is_file():
                step("Create separate GNM Python 3.12", ["uv","venv","--python","3.12",".venv-gnm"])
            step("Install pinned Google GNM and OpenCV", [
                "uv","pip","install","--python",str(vision),
                "google-gnm[predict] @ git+https://github.com/google/GNM.git@69a73d4e70c0daacdb2af9e71cc8e52260868781",
                "opencv-python==4.12.0.88"])
        else:
            step("Verify local model, CUDA and assets",[".venv/bin/python","-m","scripts.doctor"],seconds=300)
        if mode != "Launch" and os.pread(diagnostics.fileno(),65536,max(0,os.fstat(diagnostics.fileno()).st_size-65536)).count(b"KATE Desktop model discovery") >= 2:
            ctx.log("KATE doctor reached the in-job model")
        show("Runtime checks complete",80,runtime=True)
        if not vision.is_file():
            raise RuntimeError("Missing GNM vision environment. Run Install to repair.")
        if mode in ("Install", "Verify"):
            show("Testing GNM on the bundled portrait",85)
            ctx.progress(85,"Checking GNM")
            ctx.log("Test GNM v4 on bundled portrait only")
            test = subprocess.run([str(vision), "app/vision/gnm_worker.py", "--image", "assets/portrait.png"],
                                  env=env, cwd=app, stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=600)
            if test.returncode:
                raise RuntimeError("GNM image test failed. Check GNM downloads and Python dependencies.")
            result = next((json.loads(line[9:]) for line in reversed(test.stdout.splitlines()) if line.startswith("GNM_JSON:")), {})
            if result.get("status") != "ok" or result.get("present") is not True:
                raise RuntimeError("GNM could not detect the bundled face.")
            ctx.log("GNM portrait inference passed")
            show("Testing Qwen with the bundled portrait",95,gnm=True)
            ctx.progress(95,"Checking Qwen")
            ctx.log("Checking Qwen vision with bundled portrait only")
            import base64
            answer = api("/api/chat", {"model": model, "stream": False, "think": False,
                "messages": [{"role":"user","content":"Is the main subject a person, a car or a tree? Answer with one word.",
                    "images":[base64.b64encode((app/"assets/portrait.png").read_bytes()).decode()]}],
                "options":{"num_ctx":2048,"num_predict":16},"keep_alive":0}, 300)
            if "person" not in answer.get("message",{}).get("content","").lower():
                raise RuntimeError("Qwen did not identify the person in the portrait.")
            show("Qwen portrait request passed",98,qwen=True)
            ctx.log("Qwen portrait request passed")
            if mode == "Install":
                (app / ".ready-hf-851bf6e8").touch()
        if mode == "Launch":
            step("Starting KATE with mic and camera. Close the window to finish.",["bash","launch-pmm.sh"],seconds=None)
        ctx.progress(100,"Finished")
        return {"action":mode,"completed":True,"revision":rev,"model_revision":hf_rev}
    except Exception:
        diagnose()
        raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()