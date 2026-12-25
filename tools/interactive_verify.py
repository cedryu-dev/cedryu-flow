#!/usr/bin/env python3
import http.server, json, os, re, struct, subprocess, urllib.parse, webbrowser, zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(REPO, "target", "release", "cedryu-bench")
EVAL = os.path.join(REPO, "tools", "eval_interp.py")
OUT = "/tmp/cedryu_interactive"
os.makedirs(OUT, exist_ok=True)

SCENES = {
    "realsim_2f_1080p": (1280, 720, 1920, 1080, ["--input-f0", "tests/real_sim/f0.ppm", "--input-f1", "tests/real_sim/f1.ppm"], "tests/real_sim/gt05.ppm", "tests/real_sim/f0.ppm", "tests/real_sim/f1.ppm"),
    "realsim_5f_1080p": (1280, 720, 1920, 1080, ["--input-seq", "tests/real_sim/m3.ppm,tests/real_sim/m2.ppm,tests/real_sim/m1.ppm,tests/real_sim/f0.ppm,tests/real_sim/f1.ppm"], "tests/real_sim/gt05.ppm", "tests/real_sim/f0.ppm", "tests/real_sim/f1.ppm"),
    "realsim_2f_720p":  (1280, 720, 1280, 720,  ["--input-f0", "tests/real_sim/f0.ppm", "--input-f1", "tests/real_sim/f1.ppm"], "tests/real_sim/gt05_720p.ppm", "tests/real_sim/f0.ppm", "tests/real_sim/f1.ppm"),
    "realsim_5f_720p":  (1280, 720, 1280, 720,  ["--input-seq", "tests/real_sim/m3.ppm,tests/real_sim/m2.ppm,tests/real_sim/m1.ppm,tests/real_sim/f0.ppm,tests/real_sim/f1.ppm"], "tests/real_sim/gt05_720p.ppm", "tests/real_sim/f0.ppm", "tests/real_sim/f1.ppm"),
    "stress_2f_1080p":  (1280, 720, 1920, 1080, ["--input-f0", "tests/stress/stress_f0.ppm", "--input-f1", "tests/stress/stress_f1.ppm"], "tests/stress/stress_gt05.ppm", "tests/stress/stress_f0.ppm", "tests/stress/stress_f1.ppm"),
    "stress_5f_1080p":  (1280, 720, 1920, 1080, ["--input-seq", "tests/stress/stress_m3.ppm,tests/stress/stress_m2.ppm,tests/stress/stress_m1.ppm,tests/stress/stress_f0.ppm,tests/stress/stress_f1.ppm"], "tests/stress/stress_gt05.ppm", "tests/stress/stress_f0.ppm", "tests/stress/stress_f1.ppm"),
}

def ppm_to_png_bytes(path):
    with open(path, "rb") as f:
        toks = []
        while len(toks) < 4:
            ln = f.readline().split(b"#", 1)[0].strip()
            if ln: toks.extend(ln.split())
        w, h = int(toks[1]), int(toks[2])
        raw = f.read(w * h * 3)
    stride = w * 3
    scan = b"".join(b"\x00" + raw[y*stride:(y+1)*stride] for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(scan, 1)) + chunk(b"IEND", b"")

def find_intel_icd():
    for p in ("/usr/share/vulkan/icd.d/intel_icd.json", "/etc/vulkan/icd.d/intel_icd.json"):
        if os.path.exists(p): return p
    return None

def run_test(params):
    scene = params.get("scene", ["realsim_5f_1080p"])[0]
    gpu = params.get("gpu", ["auto"])[0]
    prof = params.get("profile", ["auto"])[0]
    fs = params.get("flow_scale", ["0.50"])[0]
    sharp = params.get("sharpness", ["0.15"])[0]
    view = params.get("view", ["interp"])[0]
    sw, sh, dw, dh, inargs, gt, f0, f1 = SCENES[scene]

    env = os.environ.copy()
    if gpu == "intel":
        icd = find_intel_icd()
        if icd: env["VK_DRIVER_FILES"] = env["VK_ICD_FILENAMES"] = icd
    elif gpu == "nvidia":
        for p in ("/usr/share/vulkan/icd.d/nvidia_icd.json", "/etc/vulkan/icd.d/nvidia_icd.json"):
            if os.path.exists(p): env["VK_DRIVER_FILES"] = env["VK_ICD_FILENAMES"] = p; break

    out_ppm = os.path.join(OUT, "out.ppm")
    rep_ppm = os.path.join(OUT, "rep.ppm")
    cmd = [BENCH, "--profile", prof, "--width", str(sw), "--height", str(sh),
           "--dst-width", str(dw), "--dst-height", str(dh),
           "--flow-scale", fs, "--sharpness", sharp, "--no-osd", "--dump-ppm", "--out-ppm", out_ppm] + inargs
    if view == "debug_flow": cmd.append("--debug-flow")
    elif view == "debug_hud": cmd.append("--debug-hud")

    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": r.stderr or r.stdout}

    info = {}
    for k, pat in [
        ("ready", r"(\[cedryuflow\] Ready.*)"),
        ("new_ms", r"New Frame.*?:\s*([0-9.]+)\s*ms"),
        ("interp_ms", r"VBlank Interp.*?:\s*([0-9.]+)\s*ms"),
        ("avg_ms", r"2x Avg GPU Cost / Out\s*:\s*([0-9.]+)\s*ms.*?\(([^)]+)\)"),
    ]:
        m = re.search(pat, r.stdout)
        if m: info[k] = " | ".join(m.groups())

    metrics = {}
    if view == "interp":
        ev = subprocess.run(["python3", EVAL, "--gt", gt, "--interp", out_ppm, "--f0", f0, "--f1", f1, "--report", rep_ppm],
                            cwd=REPO, capture_output=True, text=True)
        for k, pat in [
            ("psnr", r"全畫面 PSNR\s*:\s*([0-9.]+)"),
            ("edge_psnr", r"動態邊緣 PSNR\s*:\s*([0-9.]+)"),
            ("edge_ssim", r"動態邊緣 SSIM\s*:\s*([0-9.]+)"),
            ("hud_mae", r"靜態 HUD MAE\s*:\s*([0-9.]+)"),
            ("sharp_ratio", r"高頻銳度保留率\s*:\s*([0-9.]+)"),
            ("hotspot", r"最差熱點中心:\s*([0-9,]+)"),
        ]:
            m = re.search(pat, ev.stdout)
            if m: metrics[k] = m.group(1)

    with open(os.path.join(OUT, "left.png"), "wb") as f:
        f.write(ppm_to_png_bytes(os.path.join(REPO, gt)))
    with open(os.path.join(OUT, "right.png"), "wb") as f:
        f.write(ppm_to_png_bytes(out_ppm))
    if view == "interp" and os.path.exists(rep_ppm):
        with open(os.path.join(OUT, "rep.png"), "wb") as f:
            f.write(ppm_to_png_bytes(rep_ppm))
    return {"info": info, "metrics": metrics, "ts": os.path.getmtime(out_ppm)}

HTML = r"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>Cedryu-Flow 互動驗收台</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#0f1117;color:#e6e8ef;display:flex;height:100vh}
#side{width:300px;background:#161922;padding:16px;box-sizing:border-box;overflow:auto;border-right:1px solid #262b38}
#main{flex:1;display:flex;flex-direction:column;padding:16px;gap:12px;overflow:auto}
label{display:block;font-size:12px;color:#9aa3b2;margin:10px 0 4px}
select,input[type=range],button{width:100%;box-sizing:border-box}
select,button{background:#222736;color:#e6e8ef;border:1px solid #32394e;border-radius:6px;padding:7px}
button{background:#3b82f6;border:none;font-weight:600;cursor:pointer;margin-top:12px}
button:hover{background:#2563eb}
.val{float:right;color:#60a5fa}
.stats{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}
.card{background:#161922;border:1px solid #262b38;border-radius:8px;padding:8px 10px;font-size:12px}
.card b{display:block;font-size:16px;color:#60a5fa;margin-top:2px}
#stage{position:relative;flex:1;min-height:420px;background:#090b10;border:1px solid #262b38;border-radius:8px;overflow:hidden;user-select:none;cursor:ew-resize}
#stage img{position:absolute;top:0;left:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#clip{position:absolute;inset:0;overflow:hidden}
#line{position:absolute;top:0;bottom:0;width:2px;background:#3b82f6;left:50%;pointer-events:none}
.tag{position:absolute;top:8px;background:rgba(0,0,0,.65);padding:3px 8px;border-radius:4px;font-size:12px}
#msg{font-size:12px;color:#9aa3b2;word-break:break-all}
</style></head><body>
<div id="side">
  <h3 style="margin:0 0 8px">Cedryu-Flow 互動驗收台</h3>
  <label>顯卡裝置 (ICD)</label>
  <select id="gpu"><option value="auto">自動 (預設 dGPU)</option><option value="nvidia">NVIDIA (MX330)</option><option value="intel">Intel (Iris Xe)</option></select>
  <label>加速器檔位 (Profile)</label>
  <select id="profile"><option value="auto">auto</option><option value="nvidia">nvidia</option><option value="amd">amd</option><option value="intel">intel</option><option value="universal">universal</option></select>
  <label>測試場景</label>
  <select id="scene">
    <option value="realsim_5f_1080p">realsim_5f (720p→1080p)</option>
    <option value="realsim_2f_1080p">realsim_2f (720p→1080p)</option>
    <option value="realsim_5f_720p">realsim_5f (原生 720p)</option>
    <option value="realsim_2f_720p">realsim_2f (原生 720p)</option>
    <option value="stress_5f_1080p">stress_5f (高速壓力)</option>
    <option value="stress_2f_1080p">stress_2f (高速壓力)</option>
  </select>
  <label>檢視模式</label>
  <select id="view"><option value="interp">滑桿對比：GT vs 插幀成品</option><option value="report">四宮格誤差熱力圖</option><option value="debug_flow">光流向量圖 (--debug-flow)</option><option value="debug_hud">HUD 遮罩圖 (--debug-hud)</option></select>
  <label>FlowScale <span class="val" id="fs_v">0.50</span></label>
  <input id="fs" type="range" min="0.25" max="0.65" step="0.05" value="0.50" oninput="fs_v.textContent=this.value">
  <label>Sharpness <span class="val" id="sh_v">0.30</span></label>
  <input id="sh" type="range" min="0.00" max="0.60" step="0.05" value="0.30" oninput="sh_v.textContent=this.value">
  <button id="run" onclick="go()">執行實機驗收</button>
  <p id="msg">按下「執行實機驗收」開始…</p>
</div>
<div id="main">
  <div class="stats">
    <div class="card">平均耗時<b><span id="s_avg">-</span></b></div>
    <div class="card">全畫面 PSNR<b><span id="s_psnr">-</span></b></div>
    <div class="card">邊緣 PSNR<b><span id="s_ep">-</span></b></div>
    <div class="card">邊緣 SSIM<b><span id="s_ss">-</span></b></div>
    <div class="card">銳度保留率<b><span id="s_sr">-</span></b></div>
    <div class="card">HUD MAE<b><span id="s_hud">-</span></b></div>
  </div>
  <div id="stage">
    <img id="imgR"><div id="clip"><img id="imgL"></div><div id="line"></div>
    <div class="tag" style="left:8px" id="tagL">GT 原圖</div>
    <div class="tag" style="right:8px" id="tagR">Cedryu-Flow</div>
  </div>
</div>
<script>
const stage=document.getElementById('stage'),clip=document.getElementById('clip'),line=document.getElementById('line');
let drag=false;
function setSplit(x){const r=stage.getBoundingClientRect();const p=Math.max(0,Math.min(100,(x-r.left)/r.width*100));clip.style.clipPath=`inset(0 ${100-p}% 0 0)`;line.style.left=p+'%';}
stage.onmousedown=e=>{drag=true;setSplit(e.clientX)};window.onmouseup=()=>drag=false;window.onmousemove=e=>{if(drag)setSplit(e.clientX)};
clip.style.clipPath='inset(0 50% 0 0)';
async function go(){
  const btn=document.getElementById('run');btn.disabled=true;btn.textContent='執行中…';
  const v=document.getElementById('view').value;
  const q=new URLSearchParams({gpu:gpu.value,profile:profile.value,scene:scene.value,flow_scale:fs.value,sharpness:sh.value,view:v==='report'?'interp':v});
  const res=await (await fetch('/api/run?'+q)).json();
  btn.disabled=false;btn.textContent='執行實機驗收';
  if(res.error){msg.textContent='錯誤：'+res.error;return;}
  msg.textContent=(res.info.ready||'') + (res.metrics.hotspot?' | 最差熱點: '+res.metrics.hotspot:'');
  s_avg.textContent=res.info.avg_ms?res.info.avg_ms.replace('Max Engine Throughput: ',''):'-';
  s_psnr.textContent=res.metrics.psnr?res.metrics.psnr+' dB':'-';
  s_ep.textContent=res.metrics.edge_psnr?res.metrics.edge_psnr+' dB':'-';
  s_ss.textContent=res.metrics.edge_ssim||'-';
  s_sr.textContent=res.metrics.sharp_ratio?res.metrics.sharp_ratio+'x':'-';
  s_hud.textContent=res.metrics.hud_mae||'-';
  const t='?t='+res.ts;
  if(v==='report'){imgL.src='/img/rep.png'+t;imgR.src='/img/rep.png'+t;tagL.textContent='四宮格報告';tagR.textContent='誤差熱力圖';}
  else{imgL.src='/img/left.png'+t;imgR.src='/img/right.png'+t;tagL.textContent='GT 原圖';tagR.textContent=v==='interp'?'Cedryu-Flow':v;}
}
go();
</script></body></html>"""

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            b = HTML.encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path == "/api/run":
            data = json.dumps(run_test(urllib.parse.parse_qs(u.query))).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        elif u.path.startswith("/img/"):
            p = os.path.join(OUT, os.path.basename(u.path))
            if not os.path.exists(p): self.send_error(404); return
            b = open(p, "rb").read()
            self.send_response(200); self.send_header("Content-Type", "image/png"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        else: self.send_error(404)

if __name__ == "__main__":
    port = 8765
    print(f"啟動互動驗收台：http://127.0.0.1:{port}  (按 Ctrl+C 結束)")
    webbrowser.open(f"http://127.0.0.1:{port}")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
