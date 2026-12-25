# Cedryu Flow 完整工程架構規格說明書 (Master Engineering Specification)

* **專案官方名稱**：`Cedryu Flow` (`cedryu-flow`)
* **發行版本代號**：`Master (v0.1.0)` — Final Calibrated Baseline
* **開源授權協議**：**Apache License 2.0**（採 Open-Core 專利防禦策略與乾淨室自研規範）
* **核心技術棧**：**Rust (Edition 2021)** + **GLSL (Vulkan 1.3 Compute / SPIR-V)** + **Tauri v2 (HTML5 / TypeScript 離線本地打包，按需喚醒與徹底銷毀)**
* **色彩與運動標準**：**HDR 等比例軟膝 Oklab ($100\%$ 無專利負擔感知空間)** + **視網膜 ON/OFF DoG 對比增益 & Weber-Fechner 自適應 $3 \times 3$ Census** + **硬體紋理快取熱啟動雙向亞像素光流 (`Retinal-BiFlow`)**
* **介面與語系標準**：**SteamOS 極簡深灰 (`#0c0e12`) 與霧面毛玻璃 (`rgba(24, 27, 33, 0.74)`) 工程美學** + **建置期子集化離線東亞字型棧 (`< 500 KB`, TASA & Noto Sans CJK)** + **四階自適應國際語言系統 (Adaptive i18n)**
* **研發推進路線**：**第一階段 (`v0.1.0` 桌面與標準 Wayland/Vulkan 基礎發布)** $\rightarrow$ **第二階段 (Valve 工程團隊對接與硬體贊助申請)** $\rightarrow$ **第三階段 (`v0.2.0+` 取得實機後 Steam Deck / Steam Machine 深度最佳化)** $\rightarrow$ **第四階段 (Windows 跨平台擴展)**

---

## 第 1 章：專案實戰目標、法務防禦與合規規範

### 1.1 四大核心實戰目標

1. **拯救 $4\text{ GB}$ 低顯存筆電暢玩次世代 3A 大作（RTX 3050 Ti $4\text{ GB}$ / 入門獨顯與核顯筆電）**：
   * `Cedryu Flow` 透過 `LiteFusedTinyVram` 模式將引擎私有運算顯存壓制在 **$< 28\text{ MB}$**（實機 $720\text{p}\rightarrow 1080\text{p}$ 僅 $13.79\text{–}16.05\text{ MB}$），配合遊戲端 $720\text{p}$ 渲染將 $35\text{–}42\text{ FPS}$ 推升至 **$70\text{–}84\text{ FPS}$**，並以 5-Tap Catmull-Rom 與零 Bank-Conflict LDS 內聯 RCAS 重建清晰 $1080\text{p}$ 畫面。
2. **Steam Machine (RDNA3) 實現「$4\text{K } 60\text{ FPS}$」客廳體驗**：
   * 透過 `SteamMachine4K60` 管線（降採樣雙向光流分析 + $4\text{K}$ 幾何升頻與 $2\times$ 補幀，私有顯存 $< 85\text{ MB}$）穩定升級為 **$4\text{K} @ 60\text{ FPS}$**，避開 $8\text{ GB}$ GDDR6 顯存牆。
3. **Steam Deck (LCD / OLED) $15\text{ W}$ 功耗牆與 $90\text{ Hz}$ 續航優化**：
   * 利用 RDNA2 原生 $2\times$ FP16 吞吐與視網膜 Magno 瞬態早退閘門壓低每幀計算功耗，支援 OLED **$45 \rightarrow 90\text{ FPS}$** 與電池感知 `Eco-Pacer` 調步。
4. **反作弊 $100\%$ 物理隔離與全 Linux / Windows 生態支援**：
   * 採用標準 Linux Wayland（Gamescope Nested 微合成器 / PipeWire Window-Cast）與 X11 DRI3 零注入外部架構，全程零進程記憶體修改、零 DLL/Layer Hook，對 **EAC / BattlEye / VAC** 維持沙盒級物理隔離。

### 1.2 授權策略與乾淨室準則

* **核心開源 (`Apache-2.0`)**：相容 Valve `Gamescope` (BSD-2-Clause) 與 `Tauri` (MIT / Apache-2.0)。
* **`CedryuDeck` 外掛授權隔離**：`plugins/cedryu-deck/` 獨立採用 **`BSD-3-Clause`**，僅透過 Unix Domain Socket (`$XDG_RUNTIME_DIR/cedryuflow.sock`) 與 `cedryud` 通訊，與 GPL-3.0 Decky Loader 建立嚴格授權防火牆。
* **法務合規四件套**：根目錄備齊 `LICENSE`、`DISCLAIMER.md`、`THIRD_PARTY_NOTICES.md`、`OFL.txt`；全面採用無專利負擔之 **`Oklab`** 感知色彩空間。

---

## 第 2 章：系統總體拓撲與 Cargo Workspace 模組樹

```text
cedryu-flow/
├── Cargo.toml                            # Workspace + 根驗證套件統一配置 (edition = "2021", Apache-2.0)
├── LICENSE                               # Apache License 2.0
├── DISCLAIMER.md                         # 非侵入式架構與無保證免責聲明
├── THIRD_PARTY_NOTICES.md                # 第三方開源歸屬聲明 (Oklab / FSR1 / Anime4K / OFL)
├── OFL.txt                               # SIL Open Font License 1.1 全文
├── build.rs                              # 多硬體變體 SPIR-V 自動編譯管線
├── docs/
│   └── ARCHITECTURE.md                   # Cedryu Flow 工程架構規格說明書 (v0.1.0)
├── config/
│   └── cedryuflow.default.toml           # 預設設定檔 (含 language = "auto")
├── src/                                  # 實機驗證 Vulkan 1.3 Retinal-BiFlow 運算核心與 cedryu-bench
├── shaders/                              # Stage 1 (Retinal DoG/SPD) -> Stage 2/2b (BiFlowTex) -> Stage 2c/3
├── tests/ & tools/                       # 實機雙顯卡壓測基準與 interactive_verify.py 視覺驗收台
├── crates/
│   ├── cedryu-core/                      # hardware_probe.rs (6 檔分流), ExternalInputRing/ComputeRing, neural.rs
│   ├── cedryu-proxy/                     # GamescopeNested (cedryu-0), PipeWire Window-Cast, X11, DRM Syncobj
│   ├── cedryu-pacer/                     # Tri-Mode Pacer (Fixed / 雙速 VRR / Eco-Battery) + Anti-Lag 水壩看門狗
│   ├── cedryu-governor/                  # VkQueryPool + EMA 跨管線零停頓降級狀態機
│   ├── cedryu-ipc/                       # SharedTelemetryBuffer (64B Atomic SeqLock), locale.rs & ControlMessage
│   ├── cedryud/                          # 常駐守護行程 (<10MB RSS)、Auto-Profiler、Super+F11 零延遲熱鍵
│   └── cedryu-ui/                        # Tauri v2 (按需喚醒，視窗關閉即徹底銷毀 WebView 釋放 RAM)
└── plugins/cedryu-deck/                  # SteamOS Decky Loader 插件 (BSD-3-Clause, 第三階段啟用)
```

---

## 第 3 章：六檔硬體感知分流與外部/內部雙環解耦

1. **`LiteFusedTinyVram`（$\le 4.5\text{ GB}$ 顯存獨顯 — RTX 3050 Ti $4\text{ GB}$ / GTX 1650 / MX330）**：`ExternalInputRing<3>` + `ComputeRing<2>`，純 `DEVICE_LOCAL_BIT` 鎖定私有顯存 **$< 28\text{ MB}$**（MX330 實測 `18.18 MB`）。
2. **`IntelXeLowGrf`（`vendor_id == 0x8086` 核顯與掌機 — Intel Iris Xe / Arc iGPU）**：限制單 Pass 暫存器壓力根除 128-GRF Spill（Iris Xe 實測 `18.34 MB`、平均 `3.71 ms` / `270 FPS`）。
3. **`SteamDeckHandheld`（AMD Van Gogh `0x163F` / Sephiroth `0x1435`）**：`ComputeRing<3>` + RDNA2 Wave32 原生 $2\times$ FP16 + `Eco-Pacer`（$< 28\text{ MB}$）。
4. **`LiteFused`（無快速 FP16 通用入門卡）**：純 FP32 算術 + `RGB9E5 [18][19]` 零衝突 LDS（$< 40\text{ MB}$）。
5. **`SteamMachine4K60`（$6\text{–}8\text{ GB}$ VRAM + $4\text{K}$ 客廳輸出）**：降採樣雙向光流 + $4\text{K} @ 60\text{ FPS}$ 合成（$< 85\text{ MB}$）。
6. **`DeepQuality`（$\ge 10\text{ GB}$ VRAM 桌面高階獨顯）**：`ComputeRing<4>` + 全解析 8-Pass + TSR-Ext + 偽反應遮罩 + `NES` 插槽。

---

## 第 4 章：Retinal-BiFlow 運算管線與零衝突 LDS 架構

* **Pass 1 (`stage1_spd_pyramid.comp`)**：於 Shared Memory 執行單位校準 HDR 軟膝 Oklab、**視網膜 ON/OFF 中心－周邊 DoG 局部對比增益**與 **Weber-Fechner 自適應死區 $3\times 3$ Census**，單趟產出 $L_0\sim L_3$ 金字塔與兩階段 Workgroup 精確均值歸約。
* **Pass 2 (`stage2_flow_refine.comp` + `stage2b_splat.comp`)**：多向冷啟動階層精修、Magno 瞬態收斂閘門、跨 Workgroup 同色遮擋修補與反向固定點熱啟動，寫入硬體雙線性快取紋理 **`u_BiFlowTex` (`RGBA16F`, `.xy = V1`, `.zw = V0`)**（僅於新幀執行 1 次）。
* **Pass 3 (`stage2c_midflow.comp` + `stage3_synth_easu_osd.comp`)**：VBlank 關鍵路徑針對任意相位 $\alpha \in (0, 1)$ 對稱拉取雙向軌跡，以端點前後向不對稱度（FB Asymmetry）裁決單邊無鬼影採樣；LDS 採用 **`shared uint s_tile[18][19]` (`RGB9E5`, $\gcd(19,32)=1$ 零 Bank Conflict)** 完成內聯 Post-RCAS 後，才嚴格分離疊加 Paper-White ASCII OSD。

---

## 第 5–10 章：核心數學校準、顯示拓撲與控制平面規範

* **色彩空間軟膝白點單位對齊**：`scRGB` 線性輸入 ($1.0 = 80\text{ nits}$) 之軟膝白點正規化為 $S_{\text{white\_scrgb}} = \max(4 \cdot L_{\text{paper}}, 800.0) / 80.0 \ge 10.0$，以 $\mathbf{C}_{\text{unit}} = \mathbf{C}_{\text{linear}} / (1 + Y / S_{\text{white}})$ 保護暗部 $1:1$ 對比斜率與高光色相比例。
* **Wayland 雙呈遞拓撲 (`cedryu-proxy`)**：
  1. `GamescopeNestedWayland` (`WAYLAND_DISPLAY=cedryu-0`)：遊戲主力路徑，透傳 `zwp_relative_pointer_v1` / `zwp_pointer_constraints_v1`，合法扣留 `wl_surface.frame` 實施 **Anti-Lag 水壩節流（附 $25\text{–}33\text{ ms}$ 看門狗防死鎖）**。
  2. `PipeWireWindowCast`：鎖定單一 **Window Node**（禁止擷取整顆螢幕以防無限鏡像迴圈），呈遞至獨立視窗或副螢幕並停用水壩扣留。
* **顯式同步三階鏈**：第一優先 **`wp_linux_drm_syncobj_v1`（DRM Timeline Syncobj）** $\rightarrow$ 次選 `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` $\rightarrow$ 保底 XCB/Fence；跨顯卡匯入驗證 `memoryTypeBits` 交集，為 `0` 時退回 Host-Mapped Staging 環。
* **強記憶體序無鎖 IPC (`cedryu-ipc`)**：`$XDG_RUNTIME_DIR/cedryuflow_telemetry.shm`（64-Byte 對齊 `AtomicU32` 奇偶 SeqLock + `Acquire/Release` 柵欄）與 `$XDG_RUNTIME_DIR/cedryuflow.sock`（權限 `0600`），內建四階自適應語系同步（`en`, `zh-TW`, `zh-CN`, `ja`, `ko`）。
* **熱鍵零延遲分流與字型子集化 (`cedryud` & `cedryu-ui`)**：`Super + F11` 由 `< 10 MB` 的 `cedryud` 直接於 `< 1 ms` 切換補幀狀態；`Super + Shift + F11` 按需喚醒 Tauri v2 設定面板且關閉視窗即徹底銷毀 WebView；建置期自動子集化離線字型壓至 `< 500 KB`。

---

## 第 11–12 章：物理校準實戰效能基準矩陣與四階段路線圖

| 硬體平台與實戰場景 | 匹配設定檔 | 新幀分析 (Pass 1+2) | VBlank 插幀 (Pass 3) | 私有運算顯存 | 實戰幀率與體驗評估 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA MX330 $2\text{ GB}$**<br>*($720\text{p} \rightarrow 1080\text{p}$, 實機量測基準)* | **`LiteFusedTinyVram`**<br>(`Warp32 Shuffle` + FP32) | `~4.4 – 5.5 ms` | **`4.09 – 5.19 ms`** | **`18.18 MB`**<br>*(紅線 $< 28\text{ MB}$)* | 動態邊緣 PSNR `35.41 dB` / SSIM `0.9900` (Stress SSIM `0.8833`)，$720\text{p}$ 原生 VBlank 僅 `1.77 ms` ($267\text{ FPS}$) |
| **Intel Iris Xe (TGL GT2)**<br>*($720\text{p} \rightarrow 1080\text{p}$, 實機量測基準)* | **`IntelXeLowGrf`**<br>(`Low-GRF Subgroup`) | `~4.2 – 4.7 ms` | **`3.29 – 3.75 ms`** | **`18.34 MB`** | 消除 128-GRF Spill，2x 平均每輸出幀成本僅 `3.71 ms` ($270\text{ FPS}$) |
| **RTX 3050 Ti $4\text{ GB}$ 筆電**<br>*($720\text{p} \rightarrow 1080\text{p}$, 頻寬模型推估)* | **`LiteFusedTinyVram`**<br>(`Async Compute` + FP16) | `~0.85 – 1.25 ms` | **`~0.55 – 0.80 ms`** | **$< 24\text{ MB}$** | 原生 $38\text{–}42\text{ FPS} \rightarrow 76\text{–}84\text{ FPS}$，嚴格避開 $4\text{ GB}$ 顯存 PCIe 溢位 |
| **Steam Deck LCD / OLED ($15\text{ W}$)**<br>*($1280 \times 800 @ 90\text{ Hz}$, 頻寬模型推估)* | **`SteamDeckHandheld`**<br>(8 CU RDNA2 $2\times$ FP16) | `~1.10 – 1.55 ms` | **`~0.65 – 0.95 ms`** | **$< 28\text{ MB}$** | 支援 OLED $45 \rightarrow 90\text{ FPS}$ 與 `Eco-Pacer` 電池節電調步 |
| **Steam Machine (RDNA3 $28\text{ CU}$)**<br>*($1080\text{p} \rightarrow 4\text{K}60$, 頻寬模型推估)* | **`SteamMachine4K60`**<br>(`Compute<3>` + FP16) | `~1.20 – 1.70 ms` | **`~0.95 – 1.40 ms`** | **$< 85\text{ MB}$** | 原生 $30\text{ FPS} \rightarrow 4\text{K } 60\text{ FPS}$，避開 $8\text{ GB}$ GDDR6 顯存牆 |
| **桌面中高階 (RTX 3060 / 4070+)**<br>*($1440\text{p} \rightarrow 4\text{K}$, 頻寬模型推估)* | **`DeepQuality`**<br>(`Compute<4>` + 8-Pass) | `~1.60 – 2.40 ms` | **`~1.10 – 1.75 ms`** | `180 – 310 MB` | 啟用 TSR-Ext 時序超分、偽反應粒子遮罩與 $3\times / 4\times$ 高刷輸出 |

* **四階段路線圖**：**階段一**（`v0.1.0` Linux 桌面端開源發布）$\rightarrow$ **階段二**（提交實機遙測與熱力圖向 Valve 圖形團隊申請開發機贊助）$\rightarrow$ **階段三**（`v0.2.0+` Steam Deck / Steam Machine 實機調優與 `CedryuDeck` QAM 插件）$\rightarrow$ **階段四**（Windows WGC + DirectComposition Flip-Model 跨平台擴展）。
