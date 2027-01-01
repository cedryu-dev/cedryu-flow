<!-- SPDX-License-Identifier: Apache-2.0 -->
# CNFG (Cedryu Neural Frame Generation) 架構與安全規格書

- **文件狀態**：Baseline（對齊 Workspace `v0.3.2`）
- **核心引擎代號**：`CNFG`（Cedryu Neural Frame Generation）
- **Gamescope 合成管線代號**：`ScopeFlow`
- **涵蓋模組**：`cedryu-core`、`cedryu-proxy`、`cedryu-pacer`、`cedryu-governor`、`cedryu-ipc`、`cedryud`、`shaders/deep/*`、`tools/micro_refiner_model.py`

---

## 1. 設計目標與核心定位

`CNFG` 旨在不修改遊戲原始碼、不依賴遊戲引擎內部 SDK（無原生 Motion Vector / Depth 輸入）的前提下，於 Linux（Gamescope / Wayland / X11）與 Windows 10/11 雙平台提供兼具**高頻邊緣細緻度**與**極低合成延遲**的補幀管線：

1. **預設反作弊相容邊界（Out-of-Process First）**：預設路徑採純行程外（Out-of-Process）作業系統授權擷取與獨立合成平面，不向目標遊戲注入 DLL / Vulkan Layer、不讀取遊戲行程記憶體、不掛載全域鍵盤或滑鼠輸入 Hook。
2. **微合成器級低延遲調步**：在 Linux 結合 Gamescope 的 VBlank 死線倒推非同步計算（Async Compute）與原生子圖層分離；在 Windows 對映至 `Windows.Graphics.Capture`（WGC）與 DirectComposition Flip-Model Multiplane Overlay（MPO）。
3. **純外部 RGB 遮擋解算與稀疏微精煉**：透過線上前後向光流發散度估計邊界歸屬，搭配離線遮擋蒸餾訓練之 `28.51 KiB` FP16 `Micro-Refiner`，並以 `vkCmdDispatchIndirect` 僅針對低信心遮擋磚塊派發推論，將單幀神經修補開銷控制在極低預算內。
4. **連續相位任意倍率（Adaptive FG）**：基於 `CedryuFrameInputs::alpha` 連續時間軸（`0.0..1.0`），動態對齊 120Hz / 144Hz / 240Hz 或 VRR 顯示器掃描週期，支援非整數倍幀率平滑補滿。

---

## 2. 雙層反作弊安全邊界與進程守護（Anti-Cheat Safety Boundary）

不同反作弊系統（如 Easy Anti-Cheat、BattlEye、Vanguard、RICOCHET 等）的啟發式規則會隨版本與遊戲設定而異；為避免觸發行程完整性或輸入攔截偵測，`CNFG` 在架構層將執行權限嚴格劃分為兩個隔離等級：

| 維度 | `Tier 0: Pure External`（純外部合成模式） | `Tier 1: Native / Layer`（原生管線模式） |
| :--- | :--- | :--- |
| **預設啟用狀態** | **全域預設（Default）** | **預設停用**（需顯式 CLI 旗標或 C-ABI 連結） |
| **行程邊界** | 獨立於遊戲行程之外（Out-of-Process） | 掛載於目標行程內（Vulkan Layer 或 `cedryu_flow.h`） |
| **畫面取得方式** | Linux: Gamescope / PipeWire DMA-BUF<br>Windows: Official WGC API (`ID3D11Texture2D`) | `vkQueuePresentKHR` Swapchain 攔截或宿主主動提交 `VkImage` |
| **記憶體與檔案接觸** | 不修改遊戲目錄、不附加 Process Handle、不讀取遊戲虛擬記憶體 | 僅限使用者顯式指定之單機遊戲、開源引擎或模擬器 |
| **輸入訊號偵測** | **純 GPU 粗層光流角速度估計**（不呼叫 OS 鍵鼠輸入 API） | 同左，或由宿主引擎透過 `CedryuFrameInputs` 主動傳遞 |
| **適用場景** | 含反作弊保護之多人連線遊戲、一般桌面視窗／無邊框遊戲 | RPCS3 / Ryujinx 等模擬器、無反作弊單機遊戲、原生整合開發 |

### 2.1 `Tier 0` 的三項硬性約束
1. **禁止行程內注入**：在 `Tier 0` 模式下，`cedryud` 與前端啟動器不得設定 `VK_INSTANCE_LAYERS`、`LD_PRELOAD`，亦不得於遊戲目錄寫入任何 Proxy DLL（如 `dxgi.dll`、`d3d12.dll`）。
2. **禁止全域輸入掛鉤**：不得使用 Windows `SetWindowsHookEx`、全域 `WM_INPUT` 註冊，或 Linux `/dev/input/event*` 攔截來偵測滑鼠甩動，統一改由第 4 節之純 GPU 視覺角速度估計取代。
3. **防自我擷取標記**：Windows 外部覆蓋視窗建立時必須套用 `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`（`0x11`，已定義於 `crates/cedryu-proxy/src/win32.rs`），確保 WGC 擷取迴圈只讀到乾淨的遊戲原始表面。

### 2.2 本地反作弊進程守護（Process Guard）
於 `cedryud` 與 `tools/cedryu-run` 實作啟動前與執行期輕量檢查（僅列舉系統公開行程名稱，不開啟目標行程記憶體控制代碼）：
- **偵測清單**：包含但不限於 `EasyAntiCheat`、`EasyAntiCheat_EOS`、`BEService`、`vgc`、`vgk`、`Randgrid`、`PnkBstrA`、`equ8_helper`。
- **強制降級策略**：當使用者嘗試以 `Tier 1`（Layer 模式）啟動，而 Process Guard 偵測到上述服務正在執行時，系統立即拒絕掛載 `cedryu_layer`，自動切回 `Tier 0: Pure External` 並於遙測 API 回報 `security_tier_fallback = true`。

---

## 3. Gamescope (`ScopeFlow`) 與 Win32 雙平台對映架構

`cedryu-core` 的 Vulkan Compute 管線與 SPIR-V 著色器在雙平台完全共用；平台差異收斂於 `crates/cedryu-proxy`、`cedryu-pacer` 與 `cedryu-ipc`。實際端到端延遲與硬體平面升格（MPO / Independent Flip）表現會依顯示卡驅動、全螢幕／無邊框視窗設定及多螢幕拓樸而有所差異：

| 架構環節 | Linux / SteamOS (`ScopeFlow` 路線) | Windows 10 / 11 (`Win32 MPO` 路線) |
| :--- | :--- | :--- |
| **零拷貝畫面擷取** | Gamescope `linux-dmabuf-v1` / PipeWire DMA-BUF FD | `Windows.Graphics.Capture` (WGC) 取得 `ID3D11Texture2D` |
| **跨 API 顯存匯入** | `VK_EXT_external_memory_dma_buf` + DRM Format Modifier | DXGI Shared NT Handle → `VK_KHR_external_memory_win32` |
| **跨佇列／跨設備同步** | `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` / `VK_KHR_timeline_semaphore` | D3D11/12 Shared Fence → `VK_KHR_external_semaphore_win32` |
| **UI 與系統疊加層隔離** | Wayland Subsurface 原生平面分離（Steam QAM / MangoHud 後置合成） | `WDA_EXCLUDEFROMCAPTURE` 穿透覆蓋視窗 + Pass 5 靜態 HUD 遮罩保護 |
| **硬體游標脫鉤** | Gamescope 獨立硬體游標平面（維持螢幕原生刷新率） | WGC 設定 `IsCursorCaptureEnabled = false`，交由系統硬體游標直接掃描 |
| **低延遲送顯路徑** | DRM/KMS Atomic Commit + Async Compute VBlank 死線倒推 | `WS_EX_NOREDIRECTIONBITMAP` + DirectComposition Flip-Model (`ALLOW_TEARING`) 爭取 Independent Flip / MPO |
| **高精度計時調步** | `clock_nanosleep` + `TriModePacer::pace_until` 自旋收尾 | `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (~0.5 ms) + `pace_until` 自旋收尾 |
| **跨行程遙測共享** | `/dev/shm` `mmap` 64-byte Cacheline Seqlock (`cedryu-ipc`) | `CreateFileMappingW` Named Shared Memory 64-byte Seqlock |

### 3.1 Linux `ScopeFlow` 管線設計（`crates/cedryu-proxy/src/gamescope.rs`）
1. **Deadline-Driven Async Compute**：利用獨立的 Vulkan Async Compute Queue 執行 `CNFG` Pass 0～Pass 8，透過 `VK_KHR_timeline_semaphore` 與 Gamescope 主合成迴圈同步，依據下一個 VBlank 時間戳倒推派發時機，減少傳統外部擷取多排一幀佇列的等待開銷。
2. **原生圖層隔離**：僅對遊戲主表面（Base Game Surface）執行光流與插值，SteamOS 快捷選單、通知與效能疊加層維持在合成器上層平面獨立混合，避免文字與選單受運動向量拉扯。

### 3.2 Windows `Win32 MPO` 管線設計（`crates/cedryu-proxy/src/win32.rs`）
1. **零 CPU 拷貝橋接**：WGC 擷取之 D3D11 紋理透過 `IDXGIResource1::CreateSharedHandle` 匯出 NT Handle，直接由 Vulkan `VkImportMemoryWin32HandleInfoKHR` 映射為 `VkImage`，全程駐留於 GPU VRAM。
2. **Flip-Model 穿透視窗**：建立具備 `WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOREDIRECTIONBITMAP` 屬性之無重導向表面視窗，綁定 DirectComposition 視覺樹與 `DXGI_SWAP_EFFECT_FLIP_DISCARD`、`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`。在符合硬體平面條件時可由 DWM 升格為 Multiplane Overlay（MPO）直接掃描輸出。

### 3.3 跨顯卡分流模式（Cross-GPU Offload：`dGPU -> iGPU`）
延續 `crates/cedryu-proxy/src/x11.rs` 的 `negotiate_optimus_transfer` 協商機制（Linear DMA-BUF / Shared NT Handle 與 `memoryTypeBits` 交集檢查），允許筆記型電腦或雙顯卡桌機將「遊戲渲染」留給主獨顯（dGPU），並將擷取表面交由閒置內顯或副卡（iGPU / Secondary GPU）執行 `CNFG` 後直接送顯，降低主顯卡功耗與算力競爭。

---

## 4. 純 GPU 甩槍感知動態相位與任意倍率（Flick-Aware Adaptive Phase）

為同時解決「外部補幀急轉視角時的黏手感（Hold Latency）」以及「任意螢幕刷新率平滑補幀」，`CNFG` 將金字塔粗層統計與 `TriModePacer` 結合：

### 4.1 零輸入 API 的純 GPU 視角角速度估計
1. **資料來源**：在 `shaders/deep/pass2_pyramid_down.comp` 與 `pass3_temporal_stats.comp` 計算最粗金字塔層級（Coarse Mip）的全畫面光流向量中位數 $\mathbf{v}_{\text{global}} = (\text{median}(u), \text{median}(v))$ 與幀間加速度 $\Delta \mathbf{v}_{\text{global}}$。
2. **優勢**：單次 Reduction 在 GPU 上通常僅需不到 `0.05 ms`，不接觸任何作業系統滑鼠／手把／陀螺儀 API，符合 `Tier 0` 反作弊邊界，且跨所有輸入裝置一致生效。

### 4.2 甩槍動態相位偏移（Flick-Aware Phase Shift）
設 `TriModePacer` 根據目前螢幕 VBlank 時間軸算出的目標插值相位為 $\alpha \in (0, 1)$：
- **一般視角移動（$|\mathbf{v}_{\text{global}}| \le \tau_{\text{low}}$）**：使用標準時間軸相位 $\alpha_{\text{eff}} = \alpha$，維持最均勻的幀間步進。
- **高速甩槍／急轉彎（$|\mathbf{v}_{\text{global}}| > \tau_{\text{low}}$）**：依平滑斜率函數 $\beta = \text{smoothstep}(\tau_{\text{low}}, \tau_{\text{high}}, |\mathbf{v}_{\text{global}}|)$，動態將有效取樣相位向最新實幀 $F_t$ 偏移（$\alpha_{\text{eff}} = \text{lerp}(\alpha, \min(1.0, \alpha + \Delta\alpha_{\max}), \beta)$），並同步收緊 `pass6_tsr_catmull_warp.comp` 的時域夾制盒（Temporal Neighborhood Clamp），優先確保畫面跟手度並抑制大幅度視角旋轉時的殘影。
- **場景切換保護（Scene-Cut Fallback）**：當 `pass3_temporal_stats.comp` 偵測到全域亮度／色度突變超過場景切換門檻時，直接退回最新實幀（$\alpha_{\text{eff}} = 1.0$），避免跨鏡頭混幀閃爍。

### 4.3 任意刷新率連續時間軸（Adaptive Frame Generation）
`cedryu-pacer` 追蹤最近實幀到達間隔 $T_{\text{game}}$ 與目標顯示器掃描週期 $T_{\text{display}}$（例如 `48 FPS -> 120Hz` 或 `55 FPS -> 144Hz` VRR）：
- 每個顯示器 VBlank 死線前，動態計算當前時間點相對於上一組實幀區間的正規化相位 $\alpha \in (0, 1)$，寫入 `CedryuFrameInputs::alpha` 觸發合成；不再受限於固定 `0.5` 的整數 `2x` 插值。

---

## 5. 離線遮擋蒸餾與稀疏磚塊微精煉（Occlusion Distillation & Sparse Micro-Refiner）

在 `Tier 0` 純 RGB 條件下，為抑制傳統 2D 光流常見的「人物輪廓半透明光暈（Haloing）」與「高頻紋理模糊」，`CNFG` 採用物理幾何線索與快取駐留微神經網路協同設計：

### 5.1 線上邊界歸屬光流與高低頻分離 Warp
1. **遮擋發散度與邊界歸屬（Boundary Ownership）**：
   - 於 `pass1_oklab_census.comp` 與 `pass4_bilateral_lk_flow.comp` 計算前後向光流一致性誤差與局部發散度（$\nabla \cdot \mathbf{V}$）：正發散區對應新露出的背景（Disocclusion，資訊主要存在於最新幀 $F_t$），收斂區對應被覆蓋背景（Occlusion，資訊主要存在於前一幀 $F_{t-1}$）。
   - 結合 `pass4b_median_depth_react.comp` 的色彩邊緣對齊估計偽深度前後景歸屬，在遮擋帶自動切換為單一乾淨幀全權重（`1.0`）取樣，減少前景與背景硬混產生的雙影。
2. **頻率分離重構（`pass6_tsr_catmull_warp.comp` + `pass8_post_rcas_osd.comp`）**：
   - 在感知均勻的 Oklab 空間將畫面拆為低頻基底與高頻細節殘差：低頻走抗閃爍運動補償，高頻走 4-Tap Catmull-Rom 亞像素重取樣與抗振鈴微銳化，保留草地、髮絲與遠景細線的顆粒感。

### 5.2 離線遮擋蒸餾訓練（`tools/micro_refiner_model.py`）
- **網路規格**：膨脹深度可分離卷積殘差網路（Dilated Depthwise-Separable Residual Network），固定為 **`14,596` 參數**，打包後 FP16 權重檔精確為 **`28.51 KiB`**（由 `crates/cedryu-core/src/neural.rs` 嚴格校驗，遠低於 `100 KB` 預算），可常駐於現代 GPU 的 L2 Cache 內以降低 VRAM 頻寬消耗。
- **遮擋加權損失函數（Occlusion-Weighted Loss）**：離線訓練階段使用乾淨實機連續影格（如 60 FPS 基準序列與合成遮擋三元組），預先標記真實遮擋邊界遮罩 $M_{\text{occ}}$ 與高頻梯度遮罩 $M_{\text{edge}}$：
  $$\mathcal{L} = \mathcal{L}_{\text{Charbonnier}}(\hat{I}, I_{\text{gt}}) + \lambda_{\text{occ}} \| M_{\text{occ}} \odot (\hat{I} - I_{\text{gt}}) \|_1 + \lambda_{\text{grad}} \| \nabla_{\text{Oklab}} \hat{I} - \nabla_{\text{Oklab}} I_{\text{gt}} \|_1$$
  透過離線蒸餾讓模型學會僅憑「Oklab Warp 初稿 ＋ 前後向光流殘差 ＋ 信心圖」修補遮擋裂縫，執行期無須讀取遊戲 Depth Buffer。

### 5.3 Tile-Gated `vkCmdDispatchIndirect` 稀疏派發（`pass7_micro_refiner.comp`）
一幀畫面中多數平坦背景或高信心平移區域無須動用神經網路：
1. **磚塊篩選（Tile Classification）**：以 `16×16` 像素為一個 Tile，在 `pass5_ui_preservation.comp` / `pass6_tsr_catmull_warp.comp` 統計該 Tile 內的最大遮擋殘差與最低光流信心值。
2. **間接派發（Indirect Dispatch）**：僅當 Tile 存在低信心遮擋帶或高頻邊緣殘差（且非純靜態 UI 區塊）時，透過 Atomic 計數器將該 Tile 座標寫入 `ActiveTileBuffer`，並由 Pass 7 以 `vkCmdDispatchIndirect` 精準派發 Workgroup。
3. **硬體加速與靜態 HUD 保護**：Pass 7 優先使用 Subgroup FP16（或於支援硬體上啟用 `VK_KHR_cooperative_matrix`），輸出殘差嚴格乘上 `(1.0 - hud_mask)`，確保準星、字幕與抬頭顯示器像素不受神經殘差擾動。

---

## 6. 遙測、OSD 標籤與分階段落地路線圖

### 6.1 遙測與 OSD 規範
- **`cedryud` HTTP API（`/api/capabilities` & `/api/telemetry`）**：
  - `features.cnfg`: `bool`（Pass 7 權重就緒且 `BackendCaps::neural_mode` 啟用時為 `true`）
  - `security_tier`: `"tier0_external"` | `"tier1_native"`
  - `active_tiles_ratio`: `f32`（Pass 7 稀疏派發磚塊佔全畫面比例，供評估算力節省幅度）
- **OSD 顯示格式**：
  - 標準神經微精煉模式：`CNFG 2X · {gpu_ms}ms`（自適應倍率時顯示 `CNFG {target_hz}Hz · {gpu_ms}ms`）
  - `LoadGovernor` 降檔至 Lite 管線時：`CNFG LITE · {gpu_ms}ms`

### 6.2 實作階段劃分（Phase 4B ～ Phase 6）
1. **Phase 4B（畫質與稀疏推論落地）**：擴充 `tools/micro_refiner_model.py` 遮擋加權訓練迴圈，使用實機影格產出首版 `28.51 KiB` FP16 權重檔；於 `engine.rs` 與 `shaders/deep/pass7_micro_refiner.comp` 接通 SSBO 綁定與 **Tile-Gated `vkCmdDispatchIndirect`**。
2. **Phase 5A（反作弊守護、甩槍相位與 Gamescope 深化）**：於 `cedryud` / `tools/cedryu-run` 實裝 `Tier 0` Process Guard；在 Pass 2/3 與 `cedryu-pacer` 接通純 GPU 甩槍相位偏移與連續 `alpha` 自適應刷新率調步，並更新 `CNFG` OSD／遙測欄位。
3. **Phase 5B（Windows `Tier 0` 完整後端）**：補完 `crates/cedryu-proxy/src/win32.rs`（WGC + Shared NT Handle + DirectComposition Flip-Model MPO）、Windows 高精度 Waitable Timer 調步器與 Named Shared Memory IPC。
4. **Phase 6（跨顯卡分流模式）**：打通 Linux DMA-BUF 與 Windows Shared NT Handle 的 `dGPU -> iGPU` 一鍵 `CNFG Offload Mode`。

---

## 7. v0.3.2 實作落地與多平台發布摘要

1. **真實 Vulkan Stage 3 離線殘差蒸餾（`tools/gen_aaa_stage3_dataset.py` + `cedryu-bench`）**：
   - 以免影片程序合成混搭實機貼圖之 80 組 `768×432` 3A 壓力三連圖（涵蓋 4–14 px 高速視差遮擋、1–3 px 細柵欄、反向半透明反光與靜態高對比 HUD），透過 `cedryu-bench --dump-ppm`（關閉 Pass 7）傾印真實 Vulkan Stage 3 輸出 `s3_*.ppm` 作為蒸餾基底。
   - `tools/micro_refiner_model.py` 升級 2 層 Coarse-to-Fine 金字塔光流特徵與 RGB 通道置換／曝光擾動，維持 `14,596` 參數（`29,192 bytes` / `28.51 KiB` FP16 SSBO），於真實 Stage 3 殘差基準上取得遮擋區 **`+0.35 dB`** PSNR 增益。
2. **零環境變數權重載入鏈（`crates/cedryu-core/src/neural.rs`）**：
   - 搜尋順序：`CEDRYU_REFINER_WEIGHTS` 外部覆寫 → 工作目錄 `assets/weights/micro_refiner_fp16.bin` → `/usr/share/cedryu-flow/weights/` → `/usr/local/share/cedryu-flow/weights/` → `~/.local/share/cedryu-flow/weights/` → 編譯期 `include_bytes!` 內嵌權重回退。
3. **Cross-GPU Offload 自動解鎖（`select_neural_mode_with_offload`）**：
   - 當 `CEDRYU_CROSS_GPU_OFFLOAD=1` 且副卡具備原生快速 FP16 與 `>= 512 MB` 可用外部顯存時，自動啟用 `SubgroupFp16Fallback`（或 `CooperativeMatrixKhr`）並將 `IntelXeLowGrf` 等級之私有顯存上限由 `20 MB` 放寬至 `48 MB`（720p 實測佔用 `25.59 MB`）；單卡低顯存機型維持預設 `DisabledZeroCost`。
4. **多架構／多發行版雲端產物（`.github/workflows/release.yml`）**：
   - 基於 Ubuntu 24.04（`glibc 2.39+`）與容器封裝產出 `x86_64` / `aarch64` `.tar.gz`、`amd64` / `arm64` `.deb`、Arch `x86_64.pkg.tar.zst`、Fedora / Bazzite `x86_64` & `aarch64` `.rpm` 與統一 `SHA256SUMS.txt`。
