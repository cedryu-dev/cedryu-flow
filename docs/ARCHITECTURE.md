# Cedryu Flow 工程架構規格說明書（Master Baseline v0.2.1 + v0.3.2 演進補遺）

> **版本提示**：第 1–9 章保留 `v0.2.1` 主幹架構基準；`v0.3.2` 新增之真實 Vulkan Stage 3 蒸餾、內嵌 `28.51 KiB` 權重、雙卡 Offload `48 MB` 自動解鎖與多發行版打包規範請見文末**第 10 章**與 `docs/CNFG_SPEC.md`。

> 本文件整併原架構草案（第 2–8 章核心拓撲、五檔硬體分流、數學模型、同步與調步規範）與現行 `cedryu-flow` v0.2.1 實作現況。標註為 `[規劃/整併]` 的項目代表目標模組拆分或後續階段介面，現行 Workspace 已實作編譯單元為 `cedryu-core`、`cedryu-proxy`、`cedryud`。

---

## 第 1 章：版本定位與 v0.2.1 演進總覽

* **授權與隔離原則**：採 `Apache-2.0` 授權，維持非侵入式進程隔離架構，不注入遊戲行程記憶體。
* **從草案到 v0.2.1 的收斂**：
  * 核心引擎、負載治理與多變體著色器編譯集中於 `crates/cedryu-core`（`build.rs` 內建編譯 6 組硬體特化 SPIR-V）。
  * 捕獲與 Vulkan Layer 入口集中於 `crates/cedryu-proxy`。
  * 常駐守護行程與輕量 HTTP 遙測介面集中於 `crates/cedryud`（`ui_http.rs`）。
  * 新增無頭 C-ABI 標頭 `include/cedryu_flow.h`（通過 C99 / C++17 `-Werror` 檢查）與 `tools/micro_refiner_model.py`（14,596 參數、FP16 權重 `28.51 KiB < 100 KB`）。

---

## 第 2 章：系統總體拓撲與 Cargo Workspace 模組樹

```mermaid
flowchart TD
    Game["遊戲 / Proton / 模擬器 / MPV (獨立進程 PID 1001, 反作弊 100% 隔離)"]
    Proxy["1. 顯存捕獲與顯式同步層 (cedryu-proxy): Vulkan Layer / PipeWire / Gamescope / X11 DRI3 / Win32 WGC"]
    Core["2. 五檔自適應與多態雙管線引擎 (cedryu-core): ExternalInputRing(3) + ComputeRing(2..4) + VkPipelineCache"]
    Pacer["3. 三模抗延遲調步與負載治理 (pacer / governor / qos_gear): Anti-Lag 水壩 / VRR 雙速追蹤 / EMA 降級"]
    IPC["IPC 雙通道: $XDG_RUNTIME_DIR/cedryuflow_telemetry.shm (SeqLock 60Hz) + cedryuflow.sock"]
    Daemon["控制平面 (cedryud): Auto-Profiler / HTTP 遙測 (ui_http.rs) / Steam 語系同步 / 熱鍵 / OTA"]
    UI["控制介面 (ui_http / Tauri v2 按需喚醒) & CedryuDeck (Decky QAM, 規劃) & C-ABI (cedryu_flow.h)"]

    Game -->|"DMA-BUF / WGC 零拷貝"| Proxy
    Proxy --> Core
    Core --> Pacer
    Pacer --> IPC
    IPC --> Daemon
    Daemon --> UI
```

### Workspace 目錄配置（現行 v0.2.1 與規劃模組對照）

```text
cedryu-flow/
├── Cargo.toml                            # Workspace 統一配置 (edition = "2021", license = "Apache-2.0")
├── LICENSE                               # Apache License 2.0
├── DISCLAIMER.md                         # 非侵入式架構與無保證免責聲明 [規劃/選配]
├── THIRD_PARTY_NOTICES.md                # 第三方開源歸屬聲明 (FSR1 / Anime4K MIT) [規劃/選配]
├── include/
│   └── cedryu_flow.h                     # 無頭 C-ABI 標頭 (零 WSI 依賴，相容 C99 / C++17)
├── tools/
│   └── micro_refiner_model.py            # Micro-Refiner 骨架與 FP16 <100KB dry-run 匯出工具
├── docs/
│   └── ARCHITECTURE.md                   # 本工程架構規格說明書 (Master Baseline v0.2.1)
├── config/
│   └── cedryuflow.default.toml           # 預設設定檔 (含 language = "auto") [規劃/整併]
├── crates/
│   ├── cedryu-core/                      # 核心引擎、雙環顯存、多變體 SPIR-V、qos_gear 降級
│   │   ├── build.rs                      # 自動編譯 GLSL 為 6 組硬體特化 SPIR-V
│   │   └── src/
│   │       ├── backend.rs                # 內嵌 amd_w32 / amd_w64 / nvidia / intel / universal_sg / universal
│   │       └── engine.rs                 # Push Constants、管線分派、CEDRYU_HUD_THRESH 覆寫
│   ├── cedryu-proxy/                     # 顯存捕獲、Vulkan Layer (vk_layer.rs)、PipeWire/Gamescope/X11/Win32
│   ├── cedryud/                          # 常駐守護行程 (<10MB RSS) 與輕量 HTTP 遙測 (ui_http.rs)
│   ├── cedryu-pacer/                     # [規劃/整併] Tri-Mode Pacer (Fixed / 雙速 VRR / Eco-Battery) + Anti-Lag 水壩
│   ├── cedryu-governor/                  # [規劃/整併] VkQueryPool + EMA 跨管線 0 卡頓降級狀態機
│   ├── cedryu-ipc/                       # [規劃/整併] SharedTelemetryBuffer (64B SeqLock) & ControlMessage
│   └── cedryu-ui/                        # [規劃/選配] Tauri v2 (純本地 CSS/i18n，關閉即銷毀 WebView)
│       ├── locales/                      # en.json, zh-TW.json, zh-CN.json, ja.json, ko.json
│       └── ui/                           # index.html、本地 Tailwind CSS、OFL 1.1 字型
├── plugins/cedryu-deck/                  # [規劃] SteamOS Decky Loader 插件 (BSD-3-Clause)
└── shaders/
    ├── common/
    │   ├── push_constants.glsl           # 統一推入常數旗標 (FLAG_DEBUG_HUD 等) 與 GlobalStatsSSBO
    │   └── oklab_census.glsl             # 等比例亮度軟膝歸一化、無專利 Oklab 矩陣與 3x3 Census 編碼
    ├── lite/                             # [極速融合著色器群 — 現行 Stage 1~3]
    │   ├── stage2_flow_refine.comp       # 多向冷啟動階層精修、Magno 瞬態閘門、HUD 遮罩與中值濾波
    │   ├── stage2b_splat.comp            # 前向/雙向運動向量 Splat 寫入 u_BiFlowTex (RGBA16F)
    │   ├── stage2c_midflow.comp          # 中點流場計算與遮擋信心度估計
    │   └── stage3_synth_easu_osd.comp    # 多路徑合成 (passthrough/extrap/interp)、LDS Post-RCAS 與 OSD 隔離
    └── deep/                             # [8-Pass 深層擬真著色器群]
        ├── pass0_easu_pre_rcas.comp
        ├── pass1_oklab_census.comp
        ├── pass2_pyramid_down.comp
        ├── pass3_temporal_stats.comp
        ├── pass4_bilateral_lk_flow.comp
        ├── pass4b_median_depth_react.comp
        ├── pass5_ui_preservation.comp    # Sobel 高頻與時域不變性靜態 HUD 鎖定
        ├── pass6_tsr_catmull_warp.comp
        └── pass8_post_rcas_osd.comp
```

---

## 第 3 章：五檔硬體感知分流、外部/內部雙環解耦與記憶體別名架構

啟動時透過 `vkGetPhysicalDeviceFeatures2`、`VkPhysicalDeviceSubgroupProperties` 與 `VK_EXT_memory_budget` 探測硬體實體顯存與運算能力，自動匹配五種硬體設定檔（亦可手動覆寫）：

### 3.1 五檔硬體設定檔定義（設計預算）

1. **`LiteFusedTinyVram`（<= 4.5 GB 顯存保命專用 — RTX 3050 Ti 4 GB / GTX 1650 / MX330）**：
   * 啟用 **`ExternalInputRing<3>`（外部零拷貝）+ `ComputeRing<2>`（Ping-Pong 雙槽位）**，引擎私有運算顯存死鎖在 **`< 28 MB`**（明確區分於系統 WSI Swapchain 配置）。
   * 透過 `VK_EXT_memory_budget` 檢查可用實體預算，強制內部工作紋理僅從純 `DEVICE_LOCAL_BIT` 記憶體池分配（排除 `HOST_VISIBLE` 共享池），杜絕 4 GB 顯存滿載時靜默溢位至 PCIe 系統記憶體導致頻寬暴跌。

2. **`SteamDeckHandheld`（AMD Van Gogh `0x163F` / Sephiroth `0x1435` 掌機專用）**：
   * 啟用 **`ExternalInputRing<3>` + `ComputeRing<3>`**（私有運算顯存 **`< 36 MB`**），全面開啟 RDNA2 原生 2x 速率 `float16_t` 色彩與代價運算，單幀耗時目標 **`0.36–0.45 ms`**（額外功耗約 `0.6 W`），並連動電池感知 `Eco-Pacer`。

3. **`LiteFused`（缺乏高速 FP16 之入門卡 — Pascal 架構等）**：
   * 啟用 **`ExternalInputRing<3>` + `ComputeRing<3>`**（私有運算顯存 **`< 48 MB`**），全線採用 FP32 暫存器運算與半解析度定點光流，LDS 共享記憶體嚴格採用與 Pascal 相容的 32-bit 打包格式。

4. **`SteamMachine4K60`（6–8 GB 顯存 + 高速 FP16 / WMMA + >= 2160p 4K 輸出 — 2026 Steam Machine）**：
   * 啟用 **`ExternalInputRing<3>` + `ComputeRing<3>`**（私有運算顯存 **`< 95 MB`**），光流與 Census 分析固定在 1080p/1440p 執行（目標耗時約 `0.55 ms`），輸出端融合 5-Tap Catmull-Rom 與 LDS 內聯 RCAS 直接重建銳利 **4K @ 60 FPS** 畫面，避開 8 GB GDDR6 顯存牆。

5. **`DeepQuality`（>= 10 GB 顯存 + 高速 FP16 / Tensor — 桌面中高階獨顯）**：
   * 啟用 **`ExternalInputRing<3>` + `ComputeRing<4>`**，解鎖全解析度 8-Pass 管線、TSR-Ext 多幀時序超分、偽深度前後景遮擋分離與 `Micro-Refiner` / `NES` 神經卷積插槽。

### 3.2 外部/內部雙環解耦與瞬態記憶體別名（Memory Aliasing）

* **外部輸入環與內部運算環解耦（消除雙槽死鎖）**：`ExternalInputRing<3>` 僅持有 3 個由遊戲或合成器擁有的外部 DMA-BUF / WGC 影像控制代碼（`Pending`、`Curr`、`Prev`），不佔用 Cedryu Flow 私有顯存。當 GPU 正在計算 `Prev <-> Curr` 時，`cedryu-proxy` 可非阻塞寫入下一個 `Pending` 槽位，徹底解決 2 槽位下的非同步捕獲停頓問題。
* **瞬態記憶體別名（`VkDeviceMemory` Offset Aliasing）**：對生命週期不重疊的中間資源（例如 `DeepQuality` 中 Pass 2 的金字塔下層紋理與 Pass 4.5 的偽深度／反應遮罩），透過 `VK_KHR_maintenance4` 或 `gpu-allocator` 共用同一塊 `VkDeviceMemory` 區塊，額外省下約 `20%–30%` 峰值顯存。
* **硬體佇列拓撲自適應**：RDNA3 / RTX / Arc 偵測到獨立 `VK_QUEUE_COMPUTE_BIT` 佇列族時啟用 Async Compute 並行重疊；Pascal（MX330）等不支援像素級運算搶占的架構則鎖定單一 `Graphics + Compute` 佇列，消除跨佇列同步開銷。

### 3.3 Rust 核心探測與統一推入常數（`crates/cedryu-core`）

以下定義保留原草案的 64-Byte `UnifiedPushConstants` 基準介面：

```rust
// SPDX-License-Identifier: Apache-2.0
use ash::vk;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineProfile {
    LiteFusedTinyVram, // <= 4.5 GB VRAM: External<3> + Compute<2>, < 28 MB 私有顯存
    SteamDeckHandheld, // AMD Van Gogh/Sephiroth (0x163F / 0x1435): FP16 2x + Eco-Pacer, < 36 MB
    LiteFused,         // 缺乏高速 FP16: 3-Pass 半解析光流, < 48 MB 私有顯存
    SteamMachine4K60,  // 6~8 GB VRAM + 高速 FP16 + 4K 輸出: 1080p/1440p -> 4K60, < 95 MB
    DeepQuality,       // >= 10 GB VRAM + 高速 FP16/Tensor: 8-Pass 全解析 + TSR-Ext
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UnifiedPushConstants {
    pub src_size: [u32; 2],        // 0..8
    pub dst_size: [u32; 2],        // 8..16
    pub inv_src_size: [f32; 2],    // 16..24
    pub inv_dst_size: [f32; 2],    // 24..32
    pub alpha: f32,                // 32..36 (插值時間軸相位 0.0..1.0)
    pub paper_white_nits: f32,     // 36..40 (預設 240.0)
    pub fovea_radius: f32,         // 40..44 (預設 0.35)
    pub sharpness: f32,            // 44..48 (預設 0.35)
    pub ui_luma_thresh: f32,       // 48..52 (預設 0.02)
    pub scene_cut_thresh: f32,     // 52..56 (預設 45.0)
    pub color_profile: i32,        // 56..60 (0: SDR, 1: HDR10 PQ, 2: scRGB)
    pub flags: u32,                // 60..64 (Bit0: OSD, Bit1: DebugFlow, Bit2: DebugHUD / VRR, Bit3: TinyVram)
} // 嚴格 64 Bytes，全 Pass 共用，100% 駐留硬體暫存器快取
```

#### 現行 `engine.rs` 緊湊 `f16x2` 打包對照與執行期環境變數

現行 `crates/cedryu-core/src/engine.rs` 已將常用純量進一步以 `pack_half2x16` 壓縮進 Push Constants，以節省暫存器與頻寬：

| 欄位 | 打包內容 | 備註 |
| :--- | :--- | :--- |
| `flow_size_packed` | `pack_u16x2(res.flow_w, res.flow_h)` | 光流網格解析度 |
| `alpha` / `hdr_soft_knee_white` | `f32` | 時間相位與 HDR 軟膝白點 |
| `sharp_hud_f16` | `(desc.sharpness, hud_thresh)` | `hud_thresh` 原基準 `0.72`；支援 `CEDRYU_HUD_THRESH`（`OnceLock` 快取，範圍 `0.05..0.99`） |
| `cut_div_f16` | `(38.0, 3.5)` | 轉場門檻與散度限制 `div_limit` |
| `input_vel_f16` / `conf_smooth_f16` | `(0.0, 0.0)` / `(0.0, 0.5)` | 輸入速度補償與平滑信心係數 |
| `flags` (`vk_layer.rs`) | `(desc.flags & 0xFFFF) << 16` | 由 `CEDRYU_FLAGS` 控制，`FLAG_DEBUG_HUD = 1u << 2`（值 `4`）僅作除錯紅色視覺化；一般補幀預設即啟用無紅框 `hud >= hud_thresh` 保護 |

---

## 第 4 章：多態雙管線運算引擎（`LiteFused` vs. `DeepQuality`）

### 4.1 模式 A：`LiteFused` 3-Pass 極速融合管線（對應現行 Stage 1–3）

覆蓋 `LiteFusedTinyVram`、`SteamDeckHandheld`、`LiteFused` 以及 `SteamMachine4K60` 的快速光流子模式：

1. **雙視圖別名 + 硬體壓縮保護（`VK_KHR_image_format_list`, 4 Bytes/px）**：
   特徵紋理建立時開啟 `MUTABLE_FORMAT | EXTENDED_USAGE`，並透過 `pNext` 附掛 **`VkImageFormatListCreateInfo`** 限定僅使用 `[R8G8B8A8_UNORM, R8G8B8A8_UINT]`，確保硬體驅動保留 **Delta Color Compression (DCC)** 無損壓縮：
   * **視圖 A（`VK_FORMAT_R8G8B8A8_UNORM`）**：硬體雙線性亞像素採樣通道：`R` 存正規化亮度 `L`（SDR 下啟用 `sqrt(L)` 暗部增強），`G/B` 存線性偏置色度 `a, b in [-0.454, +0.454] -> [0, 1]`。
   * **視圖 B（`VK_FORMAT_R8G8B8A8_UINT`）**：綁定同一塊顯存讀取 `A` 通道之位元無損 **8-bit Census 結構碼**，避免雙線性插值破壞漢明距離。

2. **定點正規化光流（`VK_FORMAT_R16G16_SNORM`, 4 Bytes/px）與線性採樣回退保護**：
   * 在 `[-128, +128] px` 運動範圍內提供全域均勻的 `1/256 px`（`0.0039 px`）亞像素解析度，消滅高速甩槍時的浮點指數進位抖動。
   * **驅動相容性三階探測**：初始化時呼叫 `vkGetPhysicalDeviceFormatProperties` 同時驗證 `STORAGE_IMAGE_BIT` 與 `SAMPLED_IMAGE_FILTER_LINEAR_BIT`。若目標驅動不支援 `R16G16_SNORM` 雙旗標，**第一順位降級為 `VK_FORMAT_R16G16_SFLOAT`**（主流驅動普遍原生支援儲存與硬體雙線性插值）；僅在極端舊驅動下退回 `r32ui`（`packSnorm2x16`），並透過 Specialization Constants 切換為手動 4-Tap 解包雙線性插值。

3. **Pass 1（特徵預處理與縮圖歸約）**：讀取原始幀 -> 暫存器內聯完成 Pre-RCAS（`0.22`）+ 軟膝 Oklab + `3x3` Census 編碼 -> 寫出半解析度特徵圖，並透過 `subgroupAdd` / `shared` 順便寫出 `1/8` 解析度粗粒度特徵縮圖（1080p 下僅 `< 40 KB`），同步以 Workgroup 精確均值化兩階段歸約累加 `SceneCut`、`DuplicateCount` 與時序亮度能量質心。

4. **Pass 2（現行 `stage2_flow_refine.comp` + `stage2b_splat.comp` + `stage2c_midflow.comp`）**：先讀取 `1/8` 粗粒度縮圖執行 **3 步菱形粗搜尋（Coarse Diamond Search）** 鎖定大位移起點（將有效追蹤範圍擴展至 `±64–128 px`），再於半解析度下利用 **LDS 共享記憶體快取（`24x24` Tile）** 計算視網膜專注化對稱雙向光流 + LK 亞像素步進 + `3x3` 向量中值濾波去噪 + Sobel / 時域 UI 保護遮罩（寫入 `u_HudMaskOut` 與硬體雙線性快取 `u_BiFlowTex` `RGBA16F`），最後經 Splat 與中點流場計算導出 `u_MidFlowTex`（僅於新幀執行 1 次）。

5. **Pass 3（現行 `stage3_synth_easu_osd.comp`：多路徑合成、324 格雙輪 LDS 內聯銳化與 OSD 嚴格隔離）**：
   * 讀取 `GlobalStatsSSBO` 判斷轉場旁路或重複幀勻速推進；`engine.rs` 依據 `desc.mode`、`effective_alpha`、`qos_gear` 與除錯旗標動態分派 `fast_passthrough`、`fast_extrap` 或完整插補管線，並透過 `do_wg_probe` 與 `smoothstep(hud_thresh * 0.35, hud_thresh, hud)` 保護無紅框靜態 HUD 邊緣。
   * 當 `alpha != 0.5`（3x / 4x 補幀）時先執行一次 **相位重投影修正** `uv_mid = uv + (alpha - 0.5) * v0`，消除邊緣視差錯位。
   * **消除 Pascal `f16vec3` 陷阱與 Bank Conflict**：嚴禁在 LDS 宣告 `shared f16vec3`（NVIDIA Pascal / MX330 不支援 Vulkan `shaderFloat16` 算術擴展）。統一改用核心內建零擴展的 **`shared uvec2 s_tile[18][18]`**（搭配 `packHalf2x16` / `unpackHalf2x16`，僅佔約 `2.5 KB` LDS），或於現行 SDR/HDR 快速路徑透過 **`pack_rgb9e5_fast`** / **`packUnorm4x8`** 僅佔約 `1.3 KB` LDS。
   * **324 格 Halo 雙輪寫入與同步秩序**：`16x16 = 256` 條執行緒透過步進迴圈（或 `lid < 68u` 邊界補填）合作完成雙向扭曲採樣與原生 HUD 覆蓋，填滿含 1 px 邊界的 `18x18`（324 格）LDS 空間，隨後執行強制 `barrier();`。
   * **Post-RCAS 與 OSD 嚴格分離**：`barrier()` 之後，每條執行緒從 LDS 讀取中心與上下左右十字鄰居完成無額外顯存存取的 Post-RCAS 防振鈴銳化 + 微弱藍噪點顆粒；**Paper-White 國際通用符號 OSD 必須在 Post-RCAS 算完之後才進行混疊寫入 `imageStore`**，絕對禁止將 OSD 文字送入 RCAS 導致字體產生黑邊過衝鋸齒。

```glsl
// shaders/lite/stage3_synth_easu_osd.comp (核心 324 格 LDS 雙輪寫入與 OSD 隔離範本)
shared uvec2 s_tile[18][18]; // 採用所有 Vulkan 1.0+ 顯卡皆支援的 packHalf2x16 打包，完美相容 MX330

void main() {
    uint lid = gl_LocalInvocationIndex;
    ivec2 wg_origin = ivec2(gl_WorkGroupID.xy) * 16 - ivec2(1);

    // 1. 雙輪協作填滿 18x18 (324 格) Warp 結果與 HUD 覆蓋
    for (uint idx = lid; idx < 324u; idx += 256u) {
        uint ty = idx / 18u;
        uint tx = idx % 18u;
        ivec2 p_coord = clamp(wg_origin + ivec2(tx, ty), ivec2(0), ivec2(pc.dst_size) - ivec2(1));
        vec3 warped_rgb = compute_warp_and_hud_injection(p_coord);

        s_tile[ty][tx] = uvec2(
            packHalf2x16(warped_rgb.rg),
            packHalf2x16(vec2(warped_rgb.b, 0.0))
        );
    }
    barrier();

    // 2. 僅在有效輸出座標執行 Post-RCAS 銳化與最終 OSD 疊加
    ivec2 coord = ivec2(gl_GlobalInvocationID.xy);
    if (coord.x >= int(pc.dst_size.x) || coord.y >= int(pc.dst_size.y)) return;

    ivec2 lc = ivec2(gl_LocalInvocationID.xy) + ivec2(1);
    vec3 sharp_rgb = compute_post_rcas_from_lds(lc); // 僅讀取 s_tile，零全域顯存消耗
    sharp_rgb += sample_blue_noise_dither(coord);

    // Paper-White OSD 嚴格於 Post-RCAS 之後才疊加，確保字體絕不產生銳化鋸齒
    vec3 final_rgb = apply_ascii_osd_overlay(coord, sharp_rgb);
    imageStore(u_OutFrame, coord, vec4(final_rgb, 1.0));
}
```

### 4.2 模式 B：`DeepQuality` 8-Pass 擬真超分補幀管線（高階桌面獨顯專屬）

* **Pass 0（`pass0_easu_pre_rcas.comp`）**：雙軌分離，僅對供光流分析之 `I_sharp` 執行 EASU 與 `0.22` 溫和銳化，破解遊戲 TAA 模糊。
* **Pass 1（`pass1_oklab_census.comp`）**：全解析度轉換至 Oklab 感知空間與 8-bit Census 紋理碼。
* **Pass 2（`pass2_pyramid_down.comp`）**：4 層下採樣金字塔（`L0 ~ L3`）。
* **Pass 3（`pass3_temporal_stats.comp`）**：2D Tiled Workgroup 精準均值兩階段並行歸約計算全域轉場色差、重複幀（24 fps 3:2 Pulldown）去重計數與 `L3` 運動能量質心。
* **Pass 4（`pass4_bilateral_lk_flow.comp`）**：全解析度注視點對稱光流、歷史光流時間重投影（Temporal Candidate）及 1 步 **Lucas-Kanade 梯度求解（達 `0.125 px` 亞像素精度）**。
* **Pass 4.5（`pass4b_median_depth_react.comp`）**：`3x3` 向量中值濾波剔除噪點向量、光流散度計算運動視差偽深度圖（Pseudo-Depth Proxy）分離前後景遮擋，並生成**偽反應遮罩（Pseudo-Reactive Mask）**瞬間歸零閃爍粒子的歷史權重，根除粒子長條拖影。
* **Pass 5（`pass5_ui_preservation.comp`）**：Sobel 高頻邊緣與時域光度不變性遮罩，鎖死靜態 HUD 運動向量。
* **Pass 6（`pass6_tsr_catmull_warp.comp`）**：**TSR-Ext 多幀時序累積超分**（利用 3–4 幀亞像素視差重投影與 YCoCg 標準差裁剪消滅遠景鋸齒）+ **5-Tap Catmull-Rom 雙三次時間扭曲** + 原生 HUD 無損覆蓋。
* **Pass 7（`Micro-Refiner` / `NES` 插槽）**：透過 `VK_KHR_cooperative_matrix` / FP16 Subgroup 執行 3 層深度可分離殘差卷積神經網路微調紋理（規格詳見第 9 章）。
* **Pass 8（`pass8_post_rcas_osd.comp`）**：Post-RCAS 防振鈴銳化 + 藍噪點微顆粒重建 + Paper-White 240 nits OSD 疊加（同樣與 Post-RCAS 嚴格分離）。

---

## 第 5 章：核心數學模型與 HDR-Scaled Oklab / Census 演算法

### 5.1 亮度等比例軟膝歸一化與無專利 Oklab 打包

為避免 HDR 訊號在經歷 ST.2084 PQ 與 Oklab 立方根後產生雙重非線性暗部噪點放大，且**防止逐通道 Reinhard 造成飽和紅/金高光色相偏移**，所有輸入先解碼為線性光，再對**總亮度 $Y$** 執行等比例軟膝歸一化：

1. **等比例亮度軟膝歸一化（完全保留原始 HDR 色相比例）**：

$$Y = \text{dot}(\mathbf{C}_{\text{linear}}, \mathbf{W}_{\text{luma}}), \quad \mathbf{C}_{\text{unit}} = \frac{\mathbf{C}_{\text{linear}}}{Y + S_{\text{white}}}$$

*(註：SDR 模式下直接採用 $[0, 1]$ 線性光；Gamescope `scRGB` 模式下 `1.0 = 80 nits`，$S_{\text{white}} = \max(4 \cdot L_{\text{paper}}, 800\text{ nits})$)*

2. **無專利 Oklab 轉換與 `LiteFused` 廣色域無截斷偏置打包**：
   採用 **`1.10`** 偏置係數（對應 Rec.2020 廣色域 $a, b \in [-0.454, +0.454] \mapsto [0, 1]$），確保極端飽和高光色度在 8-bit 通道內零截斷：

$$\begin{bmatrix} l \\ m \\ s \end{bmatrix} = \mathbf{M}_{1} \cdot \mathbf{C}_{\text{unit}}, \quad \begin{bmatrix} L \\ a \\ b \end{bmatrix} = \mathbf{M}_{2} \cdot \begin{bmatrix} \text{sign}(l)\lvert l \rvert^{1/3} \\ \text{sign}(m)\lvert m \rvert^{1/3} \\ \text{sign}(s)\lvert s \rvert^{1/3} \end{bmatrix}$$

$$R_{\text{unorm}} = \begin{cases} \sqrt{\text{clamp}(L, 0, 1)}, & \text{SDR} \\ \text{clamp}(L, 0, 1), & \text{HDR} \end{cases}, \quad G/B_{\text{unorm}} = \text{clamp}(a/b \cdot 1.10 + 0.5, 0, 1)$$

3. **感知距離函數**：

$$\Delta E_{\text{OK}}(\mathbf{x}, \mathbf{y}) = \sqrt{(L_{\mathbf{x}} - L_{\mathbf{y}})^2 + 0.5(a_{\mathbf{x}} - a_{\mathbf{y}})^2 + 0.5(b_{\mathbf{x}} - b_{\mathbf{y}})^2}$$

### 5.2 3x3 Census 抗曝光閃爍結構編碼

$$\text{Census}(\mathbf{x}) = \sum_{k=0}^{7} \mathbb{I}(L(p_k) > L_c) \cdot 2^k, \quad \text{MatchingCost}(\mathbf{x}, \mathbf{v}) = \Delta E_{\text{OK}} + \lambda \cdot \text{bitCount}\big(\text{Census}_{\text{prev}} \oplus \text{Census}_{\text{curr}}\big)$$

### 5.3 對稱雙向光流、非對稱相位重投影與 LK 亞像素精化

* **消滅正負號反轉**：以插值中心 $\mathbf{uv}$ 為基準對稱搜尋，直接產出無偏前向向量 $\mathbf{V}_{t-1 \rightarrow t}$：

$$I_{\text{prev}}(\mathbf{uv} - 0.5\mathbf{v}) \leftrightarrow I_{\text{curr}}(\mathbf{uv} + 0.5\mathbf{v})$$

* **非對稱相位重投影修正（3x / 4x 補幀專屬）**：當 $\alpha \neq 0.5$ 時，以中點向量先對自身做一次位移補償，避免高速物體邊緣雙影：

$$\mathbf{v}_0 = \mathbf{V}(\mathbf{uv}), \quad \mathbf{uv}_{\text{mid}} = \mathbf{uv} + (\alpha - 0.5)\mathbf{v}_0, \quad \mathbf{v}_{\text{final}} = \mathbf{V}(\mathbf{uv}_{\text{mid}})$$

* **LK 1 步梯度精化**：

$$\Delta \mathbf{v} = -\frac{I_t \cdot \nabla I}{\Vert{}\nabla I\Vert{}^2 + \epsilon} \implies \mathbf{V}_{\text{subpixel}} = \mathbf{V}_{\text{int}} + \text{clamp}(\Delta \mathbf{v}, -0.5, 0.5)$$

---

## 第 6 章：Vulkan 1.3 描述符、防溢位並行歸約、管線快取與零競爭同步規範

### 6.1 強制描述符型別對齊、預烘焙、多變體 SPIR-V 與 `VkPipelineCache`

* **多變體 SPIR-V 自動編譯（`crates/cedryu-core/build.rs`）**：編譯期產出並於 `backend.rs` 內嵌 `amd_w32`、`amd_w64`、`nvidia`、`intel`、`universal_sg`、`universal` 共 6 組變體。
* **預烘焙描述符集**：啟動時為 `ExternalInputRing` 與 `ComputeRing` 的所有相位預先寫入完整 `VkDescriptorSet`，渲染迴圈內零動態更新，僅切換槽位指標。
* **管線快取與特化常數（`VkPipelineCache` + Specialization Constants）**：將 `VkPipelineCache` 序列化持久化至 `$XDG_CACHE_HOME/cedryuflow/vk_pipeline.bin`，並透過 GLSL `layout(constant_id = ...)` 切換 `R16G16_SNORM` / `R16G16_SFLOAT`、Subgroup / Shared 回退與 SDR / HDR 分支，確保切換管線時達成 0 幀卡頓（嚴禁呼叫 `vkDeviceWaitIdle`）。
* **描述符綁定規範**：
  * 唯讀輸入紋理（`uniform sampler2D` / `usampler2D`）：強制使用 **`VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`**（`UNORM` 視圖配置 `VK_FILTER_LINEAR`，`UINT` Census 視圖配置 `VK_FILTER_NEAREST`）。
  * 寫入輸出紋理（`uniform writeonly image2D` / `uimage2D`）：使用 **`VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`**。
  * 統計與權重結構（`layout(std430) buffer`）：使用 **`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`**。

### 6.2 8K 零溢位精確均值兩階段並行歸約與靜止計數降爭用

所有全域統計量（包含 `g_accum_diff`、`g_saliency_*` 與 `g_duplicate_cnt`）均必須在 Workgroup 內透過 `subgroupAdd` / `subgroupBallotBitCount`（無 Subgroup 時透過 Specialization Constant 切換為純 `shared` 記憶體歸約）完成群組內聚合，並精確除以 `max(valid_cnt, 1u)` 確保非 16 整除解析度（如 1080p）邊界數值無誤差，再由 Workgroup 主執行緒執行 1 次 `atomicAdd`，徹底消滅靜態畫面下每幀超過 200 萬次的全域原子寫入爭用，且在 8K / 16K 下絕無 `uint32` 溢位：

```glsl
// GlobalStatsSSBO (24 bytes, 每幀開頭由 CPU vkCmdFillBuffer 歸零)
layout(std430, binding = 2) buffer GlobalStatsSSBO {
    uint g_accum_diff;      // 0..4 bytes: Workgroup 平均色差累加 (8K 零溢位)
    uint g_duplicate_cnt;   // 4..8 bytes: Workgroup 級別聚合之靜止區塊數 (重複幀去重)
    uint g_saliency_x_sum;  // 8..12 bytes: Workgroup 能量加權 X 座標總和
    uint g_saliency_y_sum;  // 12..16 bytes: Workgroup 能量加權 Y 座標總和
    uint g_saliency_weight; // 16..20 bytes: Workgroup 平均運動能量總權重
    uint g_wg_count;        // 20..24 bytes: 有效 Workgroup 總數
};
```

### 6.3 零競爭同步序列（`Synchronization2`）

1. `vkCmdFillBuffer(cmd, stats_ssbo, 0, 24, 0)` 歸零全域統計器。
2. `MemoryBarrier2`：`TRANSFER_WRITE` -> `COMPUTE_SHADER (READ | WRITE)`。
3. 執行 Pass 1（特徵編碼 + `1/8` 粗縮圖 + 兩階段 Workgroup 原子歸約）。
4. `MemoryBarrier2`：`COMPUTE_SHADER_WRITE` -> `COMPUTE_SHADER_READ`。
5. 執行光流搜尋（3 步粗搜尋 + LDS `24x24` 精細搜尋，讀取 `g_saliency_*` 計算注視點半徑，若 `g_saliency_weight < 10u` 退回 `(0.5, 0.5)`）-> `Barrier` -> 中值濾波與 UI 遮罩 -> `Barrier`。
6. Warp 著色器讀取已完全就緒的 `g_accum_diff / max(g_wg_count, 1u)` 判斷是否旁路（`mean_diff > 45.0` 轉場旁路；`mean_diff < 0.5` 重複幀延續勻速向量），以雙輪 324 格 LDS 寫入完成 Post-RCAS 後，才疊加 Paper-White OSD 並輸出。

---

## 第 7 章：顯示捕獲抽象層：PipeWire / Gamescope 雙路徑與跨平台擴展（`cedryu-proxy`）

### 7.1 桌面 Wayland 通用捕獲：PipeWire ScreenCast + Gamescope 雙路徑

* **通用免改參數路徑（`PipeWireBackend`）**：透過 `xdg-desktop-portal` ScreenCast 協定取得指定遊戲視窗的 PipeWire DMA-BUF 串流，一般桌面 Wayland 遊戲無須加上額外啟動參數即可享受零拷貝補幀。
* **低延遲直通端點（`GamescopeHost`）**：建立獨立 Wayland 合成端點（`WAYLAND_DISPLAY=cedryu-0`），承接 `gamescope` 子進程輸出的 `linux-dmabuf-v1`（完整支援 `scRGB` 與 HDR10 PQ），並強制實作 `zwp_relative_pointer_v1` 與 `zwp_pointer_constraints_v1` 滑鼠鎖定透傳，確保第一人稱射擊遊戲視角旋轉不卡死。

### 7.2 桌面 X11 與 Optimus 跨顯卡顯式同步

* 透過 `xcb_composite_redirect_window` 與 `xcb_dri3_buffer_from_pixmap` 獲取視窗 DMA-BUF FD。
* **跨顯卡平鋪協商與記憶體型別交集安全回退**：
  * 查詢 `VK_EXT_image_drm_format_modifier`，當偵測到 Intel iGPU 輸出的 Tiling 格式無法被 NVIDIA 獨顯直接讀取時，自動透過 `DRM_FORMAT_MOD_LINEAR` 建立線性共享通道回退。
  * 在執行跨顯卡 DMA-BUF 匯入時，必須將 `vkGetMemoryFdPropertiesKHR` 取得的 `memoryTypeBits` 與 `vkGetImageMemoryRequirements` 的 `memoryTypeBits` 取位元交集（`&`）；若交集為 `0`，立即切換至預先配置好的 Host-Mapped Staging 環形緩衝區作為安全回退。
* **隱式轉顯式柵欄（`DMA_BUF_IOCTL_EXPORT_SYNC_FILE`）**：優先呼叫 `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`（Linux Kernel 6.0+）匯出 `sync_file FD` 並透過 `vkImportSemaphoreFdKHR` 匯入為 Vulkan `VkSemaphore`；若舊內核返回 `ENOTTY`，自動優雅回退至顯式 `xcb_sync` / Vulkan Fence 同步。

### 7.3 未來 Windows 跨平台擴展介面（`win32.rs`）

* **零拷貝捕獲**：透過 **Windows Graphics Capture (WGC)** 抓取無邊框遊戲視窗，並藉由 **`VK_KHR_external_memory_win32`**（NT Shared Handle）將 D3D11 紋理零拷貝共享給 Vulkan，不增加任何額外顯存負擔（保障 RTX 3050 Ti 4 GB 安全）。
* **Flip-Model 防迴圈透明覆蓋層**：捨棄會破壞硬體 Flip-Model 的傳統 GDI `WS_EX_LAYERED`，改採 **`WS_EX_NOREDIRECTIONBITMAP | WS_EX_TRANSPARENT | WS_EX_TOPMOST`** 搭配 **DirectComposition / DXGI Flip-Model** 建立滑鼠點擊穿透的透明覆蓋層，並設定 **`WDA_EXCLUDEFROMCAPTURE`** 屬性防止系統重複擷取自身輸出。

---

## 第 8 章：三模抗延遲水壩調步與負載治理（`pacer` / `governor` / `qos_gear`）

1. **Anti-Lag 水壩節流（含看門狗逾時保護）**：
   * 動態控管 Wayland `wl_surface.frame` 回調時序，扣住遊戲 CPU 直到顯卡補幀完成前 `0.5 ms` 才放行讀取輸入，將系統渲染佇列壓扁至 `<= 0.5 幀`。
   * **看門狗逾時防護（Watchdog Timeout）**：為每個被扣留的 `wl_surface.frame` 回調設定硬性逾時上限（`25–33 ms`）。若遊戲遭遇場景載入停頓或著色器編譯卡頓，逾時機制將自動放行回調，防止客戶端 Swapchain 陷入永久等待而發生死鎖。

2. **Mailbox 無鎖三重緩衝（`VK_PRESENT_MODE_MAILBOX_KHR`）**：永遠只呈遞最新算出的影格，拋棄 FIFO 排隊延遲。

3. **三模時鐘調步器（Tri-Mode Pacer）**：
   * **固定更新率模式（Fixed-Hz）**：距離 VBlank 超過 `1.2 ms` 時進入系統休眠，最後 `1.2 ms` 切入 `spin_loop()`，精準對齊掃描線（誤差 `< 2 µs`）。
   * **可變更新率模式（VRR 雙速追蹤）**：優先讀取 Wayland `wp_presentation`（或 `VK_GOOGLE_display_timing`，在 NVIDIA X11 未暴露時自動回退高精度系統時鐘），並採用 **非對稱雙速追蹤** 計算遊戲幀間隔 `T_game_ema`（當實際幀時間突然拉長 `> 1.25 * T_game_ema` 時快速拉升預測值，平穩時才採用 `alpha = 0.15` 平滑濾波），避免過場動畫或幀率驟降時補幀過早呈遞造成微卡頓。
   * **掌機電池節電模式（`Eco-Pacer`）**：讀取 `/sys/class/power_supply/BAT1/status`，使用電池供電時將 `spin_loop()` 視窗壓縮至 **`0.25 ms`**，讓 Zen 2 核心進入深層休眠以節省約 `1.5–2.5 W` 電力；接上電源底座（Docked）時自動恢復桌面級精準調步。

4. **GPU 負載三階自適應退避治理（`governor` / `qos_gear`）**：
   * 透過 `VkQueryPool` 硬體時間戳取得實測耗時，以 EMA（`alpha = 0.15`）平滑化。
   * 超過 `90%` 預算時降級並冷卻 30 幀（`DeepQuality` -> `LiteFused` / 快速外推 -> `vkCmdCopyImage`）；低於 `50%` 預算且維持 60 幀後升級。所有降級切換均使用預烘焙描述符與 `VK_KHR_timeline_semaphore` 在影格邊界無縫切換，絕不呼叫 `vkDeviceWaitIdle()`。

---

## 第 9 章：無頭 C-ABI 與 `Micro-Refiner` 神經殘差插槽（v0.2.1 新增基準）

* **無頭 C-ABI（`include/cedryu_flow.h`）**：提供零視窗系統（WSI）依賴的外部呼叫介面，已通過 C99 與 C++17 `-Werror` 編譯檢查，便於嵌入合成器、模擬器或串流服務。
* **`Micro-Refiner` 輕量殘差網路（`tools/micro_refiner_model.py`）**：
  * **架構**：Depthwise Separable Residual CNN（`stem` + 3 個 `DWSepResBlock` + `head`，`hidden_ch = 48`，無 BatchNorm）。
  * **張量介面**：輸入 10 通道 `[warped_prev_rgb(3), curr_rgb(3), flow_xy(2), conf(1), hud_mask(1)]`；輸出 4 通道 `[delta_rgb(3), delta_alpha(1)]`，輸出端乘上 `tanh(raw) * 0.25 * (1 - hud_mask)` 確保靜態 HUD 區域殘差歸零。
  * **規模與 dry-run 驗證**：`14,596` 個參數，原始 FP16 權重 **`29,192 bytes`（`28.51 KiB`）**，遠低於 `100,000 bytes` 上限，已對接 `demo_out/train_frames_60fps` 共 660 張基準 PNG 影格路徑驗證通過。

---

## 第 10 章：v0.3.2 演進補遺（Stage 3 真實殘差蒸餾、內嵌權重與雙卡自動解鎖）

- **Pass 7B 真實 Stage 3 蒸餾權重**：`assets/weights/micro_refiner_fp16.bin`（`14,596` 參數 / `29,192 bytes` FP16）改由 `tools/gen_aaa_stage3_dataset.py` 呼叫 `cedryu-bench` 產出之真實 Vulkan Stage 3 影像進行殘差蒸餾，並以 `include_bytes!` 內嵌於 `libcedryu_layer.so` 作為最終回退，同時安裝至 `<prefix>/share/cedryu-flow/weights/micro_refiner_fp16.bin`。
- **雙卡 Offload 動態預算與模式解鎖**：`crates/cedryu-core/src/backend.rs` 與 `neural.rs` 新增 `select_neural_mode_with_offload`；於 `CEDRYU_CROSS_GPU_OFFLOAD=1`、副卡支援快速 FP16 且 `vram_available_mb >= 512` 時，自動將 `private_vram_cap_mb` 提升至 `48 MB` 並預設啟用 Pass 7A/7B（可由 `cedryu-run --no-refiner` 或 `CEDRYU_MICRO_REFINER=0` 單次關閉）。
- **控制面板與 `config.env` 同步**：`cedryud` 與 `crates/cedryu-ui/ui/index.html` 納管 `CEDRYU_OFFLOAD`、`CEDRYU_CNFG_GPU` 與 `CEDRYU_MICRO_REFINER`，並隨雲端 CI 同步發布 `.tar.gz`、`.deb`、`.pkg.tar.zst`（Arch）與 `.rpm`（Fedora / Bazzite）。
