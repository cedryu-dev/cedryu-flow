# Disclaimer & Non-Intrusive Sandbox Statement

1. **Independent Clean-Room Implementation**:
   `Cedryu Flow` (`cedryu-flow`) is an independent open-source visual frame interpolation and spatial upscaling engine built with the Vulkan 1.3 API. It contains zero proprietary binaries, reverse-engineered code, or third-party commercial SDK components.

2. **100% Out-of-Process Physical Isolation (Anti-Cheat Safe Design)**:
   `Cedryu Flow` operates strictly as an external Wayland micro-compositor / PipeWire / X11 DRI3 / WGC display consumer. It **never** injects DLLs or shared libraries, **never** hooks `vkQueuePresentKHR` or graphics driver entry points inside target application processes, and **never** reads or modifies game process memory. Users remain solely responsible for verifying compliance with specific online game terms of service.

3. **No Affiliation**:
   `Cedryu Flow` is not affiliated with, endorsed by, or sponsored by Valve Corporation, Khronos Group, NVIDIA Corporation, Advanced Micro Devices, Inc. (AMD), Intel Corporation, or Microsoft Corporation. Product names are used strictly for factual compatibility identification.

4. **No Warranty**:
   This software is provided "AS IS" without warranty of any kind under the Apache License, Version 2.0.
