"""AMD's SMI cannot start under WSL, and vLLM uses it to count and name the cards. This answers for one RX 9060 XT.
Python loads this file by itself when its folder is on PYTHONPATH."""

try:
    import amdsmi
except ImportError:
    pass
else:
    amdsmi.amdsmi_init = lambda *a, **k: None
    amdsmi.amdsmi_shut_down = lambda *a, **k: None
    amdsmi.amdsmi_get_processor_handles = lambda: [0]
    amdsmi.amdsmi_get_gpu_asic_info = lambda handle: {
        "market_name": "AMD Radeon RX 9060 XT",
        "device_id": "0x7590",
        "target_graphics_version": "gfx1200",
    }
    amdsmi.amdsmi_get_gpu_device_uuid = lambda handle: "wsl-gpu-0"
