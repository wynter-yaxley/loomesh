"""Choose the same Cycles compute device for scan previews and exported scenes."""

from typing import Any


def select_device(context: Any, preference: str = "AUTO") -> str:
    if preference != "CPU":
        prefs = context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA") if preference == "AUTO" else (preference,):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
            except (TypeError, RuntimeError):
                continue
            matched = [d for d in prefs.devices if d.type == backend]
            if matched:
                for device in prefs.devices:
                    device.use = device.type == backend
                context.scene.cycles.device = "GPU"
                return f"GPU/{backend} ({matched[0].name})"
    context.scene.cycles.device = "CPU"
    return "CPU"
