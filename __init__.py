from .nodes import (
    AIMZ_AutoMultiplePad,
    AIMZ_AutoMultipleUnpad,
    AIMZ_FreezeFramePad,
    AIMZ_AudioSilencePad,
    AIMZ_FallbackSwitch,
    AIMZ_VAEColorMatch,
    AIMZ_PreviewImageNoneSafe,
    AIMZ_SelectiveGroupBypasser,
    AIMZ_VideoDurationSelector,
    AIMZ_CelAnimationRate,
)

NODE_CLASS_MAPPINGS = {
    "AIMZ_AutoMultiplePad": AIMZ_AutoMultiplePad,
    "AIMZ_AutoMultipleUnpad": AIMZ_AutoMultipleUnpad,
    "AIMZ_FreezeFramePad": AIMZ_FreezeFramePad,
    "AIMZ_AudioSilencePad": AIMZ_AudioSilencePad,
    "AIMZ_FallbackSwitch": AIMZ_FallbackSwitch,
    "AIMZ_VAEColorMatch": AIMZ_VAEColorMatch,
    "AIMZ_PreviewImageNoneSafe": AIMZ_PreviewImageNoneSafe,
    "AIMZ_SelectiveGroupBypasser": AIMZ_SelectiveGroupBypasser,
    "AIMZ_VideoDurationSelector": AIMZ_VideoDurationSelector,
    "AIMZ_CelAnimationRate": AIMZ_CelAnimationRate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIMZ_AutoMultiplePad": "AIMZ Auto Multiple Pad",
    "AIMZ_AutoMultipleUnpad": "AIMZ Auto Multiple Unpad",
    "AIMZ_FreezeFramePad": "AIMZ Freeze Frame Pad",
    "AIMZ_AudioSilencePad": "AIMZ Audio Silence Pad",
    "AIMZ_FallbackSwitch": "AIMZ Fallback Switch (Any Type)",
    "AIMZ_VAEColorMatch": "AIMZ VAE Color Match",
    "AIMZ_PreviewImageNoneSafe": "AIMZ Preview Image (None Safe)",
    "AIMZ_SelectiveGroupBypasser": "AIMZ Selective Group Bypasser",
    "AIMZ_VideoDurationSelector": "AIMZ Video Duration Selector",
    "AIMZ_CelAnimationRate": "AIMZ Cel Animation Rate (2-Koma / Frame Hold)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
