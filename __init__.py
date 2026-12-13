"""comfyui-scenestream: frames in and out of ComfyUI as live streams (ACEScct or sRGB codes, HTJ2K).

Install: this folder in ComfyUI/custom_nodes/ and `pip install imagecodecs` into the ComfyUI Python
(README.md). Gear Comp's AI Workflow node is the reference client.
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from . import stream_server

stream_server.install_into_comfy()

WEB_DIRECTORY = None
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
