"""Voice Noah — 100% free, local-first JARVIS/Ultron-style AI voice companion.

Note: Subpackages (audio, brain, tts, actions, rgb, hud, app, main) are
intentionally NOT imported eagerly here so lightweight/headless imports and
parallel module loading stay isolated and fast.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
