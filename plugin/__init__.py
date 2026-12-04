"""sarathi-graph memory provider plugin."""
from .provider import SarathiGraphProvider


def register(ctx) -> SarathiGraphProvider:
    inst = SarathiGraphProvider()
    ctx.register_memory_provider(inst)
    return inst


__all__ = ["SarathiGraphProvider", "register"]
