"""Replaces Chroma's usage reporting, which is not thread safe: reads running at
the same time could fail with a KeyError from its event counter, even with
reporting turned off."""
from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class NoTelemetry(ProductTelemetryClient):
    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        pass
