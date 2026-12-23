"""Coding presets shared by the stdlib CLI, tray and governor."""

from typing import NamedTuple


class CodingContext(NamedTuple):
    tokens: int
    cache: str

    @property
    def label(self) -> str:
        precision = "FP16" if self.cache == "f16" else "Q8"
        return f"{self.tokens // 1024}K {precision}"


CODING_CONTEXTS = {
    "32k": CodingContext(32768, "f16"),
    "64k": CodingContext(65536, "f16"),
    "128k": CodingContext(131072, "f16"),
    "128k-q8": CodingContext(131072, "q8_0"),
    "256k-fp16": CodingContext(262144, "f16"),
    "256k-q8": CodingContext(262144, "q8_0"),
    "512k": CodingContext(524288, "q8_0"),
}
