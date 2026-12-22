"""Figure style: uses the authors' ``study_style`` package when it is installed, else matplotlib defaults.

``study_style`` only sets fonts, line weights and colors; nothing here changes a result. Without it,
figures keep their sizes, colors and labels but use matplotlib's default fonts and line widths.
"""
from dataclasses import dataclass
from typing import Literal

from matplotlib.colors import to_rgba

try:
    from study_style import (
        FIG_SIZE_SINGLE,
        LEARNER1_RGBA,
        LEARNER2_RGBA,
        MARKERS,
        MEAN_COLOR,
        METHOD2COLOR,
        METHOD2NAME,
        METHODS,
        MODEL_STYLE,
        OBSERVED_COLOR,
        REF_COLOR,
        SERIES_COLOR,
        apply_study_style,
        apply_venue_style,
        model_style,
        venue,
    )
except ImportError:
    PT = 1 / 72.27  # inches per TeX point

    @dataclass(frozen=True)
    class Venue:
        name: str
        text: float  # \textwidth, pt
        column: float  # \columnwidth, pt
        body: float  # body font, pt
        caption: float  # caption font, pt

        def width(self, span: Literal["text", "column"] | float = "text") -> float:
            if span == "text":
                return self.text * PT
            if span == "column":
                return self.column * PT
            return float(span) * self.text * PT

        @property
        def marks(self) -> dict[str, float]:
            f = self.caption
            return {"ms": .5625 * f, "mew": .0625 * f, "line": .175 * f, "interval": .125 * f,
                    "ref": .1 * f, "spine": .1 * f, "grid": .075 * f}

    _VENUES = {"edm": Venue("acm-sigconf", text=506.295, column=241.1475, body=9, caption=9),
               "aied": Venue("llncs", text=347.12354, column=347.12354, body=10, caption=9)}

    def venue(name: str) -> Venue:
        """Page geometry of a venue (edm or aied), so figures are saved at their printed size."""
        return _VENUES[name.lower()]

    def apply_study_style(*args, **kwargs) -> None:
        """Without study_style, keep matplotlib's defaults."""

    def apply_venue_style(name: str, **kwargs) -> Venue:
        return venue(name)

    METHOD2NAME = {"egal": "Egalitarian", "ks": "Kalai-Smorodinsky", "nash": "Nash", "util": "Utilitarian"}
    METHOD2COLOR = {"util": "#eb6834", "nash": "#1baf7a", "ks": "#eda100", "egal": "#8c5ecb"}
    METHODS = ["util", "nash", "ks", "egal"]
    MARKERS = [(3, 0, 0), (4, 0, 0), (5, 0, 0), (6, 0, 0)]
    SERIES_COLOR = OBSERVED_COLOR = "#2a78d6"
    REF_COLOR = "#888888"
    MEAN_COLOR = "#1a1a1a"
    LEARNER1_RGBA = to_rgba(MEAN_COLOR, alpha=0.5)
    LEARNER2_RGBA = to_rgba(REF_COLOR, alpha=0.7)
    FIG_SIZE_SINGLE = (122 / 25.4, 2.4)
    MODEL_STYLE = {
        "gemini-3.5-flash-lite": {"color": "#2a78d6", "marker": "o", "label": "Gemini 3.5 Flash-Lite"},
        "gpt-6-luna": {"color": "#1a1a1a", "marker": "D", "label": "GPT-6 Luna"},
        "claude-haiku-5-5": {"color": "#d97757", "marker": "^", "label": "Claude Haiku 5.5"},
    }

    def model_style(model: str) -> dict[str, str]:
        return MODEL_STYLE.get(model, {"color": SERIES_COLOR, "marker": "o", "label": model})
