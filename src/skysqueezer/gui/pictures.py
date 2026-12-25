"""Explanations in pictures: the drawing helpers and the pop-up that ``regrid_help`` and ``summary_help`` share.

Every drawing is ``W`` units wide, so two fit side by side and one fills a phone."""

from dataclasses import dataclass

from nicegui import ui

from .theme import MUTED, SURFACE_2, TEXT

W, H = 380, 160
RAMP = ("#232b37", "#26364f", "#294368", "#2f5488", "#3868ad", "#427cd6", "#4c8dff", "#86b2ff", "#c9dcff")

CSS = """<style>
.rg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 36px 32px; width: 100%; }
.rg-head { font-size: var(--edh-fs-lg); font-weight: 500; line-height: 1.4; letter-spacing: normal; margin: 0 0 20px; }
.rg-grid + .rg-head { margin-top: 44px; }
.rg-fig { margin: 0; min-width: 0; }
.rg-fig svg { display: block; width: 100%; height: auto; }
.rg-fig h3 { font-size: var(--edh-fs-md); font-weight: 500; line-height: 1.4; letter-spacing: normal; margin: 0 0 12px; }
.rg-fig figcaption { color: var(--edh-muted); font-size: var(--edh-fs-sm); line-height: 1.5; margin-top: 10px; }
.rg-fig code { font-family: 'Roboto Mono', monospace; color: var(--edh-text); overflow-wrap: anywhere; }
</style>"""


@dataclass
class Figure:
    title: str
    drawing: str
    caption: str

    def html(self) -> str:
        return (f'<figure class="rg-fig"><h3>{self.title}</h3>{self.drawing}'
                f'<figcaption>{self.caption}</figcaption></figure>')


# ---------------------------------------------------------------- drawing helpers
def svg(label: str, body: str, h: float = H) -> str:
    return (f'<svg viewBox="0 0 {W} {h:g}" role="img" aria-label="{label}" font-size="13" fill="{TEXT}">{body}</svg>')


def rect(x, y, w, h, fill=SURFACE_2, stroke=MUTED, width=0.6, more="") -> str:
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" {more}/>')


def new_cell(x, y, w, h, fill="none") -> str:
    """A cell outlined in white: the one a drawing is about."""
    return rect(x, y, w, h, fill, TEXT, 2.5)


def text(x, y, s, fill=TEXT, anchor="middle", size=13, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" {more}>{s}</text>'


def arrow(x0, y0, x1, y1) -> str:
    n = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1)
    dx, dy = 7 * (x1 - x0) / n, 7 * (y1 - y0) / n
    return (f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}M{x1 - dx + dy * .7:.1f} {y1 - dy - dx * .7:.1f}L{x1:.1f} {y1:.1f}'
            f'L{x1 - dx - dy * .7:.1f} {y1 - dy + dx * .7:.1f}" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')


# ---------------------------------------------------------------- the pop-up
def show_pictures(host, title: str, sections: list[tuple[str, list[Figure]]], details: str) -> None:
    """A pop-up with the figures of each (heading, figures) section, and ``details`` (Markdown) folded under them."""
    with host, ui.dialog() as dlg, ui.card().classes("edh-card gap-3").style("width:min(880px,94vw);max-width:94vw"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label(title).classes("edh-title").props("role=heading aria-level=2")
            ui.button(icon="close", on_click=dlg.close).props('flat round aria-label="Close"')
        with ui.scroll_area().classes("w-full h-[76vh]"), ui.column().classes("w-full gap-6 pr-3"):
            ui.html(CSS + "".join((f'<h2 class="rg-head">{head}</h2>' if head else "") + '<div class="rg-grid">'
                                  + "".join(f.html() for f in figs) + "</div>" for head, figs in sections),
                    sanitize=False).classes("w-full")
            with ui.expansion("Details and exceptions").classes("w-full"):
                ui.markdown(details).style("max-width:70ch")
    dlg.on("hide", lambda: dlg.delete())
    dlg.open()
