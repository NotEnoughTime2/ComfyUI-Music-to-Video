/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * ComfyUI shows the name of a large text box only as a hint inside it, or not at all when
 * the box has a hint of its own, and any hint is gone once something is typed. This writes
 * the name above each large text box of our nodes, where it stays.
 *
 * The name goes in the empty margin above the box, which only gives up a few pixels. So no
 * node grows, no saved workflow changes, and nothing is pushed over its neighbour.
 * ComfyUI's newer node design (Nodes 2.0) names the boxes itself and never calls draw().
 */
import { app } from "../../../scripts/app.js";

const OURS = "Geekatplay Studio";
const ROOM = 5;          // added to ComfyUI's own margin of 10
const BASELINE = 10;

function label(widget) {
  widget.element.style.marginTop = `${ROOM}px`;
  widget.element.style.height = `calc(100% - ${ROOM}px)`;

  const draw = widget.draw;
  widget.draw = function (ctx, node, width, y, ...rest) {
    draw?.call(this, ctx, node, width, y, ...rest);
    if (!this.isVisible()) return;
    ctx.save();
    ctx.font = `12px ${LiteGraph.NODE_FONT ?? "Arial"}`;
    ctx.fillStyle = LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(this.label || this.name, this.margin + 2, y + BASELINE, width - 2 * this.margin);
    ctx.restore();
  };
}

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.TextLabels",

  nodeCreated(node) {
    if (!node.constructor.nodeData?.category?.startsWith(OURS)) return;
    for (const widget of node.widgets || []) {
      if (widget.element instanceof HTMLTextAreaElement) label(widget);
    }
  },
});
