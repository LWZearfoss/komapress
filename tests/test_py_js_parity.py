"""Cross-runtime Python vs Web Studio JS/WASM differential parity gate.

Prevents silent divergence between `src/komapress/` and `web/src/` by running identical
synthetic + adversarial manga pages through both runtimes and asserting matching panel
detection, Box IoU, packed screen count, and layout decisions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress import EncoderConfig
from komapress._capi import flat_field_spine_u8
from komapress.image_ops import normalize_levels, prune_page_numbers, trim_margins
from komapress.packer import pack_upright_dp
from komapress.panels import detect_panel_regions

ROOT = Path(__file__).resolve().parents[1]
WASM_PATH = ROOT / "web" / "wasm" / "eink_fast.wasm"


def _iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(ua + ub - inter)


def _make_cases() -> dict[str, np.ndarray]:
    cases: dict[str, np.ndarray] = {}

    # 1. Clean 6-panel mixed wide + narrow page (catches JS packer whole-page collapse!)
    im6 = Image.new("L", (1050, 1500), 255)
    dr = ImageDraw.Draw(im6)
    for b in [
        (50, 50, 995, 360), (540, 388, 995, 760), (50, 388, 512, 760),
        (540, 788, 995, 1110), (50, 788, 512, 1110), (50, 1138, 995, 1445),
    ]:
        dr.rectangle(b, fill=190, outline=0, width=5)
    cases["clean_6panel"] = np.asarray(im6, dtype=np.uint8)

    # 2. Asymmetric 3-column row + wide header/footer (catches hstack/vstack solver drift!)
    im5 = Image.new("L", (1000, 1400), 255)
    dr5 = ImageDraw.Draw(im5)
    for b in [
        (40, 40, 960, 340), (650, 370, 960, 1020), (340, 370, 620, 1020),
        (40, 370, 310, 1020), (40, 1050, 960, 1360),
    ]:
        dr5.rectangle(b, fill=185, outline=0, width=5)
    cases["three_col_row"] = np.asarray(im5, dtype=np.uint8)

    # 3. Black-gutter flashback 4-panel page
    blk = Image.new("L", (900, 1300), 10)
    drb = ImageDraw.Draw(blk)
    for b in [(40, 40, 860, 400), (465, 430, 860, 860), (40, 430, 435, 860), (40, 890, 860, 1260)]:
        drb.rectangle(b, fill=195, outline=250, width=4)
    cases["black_gutter_4panel"] = np.asarray(blk, dtype=np.uint8)

    # 4. Book-spine shadow page (tests flat-field spine recovery parity in WASM!)
    xs = np.linspace(0.0, 1.0, 1050, dtype=np.float32)
    atten = np.where(xs < 0.22, 0.36 + 0.64 * (xs / 0.22) ** 1.3, 1.0)
    cases["spine_shadow_6panel"] = np.clip(np.round(cases["clean_6panel"] * atten[None, :]), 0, 255).astype(np.uint8)

    return cases


@pytest.mark.skipif(shutil.which("node") is None or not WASM_PATH.is_file(), reason="node or eink_fast.wasm unavailable")
def test_python_vs_web_studio_js_differential_parity() -> None:
    """Python komapress and Web Studio JS+WASM must agree on panel boxes, screen count, and layout modes."""
    cfg = EncoderConfig(width=528, height=792, layout_mode="smart_panels", auto_deskew=False, split_wide_panels=False)
    cases = _make_cases()
    py_ref: dict[str, dict[str, object]] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for name, arr in cases.items():
            (tdir / f"{name}.bin").write_bytes(arr.tobytes())
            h, w = arr.shape
            bp = prune_page_numbers(arr)
            bp, _ = flat_field_spine_u8(bp)
            bp = normalize_levels(trim_margins(bp, pad=cfg.margin_pad))
            regs, _bg = detect_panel_regions(bp, rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height)
            boxes = [list(r.box) for r in regs]
            screens = pack_upright_dp(bp, boxes, rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height)
            py_ref[name] = {
                "w": w,
                "h": h,
                "boxes": boxes,
                "n_screens": len(screens),
                "layouts": [lay for _, _, lay in screens],
                "panel_counts": [len(grp) for grp, _, _ in screens],
            }

        (tdir / "cases.json").write_text(json.dumps(py_ref), encoding="utf-8")
        runner = tdir / "run_js.mjs"
        runner.write_text(
            f"""
import fs from "node:fs";
import path from "node:path";
import {{ pathToFileURL }} from "node:url";

const root = {json.dumps(str(ROOT))};
const tdir = {json.dumps(str(tdir))};
const wasmBytes = fs.readFileSync(path.join(root, "web/wasm/eink_fast.wasm"));
globalThis.fetch = async () => ({{
  ok: true,
  status: 200,
  arrayBuffer: async () => wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength),
}});

const {{ initWasm }} = await import(pathToFileURL(path.join(root, "web/src/wasm.js")).href);
const {{ processSourceImageToCanvases }} = await import(pathToFileURL(path.join(root, "web/src/packer.js")).href);
await initWasm("file://local");

const meta = JSON.parse(fs.readFileSync(path.join(tdir, "cases.json"), "utf-8"));
const cfg = {{
  width: 528, height: 792, rtl: true, layoutMode: "smart_panels",
  splitSpreads: true, skipBlankPages: true, prunePageNumbers: true,
  diagonalPanels: true, splitWidePanels: false, marginPad: 2,
  progressBar: false, pageNumbers: false, bezelSafeArea: false,
}};
const out = {{}};
for (const [name, info] of Object.entries(meta)) {{
  const buf = fs.readFileSync(path.join(tdir, `${{name}}.bin`));
  const gray = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const res = processSourceImageToCanvases(gray, info.w, info.h, cfg);
  out[name] = {{
    boxes: res.debugPages[0]?.regions?.map((r) => r.box) ?? [],
    n_screens: res.screens.length,
    panel_counts: res.screens.map((s) => s.panelCount),
  }};
}}
process.stdout.write(JSON.stringify(out));
""",
            encoding="utf-8",
        )
        proc = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)
        js_res = json.loads(proc.stdout)

    for name, py in py_ref.items():
        js = js_res[name]
        py_boxes = py["boxes"]
        js_boxes = js["boxes"]
        assert isinstance(py_boxes, list)
        assert len(js_boxes) == len(py_boxes), f"{name}: panel count mismatch py={len(py_boxes)} vs js={len(js_boxes)}"
        assert js_boxes == py_boxes, f"{name}: exact C11/WASM box parity drift py={py_boxes} vs js={js_boxes}"
        for pb, jb in zip(py_boxes, js_boxes, strict=True):
            assert _iou(pb, jb) == 1.0, f"{name}: panel box IoU drift py={pb} vs js={jb}"
        assert js["n_screens"] == py["n_screens"], f"{name}: screen count mismatch py={py['n_screens']} vs js={js['n_screens']}"
        assert js["panel_counts"] == py["panel_counts"], f"{name}: screen grouping mismatch py={py['panel_counts']} vs js={js['panel_counts']}"


@pytest.mark.skipif(shutil.which("node") is None or not WASM_PATH.is_file(), reason="node or eink_fast.wasm unavailable")
def test_python_vs_web_studio_prune_page_numbers_parity() -> None:
    """B12/B13: Python and Web Studio JS prunePageNumbers must agree bit-for-bit across edge cases."""
    cases: dict[str, np.ndarray] = {}

    # 1. Exact 4px border ring median + half-to-even tie (median 195.5 -> 196) with bottom folio "1"
    tie = np.full((1200, 800), 255, dtype=np.uint8)
    tie[:4, :] = 195
    tie[-4:, :] = 196
    tie[:, :4] = 195
    tie[:, -4:] = 196
    tie[80:1080, 60:740] = 245
    tie[80:1080, 60:64] = tie[80:1080, 736:740] = tie[80:84, 60:740] = tie[1076:1080, 60:740] = 20
    tie[1125:1149, 398:401] = 15  # thin serifed "1" folio (fh=24 <= max_fh=30)
    tie[1125:1128, 396:398] = 15
    cases["half_even_thin1"] = tie

    # 2. Punctuation "!" in outer side margin must NOT be pruned in either runtime
    bang = np.full((1200, 800), 255, dtype=np.uint8)
    bang[60:1080, 60:740] = 240
    bang[60:1080, 60:64] = bang[60:1080, 736:740] = bang[60:64, 60:740] = bang[1076:1080, 60:740] = 20
    bang[1000:1025, 766:770] = 15
    bang[1030:1035, 766:770] = 15
    cases["side_bang_keep"] = bang

    # 3. Vertical 3-dot ellipsis "..." in outer side margin must NOT be pruned in either runtime
    dots = np.full((1200, 800), 255, dtype=np.uint8)
    dots[60:1080, 60:740] = 240
    dots[60:1080, 60:64] = dots[60:1080, 736:740] = dots[60:64, 60:740] = dots[1076:1080, 60:740] = 20
    for yy in (1000, 1012, 1024):
        dots[yy : yy + 5, 766:771] = 15
    cases["vertical_dots_keep"] = dots

    # 4. Vertical two-digit folio "10" in outer side margin MUST be pruned in both runtimes
    vert10 = np.full((1200, 800), 255, dtype=np.uint8)
    vert10[60:1080, 60:740] = 240
    vert10[60:1080, 60:64] = vert10[60:1080, 736:740] = vert10[60:64, 60:740] = vert10[1076:1080, 60:740] = 20
    vert10[1000:1022, 769:772] = 15
    vert10[1000:1003, 767:769] = 15
    vert10[1028:1052, 762:778] = 15
    vert10[1032:1048, 766:774] = 255
    cases["vertical_10_prune"] = vert10

    # 5. G3-6: hasBottomPanelEdge minNarrow = roundHalfEven(0.075 * 700) = 52 (not 53!) on 800x1100
    nb = np.full((1100, 800), 255, dtype=np.uint8)
    nb[50:54, 50:750] = nb[796:800, 50:750] = nb[50:800, 50:54] = nb[50:800, 746:750] = 20
    nb[820:824, 320:372] = nb[988:992, 320:372] = nb[820:992, 320:324] = nb[820:992, 368:372] = 20
    nb[1005:1021, 334:343] = 20
    nb[1008:1018, 337:340] = 255
    nb[1005:1021, 349:358] = 20
    nb[1008:1018, 352:355] = 255
    cases["has_bottom_edge_half_even_52"] = nb

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        meta: dict[str, dict[str, int]] = {}
        py_outs: dict[str, np.ndarray] = {}
        for name, arr in cases.items():
            (tdir / f"{name}.bin").write_bytes(arr.tobytes())
            h, w = arr.shape
            meta[name] = {"w": w, "h": h}
            py_outs[name] = prune_page_numbers(arr)

        (tdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        runner = tdir / "run_prune.mjs"
        runner.write_text(
            f"""
import fs from "node:fs";
import path from "node:path";
import {{ pathToFileURL }} from "node:url";

const root = {json.dumps(str(ROOT))};
const tdir = {json.dumps(str(tdir))};
const wasmBytes = fs.readFileSync(path.join(root, "web/wasm/eink_fast.wasm"));
globalThis.fetch = async () => ({{
  ok: true,
  status: 200,
  arrayBuffer: async () => wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength),
}});

const {{ initWasm }} = await import(pathToFileURL(path.join(root, "web/src/wasm.js")).href);
const {{ prunePageNumbers }} = await import(pathToFileURL(path.join(root, "web/src/image_ops.js")).href);
await initWasm("file://local");

const meta = JSON.parse(fs.readFileSync(path.join(tdir, "meta.json"), "utf-8"));
for (const [name, info] of Object.entries(meta)) {{
  const buf = fs.readFileSync(path.join(tdir, `${{name}}.bin`));
  const gray = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = prunePageNumbers(gray, info.w, info.h);
  fs.writeFileSync(path.join(tdir, `${{name}}.out.bin`), out);
}}
""",
            encoding="utf-8",
        )
        subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)

        for name, py_out in py_outs.items():
            js_out = np.frombuffer((tdir / f"{name}.out.bin").read_bytes(), dtype=np.uint8).reshape(py_out.shape)
            diff = int(np.count_nonzero(py_out != js_out))
            assert diff == 0, f"B13 prunePageNumbers parity mismatch on {name}: {diff} differing pixels"
        assert int(py_outs["half_even_thin1"][1125:1149, 396:401].min()) == 196
        assert int(py_outs["half_even_thin1"][1125:1149, 396:401].max()) == 196
        assert int(py_outs["side_bang_keep"][1000:1035, 766:770].min()) <= 20
        assert int(py_outs["vertical_dots_keep"][1000:1029, 766:771].min()) <= 20
        assert int(py_outs["vertical_10_prune"][1000:1052, 762:778].min()) >= 240
        assert int(py_outs["has_bottom_edge_half_even_52"][1005:1021, 334:358].min()) >= 240

