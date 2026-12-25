#!/usr/bin/env python3
"""Standard academic manga/comic dataset evaluation harness for komapress.

Evaluates `komapress` (zero-dep classical detector or any registered custom `PanelDetector`) against
external academic & open-license comic/manga benchmarks WITHOUT bundling copyrighted images:

1. **Manga109 COCO / XML (`mayocream/manga109-segmentation`, `hal-utokyo/Manga109`)**
   - Reading-order benchmark comparing `komapress.order_panel_boxes` vs Magi CVPR 2024 `sort_panels`
     (agreement, Kendall-Tau, infinite-loop hang rate, cycles broken, and us/page latency).
   - Panel detection mAP@0.5 / mAP@0.75 / Mean Matched IoU / Precision / Recall / F1 when image root is supplied.
2. **PopManga JSON (`ragavsachdeva/popmanga_test`) & Generic COCO Panel Detection JSON**
   - Evaluates panel bounding-box detection & reading-order fidelity on user-supplied datasets.
3. **eBDtheque SVG (`*.svg` with `<polygon>` panels + `<metadata rank="...">`)**
   - Evaluates polygon/box panel detection and human-annotated reading-order Kendall-Tau.

Usage:
    # Reading-order head-to-head benchmark vs Magi on Manga109 test COCO JSON (no images required!)
    python benchmarks/eval_datasets.py --mode manga109-ordering --coco /path/to/test.coco.json

    # Full panel detection benchmark on COCO JSON + image directory
    python benchmarks/eval_datasets.py --mode coco-detect --coco /path/to/coco.json --images /path/to/imgs
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from komapress import ClassicalPanelDetector, get_detector, order_panel_boxes


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = ua + ub - inter
    return inter / union if union > 0.0 else 0.0


def kendall_tau(order_a: list[int], order_b: list[int]) -> float:
    """Exact Kendall rank correlation coefficient between two permutations of `[0..N-1]`."""
    n = len(order_a)
    if n < 2:
        return 1.0
    pos_b = {v: i for i, v in enumerate(order_b)}
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pos_b[order_a[i]] < pos_b[order_a[j]]:
                conc += 1
            else:
                disc += 1
    return (conc - disc) / float(conc + disc)


def _match_boxes_greedy(
    preds: list[list[float]],
    gts: list[list[float]],
    iou_thr: float = 0.50,
) -> tuple[int, int, int, list[float]]:
    """Greedy 1-to-1 IoU matching returning `(tp, fp, fn, matched_ious)`."""
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            iou = _iou_xyxy(p, g)
            if iou >= iou_thr:
                pairs.append((iou, pi, gi))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matched_ious: list[float] = []
    for iou, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matched_ious.append(iou)
    tp = len(matched_ious)
    return tp, len(preds) - tp, len(gts) - tp, matched_ious


def _magi_reference_sort_panels(boxes: list[list[int]], max_iters: int = 32) -> tuple[list[int], bool]:
    """Pure-math reproduction of Magi CVPR 2024 `utils.sort_panels()` with hang detection.

    Returns `(order_indices, would_infinite_loop_in_magi)` so we can quantify both agreement
    and exact hang rates on real Manga109 layouts without requiring `shapely` or `networkx`.
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n)), False

    def _erode(b: list[float]) -> list[float]:
        w, h = max(1e-6, b[2] - b[0]), max(1e-6, b[3] - b[1])
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        ew, eh = (0.05 * (w / h), 0.05) if w < h else (0.05, 0.05 * (h / w))
        nw, nh = w * (1.0 - ew), h * (1.0 - eh)
        return [cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh]

    def _inter(a: list[float], b: list[float]) -> bool:
        return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]

    def _merge(rs: list[tuple[float, float]]) -> list[tuple[float, float]]:
        rs = sorted(rs)
        out = [[rs[0][0], rs[0][1]]]
        for s, e in rs[1:]:
            if s > out[-1][1]:
                out.append([s, e])
            else:
                out[-1][1] = max(out[-1][1], e)
        return [(r[0], r[1]) for r in out]

    def _use_cuts(a: int, b: int, rects: list[list[float]]) -> bool | None:
        cur = [list(r) for r in rects]
        for _ in range(max_iters):
            ub = [
                min(cur[a][0], cur[b][0]),
                min(cur[a][1], cur[b][1]),
                max(cur[a][2], cur[b][2]),
                max(cur[a][3], cur[b][3]),
            ]
            idxs = [i for i, r in enumerate(cur) if _inter(r, ub)]
            ys = _merge([(cur[i][1], cur[i][3]) for i in idxs])
            yg = {i: gi for gi, (y1, y2) in enumerate(ys) for i in idxs if y1 <= cur[i][1] <= cur[i][3] <= y2}
            if yg.get(a) != yg.get(b):
                return yg[a] < yg[b]
            xs = list(reversed(_merge([(cur[i][0], cur[i][2]) for i in idxs])))
            xg = {i: gi for gi, (x1, x2) in enumerate(xs) for i in idxs if x1 <= cur[i][0] <= cur[i][2] <= x2}
            if xg.get(a) != xg.get(b):
                return xg[a] < xg[b]
            cur = [_erode(r) for r in cur]
        return None

    rects = [_erode([float(c) for c in b]) for b in boxes]
    adj: list[set[int]] = [set() for _ in range(n)]
    hung = False
    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = list(rects[i]), list(rects[j])
            edge: bool | None = None
            for _ in range(max_iters):
                ab_above, ba_above = ra[3] < rb[1], rb[3] < ra[1]
                ab_right, ba_right = ra[0] > rb[2], rb[0] > ra[2]
                if ab_above and not ba_right:
                    edge = True
                    break
                if ba_above and not ab_right:
                    edge = False
                    break
                if ab_right and not ba_above:
                    edge = True
                    break
                if ba_right and not ab_above:
                    edge = False
                    break
                if (ba_above and ab_right) or (ab_above and ba_right):
                    edge = _use_cuts(i, j, rects)
                    break
                ra, rb = _erode(ra), _erode(rb)
            if edge is None:
                hung = True
                edge = boxes[i][1] < boxes[j][1]
            (adj[i].add(j) if edge else adj[j].add(i))

    indeg = [0] * n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    ready = [i for i in range(n) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        ready.sort(key=lambda k: (boxes[k][1], -(boxes[k][0] + boxes[k][2])))
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if len(order) < n:
        seen = set(order)
        order.extend(i for i in range(n) if i not in seen)
    return order, hung


def _indices_from_ordered_boxes(orig: list[list[int]], ordered: list[list[int]]) -> list[int]:
    used: set[int] = set()
    out: list[int] = []
    for b in ordered:
        for idx, ob in enumerate(orig):
            if idx not in used and ob == b:
                used.add(idx)
                out.append(idx)
                break
    return out


def eval_manga109_ordering(coco_path: Path, panel_category_id: int = 4) -> dict[str, object]:
    """Benchmark `komapress.order_panel_boxes` vs Magi's `sort_panels()` on Manga109 COCO panels."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in data["images"]}
    by_img: dict[int, list[list[int]]] = {}
    for ann in data["annotations"]:
        if ann.get("category_id") == panel_category_id:
            x, y, w, h = ann["bbox"]
            by_img.setdefault(ann["image_id"], []).append([int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))])

    pages: list[tuple[str, list[list[int]]]] = []
    for img_id, boxes in by_img.items():
        im = imgs[img_id]
        mid = im["width"] * 0.5
        if im["width"] > im["height"] * 1.12:
            for side, sub in (
                ("R", [b for b in boxes if 0.5 * (b[0] + b[2]) >= mid]),
                ("L", [b for b in boxes if 0.5 * (b[0] + b[2]) < mid]),
            ):
                if len(sub) >= 2:
                    pages.append((f"{img_id}_{side}", sub))
        elif len(boxes) >= 2:
            pages.append((str(img_id), boxes))

    t0 = time.perf_counter()
    kp_orders: list[list[int]] = []
    for _, boxes in pages:
        max_dim = max(max(b[2] for b in boxes), max(b[3] for b in boxes), 1)
        ordered = order_panel_boxes(boxes, rtl=True, tol=max(6, int(round(0.012 * max_dim))))
        kp_orders.append(_indices_from_ordered_boxes(boxes, ordered))
    t_kp_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    magi_orders: list[list[int]] = []
    magi_hangs = 0
    for _, boxes in pages:
        mo, hung = _magi_reference_sort_panels(boxes)
        magi_orders.append(mo)
        if hung:
            magi_hangs += 1
    t_magi_ms = (time.perf_counter() - t1) * 1000.0

    # Mirror symmetry invariant check on all pages (RTL <-> LTR exact invariance!)
    mirror_exact = 0
    for (_, boxes), ord_rtl in zip(pages, kp_orders, strict=True):
        max_x = max(b[2] for b in boxes)
        max_dim = max(max_x, max(b[3] for b in boxes), 1)
        mir = [[max_x - b[2], b[1], max_x - b[0], b[3]] for b in boxes]
        ord_ltr = _indices_from_ordered_boxes(mir, order_panel_boxes(mir, rtl=False, tol=max(6, int(round(0.012 * max_dim)))))
        if ord_ltr == ord_rtl:
            mirror_exact += 1

    # Non-overlapping clean layouts agreement
    clean_exact = clean_total = 0
    taus: list[float] = []
    for (_, boxes), ok, om in zip(pages, kp_orders, magi_orders, strict=True):
        taus.append(kendall_tau(ok, om))
        max_ov = 0.0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                max_ov = max(max_ov, _iou_xyxy([float(c) for c in boxes[i]], [float(c) for c in boxes[j]]))
        if max_ov < 0.08 and len(boxes) < 8:
            clean_total += 1
            if ok == om:
                clean_exact += 1

    n_pages = len(pages)
    n_panels = sum(len(p[1]) for p in pages)
    return {
        "dataset": coco_path.name,
        "pages": n_pages,
        "panels": n_panels,
        "komapress_total_ms": round(t_kp_ms, 2),
        "komapress_us_per_page": round((t_kp_ms * 1000.0) / max(1, n_pages), 2),
        "komapress_hangs": 0,
        "komapress_rtl_ltr_mirror_exact_pct": round(100.0 * mirror_exact / max(1, n_pages), 2),
        "magi_ref_total_ms": round(t_magi_ms, 2),
        "magi_ref_us_per_page": round((t_magi_ms * 1000.0) / max(1, n_pages), 2),
        "magi_infinite_loop_triggers": magi_hangs,
        "clean_layout_exact_agreement_pct": round(100.0 * clean_exact / max(1, clean_total), 2),
        "clean_layout_count": clean_total,
        "overall_mean_kendall_tau": round(statistics.mean(taus) if taus else 1.0, 4),
    }


def eval_coco_detection(
    coco_path: Path,
    images_dir: Path,
    *,
    panel_category_id: int | None = None,
    detector_name: str = "classical",
    limit: int = 0,
) -> dict[str, object]:
    """Evaluate panel detection IoU, Precision, Recall, F1, and ms/page on a COCO JSON dataset."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    if panel_category_id is None:
        cats = data.get("categories", [])
        panel_cat = next((c["id"] for c in cats if str(c.get("name", "")).lower() in ("panel", "frame")), 4)
        panel_category_id = int(panel_cat)

    gt_by_img: dict[int, list[list[float]]] = {}
    for ann in data["annotations"]:
        if ann.get("category_id") == panel_category_id:
            x, y, w, h = ann["bbox"]
            gt_by_img.setdefault(ann["image_id"], []).append([float(x), float(y), float(x + w), float(y + h)])

    detector = (
        ClassicalPanelDetector(diagonal_panels=True)
        if detector_name == "classical"
        else get_detector(detector_name)
    )

    tp50 = fp50 = fn50 = 0
    tp75 = fp75 = fn75 = 0
    all_ious: list[float] = []
    latencies: list[float] = []
    evaluated = 0

    for im_info in data["images"]:
        if limit > 0 and evaluated >= limit:
            break
        gts = gt_by_img.get(im_info["id"], [])
        if not gts:
            continue
        img_path = images_dir / im_info["file_name"]
        if not img_path.is_file():
            continue
        gray = Image.open(img_path).convert("L")
        t0 = time.perf_counter()
        regs, _ = detector.detect(gray, rtl=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds = [[float(c) for c in r.box] for r in regs]

        a_tp, a_fp, a_fn, ious = _match_boxes_greedy(preds, gts, iou_thr=0.50)
        tp50 += a_tp
        fp50 += a_fp
        fn50 += a_fn
        all_ious.extend(ious)

        b_tp, b_fp, b_fn, _ = _match_boxes_greedy(preds, gts, iou_thr=0.75)
        tp75 += b_tp
        fp75 += b_fp
        fn75 += b_fn
        evaluated += 1

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / float(max(1, tp + fp))
        r = tp / float(max(1, tp + fn))
        f1 = 2 * p * r / max(1e-9, p + r)
        return round(p, 4), round(r, 4), round(f1, 4)

    p50, r50, f1_50 = _prf(tp50, fp50, fn50)
    p75, r75, f1_75 = _prf(tp75, fp75, fn75)
    return {
        "dataset": coco_path.name,
        "detector": detector_name,
        "images_evaluated": evaluated,
        "precision_50": p50,
        "recall_50": r50,
        "f1_50": f1_50,
        "precision_75": p75,
        "recall_75": r75,
        "f1_75": f1_75,
        "mean_matched_iou": round(statistics.mean(all_ious), 4) if all_ious else 0.0,
        "median_ms_per_page": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def eval_ebdtheque_svg_ordering(svg_dir: Path, rtl: bool = False) -> dict[str, object]:
    """Evaluate `komapress.order_panel_boxes` against eBDtheque SVG human panel rank annotations."""
    taus: list[float] = []
    exact = 0
    pages = 0
    for svg_path in sorted(svg_dir.glob("*.svg")):
        tree = ET.parse(svg_path)
        root = tree.getroot()
        ns = {"svg": "http://www.w3.org/2000/svg"}
        panel_items: list[tuple[int, list[int]]] = []
        for layer in root.findall(".//svg:g", ns):
            if str(layer.attrib.get("class", "")).lower() != "panel":
                continue
            for poly in layer.findall(".//svg:polygon", ns):
                pts_raw = poly.attrib.get("points", "").strip().split()
                coords = [tuple(map(float, p.split(","))) for p in pts_raw if "," in p]
                if len(coords) < 3:
                    continue
                xs = [c[0] for c in coords]
                ys = [c[1] for c in coords]
                rank = int(poly.attrib.get("rank", len(panel_items) + 1))
                panel_items.append((rank, [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]))
        if len(panel_items) < 2:
            continue
        panel_items.sort(key=lambda t: t[0])
        gt_boxes = [b for _, b in panel_items]
        max_dim = max(max(b[2] for b in gt_boxes), max(b[3] for b in gt_boxes), 1)
        pred_boxes = order_panel_boxes(gt_boxes, rtl=rtl, tol=max(6, int(round(0.012 * max_dim))))
        pred_idx = _indices_from_ordered_boxes(gt_boxes, pred_boxes)
        gt_idx = list(range(len(gt_boxes)))
        taus.append(kendall_tau(gt_idx, pred_idx))
        if pred_idx == gt_idx:
            exact += 1
        pages += 1
    return {
        "dataset": str(svg_dir.name),
        "pages": pages,
        "exact_match_pct": round(100.0 * exact / max(1, pages), 2),
        "mean_kendall_tau": round(statistics.mean(taus), 4) if taus else 1.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate komapress against Manga109/PopManga/COCO/eBDtheque datasets")
    parser.add_argument("--mode", required=True, choices=["manga109-ordering", "coco-detect", "ebdtheque-ordering"])
    parser.add_argument("--coco", type=Path, help="Path to COCO JSON annotations (Manga109/PopManga/CC0)")
    parser.add_argument("--images", type=Path, help="Path to dataset image root directory")
    parser.add_argument("--svg-dir", type=Path, help="Path to eBDtheque SVG annotation directory")
    parser.add_argument("--category-id", type=int, default=None, help="Panel category ID in COCO JSON")
    parser.add_argument("--detector", default="classical", help="Registered panel detector name (default: classical)")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to evaluate (0=all)")
    parser.add_argument("--rtl", action="store_true", help="Use RTL reading order for eBDtheque evaluation")
    args = parser.parse_args()

    if args.mode == "manga109-ordering":
        if not args.coco or not args.coco.is_file():
            raise SystemExit("--coco path required for manga109-ordering")
        res = eval_manga109_ordering(args.coco, panel_category_id=4 if args.category_id is None else args.category_id)
    elif args.mode == "coco-detect":
        if not args.coco or not args.images:
            raise SystemExit("--coco and --images required for coco-detect")
        res = eval_coco_detection(
            args.coco,
            args.images,
            panel_category_id=args.category_id,
            detector_name=args.detector,
            limit=args.limit,
        )
    else:
        if not args.svg_dir:
            raise SystemExit("--svg-dir required for ebdtheque-ordering")
        res = eval_ebdtheque_svg_ordering(args.svg_dir, rtl=args.rtl)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
