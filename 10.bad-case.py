from ultralytics import YOLO
from pathlib import Path

IOU_THRESH = 0.5
CONF = 0.35
NMS_IOU = 0.65
IMGSZ = 640

LABEL_VAL = Path("dataset/labels/val")


def yolo_txt_line_to_xyxy(xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return [x1, y1, x2, y2]


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def read_gt_boxes(label_path, img_w, img_h):
    gt_boxes = []
    if not Path(label_path).exists():
        return gt_boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cls, xc, yc, w, h = line.split()
            cls = int(cls)
            xc, yc, w, h = map(float, (xc, yc, w, h))
            xyxy = yolo_txt_line_to_xyxy(xc, yc, w, h, img_w, img_h)
            gt_boxes.append({"cls": cls, "xyxy": xyxy})
    return gt_boxes


def read_pred_boxes(r):
    pred_boxes = []
    if r.boxes is None or len(r.boxes) == 0:
        return pred_boxes
    clss = r.boxes.cls.cpu().tolist()
    xys = r.boxes.xyxy.cpu().tolist()
    for cls, xyxy in zip(clss, xys):
        pred_boxes.append({"cls": int(cls), "xyxy": xyxy})
    return pred_boxes


def match_boxes(gt_boxes, pred_boxes, iou_thresh=IOU_THRESH):
    used_pred = set()
    tp, fn_list, wrong_list = [], [], []

    for gt in gt_boxes:
        best_pi = -1
        best_iou = 0.0
        for pi, pred in enumerate(pred_boxes):
            if pi in used_pred:
                continue
            score = iou(gt["xyxy"], pred["xyxy"])
            if score > best_iou:
                best_iou = score
                best_pi = pi

        if best_pi >= 0 and best_iou >= iou_thresh:
            used_pred.add(best_pi)
            pred = pred_boxes[best_pi]
            item = {"gt": gt, "pred": pred, "iou": best_iou}
            if gt["cls"] == pred["cls"]:
                tp.append(item)
            else:
                wrong_list.append(item)
        else:
            fn_list.append({"gt": gt, "best_iou": best_iou})

    fp_list = [pred_boxes[i] for i in range(len(pred_boxes)) if i not in used_pred]
    return tp, fn_list, wrong_list, fp_list


def main():
    model = YOLO("models/best.pt")
    predict_val = model.predict(
        source="dataset/images/val",
        conf=CONF,
        iou=NMS_IOU,
        save=False,
        device=0,
        imgsz=IMGSZ,
    )

    bad_case = {
        "miss_cls_file": {},
        "false_cls_file": {},
        "wrong_cls": {},
    }

    total_tp = total_fn = total_fp = total_wrong = 0

    for r in predict_val:
        stem = Path(r.path).stem
        img_h, img_w = r.orig_shape

        label_path = LABEL_VAL / f"{stem}.txt"
        gt_boxes = read_gt_boxes(label_path, img_w, img_h)
        pred_boxes = read_pred_boxes(r)

        tp, fn_list, wrong_list, fp_list = match_boxes(gt_boxes, pred_boxes)

        total_tp += len(tp)
        total_fn += len(fn_list)
        total_fp += len(fp_list)
        total_wrong += len(wrong_list)

        if fn_list:
            bad_case["miss_cls_file"][stem] = {
                "fn": fn_list,
                "pred_all": pred_boxes,
            }
        if fp_list:
            bad_case["false_cls_file"][stem] = {
                "fp": fp_list,
                "gt_all": gt_boxes,
            }
        if wrong_list:
            bad_case["wrong_cls"][stem] = wrong_list

    print("=" * 50)
    print("Bad case 统计（框级别）")
    print(f"TP(正常配对): {total_tp}")
    print(f"FN(漏检):     {total_fn}")
    print(f"FP(误检):     {total_fp}")
    print(f"错类:         {total_wrong}")
    print("=" * 50)
    print("Bad case 统计（图片级别）")
    print(f"有漏检的图片: {len(bad_case['miss_cls_file'])}")
    print(f"有误检的图片: {len(bad_case['false_cls_file'])}")
    print(f"有错类的图片: {len(bad_case['wrong_cls'])}")
    print("=" * 50)
    print("漏检样例 stem（前10）:", list(bad_case["miss_cls_file"].keys())[:10])
    print("误检样例 stem（前10）:", list(bad_case["false_cls_file"].keys())[:10])

    return bad_case


if __name__ == "__main__":
    bad_case = main()
