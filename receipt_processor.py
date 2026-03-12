#!/usr/bin/env python3
"""
Hybrid Receipt Processor
========================
Uses PaddleOCR for text extraction + Ollama (Qwen2-VL) for structuring.
Flags low-confidence rows for manual review.

Requirements:
    pip install paddlepaddle paddleocr ollama pillow

Ollama setup:
    ollama pull qwen2-vl

Usage:
    python receipt_processor.py                        # process ./receipts folder
    python receipt_processor.py --input ./my_receipts  # custom folder
    python receipt_processor.py --review               # re-review flagged rows only
"""

import os
import re
import csv
import json
import base64
import argparse
import unicodedata
from pathlib import Path
from datetime import datetime

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("⚠ PaddleOCR not installed. Will use vision-only mode via Ollama.")

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("⚠ ollama not installed. Run: pip install ollama")
    exit(1)


# ── Configuration ─────────────────────────────────────────────────────────────

VISION_MODEL   = "qwen2.5vl"  # change to "llava" if you prefer
FALLBACK_MODEL = "qwen2.5vl"  # used when PaddleOCR confidence is low
IMAGE_EXTS     = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

CONFIDENCE_THRESHOLDS = {
    "date":     0.8,   # stricter — wrong date ruins budget tracking
    "time":     0.5,   # nice to have but not critical
    "store":    0.6,
    "address":  0.4,   # often partially visible, be lenient
    "amount":   0.85,  # strictest — money must be right
    "currency": 0.9,
    "category": 0.5,   # loosest — easy to fix manually
}

CATEGORIES = [
    "food", "transport", "shopping", "entertainment",
    "health", "utilities", "accommodation", "other"
]

OUTPUT_CSV     = "receipts_output.csv"
FLAGGED_CSV    = "receipts_flagged.csv"
CSV_FIELDS     = ["filename", "date", "time", "store", "address", "amount", "currency",
                  "category", "confidence", "flag_reason", "raw_text"]


# ── PaddleOCR extraction ───────────────────────────────────────────────────────

def resize_for_paddle(image_path: str, max_side: int = 3500) -> str:
    """Resize image if too large for PaddleOCR, save to temp file, return path."""
    try:
        from PIL import Image
        import tempfile
        img = Image.open(image_path)
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            img.save(tmp.name)
            return tmp.name
    except Exception:
        pass
    return image_path


def extract_text_paddle(image_path: str) -> tuple[str, float]:
    """
    Returns (extracted_text, mean_confidence).
    Falls back gracefully if PaddleOCR fails.
    """
    if not PADDLE_AVAILABLE:
        return "", 0.0

    try:
        import logging, os
        logging.getLogger("ppocr").setLevel(logging.ERROR)
        resized_path = resize_for_paddle(image_path)
        ocr = PaddleOCR(lang="japan")
        result = ocr.predict(resized_path)
        if resized_path != image_path:
            try: os.unlink(resized_path)
            except: pass

        lines, confidences = [], []
        # New API returns a list of result dicts
        for res in result:
            rec_texts  = res.get("rec_texts",  [])
            rec_scores = res.get("rec_scores", [])
            for text, conf in zip(rec_texts, rec_scores):
                if text.strip():
                    lines.append(text)
                    confidences.append(conf)

        full_text = "\n".join(lines)
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return full_text, mean_conf

    except Exception as e:
        print(f"    PaddleOCR error: {e}")
        return "", 0.0


# ── Ollama structuring ─────────────────────────────────────────────────────────

def structure_with_llm(image_path: str, ocr_text: str = "") -> dict:
    """
    Sends image (+ optional OCR pre-extracted text) to Ollama.
    Returns a dict with keys: date, store, amount, currency, category, confidence_notes.
    """
    context = ""
    if ocr_text.strip():
        context = f"\n\nPre-extracted OCR text (may contain errors):\n{ocr_text}"

    prompt = f"""You are a receipt data extractor. Analyse this receipt image{' and the pre-extracted text below' if context else ''}.

Extract exactly these fields and return ONLY a raw JSON object — absolutely no markdown, no ```json fences, no explanation, just the JSON:

{{
  "date":      "YYYY-MM-DD or UNKNOWN",
  "time":      "HH:MM in 24h format or UNKNOWN",
  "store":     "Store name in English (translate if Japanese)",
  "address":   "Full store address as a single string, or UNKNOWN",
  "amount":    "Total amount as number only e.g. 1234.56",
  "currency":  "JPY or USD or EUR etc.",
  "category":  "one of: {', '.join(CATEGORIES)}",
  "confidence": {{
    "date":     0.0-1.0,
    "time":     0.0-1.0,
    "store":    0.0-1.0,
    "address":  0.0-1.0,
    "amount":   0.0-1.0,
    "currency": 0.0-1.0,
    "category": 0.0-1.0
  }},
  "notes": "any caveats e.g. 'image blurry', 'amount unclear', 'possible discount'"
}}{context}"""

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    try:
        response = ollama.chat(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [img_b64]
            }]
        )
        raw = response["message"]["content"].strip()

        # Strip any accidental markdown fences
        raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"```", "", raw).strip()

        # Extract just the JSON object if there's surrounding text
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            raw = match.group(0)

        return json.loads(raw)

    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        print(f"    Raw response was:\n---\n{raw[:500]}\n---")
        return {}
    except Exception as e:
        print(f"    Ollama error: {e}")
        return {}


# ── Confidence evaluation ──────────────────────────────────────────────────────

def evaluate_confidence(data: dict, ocr_mean_conf: float) -> tuple[float, list[str]]:
    """
    Returns (overall_confidence 0-1, list of flag reasons).
    Combines LLM self-reported confidence with OCR signal.
    """
    flags = []
    field_confs = data.get("confidence", {})

    for field, threshold in CONFIDENCE_THRESHOLDS.items():
        val   = data.get(field, "UNKNOWN")
        conf  = field_confs.get(field, 0.5)

        if val in ("UNKNOWN", "", None):
            flags.append(f"{field}=UNKNOWN")
            continue

        if conf < threshold:
            flags.append(f"{field} low confidence ({conf:.0%})")

    # Amount sanity checks
    amount_str = str(data.get("amount", ""))
    if amount_str and amount_str != "UNKNOWN":
        try:
            amt = float(amount_str.replace(",", ""))
            currency = data.get("currency", "")
            if amt <= 0:
                flags.append("amount<=0")
            elif currency == "JPY" and amt > 100_000:
                flags.append("amount unusually large for JPY")
            elif currency != "JPY" and amt > 1_000:
                flags.append("amount unusually large")
            # Flag suspiciously small JPY amounts — likely misidentified USD
            elif currency == "JPY" and amt < 100 and amt > 0:
                flags.append(f"currency may be wrong — {amt} JPY is unusually small, possibly USD")
        except ValueError:
            flags.append("amount not numeric")

    # Date sanity check
    date_str = data.get("date", "UNKNOWN")
    if date_str != "UNKNOWN":
        try:
            parsed = datetime.strptime(date_str, "%Y-%m-%d")
            if parsed.year < 2000 or parsed > datetime.now():
                flags.append(f"date out of range ({date_str})")
        except ValueError:
            flags.append(f"date format invalid ({date_str})")

    # Blend OCR confidence into overall score
    llm_confs = list(field_confs.values()) if field_confs else [0.5]
    llm_mean  = sum(llm_confs) / len(llm_confs)
    ocr_weight = 0.3 if ocr_mean_conf > 0 else 0.0
    overall   = (llm_mean * (1 - ocr_weight)) + (ocr_mean_conf * ocr_weight)

    # Only flag notes that indicate real data uncertainty, not cosmetic observations
    if data.get("notes"):
        note = data["notes"].lower()
        critical_words = ["cannot read", "unreadable", "missing", "unsure", "uncertain"]
        if any(w in note for w in critical_words):
            flags.append(f"model notes: {data['notes']}")

    return round(overall, 3), flags


# ── Per-image processing ───────────────────────────────────────────────────────

def process_image(image_path: str) -> dict:
    """Full pipeline for one receipt image."""
    print(f"\n  📄 {Path(image_path).name}")

    # Step 1: PaddleOCR (fast, high-quality Japanese text extraction)
    print("    → Running PaddleOCR...", end=" ", flush=True)
    ocr_text, ocr_conf = extract_text_paddle(image_path)
    if ocr_text:
        print(f"✓ ({ocr_conf:.0%} mean confidence, {len(ocr_text.split())} words)")
    else:
        print("skipped (unavailable or no text found)")

    # Step 2: LLM structuring (vision + optional OCR text as context)
    print("    → Structuring with LLM...", end=" ", flush=True)
    data = structure_with_llm(image_path, ocr_text)
    if not data:
        print("✗ failed")
        return {
            "filename":    Path(image_path).name,
            "date":        "UNKNOWN",
            "time":        "UNKNOWN",
            "store":       "UNKNOWN",
            "address":     "UNKNOWN",
            "amount":      "UNKNOWN",
            "currency":    "UNKNOWN",
            "category":    "other",
            "confidence":  0.0,
            "flag_reason": "LLM_FAILED",
            "raw_text":    ocr_text[:300],
        }
    print("✓")

    # Step 3: Confidence evaluation
    overall_conf, flag_reasons = evaluate_confidence(data, ocr_conf)
    is_flagged = len(flag_reasons) > 0

    status = "🚩 FLAGGED" if is_flagged else "✅ OK"
    print(f"    → Confidence: {overall_conf:.0%}  {status}")
    if flag_reasons:
        for r in flag_reasons:
            print(f"       • {r}")

    return {
        "filename":    Path(image_path).name,
        "date":        data.get("date",     "UNKNOWN"),
        "time":        data.get("time",     "UNKNOWN"),
        "store":       data.get("store",    "UNKNOWN"),
        "address":     data.get("address",  "UNKNOWN"),
        "amount":      data.get("amount",   "UNKNOWN"),
        "currency":    data.get("currency", "UNKNOWN"),
        "category":    data.get("category", "other"),
        "confidence":  overall_conf,
        "flag_reason": "; ".join(flag_reasons) if flag_reasons else "",
        "raw_text":    ocr_text[:300],
    }


# ── CSV writing ────────────────────────────────────────────────────────────────

def write_csv(rows: list[dict], path: str):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# ── Interactive review mode ────────────────────────────────────────────────────

def review_flagged(flagged_csv: str, output_csv: str, review_all: bool = False):
    """
    Load flagged rows, let user correct them interactively, then merge back.
    Pass review_all=True to re-review already-reviewed rows from the main CSV.
    """
    if review_all:
        # Pull all rows from main output for re-review
        if not Path(output_csv).exists():
            print(f"No output file found at {output_csv}")
            return
        with open(output_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"  Re-reviewing all {len(rows)} rows from {output_csv}")
    else:
        if not Path(flagged_csv).exists():
            print(f"No flagged file found at {flagged_csv}")
            return
        with open(flagged_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    if not rows:
        print("No rows to review.")
        return

    print(f"\n{'='*60}")
    print(f"  Reviewing {len(rows)} flagged receipt(s)")
    print(f"  Press Enter to keep current value, or type a new one.")
    print(f"{'='*60}")

    corrected = []
    for i, row in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}] {row['filename']}")
        print(f"  Flag reason : {row['flag_reason']}")
        if row.get('raw_text', '').strip():
            print(f"  Raw OCR     : {row['raw_text'][:120]}")
        print()

        for field in ["date", "time", "store", "address", "amount", "currency", "category"]:
            current = row.get(field, "UNKNOWN")
            new_val = input(f"  {field:10} [{current}]: ").strip()
            if new_val:
                row[field] = new_val

        row["flag_reason"] = "MANUALLY_REVIEWED"
        row["confidence"]  = "1.0"
        corrected.append(row)

    # Merge with existing output CSV
    existing = []
    if Path(output_csv).exists():
        with open(output_csv, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))

    flagged_names = {r["filename"] for r in corrected}
    merged = [r for r in existing if r["filename"] not in flagged_names] + corrected
    write_csv(merged, output_csv)
    print(f"\n✅ Merged {len(corrected)} reviewed rows into {output_csv}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    global VISION_MODEL

    parser = argparse.ArgumentParser(description="Hybrid receipt processor")
    parser.add_argument("--input",  default="./receipts", help="Folder of receipt images")
    parser.add_argument("--output", default=OUTPUT_CSV,   help="Output CSV path")
    parser.add_argument("--review",    action="store_true", help="Review flagged rows interactively")
    parser.add_argument("--review-all", action="store_true", help="Re-review ALL rows in output CSV")
    parser.add_argument("--reprocess", nargs="+",            help="Force reprocess specific filenames e.g. --reprocess IMG_4177.png IMG_4181.png")
    parser.add_argument("--model",  default=VISION_MODEL,   help="Ollama model name")
    args = parser.parse_args()

    VISION_MODEL = args.model

    if args.review_all:
        review_flagged(FLAGGED_CSV, args.output, review_all=True)
        return

    if args.review:
        review_flagged(FLAGGED_CSV, args.output)
        return

    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"❌ Input folder not found: {input_dir}")
        print(f"   Create it and add receipt images, then re-run.")
        return

    images = sorted([p for p in input_dir.iterdir()
                     if p.suffix.lower() in IMAGE_EXTS])

    if not images:
        print(f"❌ No images found in {input_dir}")
        print(f"   Supported formats: {', '.join(IMAGE_EXTS)}")
        return

    # Load already-processed filenames so we can skip them on resume
    already_done = set()
    existing_rows = []
    if Path(args.output).exists():
        with open(args.output, newline="", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
            already_done = {r["filename"] for r in existing_rows}

    # --reprocess forces specific files to be re-run even if already done
    force_reprocess = set(args.reprocess) if args.reprocess else set()
    already_done -= force_reprocess
    if force_reprocess:
        existing_rows = [r for r in existing_rows if r["filename"] not in force_reprocess]

    pending = [p for p in images if p.name not in already_done]
    skipped = len(images) - len(pending)

    print(f"\n{'='*60}")
    print(f"  🧾 Receipt Processor")
    print(f"  Found {len(images)} image(s) in {input_dir}")
    if skipped:
        print(f"  ⏭  Skipping {skipped} already processed — delete {args.output} to reprocess")
    print(f"  ⏳ To process: {len(pending)}")
    print(f"  Model: {VISION_MODEL}")
    print(f"{'='*60}")

    if not pending:
        print("\n  Nothing new to process!")
        return

    all_rows = list(existing_rows)  # start with what we already have
    flagged_rows = [r for r in existing_rows if r.get("flag_reason", "")]

    for img in pending:
        row = process_image(str(img))
        all_rows.append(row)
        if row["flag_reason"] and row["flag_reason"] != "":
            flagged_rows.append(row)

    # Write outputs
    write_csv(all_rows, args.output)
    if flagged_rows:
        write_csv(flagged_rows, FLAGGED_CSV)

    # Summary
    ok_count      = len(all_rows) - len(flagged_rows)
    print(f"\n{'='*60}")
    print(f"  ✅ Auto-processed : {ok_count}/{len(all_rows)}")
    print(f"  🚩 Flagged        : {len(flagged_rows)}/{len(all_rows)}")
    print(f"\n  Output  → {args.output}")
    if flagged_rows:
        print(f"  Flagged → {FLAGGED_CSV}")
        print(f"\n  To review flagged items interactively:")
        print(f"    python receipt_processor.py --review")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test-one":
        # Quick test: run just one image and print raw LLM output
        # Usage: python3 receipt_processor.py --test-one receipts/IMG_4176.png
        if len(sys.argv) < 3:
            print("Usage: python3 receipt_processor.py --test-one <image_path>")
            sys.exit(1)
        img = sys.argv[2]
        print(f"Testing with {img}...")
        print("\n--- Raw LLM response ---")
        import base64
        with open(img, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        response = ollama.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": "This is a receipt. Please extract: date, store name, total amount, currency, and category (food/transport/shopping/entertainment/health/utilities/other). Reply with only a JSON object.", "images": [img_b64]}]
        )
        print(response["message"]["content"])
        print("--- End ---")
    else:
        main()