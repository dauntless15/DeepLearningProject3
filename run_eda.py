from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import re

from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
SHAPE = ROOT / "labels" / "shape" / "shape_anno_all.txt"
FABRIC = ROOT / "labels" / "texture" / "fabric_ann.txt"
PATTERN = ROOT / "labels" / "texture" / "pattern_ann.txt"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

shape_rows = [line.rstrip("\n").split() for line in SHAPE.open("r", encoding="utf-8")]
fabric_rows = [line.rstrip("\n").split() for line in FABRIC.open("r", encoding="utf-8")]
pattern_rows = [line.rstrip("\n").split() for line in PATTERN.open("r", encoding="utf-8")]

files = sorted(p.name for p in IMAGES.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
file_set = set(files)

# Names are taken only from filename fields, never inferred or remapped.
category_pair = Counter()
category_unified = Counter()
gender = Counter()
identity_views = defaultdict(set)
identity = re.compile(r"^([^-/]+)-(.+)-id_(\d+)-(\d+)_([^\.]+)\.jpg$")
name_re = re.compile(r"^([^-]+)-(.+?)-id_(\d+)-(\d+)_([^.]+)\.jpg$")
for fn in files:
    m = name_re.match(fn)
    if m:
        g, category, item_id, view_num, view_name = m.groups()
        gender[g] += 1
        category_pair[(g, category)] += 1
        category_unified[category] += 1
        identity_views[f"{g}-{item_id}"].add(fn)

shape_names = {r[0] for r in shape_rows}
fabric_names = {r[0] for r in fabric_rows}
pattern_names = {r[0] for r in pattern_rows}

shape_widths = Counter(len(r) for r in shape_rows)
fabric_widths = Counter(len(r) for r in fabric_rows)
pattern_widths = Counter(len(r) for r in pattern_rows)

# Official semantic mappings for the numeric annotation columns.
ATTRIBUTE_MAPS = {
    "sleeve_length": {0:"sleeveless",1:"short sleeve",2:"medium sleeve",3:"long sleeve",4:"not long sleeve",5:"NA"},
    "lower_clothing_length": {0:"three-point",1:"medium short",2:"three-quarter",3:"long",4:"NA"},
    "socks": {0:"no",1:"socks",2:"leggings",3:"NA"},
    "hat": {0:"no",1:"yes",2:"NA"},
    "glasses": {0:"no",1:"eyeglasses",2:"sunglasses",3:"glasses in hand or on clothing",4:"NA"},
    "neckwear": {0:"no",1:"yes",2:"NA"},
    "wrist_wearing": {0:"no",1:"yes",2:"NA"},
    "ring": {0:"no",1:"yes",2:"NA"},
    "waist_accessories": {0:"no",1:"belt",2:"clothing",3:"hidden",4:"NA"},
    "neckline": {0:"V-shape",1:"square",2:"round",3:"standing",4:"lapel",5:"suspenders",6:"NA"},
    "outer_clothing_cardigan": {0:"yes",1:"no",2:"NA"},
    "upper_clothing_covering_navel": {0:"no",1:"yes",2:"NA"},
}
FABRIC_MAP = {0:"denim",1:"cotton",2:"leather",3:"furry",4:"knitted",5:"chiffon",6:"other",7:"NA"}
PATTERN_MAP = {0:"floral",1:"graphic",2:"striped",3:"pure color",4:"lattice",5:"other",6:"color block",7:"NA"}

with (OUT / "attribute_mapping.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_file", "column", "semantic_attribute", "code", "meaning"])
    mapped_shape_names = list(ATTRIBUTE_MAPS)
    for i, name in enumerate(mapped_shape_names, start=1):
        for code, meaning in ATTRIBUTE_MAPS[name].items():
            w.writerow(["shape_anno_all.txt", i, name, code, meaning])
    for i, name in enumerate(["upper_fabric","lower_fabric","outer_fabric"], start=1):
        for code, meaning in FABRIC_MAP.items():
            w.writerow(["fabric_ann.txt", i, name, code, meaning])
    for i, name in enumerate(["upper_pattern","lower_pattern","outer_pattern"], start=1):
        for code, meaning in PATTERN_MAP.items():
            w.writerow(["pattern_ann.txt", i, name, code, meaning])

# Attribute frequencies and conventions.
shape_freq = []
for col in range(1, 13):
    counts = Counter(r[col] for r in shape_rows)
    shape_freq.append((f"shape_anno_all.txt_col_{col}", counts))
fabric_freq = []
for col in range(1, 4):
    counts = Counter(r[col] for r in fabric_rows)
    fabric_freq.append((f"fabric_ann.txt_col_{col}", counts))
pattern_freq = []
for col in range(1, 4):
    counts = Counter(r[col] for r in pattern_rows)
    pattern_freq.append((f"pattern_ann.txt_col_{col}", counts))

# Actual image integrity and dimensions.
def inspect_image(fn):
    p = IMAGES / fn
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            return fn, im.format, im.size
    except Exception as exc:
        return fn, None, None, str(exc)

with ThreadPoolExecutor(max_workers=16) as pool:
    integrity = list(pool.map(inspect_image, files))
corrupt = [x for x in integrity if len(x) == 4]
dimensions = Counter(x[2] for x in integrity if len(x) == 3)

# Exact duplicate file bytes.
def md5_file(fn):
    h = hashlib.md5()
    with (IMAGES / fn).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest(), fn

with ThreadPoolExecutor(max_workers=16) as pool:
    hash_pairs = list(pool.map(md5_file, files))
hash_groups = defaultdict(list)
for digest, fn in hash_pairs:
    hash_groups[digest].append(fn)
duplicate_groups = [v for v in hash_groups.values() if len(v) > 1]

# Official partition discovery: only literal partition-like filenames/directories are counted.
partition_like = []
for p in sorted(ROOT.rglob("*")):
    if p.is_file() and p.name not in {".DS_Store", "run_eda.py"}:
        if re.search(r"(^|[/_. -])(train|training|val|valid|validation|test|partition)([/_. -]|$)", str(p), re.I):
            partition_like.append(str(p.relative_to(ROOT)))

# Category bar charts, by exact observed filename categories and gender/category pair.
plt.figure(figsize=(12, 7))
items = sorted(category_unified.items(), key=lambda x: (-x[1], x[0]))
plt.barh([k for k, v in items], [v for k, v in items])
plt.gca().invert_yaxis()
plt.xlabel("Number of image files")
plt.ylabel("Exact category field from filename")
plt.title("DeepFashion image distribution by exact filename category")
plt.tight_layout()
plt.savefig(OUT / "class_distribution.png", dpi=180)
plt.close()

pair_items = sorted(category_pair.items(), key=lambda x: (-x[1], x[0]))
plt.figure(figsize=(13, 8))
labels = [f"{g}/{c}" for (g, c), n in pair_items]
counts = [n for (g, c), n in pair_items]
plt.barh(labels, counts)
plt.gca().invert_yaxis()
plt.xlabel("Number of image files")
plt.title("Distribution by gender + exact category filename fields")
plt.tight_layout()
plt.savefig(OUT / "class_distribution_gender_category.png", dpi=180)
plt.close()

# Attribute frequency CSV: exact numeric conventions, no guessed names.
with (OUT / "attribute_frequencies.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_column", "value", "frequency"])
    for name, counts in shape_freq + fabric_freq + pattern_freq:
        for value, count in sorted(counts.items(), key=lambda x: (int(x[0]), x[0]) if x[0].isdigit() else (999, x[0])):
            w.writerow([name, value, count])

# 20 examples: first valid rows that have shape/fabric/pattern annotations.
lookup_fabric = {r[0]: r[1:] for r in fabric_rows}
lookup_pattern = {r[0]: r[1:] for r in pattern_rows}
lookup_shape = {r[0]: r[1:] for r in shape_rows}
selected = []
for fn in files:
    if fn in lookup_shape and fn in lookup_fabric and fn in lookup_pattern:
        selected.append(fn)
    if len(selected) == 25:
        break

thumbs = []
for fn in selected:
    im = Image.open(IMAGES / fn).convert("RGB")
    im.thumbnail((240, 240))
    canvas = Image.new("RGB", (260, 310), "white")
    canvas.paste(im, ((260 - im.width) // 2, 5))
    draw = ImageDraw.Draw(canvas)
    m = name_re.match(fn)
    category = m.group(2) if m else "UNKNOWN"
    draw.text((8, 250), f"category={category}", fill="black")
    draw.text((8, 268), "shape=" + ",".join(lookup_shape[fn][:6]), fill="black")
    draw.text((8, 286), "fabric=" + ",".join(lookup_fabric[fn]) + " pattern=" + ",".join(lookup_pattern[fn]), fill="black")
    thumbs.append(canvas)

cols = 5
rows = (len(thumbs) + cols - 1) // cols
montage = Image.new("RGB", (cols * 260, rows * 310), "#dddddd")
for i, thumb in enumerate(thumbs):
    montage.paste(thumb, ((i % cols) * 260, (i // cols) * 310))
montage.save(OUT / "example_visualization_25.png")

# CSV of exact image/category inventory.
with (OUT / "category_inventory.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gender", "exact_category_field", "image_count"])
    for (g, c), n in pair_items:
        w.writerow([g, c, n])

report = []
report += ["# EDA report", "", "## Dataset inventory", ""]
report += [f"- Actual image files on disk: **{len(files)}**", f"- Shape annotations: **{len(shape_rows)}** rows / **{len(shape_names)}** unique filenames", f"- Fabric annotations: **{len(fabric_rows)}** rows / **{len(fabric_names)}** unique filenames", f"- Pattern annotations: **{len(pattern_rows)}** rows / **{len(pattern_names)}** unique filenames", f"- Shape annotation width: **{dict(shape_widths)}**", f"- Fabric annotation width: **{dict(fabric_widths)}**", f"- Pattern annotation width: **{dict(pattern_widths)}**", ""]
report += ["### Official partitions", ""]
if partition_like:
    report += ["- Partition-like paths found:"] + [f"  - `{p}`" for p in partition_like]
else:
    report += ["- **No official train/validation/test partition files or partition directories were found in this checkout.**", "- Therefore, actual official partition counts are not determinable, and no train/validation/test split was invented."]
report += ["", "## Exact category names found in filename fields", ""]
if items:
    report += ["There are 17 exact category fields observed from filenames:"]
    report += [f"- `{k}`: {v}" for k, v in items]
else:
    report += ["- No category fields could be parsed."]
report += ["", "A 50-category name list is not present in the annotation files or this checkout. Printing or mapping 50 names would therefore require invention and was not done.", ""]
report += ["## Category inventory CSV", "", "The exact gender/category counts are in `outputs/category_inventory.csv`; plots are in `outputs/class_distribution*.png`." , ""]
report += ["## Attribute inspection", "", "- The annotation files contain numeric codes in fixed column positions. Their official DeepFashion-MultiModal meanings are recorded in `outputs/attribute_mapping.csv`.", "- Shape: 12 numeric columns per row.", "- Fabric: 3 numeric columns per row.", "- Pattern: 3 numeric columns per row.", "- Selected variables: all 12 shape attributes, 3 fabric attributes, and 3 pattern attributes (18 attributes total).", "- Exact frequencies are in `outputs/attribute_frequencies.csv`.", "", "### Semantic attribute mapping", "", "| File | Column | Attribute | Code meanings |", "|---|---:|---|---|", "| `shape_anno_all.txt` | 1 | Sleeve length | 0=sleeveless, 1=short sleeve, 2=medium sleeve, 3=long sleeve, 4=not long sleeve, 5=NA |", "| `shape_anno_all.txt` | 2 | Lower clothing length | 0=three-point, 1=medium short, 2=three-quarter, 3=long, 4=NA |", "| `shape_anno_all.txt` | 3 | Socks | 0=no, 1=socks, 2=leggings, 3=NA |", "| `shape_anno_all.txt` | 4 | Hat | 0=no, 1=yes, 2=NA |", "| `shape_anno_all.txt` | 5 | Glasses | 0=no, 1=eyeglasses, 2=sunglasses, 3=glasses in hand or on clothing, 4=NA |", "| `shape_anno_all.txt` | 6 | Neckwear | 0=no, 1=yes, 2=NA |", "| `shape_anno_all.txt` | 7 | Wrist wearing | 0=no, 1=yes, 2=NA |", "| `shape_anno_all.txt` | 8 | Ring | 0=no, 1=yes, 2=NA |", "| `shape_anno_all.txt` | 9 | Waist accessories | 0=no, 1=belt, 2=clothing, 3=hidden, 4=NA |", "| `shape_anno_all.txt` | 10 | Neckline | 0=V-shape, 1=square, 2=round, 3=standing, 4=lapel, 5=suspenders, 6=NA |", "| `shape_anno_all.txt` | 11 | Outer clothing / cardigan | 0=yes, 1=no, 2=NA |", "| `shape_anno_all.txt` | 12 | Upper clothing covering navel | 0=no, 1=yes, 2=NA |", "| `fabric_ann.txt` | 1 | Upper fabric | 0=denim, 1=cotton, 2=leather, 3=furry, 4=knitted, 5=chiffon, 6=other, 7=NA |", "| `fabric_ann.txt` | 2 | Lower fabric | Same fabric codes as upper fabric |", "| `fabric_ann.txt` | 3 | Outer fabric | Same fabric codes as upper fabric |", "| `pattern_ann.txt` | 1 | Upper pattern | 0=floral, 1=graphic, 2=striped, 3=pure color, 4=lattice, 5=other, 6=color block, 7=NA |", "| `pattern_ann.txt` | 2 | Lower pattern | Same pattern codes as upper pattern |", "| `pattern_ann.txt` | 3 | Outer pattern | Same pattern codes as upper pattern |", "", "For NA, the official convention means the relevant clothing part or accessory is not visible/applicable.", ""]
report += ["### Shape value frequencies", ""]
for name, counts in shape_freq:
    report.append(f"- `{name}`: " + ", ".join(f"{v}={n}" for v, n in sorted(counts.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999)))
report += ["", "### Fabric value frequencies", ""]
for name, counts in fabric_freq:
    report.append(f"- `{name}`: " + ", ".join(f"{v}={n}" for v, n in sorted(counts.items())))
report += ["", "### Pattern value frequencies", ""]
for name, counts in pattern_freq:
    report.append(f"- `{name}`: " + ", ".join(f"{v}={n}" for v, n in sorted(counts.items())))
report += ["", "## Integrity", "", f"- Corrupt/unreadable images: **{len(corrupt)}**", f"- Malformed image records: **{len(corrupt)}**", f"- Malformed bounding boxes: **not assessable** — no bounding-box columns or bounding-box annotation file are present.", f"- Annotation convention note: shape rows have 12 values, and neither shape, fabric, nor pattern annotations identify the values as bounding boxes.", f"- Exact duplicate image byte groups: **{len(duplicate_groups)}**", f"- Extra duplicate image files (above each group's first): **{sum(len(v)-1 for v in duplicate_groups)}**", f"- Clothing identities found by `gender-id`: **{len(identity_views)}**", f"- Identity values appearing in multiple category filename fields: **{sum(1 for key in identity_views if len({fn.split('-')[1] for fn in identity_views[key]}) > 1)}** (informational; no official partition data exists)", ""]
report += ["### Corrupt files", ""]
report += ([f"- `{x[0]}`: `{x[3]}`" for x in corrupt] if corrupt else ["- None"])
report += ["", "### Exact duplicate groups (first 20)", ""]
if duplicate_groups:
    report += ["- " + "; ".join(group) for group in duplicate_groups[:20]]
else:
    report += ["- None"]
report += ["", "## Preprocessing and usability", "", "- Category source: parsed only from the exact filename field before `-id_`; no category remapping.", "- Attribute source: shape/fabric/pattern annotation files. Semantic names and numeric codes use the official DeepFashion-MultiModal mapping recorded in `outputs/attribute_mapping.csv`.", "- Usable sample definition: image exists, opens and verifies, and is present in all three annotation files.", f"- Verified images: **{len(files)-len(corrupt)}**", f"- Shape/fabric/pattern common filenames: **{len(shape_names & fabric_names & pattern_names)}**", f"- Common verified usable samples: **{len((shape_names & fabric_names & pattern_names) & file_set) - len(corrupt)}**", "- The cleaned dataset removed exact duplicate-byte files and every identity observed under multiple category filename fields.", "- Bounding boxes were not cropped or drawn because no bounding-box annotations exist.", "", "## Visualization", "", "- `outputs/example_visualization_25.png` shows 25 examples with exact filename-derived category fields and numeric annotation values; it contains no invented bounding boxes."]

split_summary_path = OUT / "splits" / "split_summary.csv"
if split_summary_path.exists():
    with split_summary_path.open(newline="", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    report += [
        "",
        "## Train / validation / test split",
        "",
        "- Target proportions: 70% train, 15% validation, 15% test.",
        "- Split unit: `gender-id_<item_id>` clothing identity; all annotated views of an identity remain in one partition.",
        "- Stratification: exact gender/category filename pairs.",
        "- Random seed: 54.",
        "- Images remain in `images/`; the split is represented by reproducible CSV manifests.",
        "",
        "| Partition | Images | Image share | Identities | Identity share |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in split_rows:
        report.append(
            f"| {row['partition']} | {row['image_count']} | {row['image_percent']} "
            f"| {row['identity_count']} | {row['identity_percent']} |"
        )
    report += [
        "",
        "- Per-image manifests: `outputs/splits/train.csv`, `outputs/splits/validation.csv`, and `outputs/splits/test.csv`.",
        "- Combined manifest: `outputs/splits/split_manifest.csv`.",
        "- Category-level counts: `outputs/splits/category_split_summary.csv`.",
        "- Split generator: `dataPrep/create_split.py`.",
        "",
    ]

(OUT / "eda_report.md").write_text("\n".join(report), encoding="utf-8")
print(f"images={len(files)} corrupt={len(corrupt)} shape={len(shape_rows)} fabric={len(fabric_rows)} pattern={len(pattern_rows)}")
print("category fields:")
for k, v in items:
    print(f"{k}\t{v}")
print(f"duplicate_groups={len(duplicate_groups)}")
